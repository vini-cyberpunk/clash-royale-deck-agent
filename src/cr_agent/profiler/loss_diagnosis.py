"""Standard competitive 1v1 battlelog loss-diagnosis engine."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from cr_agent.domain.cards import (
    CardRole,
    DeckArchetype,
    classify_deck_archetype,
    get_card_metadata,
)
from cr_agent.domain.modes import is_standard_competitive_match
from cr_agent.models.clash import BattleLogEntry, BattleParticipant, PlayerProfile

EMPTY_DIAGNOSIS_MESSAGE: Final[str] = (
    "Play a few standard Ranked/Ladder 1v1s to unlock loss diagnosis"
)

# Inverse rock-paper-scissors counter suggestions per nemesis archetype.
_COUNTER_ARCHETYPES: Final[dict[DeckArchetype, tuple[DeckArchetype, ...]]] = {
    DeckArchetype.BEATDOWN: (DeckArchetype.CYCLE, DeckArchetype.BAIT),
    DeckArchetype.BAIT: (DeckArchetype.SIEGE, DeckArchetype.CONTROL),
    DeckArchetype.SIEGE: (DeckArchetype.BEATDOWN, DeckArchetype.BRIDGE_SPAM),
    DeckArchetype.BRIDGE_SPAM: (DeckArchetype.CONTROL, DeckArchetype.BAIT),
    DeckArchetype.CONTROL: (DeckArchetype.BEATDOWN, DeckArchetype.GRAVEYARD),
    DeckArchetype.GRAVEYARD: (DeckArchetype.CYCLE,),
    DeckArchetype.CYCLE: (DeckArchetype.BRIDGE_SPAM,),
    DeckArchetype.HYBRID: (DeckArchetype.CONTROL, DeckArchetype.CYCLE),
}


class NemesisArchetype(BaseModel):
    """Archetype that has beaten the player in recent standard 1v1 battles."""

    model_config = ConfigDict(frozen=True)

    archetype: DeckArchetype
    losses: int = Field(ge=0)
    games: int = Field(ge=0)
    win_rate: float = Field(ge=0.0, le=1.0)


class ThreatCard(BaseModel):
    """Enemy win-condition or key threat card seen in recent losses."""

    model_config = ConfigDict(frozen=True)

    card_id: int
    card_name: str
    losses_against: int = Field(ge=0)


class LossDiagnosisReport(BaseModel):
    """Structured tactical loss-diagnosis report from standard 1v1 matches."""

    model_config = ConfigDict(frozen=True)

    total_standard_games: int = Field(ge=0)
    total_losses: int = Field(ge=0)
    avg_elixir_leaked_wins: float | None = None
    avg_elixir_leaked_losses: float | None = None
    nemesis_archetypes: tuple[NemesisArchetype, ...] = ()
    top_threat_cards: tuple[ThreatCard, ...] = ()
    summary_bullets: tuple[str, ...] = ()
    recommended_counter_archetypes: tuple[DeckArchetype, ...] = ()


def _safe_normalize_tag(tag: str) -> str:
    from cr_agent.api.client import normalize_player_tag

    try:
        return normalize_player_tag(tag)
    except ValueError:
        return tag.strip().upper()


def _locate_player_and_enemy(
    entry: BattleLogEntry,
    player_tag_norm: str,
) -> tuple[BattleParticipant, BattleParticipant]:
    team_part = entry.team[0]
    opp_part = entry.opponent[0]
    if _safe_normalize_tag(opp_part.tag) == player_tag_norm:
        return opp_part, team_part
    return team_part, opp_part


def _fmt_arch(arch: DeckArchetype) -> str:
    return arch.value.replace("_", " ").title()


def diagnose_recent_losses(
    profile: PlayerProfile,
    battles: Sequence[BattleLogEntry],
) -> LossDiagnosisReport:
    """Analyze standard 1v1 losses, nemesis archetypes, threat cards, and leaked elixir."""
    standard_battles = [b for b in battles if is_standard_competitive_match(b)]
    if not standard_battles:
        return LossDiagnosisReport(
            total_standard_games=0,
            total_losses=0,
            summary_bullets=(EMPTY_DIAGNOSIS_MESSAGE,),
        )

    player_tag_norm = _safe_normalize_tag(profile.tag)
    arch_games: dict[DeckArchetype, int] = defaultdict(int)
    arch_losses: dict[DeckArchetype, int] = defaultdict(int)
    arch_wins: dict[DeckArchetype, int] = defaultdict(int)
    win_con_losses: dict[int, int] = defaultdict(int)
    all_card_losses: dict[int, int] = defaultdict(int)
    leaked_wins: list[float] = []
    leaked_losses: list[float] = []
    total_losses = 0

    for entry in standard_battles:
        me, foe = _locate_player_and_enemy(entry, player_tag_norm)
        foe_ids = [card.id for card in foe.cards]
        foe_arch = classify_deck_archetype(foe_ids)
        arch_games[foe_arch] += 1

        if me.crowns > foe.crowns:
            arch_wins[foe_arch] += 1
            if me.elixir_leaked is not None:
                leaked_wins.append(float(me.elixir_leaked))
        elif me.crowns < foe.crowns:
            total_losses += 1
            arch_losses[foe_arch] += 1
            if me.elixir_leaked is not None:
                leaked_losses.append(float(me.elixir_leaked))
            for cid in set(foe_ids):
                all_card_losses[cid] += 1
                meta = get_card_metadata(cid)
                if CardRole.WIN_CONDITION in meta.roles:
                    win_con_losses[cid] += 1

    avg_leaked_wins = (
        round(sum(leaked_wins) / len(leaked_wins), 2) if leaked_wins else None
    )
    avg_leaked_losses = (
        round(sum(leaked_losses) / len(leaked_losses), 2) if leaked_losses else None
    )

    nemesis_list = [
        NemesisArchetype(
            archetype=arch,
            losses=losses,
            games=arch_games[arch],
            win_rate=round(arch_wins[arch] / arch_games[arch], 4),
        )
        for arch, losses in arch_losses.items()
        if losses > 0
    ]
    nemesis_list.sort(
        key=lambda item: (-item.losses, item.win_rate, -item.games, item.archetype.value)
    )

    threat_source = win_con_losses if win_con_losses else all_card_losses
    threat_cards = tuple(
        ThreatCard(
            card_id=cid,
            card_name=get_card_metadata(cid).name,
            losses_against=count,
        )
        for cid, count in sorted(
            threat_source.items(),
            key=lambda item: (-item[1], get_card_metadata(item[0]).name, item[0]),
        )[:5]
    )

    recommended: list[DeckArchetype] = []
    for nem in nemesis_list[:2]:
        for counter_arch in _COUNTER_ARCHETYPES.get(nem.archetype, ()):
            if counter_arch not in recommended:
                recommended.append(counter_arch)

    bullets: list[str] = []
    if nemesis_list:
        top = nemesis_list[0]
        leak_note = ""
        if (
            avg_leaked_losses is not None
            and avg_leaked_wins is not None
            and avg_leaked_losses > avg_leaked_wins
        ):
            leak_note = (
                f" (avg {avg_leaked_losses:.1f} elixir leaked in losses vs. "
                f"{avg_leaked_wins:.1f} in wins)"
            )
        if top.win_rate < 0.50:
            bullets.append(
                f"You lost {top.losses}/{top.games} games vs. {_fmt_arch(top.archetype)}"
                f"{leak_note or f' ({top.win_rate:.0%} win rate)'}."
            )
        else:
            wins_total = len(standard_battles) - total_losses
            bullets.append(
                f"Strong recent record ({wins_total}W/{total_losses}L) — no archetype is "
                f"beating you below 50%; closest was {_fmt_arch(top.archetype)} "
                f"({top.games - top.losses}W/{top.losses}L, {top.win_rate:.0%})."
            )
        if threat_cards:
            top_threats = ", ".join(
                f"{t.card_name} ({t.losses_against})" for t in threat_cards[:3]
            )
            bullets.append(f"Top threat cards in losses: {top_threats}.")
        if (
            avg_leaked_losses is not None
            and avg_leaked_wins is not None
            and avg_leaked_losses - avg_leaked_wins >= 0.4
        ):
            gap = avg_leaked_losses - avg_leaked_wins
            bullets.append(
                f"Elixir discipline gap: you leaked {gap:.1f} more elixir per loss than win."
            )
        if recommended and top.win_rate < 0.50:
            rec_names = " or ".join(_fmt_arch(a) for a in recommended[:2])
            bullets.append(
                f"Consider shifting toward {rec_names} to punish "
                f"{_fmt_arch(top.archetype)} matchups."
            )
        elif threat_cards and top.win_rate >= 0.50:
            bullets.append(
                f"Focus matchup prep on **{threat_cards[0].card_name}** "
                f"({threat_cards[0].losses_against} of {total_losses} losses)."
            )
    else:
        bullets.append(
            f"Undefeated across {len(standard_battles)} recent standard 1v1 games — "
            "no nemesis archetype detected!"
        )
        if avg_leaked_wins is not None:
            bullets.append(
                f"Strong elixir control: averaging {avg_leaked_wins:.1f} elixir leaked per win."
            )

    return LossDiagnosisReport(
        total_standard_games=len(standard_battles),
        total_losses=total_losses,
        avg_elixir_leaked_wins=avg_leaked_wins,
        avg_elixir_leaked_losses=avg_leaked_losses,
        nemesis_archetypes=tuple(nemesis_list),
        top_threat_cards=threat_cards,
        summary_bullets=tuple(bullets[:4]),
        recommended_counter_archetypes=tuple(recommended),
    )


__all__ = [
    "EMPTY_DIAGNOSIS_MESSAGE",
    "LossDiagnosisReport",
    "NemesisArchetype",
    "ThreatCard",
    "diagnose_recent_losses",
]

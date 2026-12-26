"""Data-driven Clash Royale level-interaction breakpoint simulator."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from cr_agent.domain.cards import CardRole, get_card_metadata

DEFAULT_CARD_STATS_PATH: Final[Path] = (
    Path(__file__).resolve().parents[3] / "data" / "card_stats_lv11.json"
)
LEVEL_SCALE_BASE: Final[int] = 11
LEVEL_SCALE_FACTOR: Final[float] = 1.1
EXACT_LEVEL_RANGE: Final[tuple[int, ...]] = (11, 12, 13, 14, 15, 16)
BURST_TOWER_HIT_SPEED_THRESHOLD: Final[float] = 0.5
BREAKPOINT_DECAY_RATE: Final[float] = 0.08
SEVERITY_SMALL_SPELL_MISS: Final[float] = 1.6
SEVERITY_CONNECTION_FLIP: Final[float] = 1.4
SEVERITY_TOWER_SHOT_FLIP: Final[float] = 1.5
SEVERITY_DEFENSIVE_SPELL_DIE: Final[float] = 1.0
SEVERITY_SWARM_ONE_SHOT_MISS: Final[float] = 0.7
SWARM_TARGET_IDS: Final[tuple[int, ...]] = (
    26000010,  # Skeletons
    26000049,  # Bats
    26000019,  # Spear Goblins
    26000002,  # Goblins
    28000004,  # Goblin Barrel
    26000041,  # Goblin Gang
    26000005,  # Minions
    26000026,  # Princess
    26000040,  # Dart Goblin
)

TOWER_PRINCESS_ID: Final[int] = 159000000
ROYAL_CHEF_ID: Final[int] = 159000004
WALL_BREAKERS_ID: Final[int] = 26000058
HEAL_SPIRIT_ID: Final[int] = 28000016
CONNECT_SPIRIT_IDS: Final[frozenset[int]] = frozenset(
    {
        26000030,  # Ice Spirit
        26000031,  # Fire Spirit
        26000084,  # Electro Spirit
    }
)
ALL_SPIRIT_IDS: Final[frozenset[int]] = CONNECT_SPIRIT_IDS | frozenset({HEAL_SPIRIT_ID})
STANDARD_CONNECT_TOWER_IDS: Final[frozenset[int]] = frozenset(
    {
        TOWER_PRINCESS_ID,
        ROYAL_CHEF_ID,
    }
)


class SpellBaseStats(BaseModel):
    """Tournament Standard (Level 11) damage profile for a spell card."""

    model_config = ConfigDict(frozen=True)

    name: str
    damage_per_wave: int = Field(gt=0)
    waves: int = Field(default=1, ge=1)
    ground_only: bool = False
    damage_by_level: dict[int, int] = Field(default_factory=dict)


class TowerTroopBaseStats(BaseModel):
    """Tournament Standard (Level 11) per-shot damage profile for a Tower Troop."""

    model_config = ConfigDict(frozen=True)

    name: str
    damage: int = Field(gt=0)
    hit_speed: float = Field(default=1.0, gt=0.0)
    damage_by_level: dict[int, int] = Field(default_factory=dict)


class TroopBaseStats(BaseModel):
    """Tournament Standard (Level 11) survivability and swarm-clear profile for a troop."""

    model_config = ConfigDict(frozen=True)

    name: str
    hp: int = Field(gt=0)
    shield_hp: int = Field(default=0, ge=0)
    flying: bool = False
    tower_sensitive: bool = False
    attack_damage: int = Field(default=0, ge=0)
    area_or_nova_damage: int = Field(default=0, ge=0)
    targets_air: bool = False
    swarm_clear_attacker: bool = False
    hp_by_level: dict[int, int] = Field(default_factory=dict)
    shield_by_level: dict[int, int] = Field(default_factory=dict)
    attack_by_level: dict[int, int] = Field(default_factory=dict)
    nova_by_level: dict[int, int] = Field(default_factory=dict)


class CardStatsTable(BaseModel):
    """Validated Tournament Standard (Level 11) card stats dataset."""

    model_config = ConfigDict(frozen=True)

    patch_version: str
    base_level: int = LEVEL_SCALE_BASE
    spells: dict[int, SpellBaseStats]
    tower_troops: dict[int, TowerTroopBaseStats] = Field(default_factory=dict)
    troops: dict[int, TroopBaseStats]


class BreakpointAlert(BaseModel):
    """Single level-flip interaction alert for an under-leveled card."""

    model_config = ConfigDict(frozen=True)

    card_id: int
    card_name: str
    player_level: int
    target_level: int
    severity: Literal["critical", "warning"]
    summary: str
    penalty: float = Field(ge=0.0)


class BreakpointReport(BaseModel):
    """Aggregated fatal level-breakpoint report for an 8-card deck."""

    model_config = ConfigDict(frozen=True)

    alerts: tuple[BreakpointAlert, ...] = ()
    total_penalty: float = Field(default=0.0, ge=0.0)
    critical_count: int = Field(default=0, ge=0)


@lru_cache(maxsize=4)
def _load_card_stats_cached(path_str: str) -> CardStatsTable:
    raw = json.loads(Path(path_str).read_text(encoding="utf-8"))
    return CardStatsTable.model_validate(raw)


def load_card_stats(path: Path | None = None) -> CardStatsTable:
    """Load and cache the Level-11 base stats JSON table."""
    resolved = (path or DEFAULT_CARD_STATS_PATH).resolve()
    return _load_card_stats_cached(str(resolved))


def scale_stat(base_lv11: int, level: int) -> int:
    """Scale a Tournament Standard (Level 11) integer stat using 10% per-level growth."""
    return round(base_lv11 * (LEVEL_SCALE_FACTOR ** (level - LEVEL_SCALE_BASE)))


def resolve_stat(
    base_lv11: int,
    level: int,
    exact_by_level: Mapping[int, int] | None = None,
) -> int:
    """Return exact synced stat for ``level`` in ``11..16`` when present, else ``scale_stat``."""
    if exact_by_level is not None and level in EXACT_LEVEL_RANGE:
        exact = exact_by_level.get(level)
        if exact is not None:
            return exact
    return scale_stat(base_lv11, level)


def spell_kills_troop(
    spell_id: int,
    spell_level: int,
    troop_id: int,
    troop_level: int,
    *,
    stats: CardStatsTable | None = None,
) -> bool:
    """Simulate wave-by-wave spell damage with Clash Royale shield-absorption rules.

    A wave striking an active shield reduces or breaks the shield without overflowing
    into base HP; only subsequent waves damage base HP.
    """
    table = stats or load_card_stats()
    spell = table.spells.get(spell_id)
    troop = table.troops.get(troop_id)
    if spell is None or troop is None:
        return False
    if spell.ground_only and troop.flying:
        return False

    dmg = resolve_stat(spell.damage_per_wave, spell_level, spell.damage_by_level)
    hp = resolve_stat(troop.hp, troop_level, troop.hp_by_level)
    shield = (
        resolve_stat(troop.shield_hp, troop_level, troop.shield_by_level)
        if troop.shield_hp > 0
        else 0
    )

    for _ in range(spell.waves):
        if shield > 0:
            shield = max(0, shield - dmg)
        else:
            hp -= dmg
            if hp <= 0:
                return True
    return hp <= 0


def tower_hits_to_kill(
    tower_id: int,
    tower_lv: int,
    troop_id: int,
    troop_lv: int,
    *,
    stats: CardStatsTable | None = None,
) -> int:
    """Return number of shots a Tower Troop needs to kill a troop (shield-aware).

    Returns ``0`` if either ``tower_id`` or ``troop_id`` is not in the stats table.
    """
    table = stats or load_card_stats()
    tower = table.tower_troops.get(tower_id)
    troop = table.troops.get(troop_id)
    if tower is None or troop is None:
        return 0

    dmg = resolve_stat(tower.damage, tower_lv, tower.damage_by_level)
    hp = resolve_stat(troop.hp, troop_lv, troop.hp_by_level)
    shield = (
        resolve_stat(troop.shield_hp, troop_lv, troop.shield_by_level)
        if troop.shield_hp > 0
        else 0
    )

    shots = 0
    while hp > 0:
        shots += 1
        if shield > 0:
            shield = max(0, shield - dmg)
        else:
            hp -= dmg
    return shots


def _resolve_troop_effective_damage(troop: TroopBaseStats, level: int) -> int:
    atk = (
        resolve_stat(troop.attack_damage, level, troop.attack_by_level)
        if troop.attack_damage > 0
        else 0
    )
    nova = (
        resolve_stat(troop.area_or_nova_damage, level, troop.nova_by_level)
        if troop.area_or_nova_damage > 0
        else 0
    )
    return max(atk, nova)


def troop_one_shots_target(
    attacker_id: int,
    attacker_lv: int,
    target_id: int,
    target_lv: int,
    *,
    stats: CardStatsTable | None = None,
) -> bool:
    """Return True iff attacker's hit or nova kills an unshielded target in one shot.

    Respects air targeting (``targets_air`` vs. ``flying``) and returns ``False`` for
    shielded targets (``shield_hp > 0``) so single hits never overflow past shields.
    """
    table = stats or load_card_stats()
    attacker = table.troops.get(attacker_id)
    target = table.troops.get(target_id)
    if attacker is None or target is None:
        return False
    if target.shield_hp > 0:
        return False
    if target.flying and not attacker.targets_air:
        return False

    attacker_dmg = _resolve_troop_effective_damage(attacker, attacker_lv)
    if attacker_dmg <= 0:
        return False

    return attacker_dmg >= resolve_stat(target.hp, target_lv, target.hp_by_level)


def _format_shots(count: int) -> str:
    return "1 shot" if count == 1 else f"{count} shots"


def _format_spell_damage(spell: SpellBaseStats, level: int) -> str:
    dmg = resolve_stat(spell.damage_per_wave, level, spell.damage_by_level)
    if spell.waves > 1:
        return f"{dmg}x{spell.waves} dmg"
    return f"{dmg} dmg"


def _format_troop_hp(troop: TroopBaseStats, level: int) -> str:
    hp = resolve_stat(troop.hp, level, troop.hp_by_level)
    if troop.shield_hp > 0:
        shield = resolve_stat(troop.shield_hp, level, troop.shield_by_level)
        return f"{hp} HP + {shield} shield"
    return f"{hp} HP"


def _format_target_group(troops: Sequence[TroopBaseStats], level: int) -> str:
    labels = [_format_troop_hp(troop, level) for troop in troops]
    names = [troop.name for troop in troops]
    if len(set(labels)) == 1:
        return f"{' / '.join(names)} ({labels[0]})"
    return " / ".join(f"{name} ({label})" for name, label in zip(names, labels, strict=True))


def _alert_penalty(deficit: float) -> float:
    return min(2.0, 1.0 + 0.5 * max(0.0, deficit - 1.0))


def analyze_deck_breakpoints(
    card_ids: Sequence[int],
    player_levels: Mapping[int, int],
    target_level: float,
) -> BreakpointReport:
    """Detect fatal ``-1+`` Clash Royale level-flip interactions via Level-11 simulation."""
    table = load_card_stats()
    alerts: list[BreakpointAlert] = []
    seen_ids: set[int] = set()

    for raw_cid in card_ids:
        card_id = int(raw_cid)
        if card_id in seen_ids:
            continue
        seen_ids.add(card_id)

        player_lvl = player_levels.get(card_id)
        if player_lvl is None:
            continue
        deficit = target_level - float(player_lvl)
        if deficit < 1.0 - 1e-9:
            continue

        target_int = max(player_lvl + 1, round(target_level))
        card_name = get_card_metadata(card_id).name
        penalty = _alert_penalty(deficit)

        troop = table.troops.get(card_id)
        if troop is not None:
            flipping_spells = [
                spell
                for spell_id, spell in table.spells.items()
                if not spell_kills_troop(spell_id, target_int, card_id, target_int, stats=table)
                and spell_kills_troop(spell_id, target_int, card_id, player_lvl, stats=table)
            ]
            if flipping_spells:
                troop_hp_str = _format_troop_hp(troop, player_lvl)
                spell_desc = " / ".join(
                    f"{spell.name} ({_format_spell_damage(spell, target_int)})"
                    for spell in flipping_spells
                )
                alerts.append(
                    BreakpointAlert(
                        card_id=card_id,
                        card_name=card_name,
                        player_level=player_lvl,
                        target_level=target_int,
                        severity="critical",
                        summary=(
                            f"{card_name} Lv{player_lvl} ({troop_hp_str}) "
                            f"dies to Lv{target_int} {spell_desc}"
                        ),
                        penalty=round(penalty * SEVERITY_DEFENSIVE_SPELL_DIE, 4),
                    )
                )

            if troop.tower_sensitive:
                tower_flips_by_ratio: dict[tuple[int, int], list[TowerTroopBaseStats]] = {}
                has_connection_flip = False
                for tower_id, tower in table.tower_troops.items():
                    # Burst-fire towers (hit_speed <= 0.5s) already stop equal-level Spirits.
                    if (
                        card_id in ALL_SPIRIT_IDS
                        and tower.hit_speed <= BURST_TOWER_HIT_SPEED_THRESHOLD
                    ):
                        continue
                    hits_equal = tower_hits_to_kill(
                        tower_id, target_int, card_id, target_int, stats=table
                    )
                    hits_under = tower_hits_to_kill(
                        tower_id, target_int, card_id, player_lvl, stats=table
                    )
                    if 0 < hits_under < hits_equal:
                        tower_flips_by_ratio.setdefault((hits_under, hits_equal), []).append(tower)
                        if tower_id in STANDARD_CONNECT_TOWER_IDS and (
                            (card_id in CONNECT_SPIRIT_IDS and hits_equal >= 3)
                            or (
                                card_id == WALL_BREAKERS_ID
                                and hits_equal == 4
                                and hits_under == 3
                            )
                        ):
                            has_connection_flip = True

                if tower_flips_by_ratio:
                    troop_hp_str = _format_troop_hp(troop, player_lvl)
                    clauses = [
                        (
                            f"dies in {_format_shots(hits_under)} to Lv{target_int} "
                            + " / ".join(
                                (
                                    f"{t.name} "
                                    f"({resolve_stat(t.damage, target_int, t.damage_by_level)} dmg)"
                                )
                                for t in towers
                            )
                            + f" instead of {hits_equal}"
                        )
                        for (hits_under, hits_equal), towers in tower_flips_by_ratio.items()
                    ]
                    suffix = " — fails to connect!" if has_connection_flip else ""
                    alerts.append(
                        BreakpointAlert(
                            card_id=card_id,
                            card_name=card_name,
                            player_level=player_lvl,
                            target_level=target_int,
                            severity="critical",
                            summary=(
                                f"{card_name} Lv{player_lvl} ({troop_hp_str}) "
                                + "; ".join(clauses)
                                + suffix
                            ),
                            penalty=round(
                                penalty
                                * (SEVERITY_CONNECTION_FLIP if has_connection_flip else 1.0),
                                4,
                            ),
                        )
                    )

            if troop.swarm_clear_attacker:
                flipped_targets = [
                    target_troop
                    for target_id in SWARM_TARGET_IDS
                    if target_id != card_id
                    and (target_troop := table.troops.get(target_id)) is not None
                    and troop_one_shots_target(
                        card_id, target_int, target_id, target_int, stats=table
                    )
                    and not troop_one_shots_target(
                        card_id, player_lvl, target_id, target_int, stats=table
                    )
                ]
                if flipped_targets:
                    atk_dmg = _resolve_troop_effective_damage(troop, player_lvl)
                    targets_desc = _format_target_group(flipped_targets, target_int)
                    alerts.append(
                        BreakpointAlert(
                            card_id=card_id,
                            card_name=card_name,
                            player_level=player_lvl,
                            target_level=target_int,
                            severity="critical",
                            summary=(
                                f"{card_name} Lv{player_lvl} ({atk_dmg} dmg) "
                                f"fails to one-shot Lv{target_int} {targets_desc}"
                            ),
                            penalty=round(penalty * SEVERITY_SWARM_ONE_SHOT_MISS, 4),
                        )
                    )

        tower_troop = table.tower_troops.get(card_id)
        if tower_troop is not None:
            troop_flips_by_ratio: dict[tuple[int, int], list[TroopBaseStats]] = {}
            for troop_id, target_troop in table.troops.items():
                if not target_troop.tower_sensitive:
                    continue
                if (
                    tower_troop.hit_speed <= BURST_TOWER_HIT_SPEED_THRESHOLD
                    and troop_id in ALL_SPIRIT_IDS
                ):
                    continue
                hits_equal = tower_hits_to_kill(
                    card_id, target_int, troop_id, target_int, stats=table
                )
                hits_under = tower_hits_to_kill(
                    card_id, player_lvl, troop_id, target_int, stats=table
                )
                if hits_under > hits_equal > 0:
                    troop_flips_by_ratio.setdefault((hits_under, hits_equal), []).append(
                        target_troop
                    )

            if troop_flips_by_ratio:
                tower_dmg = resolve_stat(
                    tower_troop.damage, player_lvl, tower_troop.damage_by_level
                )
                clauses = [
                    (
                        f"takes {_format_shots(hits_under)} instead of {hits_equal} to kill "
                        f"Lv{target_int} {_format_target_group(troops, target_int)}"
                    )
                    for (hits_under, hits_equal), troops in troop_flips_by_ratio.items()
                ]
                alerts.append(
                    BreakpointAlert(
                        card_id=card_id,
                        card_name=tower_troop.name,
                        player_level=player_lvl,
                        target_level=target_int,
                        severity="critical",
                        summary=(
                            f"{tower_troop.name} Lv{player_lvl} ({tower_dmg} dmg) "
                            + "; ".join(clauses)
                        ),
                        penalty=round(penalty * SEVERITY_TOWER_SHOT_FLIP, 4),
                    )
                )

        spell = table.spells.get(card_id)
        if spell is not None:
            flipped_troops = [
                target_troop
                for troop_id, target_troop in table.troops.items()
                if spell_kills_troop(card_id, target_int, troop_id, target_int, stats=table)
                and not spell_kills_troop(card_id, player_lvl, troop_id, target_int, stats=table)
            ]
            if flipped_troops:
                spell_dmg_str = _format_spell_damage(spell, player_lvl)
                targets_desc = _format_target_group(flipped_troops, target_int)
                is_small_spell = CardRole.SMALL_SPELL in get_card_metadata(card_id).roles
                spell_penalty = round(
                    penalty * (SEVERITY_SMALL_SPELL_MISS if is_small_spell else 1.0),
                    4,
                )
                alerts.append(
                    BreakpointAlert(
                        card_id=card_id,
                        card_name=card_name,
                        player_level=player_lvl,
                        target_level=target_int,
                        severity="critical",
                        summary=(
                            f"{card_name} Lv{player_lvl} ({spell_dmg_str}) "
                            f"fails to kill Lv{target_int} {targets_desc}"
                        ),
                        penalty=spell_penalty,
                    )
                )

    total_penalty = sum(alert.penalty for alert in alerts)
    critical_count = sum(1 for alert in alerts if alert.severity == "critical")
    return BreakpointReport(
        alerts=tuple(alerts),
        total_penalty=round(total_penalty, 4),
        critical_count=critical_count,
    )


__all__ = [
    "BREAKPOINT_DECAY_RATE",
    "BURST_TOWER_HIT_SPEED_THRESHOLD",
    "DEFAULT_CARD_STATS_PATH",
    "EXACT_LEVEL_RANGE",
    "LEVEL_SCALE_BASE",
    "LEVEL_SCALE_FACTOR",
    "SWARM_TARGET_IDS",
    "BreakpointAlert",
    "BreakpointReport",
    "CardStatsTable",
    "SpellBaseStats",
    "TowerTroopBaseStats",
    "TroopBaseStats",
    "analyze_deck_breakpoints",
    "load_card_stats",
    "resolve_stat",
    "scale_stat",
    "spell_kills_troop",
    "tower_hits_to_kill",
    "troop_one_shots_target",
]

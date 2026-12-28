"""Opponent scouting and counter-lineup CP-SAT solver."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from cr_agent.api.client import normalize_player_tag
from cr_agent.domain.cards import (
    CardRole,
    DeckArchetype,
    classify_deck_archetype,
    get_card_metadata,
)
from cr_agent.domain.modes import is_standard_competitive_match
from cr_agent.ml.evaluation import EqualLevelMatchupModel
from cr_agent.ml.level_calibrator import LevelCalibratorModel
from cr_agent.models.clash import BattleLogEntry, BattleParticipant, PlayerProfile
from cr_agent.optimizer.solver import (
    GameFormat,
    OptimizerConfig,
    build_deck_copy_url,
    solve_from_breakdowns,
)
from cr_agent.profiler.playstyle import PlayerPlaystyle, profile_playstyle
from cr_agent.scoring.evaluator import (
    DeckScoreBreakdown,
    MetaDeck,
    ScoringMode,
    SynergyScorer,
    WeightPreset,
    evaluate_corpus,
)

_DEFAULT_TOWER_TROOP_ID: Final[int] = 159000000  # Tower Princess
_RECENCY_DECAY: Final[float] = 0.08
_COUNTER_WEIGHT: Final[float] = 0.50
_PLAYER_SCORE_WEIGHT: Final[float] = 0.50
_SIGNATURE_CARD_LIMIT: Final[int] = 6

# Rock-paper-scissors archetype advantage deltas (calibrated small priors for heuristic mode).
_ARCHETYPE_EDGES: Final[dict[DeckArchetype, frozenset[DeckArchetype]]] = {
    DeckArchetype.BEATDOWN: frozenset({DeckArchetype.SIEGE, DeckArchetype.CONTROL}),
    DeckArchetype.BAIT: frozenset({DeckArchetype.BEATDOWN, DeckArchetype.BRIDGE_SPAM}),
    DeckArchetype.SIEGE: frozenset({DeckArchetype.CONTROL, DeckArchetype.BAIT}),
    DeckArchetype.BRIDGE_SPAM: frozenset({DeckArchetype.CYCLE, DeckArchetype.SIEGE}),
    DeckArchetype.CONTROL: frozenset({DeckArchetype.BRIDGE_SPAM, DeckArchetype.BAIT}),
    DeckArchetype.GRAVEYARD: frozenset({DeckArchetype.SIEGE, DeckArchetype.CONTROL}),
    DeckArchetype.CYCLE: frozenset({DeckArchetype.BEATDOWN, DeckArchetype.GRAVEYARD}),
    DeckArchetype.HYBRID: frozenset(),
}

_BAIT_KEY_CARDS: Final[frozenset[int]] = frozenset({
    28000004,  # Goblin Barrel
    26000026,  # Princess
    26000040,  # Dart Goblin
    26000041,  # Goblin Gang
    26000012,  # Skeleton Army
})
_HEAVY_TANKS: Final[frozenset[int]] = frozenset({
    26000003,  # Giant
    26000009,  # Golem
    26000029,  # Lava Hound
    26000060,  # Goblin Giant
    26000067,  # Elixir Golem
    26000085,  # Electro Giant
})
_HEAVY_SPELL_TARGETS: Final[frozenset[int]] = frozenset({
    26000028,  # Three Musketeers
    27000007,  # Elixir Collector
    26000083,  # Mother Witch
    26000033,  # Sparky
    26000017,  # Wizard
    26000007,  # Witch
})
_CHEAP_BAIT_ANSWERS: Final[frozenset[int]] = frozenset({
    28000011,  # The Log
    28000015,  # Barbarian Barrel
    28000001,  # Arrows
})
_AIR_WIN_CONS: Final[frozenset[int]] = frozenset({
    26000029,  # Lava Hound
    26000006,  # Balloon
})
_SWARM_WIN_CONS: Final[frozenset[int]] = frozenset({
    28000010,  # Graveyard
    26000059,  # Royal Hogs
    26000022,  # Minion Horde
})


class ScoutedDeck(BaseModel):
    """Deduplicated competitive deck observed in an opponent's recent matches."""

    model_config = ConfigDict(frozen=True)

    card_ids: tuple[int, ...]
    card_names: tuple[str, ...]
    active_evolutions: tuple[int, ...] = ()
    active_heroes: tuple[int, ...] = ()
    tower_troop_id: int
    archetype: DeckArchetype
    games_seen: int = Field(ge=1)
    wins: int = Field(default=0, ge=0)
    weight: float = Field(gt=0.0, le=1.0)
    card_levels: tuple[int, ...] = ()
    tower_level: int | None = None


class OpponentDossier(BaseModel):
    """Scouting summary for a target opponent account."""

    model_config = ConfigDict(frozen=True)

    tag: str
    name: str
    trophies: int = Field(ge=0)
    top_decks: tuple[ScoutedDeck, ...] = ()
    top_archetypes: tuple[DeckArchetype, ...] = ()
    preferred_tower_troop_id: int | None = None
    signature_cards: tuple[int, ...] = ()


class CounterDeckResult(BaseModel):
    """Single candidate counter deck with expected win rate vs. opponent pool."""

    model_config = ConfigDict(frozen=True)

    breakdown: DeckScoreBreakdown
    counter_win_prob: float = Field(ge=0.0, le=1.0)
    per_opponent_deck_probs: dict[str, float] = Field(default_factory=dict)
    copy_url: str


class CounterLineupResult(BaseModel):
    """Optimal 1-deck snipe or 4-deck disjoint duel counter lineup."""

    model_config = ConfigDict(frozen=True)

    dossier: OpponentDossier
    decks: tuple[CounterDeckResult, ...] = ()
    overall_counter_win_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    worst_case_win_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    unique_cards: int = Field(default=0, ge=0)
    status: str
    is_level_adjusted: bool = False


def format_scouted_deck_label(deck: ScoutedDeck, index: int) -> str:
    """Return a compact, unique label for an opponent's scouted deck."""
    arch_label = deck.archetype.value.replace("_", " ").title()
    return f"#{index + 1} {arch_label}"


def _safe_normalize_tag(tag: str) -> str:
    try:
        return normalize_player_tag(tag)
    except ValueError:
        return tag.strip().upper()


def _safe_battle_timestamp(entry: BattleLogEntry) -> float:
    try:
        return entry.battle_datetime.timestamp()
    except ValueError:
        return 0.0


def _locate_opponent_side(
    entry: BattleLogEntry,
    target_tag_norm: str,
) -> tuple[BattleParticipant, BattleParticipant]:
    team_part = entry.team[0]
    opp_part = entry.opponent[0]
    if _safe_normalize_tag(opp_part.tag) == target_tag_norm:
        return opp_part, team_part
    return team_part, opp_part


def _fallback_dossier_deck(profile: PlayerProfile) -> ScoutedDeck | None:
    if len(profile.current_deck) != 8:
        return None
    card_ids = tuple(sorted(card.id for card in profile.current_deck))
    if len(set(card_ids)) != 8:
        return None
    card_names = tuple(get_card_metadata(cid).name for cid in card_ids)
    evos = tuple(sorted(card.id for card in profile.current_deck if card.has_evolution))
    heroes = tuple(sorted(card.id for card in profile.current_deck if card.has_hero))
    if profile.current_deck_support_cards:
        tower_id = profile.current_deck_support_cards[0].id
        tower_lvl = profile.current_deck_support_cards[0].normalized_level
    elif profile.support_cards:
        tower_id = profile.support_cards[0].id
        tower_lvl = profile.support_cards[0].normalized_level
    else:
        tower_id = _DEFAULT_TOWER_TROOP_ID
        tower_lvl = profile.king_tower_level
    levels_by_id = {
        card.id: (card.normalized_level if card.normalized_level is not None else 11)
        for card in profile.current_deck
    }
    return ScoutedDeck(
        card_ids=card_ids,
        card_names=card_names,
        active_evolutions=evos,
        active_heroes=heroes,
        tower_troop_id=tower_id,
        archetype=classify_deck_archetype(card_ids),
        games_seen=1,
        wins=0,
        weight=1.0,
        card_levels=tuple(levels_by_id[cid] for cid in card_ids),
        tower_level=tower_lvl,
    )


@dataclass
class _DeckBucket:
    card_ids: tuple[int, ...]
    tower_troop_id: int
    evos: tuple[int, ...]
    heroes: tuple[int, ...]
    games: int = 1
    wins: int = 0
    weight: float = 0.0
    level_sums: list[int] | None = None
    tower_level_sum: int = 0
    tower_level_count: int = 0


def scout_opponent(
    opponent_profile: PlayerProfile,
    opponent_battlelog: Sequence[BattleLogEntry],
    max_decks: int = 4,
) -> OpponentDossier:
    """Build an :class:`OpponentDossier` from standard competitive 1v1 battlelog entries.

    Decks are deduplicated by ``(sorted card IDs, tower_troop_id)`` and weighted by
    frequency x exponential recency decay. Falls back cleanly to
    ``opponent_profile.current_deck`` when no standard 1v1 matches are present.
    """
    keep_limit = max(1, max_decks)
    target_tag = _safe_normalize_tag(opponent_profile.tag)

    standard_entries = [
        entry for entry in opponent_battlelog if is_standard_competitive_match(entry)
    ]
    standard_entries.sort(key=_safe_battle_timestamp, reverse=True)

    buckets: dict[tuple[tuple[int, ...], int], _DeckBucket] = {}
    for rank_idx, entry in enumerate(standard_entries):
        opp_side, foe_side = _locate_opponent_side(entry, target_tag)
        sorted_opp_cards = sorted(opp_side.cards, key=lambda c: c.id)
        card_ids = tuple(card.id for card in sorted_opp_cards)
        opp_levels = [
            card.normalized_level if card.normalized_level is not None else 16
            for card in sorted_opp_cards
        ]
        tower_id = (
            opp_side.support_cards[0].id
            if opp_side.support_cards
            else _DEFAULT_TOWER_TROOP_ID
        )
        opp_tower_lvl = (
            opp_side.support_cards[0].normalized_level
            if opp_side.support_cards
            else None
        )
        key = (card_ids, tower_id)
        recency_weight = math.exp(-_RECENCY_DECAY * rank_idx)
        won = 1 if opp_side.crowns > foe_side.crowns else 0

        existing = buckets.get(key)
        if existing is None:
            buckets[key] = _DeckBucket(
                card_ids=card_ids,
                tower_troop_id=tower_id,
                evos=tuple(sorted(c.id for c in sorted_opp_cards if c.has_evolution)),
                heroes=tuple(sorted(c.id for c in sorted_opp_cards if c.has_hero)),
                games=1,
                wins=won,
                weight=recency_weight,
                level_sums=list(opp_levels),
                tower_level_sum=opp_tower_lvl if opp_tower_lvl is not None else 0,
                tower_level_count=1 if opp_tower_lvl is not None else 0,
            )
        else:
            existing.games += 1
            existing.wins += won
            existing.weight += recency_weight
            if existing.level_sums is not None:
                for idx_lv, lv in enumerate(opp_levels):
                    existing.level_sums[idx_lv] += lv
            if opp_tower_lvl is not None:
                existing.tower_level_sum += opp_tower_lvl
                existing.tower_level_count += 1

    if buckets:
        ranked_buckets = sorted(
            buckets.values(),
            key=lambda b: (b.weight, b.games, b.wins, b.card_ids),
            reverse=True,
        )[:keep_limit]
        total_weight = sum(b.weight for b in ranked_buckets)
        top_decks = tuple(
            ScoutedDeck(
                card_ids=b.card_ids,
                card_names=tuple(get_card_metadata(cid).name for cid in b.card_ids),
                active_evolutions=b.evos,
                active_heroes=b.heroes,
                tower_troop_id=b.tower_troop_id,
                archetype=classify_deck_archetype(b.card_ids),
                games_seen=b.games,
                wins=b.wins,
                weight=round(b.weight / total_weight, 6),
                card_levels=(
                    tuple(round(s / b.games) for s in b.level_sums)
                    if b.level_sums is not None
                    else ()
                ),
                tower_level=(
                    round(b.tower_level_sum / b.tower_level_count)
                    if b.tower_level_count > 0
                    else None
                ),
            )
            for b in ranked_buckets
        )
    else:
        fallback = _fallback_dossier_deck(opponent_profile)
        top_decks = (fallback,) if fallback is not None else ()

    arch_weights: dict[DeckArchetype, float] = defaultdict(float)
    tower_weights: dict[int, float] = defaultdict(float)
    card_weights: dict[int, float] = defaultdict(float)
    for deck in top_decks:
        arch_weights[deck.archetype] += deck.weight
        tower_weights[deck.tower_troop_id] += deck.weight
        for cid in deck.card_ids:
            card_weights[cid] += deck.weight

    top_archetypes = tuple(
        arch
        for arch, _ in sorted(
            arch_weights.items(),
            key=lambda item: (item[1], item[0].value),
            reverse=True,
        )
    )
    if tower_weights:
        preferred_tower: int | None = max(
            tower_weights.items(),
            key=lambda item: (item[1], -item[0]),
        )[0]
    elif opponent_profile.current_deck_support_cards:
        preferred_tower = opponent_profile.current_deck_support_cards[0].id
    elif opponent_profile.support_cards:
        preferred_tower = opponent_profile.support_cards[0].id
    else:
        preferred_tower = None

    signature_cards = tuple(
        cid
        for cid, _ in sorted(
            card_weights.items(),
            key=lambda item: (-item[1], item[0]),
        )[:_SIGNATURE_CARD_LIMIT]
    )

    return OpponentDossier(
        tag=target_tag,
        name=opponent_profile.name,
        trophies=opponent_profile.trophies,
        top_decks=top_decks,
        top_archetypes=top_archetypes,
        preferred_tower_troop_id=preferred_tower,
        signature_cards=signature_cards,
    )


def _heuristic_counter_win_prob(
    candidate: DeckScoreBreakdown,
    opp_deck: ScoutedDeck,
) -> float:
    """Structural/archetype matchup prior used when ``matchup_model`` is unavailable."""
    prob = 0.50
    if opp_deck.archetype in _ARCHETYPE_EDGES.get(candidate.archetype, frozenset()):
        prob += 0.06
    elif candidate.archetype in _ARCHETYPE_EDGES.get(opp_deck.archetype, frozenset()):
        prob -= 0.06

    cand_set = set(candidate.card_ids)
    opp_set = set(opp_deck.card_ids)
    cand_roles = [get_card_metadata(cid).roles for cid in candidate.card_ids]

    if opp_set & _BAIT_KEY_CARDS:
        cheap_answers = len(cand_set & _CHEAP_BAIT_ANSWERS)
        prob += 0.025 * min(2, cheap_answers) - (0.03 if cheap_answers == 0 else 0.0)

    if opp_set & _HEAVY_TANKS:
        has_building = any(CardRole.BUILDING in r for r in cand_roles)
        has_tank_killer = any(CardRole.TANK_KILLER in r for r in cand_roles)
        if has_building:
            prob += 0.025
        if has_tank_killer:
            prob += 0.025
        if not has_building and not has_tank_killer:
            prob -= 0.03

    if opp_set & _HEAVY_SPELL_TARGETS and any(CardRole.BIG_SPELL in r for r in cand_roles):
        prob += 0.03

    if opp_set & _SWARM_WIN_CONS:
        has_splash = any(CardRole.SPLASH in r for r in cand_roles)
        has_poison = 28000009 in cand_set
        if has_splash or has_poison:
            prob += 0.03

    if opp_set & _AIR_WIN_CONS:
        air_def_count = sum(1 for r in cand_roles if CardRole.AIR_DEFENSE in r)
        prob += 0.025 if air_def_count >= 2 else -0.04

    return float(max(0.30, min(0.70, prob)))


def _score_counter_probabilities(
    candidates: Sequence[DeckScoreBreakdown],
    dossier: OpponentDossier,
    matchup_model: EqualLevelMatchupModel | None,
    *,
    level_calibrator: LevelCalibratorModel | None = None,
    player_levels: dict[int, int] | None = None,
    tower_levels: dict[int, int] | None = None,
    use_levels: bool = False,
) -> tuple[list[float], list[dict[str, float]], bool]:
    """Compute weighted counter win probability and per-opponent breakdown per candidate."""
    opp_decks = dossier.top_decks
    if not candidates or not opp_decks:
        return [0.50] * len(candidates), [{} for _ in candidates], False

    opp_labels = [format_scouted_deck_label(deck, idx) for idx, deck in enumerate(opp_decks)]

    if matchup_model is None and not (use_levels and level_calibrator is not None):
        weighted_probs: list[float] = []
        breakdowns: list[dict[str, float]] = []
        for cand in candidates:
            per_opp: dict[str, float] = {}
            total_w = 0.0
            weighted_sum = 0.0
            for label, opp in zip(opp_labels, opp_decks, strict=True):
                prob = _heuristic_counter_win_prob(cand, opp)
                per_opp[label] = round(prob, 4)
                weighted_sum += opp.weight * prob
                total_w += opp.weight
            weighted_probs.append(weighted_sum / total_w if total_w > 0.0 else 0.50)
            breakdowns.append(per_opp)
        return weighted_probs, breakdowns, False

    level_adjusted = bool(use_levels and level_calibrator is not None)
    p_lvls = player_levels or {}
    t_lvls = tower_levels or {}
    rows: list[dict[str, object]] = []
    for cand in candidates:
        cards_a = sorted(cand.card_ids)
        levels_a = (
            [p_lvls.get(cid, 11) for cid in cards_a] if level_adjusted else [16] * 8
        )
        tower_lvl_a = t_lvls.get(cand.tower_troop_id, 11) if level_adjusted else 16
        evo_a = sorted(cand.active_evolutions)
        hero_a = sorted(cand.active_heroes)
        for opp in opp_decks:
            opp_pairs = sorted(
                zip(
                    opp.card_ids,
                    opp.card_levels if len(opp.card_levels) == len(opp.card_ids) else [16] * 8,
                    strict=False,
                )
            )
            opp_cards_sorted = [cid for cid, _ in opp_pairs]
            opp_levels_sorted = (
                [lv for _, lv in opp_pairs] if level_adjusted else [16] * 8
            )
            opp_tower_lvl = (
                opp.tower_level if (level_adjusted and opp.tower_level is not None) else 16
            )
            rows.append(
                {
                    "deck_a": cards_a,
                    "deck_b": opp_cards_sorted,
                    "evo_a": evo_a,
                    "evo_b": sorted(opp.active_evolutions),
                    "hero_a": hero_a,
                    "hero_b": sorted(opp.active_heroes),
                    "levels_a": levels_a,
                    "levels_b": opp_levels_sorted,
                    "tower_a": cand.tower_troop_id,
                    "tower_b": opp.tower_troop_id,
                    "tower_level_a": tower_lvl_a,
                    "tower_level_b": opp_tower_lvl,
                }
            )

    batch_df = pd.DataFrame(rows)
    active_model = (
        level_calibrator if level_adjusted and level_calibrator is not None else matchup_model
    )
    assert active_model is not None
    flat_probs = np.clip(
        np.asarray(active_model.predict_proba(batch_df), dtype=np.float64),
        0.0,
        1.0,
    )

    n_opp = len(opp_decks)
    weighted_probs = []
    breakdowns = []
    for idx in range(len(candidates)):
        slice_probs = flat_probs[idx * n_opp : (idx + 1) * n_opp]
        per_opp = {}
        weighted_sum = 0.0
        total_w = 0.0
        for label, opp, raw_p in zip(opp_labels, opp_decks, slice_probs.tolist(), strict=True):
            prob = float(raw_p)
            per_opp[label] = round(prob, 4)
            weighted_sum += opp.weight * prob
            total_w += opp.weight
        weighted_probs.append(weighted_sum / total_w if total_w > 0.0 else 0.50)
        breakdowns.append(per_opp)
    return weighted_probs, breakdowns, level_adjusted


def solve_counter_lineup(
    player: PlayerProfile,
    playstyle: PlayerPlaystyle | None,
    meta_decks: Sequence[MetaDeck],
    dossier: OpponentDossier,
    *,
    num_decks: int = 1,
    mode: ScoringMode | WeightPreset = ScoringMode.HIGH_LADDER,
    matchup_model: EqualLevelMatchupModel | None = None,
    level_calibrator: LevelCalibratorModel | None = None,
    synergy_scorer: SynergyScorer | None = None,
    personalization_strength: float = 0.0,
    max_candidates: int = 300,
    max_time_seconds: float = 10.0,
    top_k: int = 1,
) -> CounterLineupResult:
    """Solve the optimal 1v1 snipe deck or 4-deck disjoint duel counter lineup."""
    if num_decks < 1 or num_decks > 4:
        raise ValueError(f"num_decks must be in 1..4, got {num_decks}")

    resolved_playstyle = (
        playstyle if playstyle is not None else profile_playstyle(player, [])
    )
    scored, _ = evaluate_corpus(
        meta_decks,
        player,
        resolved_playstyle,
        mode=mode,
        synergy_scorer=synergy_scorer,
        personalization_strength=personalization_strength,
    )
    if len(scored) < num_decks:
        return CounterLineupResult(
            dossier=dossier,
            decks=(),
            overall_counter_win_prob=0.0,
            worst_case_win_prob=0.0,
            unique_cards=0,
            status="INFEASIBLE",
        )

    p_levels = {
        card.id: card.normalized_level
        for card in player.cards
        if card.normalized_level is not None
    }
    t_levels = {
        troop.id: troop.normalized_level
        for troop in player.support_cards
        if troop.normalized_level is not None
    }
    counter_probs, per_opp_list, is_level_adjusted = _score_counter_probabilities(
        scored,
        dossier,
        matchup_model,
        level_calibrator=level_calibrator,
        player_levels=p_levels,
        tower_levels=t_levels,
        use_levels=(mode is not ScoringMode.LEVEL_CAPPED),
    )

    by_deck_id: dict[str, tuple[DeckScoreBreakdown, float, dict[str, float]]] = {}
    proxy_breakdowns: list[DeckScoreBreakdown] = []
    for breakdown, win_prob, per_opp in zip(scored, counter_probs, per_opp_list, strict=True):
        by_deck_id[breakdown.deck_id] = (breakdown, win_prob, per_opp)
        counter_score = _COUNTER_WEIGHT * (100.0 * win_prob) + _PLAYER_SCORE_WEIGHT * (
            breakdown.total_score
        )
        proxy_breakdowns.append(
            breakdown.model_copy(update={"total_score": round(counter_score, 4)})
        )

    game_format = GameFormat.CLAN_WAR if num_decks == 4 else (
        GameFormat.SEASONAL_ARENA if num_decks == 2 else GameFormat.LADDER
    )
    cfg = OptimizerConfig(
        game_format=game_format,
        num_decks=num_decks,
        mode=mode,
        personalization_strength=personalization_strength,
        max_candidates=max_candidates,
        max_time_seconds=max_time_seconds,
        top_k=max(1, top_k),
    )
    solutions, status = solve_from_breakdowns(proxy_breakdowns, config=cfg)
    if not solutions:
        return CounterLineupResult(
            dossier=dossier,
            decks=(),
            overall_counter_win_prob=0.0,
            worst_case_win_prob=0.0,
            unique_cards=0,
            status=status,
        )

    if num_decks == 1 and top_k > 1:
        selected_pairs: list[tuple[DeckScoreBreakdown, str]] = [
            (sol.decks[0], sol.copy_urls[sol.decks[0].deck_id]) for sol in solutions
        ]
    else:
        sol0 = solutions[0]
        selected_pairs = [
            (deck, sol0.copy_urls[deck.deck_id]) for deck in sol0.decks
        ]

    counter_decks: list[CounterDeckResult] = []
    for proxy_deck, existing_url in selected_pairs:
        orig_breakdown, win_prob, per_opp = by_deck_id[proxy_deck.deck_id]
        copy_url = existing_url or build_deck_copy_url(
            orig_breakdown.card_ids,
            orig_breakdown.tower_troop_id,
            active_evolutions=orig_breakdown.active_evolutions,
            active_heroes=orig_breakdown.active_heroes,
        )
        counter_decks.append(
            CounterDeckResult(
                breakdown=orig_breakdown,
                counter_win_prob=round(win_prob, 4),
                per_opponent_deck_probs=per_opp,
                copy_url=copy_url,
            )
        )

    probs = [d.counter_win_prob for d in counter_decks]
    unique_cards = len({cid for d in counter_decks for cid in d.breakdown.card_ids})
    return CounterLineupResult(
        dossier=dossier,
        decks=tuple(counter_decks),
        overall_counter_win_prob=round(sum(probs) / len(probs), 4),
        worst_case_win_prob=round(min(probs), 4),
        unique_cards=unique_cards,
        status=status,
        is_level_adjusted=is_level_adjusted,
    )


__all__ = [
    "CounterDeckResult",
    "CounterLineupResult",
    "OpponentDossier",
    "ScoutedDeck",
    "format_scouted_deck_label",
    "scout_opponent",
    "solve_counter_lineup",
]

"""Opponent scouting, single-deck targeting, and counter-lineup CP-SAT solver."""

from __future__ import annotations

import math
import os
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final
from urllib.parse import unquote

import numpy as np
import pandas as pd
from ortools.sat.python import cp_model
from pydantic import BaseModel, ConfigDict, Field

from cr_agent.api.client import normalize_player_tag
from cr_agent.domain.cards import (
    CARD_REGISTRY,
    TOWER_TROOP_NAMES,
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
    humanize_deck_name,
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
_DEFAULT_LEVEL_FALLBACK: Final[int] = 11
_RECENCY_DECAY: Final[float] = 0.08
_DEFAULT_COUNTER_WEIGHT: Final[float] = 0.75
_SIGNATURE_CARD_LIMIT: Final[int] = 6
_PCT_SCALE: Final[int] = 100  # hundredths of a percent: 0..10_000
_MAX_PCT_INT: Final[int] = 100 * _PCT_SCALE
_INCOMPLETE_MARKERS: Final[tuple[str, ...]] = (
    "Deck lacks a win condition",
    "Deck has no spells",
)
_COPY_URL_DECK_RE: Final[re.Pattern[str]] = re.compile(r"(?:^|[?&])deck=([0-9;]+)")
_COPY_URL_TOWER_RE: Final[re.Pattern[str]] = re.compile(r"(?:^|[?&])tt=([0-9]+)")

# Default deck-counter balance: prioritizes actual matchup advantage over generic meta score.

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
    """Scouting summary for a target opponent account or single target deck."""

    model_config = ConfigDict(frozen=True)

    tag: str
    name: str
    trophies: int = Field(ge=0)
    top_decks: tuple[ScoutedDeck, ...] = ()
    top_archetypes: tuple[DeckArchetype, ...] = ()
    preferred_tower_troop_id: int | None = None
    signature_cards: tuple[int, ...] = ()


class DuelPairing(BaseModel):
    """Optimal 1-to-1 duel matchup assignment between one player deck and one opponent deck."""

    model_config = ConfigDict(frozen=True)

    your_deck_index: int = Field(ge=0)
    your_deck_name: str
    opponent_deck_index: int = Field(ge=0)
    opponent_deck_label: str
    win_prob: float = Field(ge=0.0, le=1.0)


class CounterDeckResult(BaseModel):
    """Single candidate counter deck with expected win rate vs. opponent pool or assigned deck."""

    model_config = ConfigDict(frozen=True)

    breakdown: DeckScoreBreakdown
    counter_win_prob: float = Field(ge=0.0, le=1.0)
    per_opponent_deck_probs: dict[str, float] = Field(default_factory=dict)
    copy_url: str
    assigned_opponent_index: int | None = None
    assigned_opponent_label: str | None = None


class CounterLineupResult(BaseModel):
    """Optimal 1-deck snipe (or Top-K counters) or 4-deck disjoint duel counter lineup."""

    model_config = ConfigDict(frozen=True)

    dossier: OpponentDossier
    decks: tuple[CounterDeckResult, ...] = ()
    assignments: tuple[DuelPairing, ...] = ()
    overall_counter_win_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    worst_case_win_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    unique_cards: int = Field(default=0, ge=0)
    status: str
    is_level_adjusted: bool = False
    friendly_level_cap: bool = False
    target_deck_index: int | None = None


def format_scouted_deck_label(deck: ScoutedDeck, index: int) -> str:
    """Return a readable, unique label for an opponent's scouted deck."""
    return f"#{index + 1} {humanize_deck_name(deck.card_ids, deck.archetype)}"


def parse_deck_copy_url(url: str) -> tuple[tuple[int, ...], int | None]:
    """Parse a Clash Royale copy-deck link into ``(card_ids, tower_troop_id)``.

    Accepts full ``https://link.clashroyale.com/...?clashroyale://copyDeck?deck=...``
    links, bare ``clashroyale://copyDeck?deck=...`` URIs, or raw ``deck=id;...`` strings.
    """
    decoded = unquote((url or "").strip())
    if not decoded:
        raise ValueError("Paste a Clash Royale deck copy link first.")
    deck_match = _COPY_URL_DECK_RE.search(decoded)
    if deck_match is None:
        raise ValueError("Could not find a `deck=` parameter in that link.")

    raw_ids = [int(tok) for tok in deck_match.group(1).split(";") if tok]
    if len(raw_ids) != 8 or len(set(raw_ids)) != 8:
        raise ValueError(f"Expected 8 unique cards in deck link, found {len(set(raw_ids))}.")
    unknown = [cid for cid in raw_ids if cid not in CARD_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown card ID(s) in deck link: {', '.join(map(str, unknown))}.")

    tower_id: int | None = None
    tower_match = _COPY_URL_TOWER_RE.search(decoded)
    if tower_match is not None:
        parsed_tt = int(tower_match.group(1))
        if parsed_tt in TOWER_TROOP_NAMES:
            tower_id = parsed_tt

    return tuple(raw_ids), tower_id


def build_single_deck_dossier(
    card_ids: Sequence[int],
    *,
    tower_troop_id: int = _DEFAULT_TOWER_TROOP_ID,
    active_evolutions: Sequence[int] = (),
    active_heroes: Sequence[int] = (),
    card_levels: Sequence[int] = (),
    tower_level: int | None = _DEFAULT_LEVEL_FALLBACK,
    name: str = "Target Deck",
    tag: str = "#SINGLE",
    trophies: int = 0,
) -> OpponentDossier:
    """Build a 1-deck :class:`OpponentDossier` directly from 8 card IDs."""
    raw_ids = [int(c) for c in card_ids]
    if len(raw_ids) != 8 or len(set(raw_ids)) != 8:
        raise ValueError(f"Target deck must have exactly 8 unique cards, got {len(set(raw_ids))}.")
    unknown = [cid for cid in raw_ids if cid not in CARD_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown card ID(s): {', '.join(map(str, unknown))}.")

    if len(card_levels) == 8:
        lvl_map = {cid: int(lv) for cid, lv in zip(raw_ids, card_levels, strict=True)}
    else:
        lvl_map = dict.fromkeys(raw_ids, _DEFAULT_LEVEL_FALLBACK)

    sorted_ids = tuple(sorted(raw_ids))
    card_set = set(sorted_ids)
    evos = tuple(sorted({int(c) for c in active_evolutions if int(c) in card_set}))
    heroes = tuple(sorted({int(c) for c in active_heroes if int(c) in card_set}))
    resolved_tt = (
        int(tower_troop_id) if int(tower_troop_id) in TOWER_TROOP_NAMES else _DEFAULT_TOWER_TROOP_ID
    )
    arch = classify_deck_archetype(sorted_ids)
    scouted = ScoutedDeck(
        card_ids=sorted_ids,
        card_names=tuple(get_card_metadata(cid).name for cid in sorted_ids),
        active_evolutions=evos,
        active_heroes=heroes,
        tower_troop_id=resolved_tt,
        archetype=arch,
        games_seen=1,
        wins=0,
        weight=1.0,
        card_levels=tuple(lvl_map[cid] for cid in sorted_ids),
        tower_level=tower_level,
    )
    return OpponentDossier(
        tag=tag,
        name=name,
        trophies=max(0, trophies),
        top_decks=(scouted,),
        top_archetypes=(arch,),
        preferred_tower_troop_id=resolved_tt,
        signature_cards=sorted_ids[:_SIGNATURE_CARD_LIMIT],
    )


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
        card.id: (
            card.normalized_level
            if card.normalized_level is not None
            else _DEFAULT_LEVEL_FALLBACK
        )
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
            card.normalized_level
            if card.normalized_level is not None
            else _DEFAULT_LEVEL_FALLBACK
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


def _score_counter_matrix(
    candidates: Sequence[DeckScoreBreakdown],
    opp_decks: Sequence[ScoutedDeck],
    opp_labels: Sequence[str],
    matchup_model: EqualLevelMatchupModel | None,
    *,
    level_calibrator: LevelCalibratorModel | None = None,
    player_levels: dict[int, int] | None = None,
    tower_levels: dict[int, int] | None = None,
    use_levels: bool = False,
) -> tuple[np.ndarray[tuple[int, int], np.dtype[np.float64]], bool]:
    """Compute ``(N, M)`` win-probability matrix in one batched model call."""
    n_cand = len(candidates)
    n_opp = len(opp_decks)
    if n_cand == 0 or n_opp == 0:
        return np.full((n_cand, n_opp), 0.50, dtype=np.float64), False

    if matchup_model is None and not (use_levels and level_calibrator is not None):
        mat = np.empty((n_cand, n_opp), dtype=np.float64)
        for i, cand in enumerate(candidates):
            for j, opp in enumerate(opp_decks):
                mat[i, j] = _heuristic_counter_win_prob(cand, opp)
        return mat, False

    level_adjusted = bool(use_levels and level_calibrator is not None)
    p_lvls = player_levels or {}
    t_lvls = tower_levels or {}
    rows: list[dict[str, object]] = []
    for cand in candidates:
        cards_a = sorted(cand.card_ids)
        levels_a = (
            [p_lvls.get(cid, _DEFAULT_LEVEL_FALLBACK) for cid in cards_a]
            if level_adjusted
            else [_DEFAULT_LEVEL_FALLBACK] * 8
        )
        tower_lvl_a = (
            t_lvls.get(cand.tower_troop_id, _DEFAULT_LEVEL_FALLBACK)
            if level_adjusted
            else _DEFAULT_LEVEL_FALLBACK
        )
        evo_a = sorted(cand.active_evolutions)
        hero_a = sorted(cand.active_heroes)
        for opp in opp_decks:
            opp_pairs = sorted(
                zip(
                    opp.card_ids,
                    (
                        opp.card_levels
                        if len(opp.card_levels) == len(opp.card_ids)
                        else [_DEFAULT_LEVEL_FALLBACK] * 8
                    ),
                    strict=False,
                )
            )
            opp_cards_sorted = [cid for cid, _ in opp_pairs]
            opp_levels_sorted = (
                [lv for _, lv in opp_pairs]
                if level_adjusted
                else [_DEFAULT_LEVEL_FALLBACK] * 8
            )
            opp_tower_lvl = (
                opp.tower_level
                if (level_adjusted and opp.tower_level is not None)
                else _DEFAULT_LEVEL_FALLBACK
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
    _ = opp_labels
    return flat_probs.reshape((n_cand, n_opp)), level_adjusted


def _is_incomplete_breakdown(breakdown: DeckScoreBreakdown) -> bool:
    if breakdown.synergy_report is None:
        return False
    return any(
        msg.startswith(_INCOMPLETE_MARKERS)
        for msg in breakdown.synergy_report.anti_synergies
    )


def _filter_counter_candidates(
    scored: Sequence[DeckScoreBreakdown],
    *,
    excluded_cards: frozenset[int],
    excluded_archetypes: frozenset[DeckArchetype],
    min_required: int,
) -> list[int]:
    base_idx = [
        idx
        for idx, b in enumerate(scored)
        if b.archetype not in excluded_archetypes and not (set(b.card_ids) & excluded_cards)
    ]
    complete_idx = [idx for idx in base_idx if not _is_incomplete_breakdown(scored[idx])]
    return complete_idx if len(complete_idx) >= min_required else base_idx


def _prune_indices_for_duel(
    candidate_indices: Sequence[int],
    scored: Sequence[DeckScoreBreakdown],
    prob_matrix: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    opp_weights: Sequence[float],
    *,
    counter_weight: float,
    max_candidates: int,
) -> list[int]:
    """Keep top specialist counters per opponent deck plus balanced high-scoring backups."""
    if len(candidate_indices) <= max_candidates:
        return list(candidate_indices)

    n_opp = prob_matrix.shape[1]
    selected: list[int] = []
    seen: set[int] = set()
    per_opp_quota = max(8, max_candidates // max(1, 2 * n_opp))
    player_w = 1.0 - counter_weight

    for j in range(n_opp):
        ranked_for_j = sorted(
            candidate_indices,
            key=lambda i: (
                counter_weight * (100.0 * float(prob_matrix[i, j]))
                + player_w * scored[i].total_score,
                float(prob_matrix[i, j]),
                scored[i].deck_id,
            ),
            reverse=True,
        )
        added = 0
        for idx in ranked_for_j:
            if idx not in seen:
                selected.append(idx)
                seen.add(idx)
                added += 1
                if len(selected) >= max_candidates:
                    return selected
                if added >= per_opp_quota:
                    break

    total_w = sum(opp_weights) or 1.0
    remaining = sorted(
        (idx for idx in candidate_indices if idx not in seen),
        key=lambda i: (
            counter_weight
            * (
                100.0
                * sum(w * float(prob_matrix[i, j]) for j, w in enumerate(opp_weights))
                / total_w
            )
            + player_w * scored[i].total_score,
            scored[i].deck_id,
        ),
        reverse=True,
    )
    for idx in remaining:
        if len(selected) >= max_candidates:
            break
        selected.append(idx)
    return selected


def _solve_duel_with_assignment(
    candidate_indices: Sequence[int],
    scored: Sequence[DeckScoreBreakdown],
    prob_matrix: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    opp_decks: Sequence[ScoutedDeck],
    *,
    num_decks: int,
    counter_weight: float,
    must_include_cards: frozenset[int],
    max_per_archetype: int,
    max_candidates: int,
    max_time_seconds: float,
) -> tuple[list[tuple[int, int | None]], str]:
    """Jointly pick ``num_decks`` disjoint decks AND assign each to counter an opponent deck."""
    n_opp = len(opp_decks)
    opp_weights = [float(opp.weight) for opp in opp_decks]
    pool_indices = _prune_indices_for_duel(
        candidate_indices,
        scored,
        prob_matrix,
        opp_weights,
        counter_weight=counter_weight,
        max_candidates=max(num_decks, max_candidates),
    )
    if len(pool_indices) < num_decks:
        return [], "INFEASIBLE"

    # Ensure every must-include card is present in the pruned pool if available.
    if must_include_cards:
        pool_set = set(pool_indices)
        for req_card in sorted(must_include_cards):
            if any(req_card in scored[i].card_ids for i in pool_indices):
                continue
            extra = [
                i for i in candidate_indices if i not in pool_set and req_card in scored[i].card_ids
            ]
            if not extra:
                return [], "INFEASIBLE"
            best_extra = max(extra, key=lambda i: scored[i].total_score)
            pool_indices.append(best_extra)
            pool_set.add(best_extra)

    n_pool = len(pool_indices)
    m_match = min(num_decks, n_opp)
    total_w = sum(opp_weights) or 1.0

    model = cp_model.CpModel()
    x_vars = [model.new_bool_var(f"dx_{p}") for p in range(n_pool)]
    a_vars: list[list[cp_model.IntVar]] = [
        [model.new_bool_var(f"da_{p}_{j}") for j in range(n_opp)] for p in range(n_pool)
    ]

    model.add(sum(x_vars) == num_decks)

    card_to_pos: dict[int, list[int]] = defaultdict(list)
    arch_to_pos: dict[DeckArchetype, list[int]] = defaultdict(list)
    for p, orig_i in enumerate(pool_indices):
        for cid in scored[orig_i].card_ids:
            card_to_pos[cid].append(p)
        arch_to_pos[scored[orig_i].archetype].append(p)

    for positions in card_to_pos.values():
        if len(positions) > 1:
            model.add(sum(x_vars[p] for p in positions) <= 1)

    for req_card in sorted(must_include_cards):
        positions = card_to_pos.get(req_card, [])
        if not positions:
            return [], "INFEASIBLE"
        model.add(sum(x_vars[p] for p in positions) == 1)

    effective_max_arch = min(max_per_archetype, num_decks)
    y_vars: list[cp_model.IntVar] = []
    for arch, positions in arch_to_pos.items():
        model.add(sum(x_vars[p] for p in positions) <= effective_max_arch)
        y_var = model.new_bool_var(f"darch_{arch.value}")
        model.add(y_var <= sum(x_vars[p] for p in positions))
        model.add(sum(x_vars[p] for p in positions) <= effective_max_arch * y_var)
        y_vars.append(y_var)

    # Exact 1-to-1 matching constraints between selected decks and opponent decks.
    for p in range(n_pool):
        for j in range(n_opp):
            model.add(a_vars[p][j] <= x_vars[p])
    if n_opp <= num_decks:
        for j in range(n_opp):
            model.add(sum(a_vars[p][j] for p in range(n_pool)) == 1)
        for p in range(n_pool):
            model.add(sum(a_vars[p][j] for j in range(n_opp)) <= x_vars[p])
    else:
        for p in range(n_pool):
            model.add(sum(a_vars[p][j] for j in range(n_opp)) == x_vars[p])
        for j in range(n_opp):
            model.add(sum(a_vars[p][j] for p in range(n_pool)) <= 1)

    # Exact integer objective:
    #   counter_weight * (0.80 * mean_assigned_wp + 0.20 * min_assigned_wp)
    #   + (1 - counter_weight) * mean_Q
    #   + small flex-deck pool-counter bonus (when n_opp < num_decks)
    #   + tiny archetype-diversity tie-break (2.0 / num_decks per distinct archetype)
    w_c = round(counter_weight * 100)
    w_p = 100 - w_c
    p_ints: list[list[int]] = [
        [round(float(prob_matrix[orig_i, j]) * _MAX_PCT_INT) for j in range(n_opp)]
        for orig_i in pool_indices
    ]
    q_ints = [round(scored[orig_i].total_score * _PCT_SCALE) for orig_i in pool_indices]
    p_avg_ints = [
        round(
            (
                sum(opp_weights[j] * float(prob_matrix[orig_i, j]) for j in range(n_opp))
                / total_w
            )
            * _MAX_PCT_INT
        )
        for orig_i in pool_indices
    ]

    z_wp = model.new_int_var(0, _MAX_PCT_INT, "min_assigned_wp")
    for p in range(n_pool):
        for j in range(n_opp):
            model.add(z_wp <= p_ints[p][j] + _MAX_PCT_INT * (1 - a_vars[p][j]))

    match_terms = [
        p_ints[p][j] * a_vars[p][j]
        for p in range(n_pool)
        for j in range(n_opp)
    ]
    q_terms = [q_ints[p] * x_vars[p] for p in range(n_pool)]
    objective_expr = (
        w_c * 8 * num_decks * cp_model.LinearExpr.sum(match_terms)
        + w_c * 2 * num_decks * m_match * z_wp
        + w_p * 10 * m_match * cp_model.LinearExpr.sum(q_terms)
        + 2 * 100 * 10 * m_match * cp_model.LinearExpr.sum(y_vars)
    )
    if n_opp < num_decks:
        flex_terms = [
            p_avg_ints[p] * (x_vars[p] - cp_model.LinearExpr.sum(a_vars[p]))
            for p in range(n_pool)
        ]
        objective_expr = objective_expr + w_c * 2 * m_match * cp_model.LinearExpr.sum(flex_terms)
    model.maximize(objective_expr)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max_time_seconds
    solver.parameters.num_search_workers = min(4, os.cpu_count() or 2)
    status = solver.solve(model)
    status_name = solver.status_name(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return [], status_name

    matched_pairs: list[tuple[int, int | None]] = []
    flex_pairs: list[tuple[int, int | None]] = []
    for p, orig_i in enumerate(pool_indices):
        if not solver.boolean_value(x_vars[p]):
            continue
        assigned_j: int | None = None
        for j in range(n_opp):
            if solver.boolean_value(a_vars[p][j]):
                assigned_j = j
                break
        if assigned_j is not None:
            matched_pairs.append((orig_i, assigned_j))
        else:
            flex_pairs.append((orig_i, None))

    matched_pairs.sort(key=lambda item: item[1] if item[1] is not None else 999)
    flex_pairs.sort(
        key=lambda item: (
            sum(opp_weights[j] * float(prob_matrix[item[0], j]) for j in range(n_opp)) / total_w
        ),
        reverse=True,
    )
    return [*matched_pairs, *flex_pairs], status_name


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
    counter_weight: float = _DEFAULT_COUNTER_WEIGHT,
    friendly_level_cap: bool = False,
    target_deck_index: int | None = None,
    excluded_cards: frozenset[int] = frozenset(),
    must_include_cards: frozenset[int] = frozenset(),
    excluded_archetypes: frozenset[DeckArchetype] = frozenset(),
    max_per_archetype: int = 2,
    max_candidates: int = 140,
    max_time_seconds: float = 10.0,
    top_k: int = 1,
) -> CounterLineupResult:
    """Solve the optimal 1v1 snipe deck(s) or 4-deck disjoint duel counter lineup.

    When ``num_decks >= 2`` and the targeted opponent pool has ``>= 2`` decks, jointly
    selects ``num_decks`` unique-card-disjoint decks AND assigns each deck 1-to-1 to
    counter a specific opponent deck so Duel mode maximizes paired win probability
    rather than collapsing onto generic War decks.
    """
    if num_decks < 1 or num_decks > 4:
        raise ValueError(f"num_decks must be in 1..4, got {num_decks}")
    if not (0.0 <= counter_weight <= 1.0):
        raise ValueError(f"counter_weight must be in [0, 1], got {counter_weight}")

    active_opp_decks = dossier.top_decks
    resolved_target_idx: int | None = None
    if target_deck_index is not None:
        if not (0 <= target_deck_index < len(dossier.top_decks)):
            raise ValueError(
                f"target_deck_index {target_deck_index} out of range for "
                f"{len(dossier.top_decks)} opponent deck(s)"
            )
        selected_opp = dossier.top_decks[target_deck_index].model_copy(update={"weight": 1.0})
        active_opp_decks = (selected_opp,)
        resolved_target_idx = target_deck_index

    opp_labels = [
        format_scouted_deck_label(
            deck,
            resolved_target_idx if resolved_target_idx is not None else idx,
        )
        for idx, deck in enumerate(active_opp_decks)
    ]

    effective_mode: ScoringMode | WeightPreset = (
        ScoringMode.LEVEL_CAPPED if friendly_level_cap else mode
    )
    use_levels = (not friendly_level_cap) and (mode is not ScoringMode.LEVEL_CAPPED)

    resolved_playstyle = (
        playstyle if playstyle is not None else profile_playstyle(player, [])
    )
    scored, _ = evaluate_corpus(
        meta_decks,
        player,
        resolved_playstyle,
        mode=effective_mode,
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
            friendly_level_cap=friendly_level_cap,
            target_deck_index=resolved_target_idx,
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
    prob_matrix, is_level_adjusted = _score_counter_matrix(
        scored,
        active_opp_decks,
        opp_labels,
        matchup_model,
        level_calibrator=level_calibrator,
        player_levels=p_levels,
        tower_levels=t_levels,
        use_levels=use_levels,
    )

    n_opp = len(active_opp_decks)
    opp_weights = [float(d.weight) for d in active_opp_decks]
    total_w = sum(opp_weights) or 1.0

    def _per_opp_dict(orig_i: int) -> dict[str, float]:
        return {
            label: round(float(prob_matrix[orig_i, j]), 4)
            for j, label in enumerate(opp_labels)
        }

    def _weighted_pool_prob(orig_i: int) -> float:
        if n_opp == 0:
            return 0.50
        return sum(opp_weights[j] * float(prob_matrix[orig_i, j]) for j in range(n_opp)) / total_w

    # Multi-deck Duel with 2+ opponent decks: exact joint selection + 1-to-1 assignment.
    if num_decks >= 2 and n_opp >= 2:
        filtered_indices = _filter_counter_candidates(
            scored,
            excluded_cards=excluded_cards,
            excluded_archetypes=excluded_archetypes,
            min_required=num_decks,
        )
        assigned_pairs, status = _solve_duel_with_assignment(
            filtered_indices,
            scored,
            prob_matrix,
            active_opp_decks,
            num_decks=num_decks,
            counter_weight=counter_weight,
            must_include_cards=must_include_cards,
            max_per_archetype=max_per_archetype,
            max_candidates=max_candidates,
            max_time_seconds=max_time_seconds,
        )
        if not assigned_pairs:
            return CounterLineupResult(
                dossier=dossier,
                decks=(),
                assignments=(),
                overall_counter_win_prob=0.0,
                worst_case_win_prob=0.0,
                unique_cards=0,
                status=status,
                is_level_adjusted=is_level_adjusted,
                friendly_level_cap=friendly_level_cap,
                target_deck_index=resolved_target_idx,
            )

        counter_decks: list[CounterDeckResult] = []
        pairings: list[DuelPairing] = []
        for slot_idx, (orig_i, opp_j) in enumerate(assigned_pairs):
            breakdown = scored[orig_i]
            copy_url = build_deck_copy_url(
                breakdown.card_ids,
                breakdown.tower_troop_id,
                active_evolutions=breakdown.active_evolutions,
                active_heroes=breakdown.active_heroes,
            )
            if opp_j is not None:
                assigned_wp = round(float(prob_matrix[orig_i, opp_j]), 4)
                assigned_lbl = opp_labels[opp_j]
                pairings.append(
                    DuelPairing(
                        your_deck_index=slot_idx,
                        your_deck_name=breakdown.name,
                        opponent_deck_index=opp_j,
                        opponent_deck_label=assigned_lbl,
                        win_prob=assigned_wp,
                    )
                )
            else:
                assigned_wp = round(_weighted_pool_prob(orig_i), 4)
                assigned_lbl = None
            counter_decks.append(
                CounterDeckResult(
                    breakdown=breakdown,
                    counter_win_prob=assigned_wp,
                    per_opponent_deck_probs=_per_opp_dict(orig_i),
                    copy_url=copy_url,
                    assigned_opponent_index=opp_j,
                    assigned_opponent_label=assigned_lbl,
                )
            )

        paired_probs = [p.win_prob for p in pairings] or [d.counter_win_prob for d in counter_decks]
        unique_cards = len({cid for d in counter_decks for cid in d.breakdown.card_ids})
        return CounterLineupResult(
            dossier=dossier,
            decks=tuple(counter_decks),
            assignments=tuple(pairings),
            overall_counter_win_prob=round(sum(paired_probs) / len(paired_probs), 4),
            worst_case_win_prob=round(min(paired_probs), 4),
            unique_cards=unique_cards,
            status=status,
            is_level_adjusted=is_level_adjusted,
            friendly_level_cap=friendly_level_cap,
            target_deck_index=resolved_target_idx,
        )

    # Single-deck snipe / single-opponent path: blend matchup win prob with deck quality.
    by_deck_id: dict[str, tuple[DeckScoreBreakdown, float, dict[str, float]]] = {}
    proxy_breakdowns: list[DeckScoreBreakdown] = []
    player_w = 1.0 - counter_weight
    for orig_i, breakdown in enumerate(scored):
        win_prob = _weighted_pool_prob(orig_i)
        per_opp = _per_opp_dict(orig_i)
        by_deck_id[breakdown.deck_id] = (breakdown, win_prob, per_opp)
        counter_score = counter_weight * (100.0 * win_prob) + player_w * breakdown.total_score
        proxy_breakdowns.append(
            breakdown.model_copy(update={"total_score": round(counter_score, 4)})
        )

    game_format = (
        GameFormat.CLAN_WAR
        if num_decks == 4
        else (GameFormat.SEASONAL_ARENA if num_decks == 2 else GameFormat.LADDER)
    )
    cfg = OptimizerConfig(
        game_format=game_format,
        num_decks=num_decks,
        max_per_archetype=max_per_archetype,
        must_include_cards=must_include_cards,
        excluded_cards=excluded_cards,
        excluded_archetypes=excluded_archetypes,
        mode=effective_mode,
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
            is_level_adjusted=is_level_adjusted,
            friendly_level_cap=friendly_level_cap,
            target_deck_index=resolved_target_idx,
        )

    if num_decks == 1 and top_k > 1:
        selected_pairs: list[tuple[DeckScoreBreakdown, str]] = [
            (sol.decks[0], sol.copy_urls[sol.decks[0].deck_id]) for sol in solutions
        ]
    else:
        sol0 = solutions[0]
        selected_pairs = [(deck, sol0.copy_urls[deck.deck_id]) for deck in sol0.decks]

    counter_decks = []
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
                assigned_opponent_index=0 if n_opp == 1 else None,
                assigned_opponent_label=opp_labels[0] if n_opp == 1 else None,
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
        friendly_level_cap=friendly_level_cap,
        target_deck_index=resolved_target_idx,
    )


__all__ = [
    "CounterDeckResult",
    "CounterLineupResult",
    "DuelPairing",
    "OpponentDossier",
    "ScoutedDeck",
    "build_single_deck_dossier",
    "format_scouted_deck_label",
    "parse_deck_copy_url",
    "scout_opponent",
    "solve_counter_lineup",
]

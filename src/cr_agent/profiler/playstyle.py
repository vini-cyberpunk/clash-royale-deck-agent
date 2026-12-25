"""Infer a player's competitive target level and playstyle from recent 1v1 battles."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from cr_agent.domain.cards import (
    CARD_REGISTRY,
    CardRole,
    DeckArchetype,
    classify_deck_archetype,
    deck_average_elixir,
    get_card_metadata,
)
from cr_agent.domain.modes import is_standard_competitive_match
from cr_agent.models.clash import (
    UNIFIED_MAX_LEVEL,
    BattleLogEntry,
    BattleParticipant,
    PlayerProfile,
)

DEFAULT_TARGET_LEVEL: Final[float] = 11.0
DEFAULT_MEAN_ELIXIR: Final[float] = 3.5
DEFAULT_STD_ELIXIR: Final[float] = 0.6
MIN_STD_ELIXIR: Final[float] = 0.35
NEUTRAL_MASTERY_PRIOR: Final[float] = 0.50

SKILL_DIMENSIONS: Final[tuple[str, ...]] = (
    "cycle_micro",
    "spell_control",
    "heavy_beatdown",
    "dual_lane_pressure",
    "bait_punish",
    "building_siege",
)

SKILL_DIMENSION_LABELS: Final[dict[str, str]] = {
    "cycle_micro": "Cycle Micro",
    "spell_control": "Spell Control",
    "heavy_beatdown": "Heavy Beatdown",
    "dual_lane_pressure": "Dual-Lane Pressure",
    "bait_punish": "Bait Punish",
    "building_siege": "Building Siege",
}

_WIN_WEIGHT: Final[float] = 2.0
_DRAW_WEIGHT: Final[float] = 0.75
_LOSS_WEIGHT: Final[float] = 0.5
_RECENCY_DECAY: Final[float] = 0.97
_PRIOR_STRENGTH: Final[float] = 1.0
_TOP_COLLECTION_SIZE: Final[int] = 32
_EPOCH_UTC: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)

# Supercell internal Mastery badge suffixes that differ from display names.
_MASTERY_BADGE_ALIASES: Final[dict[str, int]] = {
    "archer": 26000001,  # Archers
    "angrybarbarians": 26000043,  # Elite Barbarians
    "assassin": 26000046,  # Bandit
    "axeman": 26000045,  # Executioner
    "barblog": 28000015,  # Barbarian Barrel
    "blowdartgoblin": 26000040,  # Dart Goblin
    "darkmagic": 28000023,  # Void
    "darkwitch": 26000048,  # Night Witch
    "dartbarrell": 26000057,  # Flying Machine
    "elitearcher": 26000062,  # Magic Archer
    "firespirits": 26000031,  # Fire Spirit
    "firespirithut": 27000010,  # Furnace
    "ghost": 26000050,  # Royal Ghost
    "giantbuffer": 26000101,  # Rune Giant
    "heal": 28000016,  # Heal Spirit
    "icegolemite": 26000038,  # Ice Golem
    "icespirits": 26000030,  # Ice Spirit
    "log": 28000011,  # The Log
    "minisparkys": 26000052,  # Zappies
    "movingcannon": 26000054,  # Cannon Cart
    "ragebarbarian": 26000035,  # Lumberjack
    "skeletonballoon": 26000056,  # Skeleton Barrel
    "skeletonwarriors": 26000025,  # Guards
    "snowball": 28000017,  # Giant Snowball
    "witchmother": 26000083,  # Mother Witch
    "zapmachine": 26000033,  # Sparky
}

_CYCLE_MICRO_IDS: Final[frozenset[int]] = frozenset({
    26000000, 26000002, 26000010, 26000019, 26000030, 26000031, 26000032,
    26000038, 26000040, 26000049, 26000058, 26000061, 26000062, 26000084,
    26000102, 27000000, 27000006, 28000016,
})
_SPELL_CONTROL_IDS: Final[frozenset[int]] = frozenset({
    26000015, 26000023, 26000034, 26000042, 26000045, 26000093,
    28000000, 28000001, 28000003, 28000007, 28000008, 28000009,
    28000010, 28000011, 28000012, 28000014, 28000015, 28000017,
    28000018, 28000023,
})
_HEAVY_BEATDOWN_IDS: Final[frozenset[int]] = frozenset({
    26000003, 26000004, 26000006, 26000009, 26000029, 26000033, 26000035,
    26000048, 26000055, 26000060, 26000063, 26000067, 26000068, 26000080,
    26000085, 26000101, 27000007, 28000007,
})
_DUAL_LANE_IDS: Final[frozenset[int]] = frozenset({
    26000008, 26000027, 26000028, 26000036, 26000043, 26000046, 26000047,
    26000050, 26000051, 26000052, 26000056, 26000057, 26000058, 26000059,
    26000062, 26000103,
})
_BAIT_PUNISH_IDS: Final[frozenset[int]] = frozenset({
    26000012, 26000019, 26000022, 26000026, 26000040, 26000041, 26000053,
    26000056, 26000058, 26000064, 26000097, 27000003, 28000003, 28000004,
})
_BUILDING_SIEGE_IDS: Final[frozenset[int]] = frozenset({
    27000000, 27000001, 27000002, 27000003, 27000004, 27000005, 27000006,
    27000007, 27000008, 27000009, 27000010, 27000012, 27000013, 28000003,
})


def _normalize_badge_token(raw: str) -> str:
    return re.sub(r"[^a-z0-9]", "", raw.lower())


_NORM_CARD_NAME_TO_ID: Final[dict[str, int]] = {
    _normalize_badge_token(meta.name): meta.id for meta in CARD_REGISTRY.values()
}


def _neutral_skill_vector() -> dict[str, float]:
    uniform = 1.0 / len(SKILL_DIMENSIONS)
    return {dim: uniform for dim in SKILL_DIMENSIONS}


class PlayerPlaystyle(BaseModel):
    """Typed summary of a player's target level, battlelog playstyle, mastery, and skills."""

    model_config = ConfigDict(frozen=True)

    target_level: float = Field(ge=1.0, le=float(UNIFIED_MAX_LEVEL))
    archetype_affinity: dict[DeckArchetype, float]
    mean_elixir: float = Field(gt=0.0)
    std_elixir: float = Field(ge=MIN_STD_ELIXIR)
    comfort_card_ids: frozenset[int] = frozenset()
    matches_analyzed: int = Field(default=0, ge=0)
    wins_analyzed: int = Field(default=0, ge=0)
    is_neutral_fallback: bool = False
    card_mastery_scores: dict[int, float] = Field(default_factory=dict)
    debiased_mastery_scores: dict[int, float] = Field(default_factory=dict)
    skill_vector: dict[str, float] = Field(default_factory=_neutral_skill_vector)
    elixir_efficiency: float | None = Field(default=None, ge=0.0, le=1.0)


def extract_card_mastery_scores(profile: PlayerProfile) -> dict[int, float]:
    """Parse ``Mastery<CardName>`` badges onto normalized ``[0.0, 1.0]`` scores."""
    scores: dict[int, float] = {}
    for badge in profile.badges:
        if not badge.name.startswith("Mastery"):
            continue
        token = _normalize_badge_token(badge.name[len("Mastery") :])
        if not token:
            continue
        card_id = _MASTERY_BADGE_ALIASES.get(token) or _NORM_CARD_NAME_TO_ID.get(token)
        if card_id is None:
            continue
        max_lvl = badge.max_level if badge.max_level and badge.max_level > 0 else 10
        progress_val = float(badge.level)
        if (
            badge.target is not None
            and badge.target > 0
            and badge.progress != badge.level
            and badge.level < max_lvl
        ):
            frac = min(1.0, max(0.0, badge.progress / float(badge.target)))
            progress_val += frac
        normalized = min(1.0, max(0.0, progress_val / float(max_lvl)))
        existing = scores.get(card_id, 0.0)
        if normalized > existing:
            scores[card_id] = round(normalized, 4)
    return scores


def compute_debiased_mastery_map(
    profile: PlayerProfile,
    target_level: float,
    raw_mastery: Mapping[int, float],
) -> dict[int, float]:
    """Apply zero-propensity debiasing so under-leveled/unseen cards receive ``0.50``."""
    debiased: dict[int, float] = {}
    for card in profile.cards:
        norm_level = card.normalized_level
        is_playable = (
            norm_level is not None and float(norm_level) >= target_level - 1.0 - 1e-9
        )
        if is_playable and card.id in raw_mastery:
            debiased[card.id] = max(0.0, min(1.0, float(raw_mastery[card.id])))
        else:
            debiased[card.id] = NEUTRAL_MASTERY_PRIOR
    return debiased


def compute_card_skill_weights(card_id: int) -> dict[str, float]:
    """Project a single card onto the 6 mechanical skill-transfer dimensions."""
    meta = get_card_metadata(card_id)
    weights = {dim: 0.0 for dim in SKILL_DIMENSIONS}
    if card_id in _CYCLE_MICRO_IDS or (meta.elixir_cost is not None and meta.elixir_cost <= 2):
        weights["cycle_micro"] += 1.0
    if CardRole.CYCLE in meta.roles:
        weights["cycle_micro"] += 0.5
    if card_id in _SPELL_CONTROL_IDS or meta.is_spell:
        weights["spell_control"] += 1.0
    if card_id in _HEAVY_BEATDOWN_IDS:
        weights["heavy_beatdown"] += 1.25
    if card_id in _DUAL_LANE_IDS:
        weights["dual_lane_pressure"] += 1.0
    if card_id in _BAIT_PUNISH_IDS:
        weights["bait_punish"] += 1.15
    if card_id in _BUILDING_SIEGE_IDS or CardRole.BUILDING in meta.roles:
        weights["building_siege"] += 1.0
    return weights


def _normalize_vector_l1(vec: Mapping[str, float]) -> dict[str, float]:
    total = sum(max(0.0, float(vec.get(dim, 0.0))) for dim in SKILL_DIMENSIONS)
    if total <= 0.0:
        return _neutral_skill_vector()
    return {dim: max(0.0, float(vec.get(dim, 0.0))) / total for dim in SKILL_DIMENSIONS}


def compute_deck_skill_vector(card_ids: Sequence[int]) -> dict[str, float]:
    """Compute a normalized 6D mechanical skill profile for ``card_ids``."""
    accum = {dim: 0.0 for dim in SKILL_DIMENSIONS}
    for raw_cid in card_ids:
        card_w = compute_card_skill_weights(int(raw_cid))
        for dim in SKILL_DIMENSIONS:
            accum[dim] += card_w[dim]
    return _normalize_vector_l1(accum)


def compute_skill_transfer(
    deck_card_ids: Sequence[int],
    playstyle: PlayerPlaystyle,
) -> float:
    """Return cosine similarity in ``[0.0, 1.0]`` between deck and player 6D skill vectors."""
    deck_vec = compute_deck_skill_vector(deck_card_ids)
    player_vec = playstyle.skill_vector
    dot = sum(
        deck_vec[dim] * max(0.0, float(player_vec.get(dim, 0.0)))
        for dim in SKILL_DIMENSIONS
    )
    norm_d = math.sqrt(sum(v * v for v in deck_vec.values()))
    norm_p = math.sqrt(
        sum(max(0.0, float(player_vec.get(dim, 0.0))) ** 2 for dim in SKILL_DIMENSIONS)
    )
    if norm_d <= 0.0 or norm_p <= 0.0:
        return 0.5
    return max(0.0, min(1.0, dot / (norm_d * norm_p)))


def compute_debiased_mastery(
    deck_card_ids: Sequence[int],
    playstyle: PlayerPlaystyle,
) -> float:
    """Return mean zero-propensity debiased mastery across ``deck_card_ids`` in ``[0.0, 1.0]``."""
    if not deck_card_ids:
        return NEUTRAL_MASTERY_PRIOR
    values = [
        playstyle.debiased_mastery_scores.get(int(cid), NEUTRAL_MASTERY_PRIOR)
        for cid in deck_card_ids
    ]
    return max(0.0, min(1.0, sum(values) / len(values)))


def top_skill_labels(playstyle: PlayerPlaystyle, *, top_n: int = 3) -> list[str]:
    """Return human-friendly labels for the player's highest-ranked skill dimensions."""
    ranked = sorted(
        SKILL_DIMENSIONS,
        key=lambda dim: (playstyle.skill_vector.get(dim, 0.0), dim),
        reverse=True,
    )
    return [SKILL_DIMENSION_LABELS[dim] for dim in ranked[: max(1, top_n)]]


def _normalize_tag_key(tag: str) -> str:
    cleaned = tag.strip().upper().replace("O", "0")
    return cleaned if cleaned.startswith("#") else f"#{cleaned}"


def _uniform_archetype_affinity() -> dict[DeckArchetype, float]:
    uniform = 1.0 / len(DeckArchetype)
    return {archetype: uniform for archetype in DeckArchetype}


def _percentile(sorted_asc: Sequence[float], q: float) -> float:
    if not sorted_asc:
        raise ValueError("Cannot compute percentile of an empty sequence")
    if len(sorted_asc) == 1:
        return sorted_asc[0]
    pos = (len(sorted_asc) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return sorted_asc[low]
    frac = pos - low
    return sorted_asc[low] * (1.0 - frac) + sorted_asc[high] * frac


def compute_target_level(profile: PlayerProfile) -> float:
    """Compute competitive target level on the unified 1-16 scale.

    Uses ``profile.king_tower_level`` when available; otherwise uses the 75th
    percentile of the player's top 32 normalized card levels.
    """
    if profile.king_tower_level is not None:
        return float(min(max(profile.king_tower_level, 1), UNIFIED_MAX_LEVEL))

    card_levels = sorted(
        (
            float(card.normalized_level)
            for card in profile.cards
            if card.normalized_level is not None
        ),
        reverse=True,
    )
    if not card_levels:
        return DEFAULT_TARGET_LEVEL

    top_levels_asc = sorted(card_levels[:_TOP_COLLECTION_SIZE])
    p75 = _percentile(top_levels_asc, 0.75)
    return float(min(max(p75, 1.0), float(UNIFIED_MAX_LEVEL)))


def _safe_battle_datetime(entry: BattleLogEntry) -> datetime:
    try:
        return entry.battle_datetime
    except ValueError:
        return _EPOCH_UTC


def _extract_1v1_sides(
    entry: BattleLogEntry,
    player_tag_key: str,
) -> tuple[BattleParticipant, BattleParticipant] | None:
    if not is_standard_competitive_match(entry):
        return None

    team_member = entry.team[0]
    opponent_member = entry.opponent[0]
    if _normalize_tag_key(team_member.tag) == player_tag_key:
        return team_member, opponent_member
    if _normalize_tag_key(opponent_member.tag) == player_tag_key:
        return opponent_member, team_member
    return None


def _build_elixir_lookup(profile: PlayerProfile) -> dict[int, int]:
    return {
        card.id: card.elixir_cost
        for card in profile.cards
        if card.elixir_cost is not None
    }


def profile_playstyle(
    profile: PlayerProfile,
    battlelog: Sequence[BattleLogEntry],
    *,
    min_battles_for_signal: int = 1,
    elixir_overrides: Mapping[int, int] | None = None,
) -> PlayerPlaystyle:
    """Derive a ``PlayerPlaystyle`` profile from recent 1v1 battles.

    Filters to standard competitive 1v1 collection matches using
    ``is_standard_competitive_match()``. Returns a graceful neutral fallback
    when fewer than ``min_battles_for_signal`` valid battles are available.
    """
    target_level = compute_target_level(profile)
    player_tag_key = _normalize_tag_key(profile.tag)
    raw_mastery = extract_card_mastery_scores(profile)
    debiased_mastery = compute_debiased_mastery_map(profile, target_level, raw_mastery)

    # Accumulate 6D skill vector strictly from playable Mastery badges (zero propensity leak)
    # plus standard competitive 1v1 battlelog matches below.
    skill_accum = {dim: 0.0 for dim in SKILL_DIMENSIONS}
    has_skill_signal = False
    for card in profile.cards:
        norm_level = card.normalized_level
        is_playable = (
            norm_level is not None and float(norm_level) >= target_level - 1.0 - 1e-9
        )
        if not is_playable or card.id not in raw_mastery:
            continue
        mastery_w = raw_mastery[card.id]
        if mastery_w <= 0.0:
            continue
        raw_card_skills = compute_card_skill_weights(card.id)
        if sum(raw_card_skills.values()) <= 0.0:
            continue
        has_skill_signal = True
        card_skills = _normalize_vector_l1(raw_card_skills)
        for dim in SKILL_DIMENSIONS:
            skill_accum[dim] += mastery_w * card_skills[dim]

    merged_elixir = _build_elixir_lookup(profile)
    if elixir_overrides is not None:
        merged_elixir.update(elixir_overrides)

    relevant_matches: list[tuple[BattleParticipant, BattleParticipant]] = []
    sorted_log = sorted(battlelog, key=_safe_battle_datetime, reverse=True)
    for entry in sorted_log:
        sides = _extract_1v1_sides(entry, player_tag_key)
        if sides is None:
            continue
        player_part, opponent_part = sides
        if len(player_part.cards) != 8:
            continue
        relevant_matches.append((player_part, opponent_part))

    if len(relevant_matches) < min_battles_for_signal or not relevant_matches:
        return PlayerPlaystyle(
            target_level=target_level,
            archetype_affinity=_uniform_archetype_affinity(),
            mean_elixir=DEFAULT_MEAN_ELIXIR,
            std_elixir=DEFAULT_STD_ELIXIR,
            comfort_card_ids=frozenset(),
            matches_analyzed=len(relevant_matches),
            wins_analyzed=sum(1 for p, o in relevant_matches if p.crowns > o.crowns),
            is_neutral_fallback=True,
            card_mastery_scores=raw_mastery,
            debiased_mastery_scores=debiased_mastery,
            skill_vector=(
                _normalize_vector_l1(skill_accum) if has_skill_signal else _neutral_skill_vector()
            ),
            elixir_efficiency=None,
        )

    archetype_weights: dict[DeckArchetype, float] = {arch: 0.0 for arch in DeckArchetype}
    elixir_samples: list[tuple[float, float]] = []
    efficiency_samples: list[float] = []
    comfort_cards: set[int] = set()
    total_weight = 0.0
    wins_count = 0

    for rank, (player_part, opponent_part) in enumerate(relevant_matches):
        card_ids = [card.id for card in player_part.cards]
        if player_part.crowns > opponent_part.crowns:
            outcome_weight = _WIN_WEIGHT
            wins_count += 1
            comfort_cards.update(card_ids)
        elif player_part.crowns == opponent_part.crowns:
            outcome_weight = _DRAW_WEIGHT
        else:
            outcome_weight = _LOSS_WEIGHT

        weight = outcome_weight * (_RECENCY_DECAY**rank)
        if player_part.elixir_leaked is not None:
            eff = math.exp(-0.25 * max(0.0, float(player_part.elixir_leaked)))
            efficiency_samples.append(eff)
            weight *= 0.85 + 0.30 * eff

        has_skill_signal = True
        deck_skills = compute_deck_skill_vector(card_ids)
        for dim in SKILL_DIMENSIONS:
            skill_accum[dim] += weight * deck_skills[dim]

        archetype = classify_deck_archetype(card_ids, elixir_overrides=merged_elixir)
        archetype_weights[archetype] += weight
        avg_elixir = deck_average_elixir(card_ids, elixir_overrides=merged_elixir)
        elixir_samples.append((avg_elixir, weight))
        total_weight += weight

    prior_per_archetype = _PRIOR_STRENGTH / len(DeckArchetype)
    denom = total_weight + _PRIOR_STRENGTH
    affinity = {
        archetype: (raw_weight + prior_per_archetype) / denom
        for archetype, raw_weight in archetype_weights.items()
    }

    mean_elixir = sum(val * w for val, w in elixir_samples) / total_weight
    if len(elixir_samples) >= 2:
        variance = (
            sum(w * ((val - mean_elixir) ** 2) for val, w in elixir_samples) / total_weight
        )
        std_elixir = max(math.sqrt(variance), MIN_STD_ELIXIR)
    else:
        std_elixir = DEFAULT_STD_ELIXIR

    elixir_eff = (
        round(sum(efficiency_samples) / len(efficiency_samples), 4)
        if efficiency_samples
        else None
    )

    return PlayerPlaystyle(
        target_level=target_level,
        archetype_affinity=affinity,
        mean_elixir=mean_elixir,
        std_elixir=std_elixir,
        comfort_card_ids=frozenset(comfort_cards),
        matches_analyzed=len(relevant_matches),
        wins_analyzed=wins_count,
        is_neutral_fallback=False,
        card_mastery_scores=raw_mastery,
        debiased_mastery_scores=debiased_mastery,
        skill_vector=(
            _normalize_vector_l1(skill_accum) if has_skill_signal else _neutral_skill_vector()
        ),
        elixir_efficiency=elixir_eff,
    )


__all__ = [
    "DEFAULT_MEAN_ELIXIR",
    "DEFAULT_STD_ELIXIR",
    "DEFAULT_TARGET_LEVEL",
    "MIN_STD_ELIXIR",
    "NEUTRAL_MASTERY_PRIOR",
    "SKILL_DIMENSIONS",
    "SKILL_DIMENSION_LABELS",
    "PlayerPlaystyle",
    "compute_card_skill_weights",
    "compute_debiased_mastery",
    "compute_debiased_mastery_map",
    "compute_deck_skill_vector",
    "compute_skill_transfer",
    "compute_target_level",
    "extract_card_mastery_scores",
    "profile_playstyle",
    "top_skill_labels",
]

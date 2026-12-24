"""Infer a player's competitive target level and playstyle from recent 1v1 battles."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from cr_agent.domain.cards import DeckArchetype, classify_deck_archetype, deck_average_elixir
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

_WIN_WEIGHT: Final[float] = 2.0
_DRAW_WEIGHT: Final[float] = 0.75
_LOSS_WEIGHT: Final[float] = 0.5
_RECENCY_DECAY: Final[float] = 0.97
_PRIOR_STRENGTH: Final[float] = 1.0
_TOP_COLLECTION_SIZE: Final[int] = 32
_EXCLUDED_BATTLE_TYPES: Final[frozenset[str]] = frozenset({"boatbattle"})
_EPOCH_UTC: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)


class PlayerPlaystyle(BaseModel):
    """Typed summary of a player's recent 1v1 playstyle and target card level."""

    model_config = ConfigDict(frozen=True)

    target_level: float = Field(ge=1.0, le=float(UNIFIED_MAX_LEVEL))
    archetype_affinity: dict[DeckArchetype, float]
    mean_elixir: float = Field(gt=0.0)
    std_elixir: float = Field(ge=MIN_STD_ELIXIR)
    comfort_card_ids: frozenset[int] = frozenset()
    matches_analyzed: int = Field(default=0, ge=0)
    wins_analyzed: int = Field(default=0, ge=0)
    is_neutral_fallback: bool = False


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
    if entry.type.strip().lower() in _EXCLUDED_BATTLE_TYPES:
        return None
    if len(entry.team) != 1 or len(entry.opponent) != 1:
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

    Filters out non-1v1 matches (e.g., 2v2) and PvE boat battles. Returns a
    graceful neutral fallback when fewer than ``min_battles_for_signal`` valid
    1v1 battles are available.
    """
    target_level = compute_target_level(profile)
    player_tag_key = _normalize_tag_key(profile.tag)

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
        )

    archetype_weights: dict[DeckArchetype, float] = {arch: 0.0 for arch in DeckArchetype}
    elixir_samples: list[tuple[float, float]] = []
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

    return PlayerPlaystyle(
        target_level=target_level,
        archetype_affinity=affinity,
        mean_elixir=mean_elixir,
        std_elixir=std_elixir,
        comfort_card_ids=frozenset(comfort_cards),
        matches_analyzed=len(relevant_matches),
        wins_analyzed=wins_count,
        is_neutral_fallback=False,
    )


__all__ = [
    "DEFAULT_MEAN_ELIXIR",
    "DEFAULT_STD_ELIXIR",
    "DEFAULT_TARGET_LEVEL",
    "MIN_STD_ELIXIR",
    "PlayerPlaystyle",
    "compute_target_level",
    "profile_playstyle",
]

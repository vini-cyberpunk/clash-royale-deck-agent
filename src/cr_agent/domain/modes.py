"""Strict competitive mode allowlist and match-pool classification."""

from __future__ import annotations

from typing import Final, Literal

from cr_agent.models.clash import UNIFIED_MAX_LEVEL, BattleLogEntry, BattleParticipant

MatchPool = Literal["equal_level", "unequal_level", "excluded"]

ALLOWED_COMPETITIVE_TYPES: Final[frozenset[str]] = frozenset(
    {
        "pathOfLegend",
        "PvP",
        "trail",
        "riverRacePvP",
        "riverRaceDuel",
        "riverRaceDuelColosseum",
        "challenge",
    }
)
_ALLOWED_TYPES_LOWER: Final[frozenset[str]] = frozenset(
    match_type.lower() for match_type in ALLOWED_COMPETITIVE_TYPES
)

BANNED_MODE_TOKENS: Final[tuple[str, ...]] = (
    "chaos",
    "draft",
    "elixir",
    "rage",
    "suddendeath",
    "sudden_death",
    "touchdown",
    "mirror",
    "rampup",
    "ramp_up",
    "heist",
    "merge",
    "event",
    "party",
    "crazy",
    "teamvsteam",
    "2v2",
    "boatbattle",
    "friendly",
    "showdown",
)


def _has_banned_token(text: str | None) -> bool:
    if not text:
        return False
    lowered = text.strip().lower()
    return any(token in lowered for token in BANNED_MODE_TOKENS)


def _is_valid_1v1_participant(
    participant: BattleParticipant,
    *,
    allow_missing_tower: bool = False,
) -> bool:
    if len(participant.cards) != 8:
        return False
    if len({card.id for card in participant.cards}) != 8:
        return False
    if allow_missing_tower:
        return len(participant.support_cards) in (0, 1)
    return len(participant.support_cards) == 1


def _normalized_levels(participant: BattleParticipant) -> list[int] | None:
    levels: list[int] = []
    for card in participant.cards:
        level = card.normalized_level
        if level is None:
            return None
        levels.append(level)
    for troop in participant.support_cards:
        level = troop.normalized_level
        if level is None:
            return None
        levels.append(level)
    return levels


def is_standard_competitive_match(entry: BattleLogEntry) -> bool:
    """Return True only for standard 1v1 collection matches free of gimmick modifiers."""
    if entry.type.strip().lower() not in _ALLOWED_TYPES_LOWER:
        return False

    if entry.deck_selection != "collection":
        return False

    if entry.modifiers:
        return False

    if len(entry.team) != 1 or len(entry.opponent) != 1:
        return False

    game_mode_name = entry.game_mode.name if entry.game_mode is not None else None
    if _has_banned_token(entry.type) or _has_banned_token(game_mode_name):
        return False

    # Supercell omits supportCards in some live Clan War 1v1 (riverRacePvP) battlelog payloads.
    allow_missing_tower = entry.type.strip().lower() == "riverracepvp"
    return _is_valid_1v1_participant(
        entry.team[0], allow_missing_tower=allow_missing_tower
    ) and _is_valid_1v1_participant(
        entry.opponent[0], allow_missing_tower=allow_missing_tower
    )


def classify_match_pool(entry: BattleLogEntry) -> MatchPool:
    """Classify a battlelog entry into ``equal_level``, ``unequal_level``, or ``excluded``."""
    if not is_standard_competitive_match(entry):
        return "excluded"

    # ML training pools require explicit tower troop metadata on both sides.
    if not _is_valid_1v1_participant(entry.team[0]) or not _is_valid_1v1_participant(
        entry.opponent[0]
    ):
        return "excluded"

    team_levels = _normalized_levels(entry.team[0])
    opp_levels = _normalized_levels(entry.opponent[0])
    if team_levels is None or opp_levels is None:
        return "excluded"

    if entry.type.strip().lower() == "challenge":
        return "equal_level"

    all_levels = team_levels + opp_levels
    # Both sides fully maxed at 16 or uniformly level-capped (e.g., PoL league cap 11..15).
    if all(level == UNIFIED_MAX_LEVEL for level in all_levels) or len(set(all_levels)) == 1:
        return "equal_level"

    return "unequal_level"


__all__ = [
    "ALLOWED_COMPETITIVE_TYPES",
    "BANNED_MODE_TOKENS",
    "MatchPool",
    "classify_match_pool",
    "is_standard_competitive_match",
]

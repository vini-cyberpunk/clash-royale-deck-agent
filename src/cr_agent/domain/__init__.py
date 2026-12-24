"""Clash Royale domain metadata, role registry, and archetype classification."""

from cr_agent.domain.cards import (
    CARD_REGISTRY,
    LEVEL_SENSITIVITY_CORE,
    LEVEL_SENSITIVITY_CYCLE,
    LEVEL_SENSITIVITY_HIGH,
    SUBSTITUTION_GROUPS,
    TOWER_TROOP_NAMES,
    CardMetadata,
    CardRole,
    DeckArchetype,
    classify_deck_archetype,
    deck_average_elixir,
    get_card_metadata,
    get_safe_substitutes,
)
from cr_agent.domain.modes import (
    ALLOWED_COMPETITIVE_TYPES,
    BANNED_MODE_TOKENS,
    MatchPool,
    classify_match_pool,
    is_standard_competitive_match,
)

__all__ = [
    "ALLOWED_COMPETITIVE_TYPES",
    "BANNED_MODE_TOKENS",
    "CARD_REGISTRY",
    "LEVEL_SENSITIVITY_CORE",
    "LEVEL_SENSITIVITY_CYCLE",
    "LEVEL_SENSITIVITY_HIGH",
    "SUBSTITUTION_GROUPS",
    "TOWER_TROOP_NAMES",
    "CardMetadata",
    "CardRole",
    "DeckArchetype",
    "MatchPool",
    "classify_deck_archetype",
    "classify_match_pool",
    "deck_average_elixir",
    "get_card_metadata",
    "get_safe_substitutes",
    "is_standard_competitive_match",
]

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

__all__ = [
    "CARD_REGISTRY",
    "LEVEL_SENSITIVITY_CORE",
    "LEVEL_SENSITIVITY_CYCLE",
    "LEVEL_SENSITIVITY_HIGH",
    "SUBSTITUTION_GROUPS",
    "TOWER_TROOP_NAMES",
    "CardMetadata",
    "CardRole",
    "DeckArchetype",
    "classify_deck_archetype",
    "deck_average_elixir",
    "get_card_metadata",
    "get_safe_substitutes",
]

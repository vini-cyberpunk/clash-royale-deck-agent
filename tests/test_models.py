"""Offline unit tests for Pydantic domain schemas and level normalization."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from cr_agent.models import (
    BattleLogEntry,
    CardCatalogItem,
    CardCatalogResponse,
    CardRarity,
    PlayerCard,
    PlayerProfile,
    TowerTroop,
    normalize_card_level,
)


@pytest.mark.parametrize(
    ("level", "max_level", "rarity", "expected"),
    [
        # Level 16 era minimum and maximum levels per rarity
        (1, 16, "common", 1),
        (16, 16, "common", 16),
        (1, 14, "rare", 3),
        (14, 14, "rare", 16),
        (1, 11, "epic", 6),
        (11, 11, "epic", 16),
        (1, 8, "legendary", 9),
        (8, 8, "legendary", 16),
        (1, 6, "champion", 11),
        (6, 6, "champion", 16),
        # Mid-range levels and case/whitespace insensitivity
        (12, 14, " Rare ", 14),
        (9, 11, "EPIC", 14),
        (7, 8, "Legendary", 15),
        (4, 6, "Champion", 14),
        # Legacy Level 14 API era
        (14, 14, "common", 14),
        (12, 12, "rare", 14),
        (9, 9, "epic", 14),
        (6, 6, "legendary", 14),
        (4, 4, "champion", 14),
        # Legacy Level 15 Elite API era (maxLevel lagged 1 behind level)
        (15, 14, "common", 15),
        (13, 12, "rare", 15),
        (10, 9, "epic", 15),
        (7, 6, "legendary", 15),
        (5, 4, "champion", 15),
    ],
)
def test_normalize_card_level_valid(
    level: int,
    max_level: int,
    rarity: str,
    expected: int,
) -> None:
    assert normalize_card_level(level, max_level, rarity) == expected


@pytest.mark.parametrize(
    ("level", "max_level", "rarity", "match"),
    [
        (1, 16, "mythic", "Unsupported card rarity"),
        (0, 16, "common", "level must be >= 1"),
        (1, 0, "common", "max_level must be >= 1"),
        (8, 16, "legendary", "exceeds maximum API level 8"),
        (14, 12, "rare", "exceeds max_level 12"),
        (15, 14, "rare", "exceeds 16"),
        (True, 16, "common", "not booleans"),
    ],
)
def test_normalize_card_level_invalid(
    level: int,
    max_level: int,
    rarity: str,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        normalize_card_level(level, max_level, rarity)


@pytest.mark.parametrize(
    ("evo_level", "max_evo_level", "has_evo", "has_hero", "sup_evo", "sup_hero"),
    [
        (None, None, False, False, False, False),
        (0, 1, False, False, True, False),
        (1, 1, True, False, True, False),
        (2, 2, False, True, False, True),
        (3, 3, True, True, True, True),
        (1, 3, True, False, True, True),
        (2, 3, False, True, True, True),
        (1, None, True, False, False, False),
    ],
)
def test_evolution_and_hero_bitmask_parsing(
    evo_level: int | None,
    max_evo_level: int | None,
    has_evo: bool,
    has_hero: bool,
    sup_evo: bool,
    sup_hero: bool,
) -> None:
    card = PlayerCard.model_validate(
        {
            "id": 26000000,
            "name": "Knight",
            "level": 14,
            "maxLevel": 16,
            "rarity": "Common",
            "evolutionLevel": evo_level,
            "maxEvolutionLevel": max_evo_level,
        }
    )
    assert card.rarity is CardRarity.COMMON
    assert card.has_evolution is has_evo
    assert card.has_hero is has_hero
    assert card.supports_evolution is sup_evo
    assert card.supports_hero is sup_hero


def test_player_card_normalized_level_with_and_without_rarity() -> None:
    card_without_rarity = PlayerCard.model_validate(
        {"id": 26000093, "name": "Little Prince", "level": 5, "maxLevel": 6}
    )
    assert card_without_rarity.normalized_level is None
    assert card_without_rarity.get_normalized_level("champion") == 15
    assert card_without_rarity.get_normalized_level(CardRarity.CHAMPION) == 15
    with pytest.raises(ValueError, match="without rarity"):
        card_without_rarity.get_normalized_level()


def test_player_profile_parsing_and_evolutions(sample_player_payload: dict[str, Any]) -> None:
    profile = PlayerProfile.model_validate(sample_player_payload)
    assert profile.tag == "#2PP"
    assert profile.exp_level == 58
    assert profile.clan is not None
    assert profile.clan.tag == "#9ABC"
    assert len(profile.cards) == 5
    assert len(profile.support_cards) == 2
    assert isinstance(profile.support_cards[0], TowerTroop)

    levels_by_name = {card.name: card.normalized_level for card in profile.cards}
    assert levels_by_name == {
        "Knight": 16,
        "Musketeer": 15,
        "Balloon": 16,
        "Miner": 15,
        "Little Prince": 16,
    }
    assert profile.support_cards[0].normalized_level == 16
    assert profile.support_cards[1].normalized_level == 15

    # Bitmask 1 (Knight) and 3 (Miner) own Evolutions; 2 (Musketeer) and 3 (Miner) own Heroes.
    assert [c.name for c in profile.owned_evolutions] == ["Knight", "Miner"]
    assert [c.name for c in profile.owned_heroes] == ["Musketeer", "Miner"]


def test_battlelog_entry_parsing(sample_battlelog_payload: list[dict[str, Any]]) -> None:
    entry = BattleLogEntry.model_validate(sample_battlelog_payload[0])
    assert entry.type == "pathOfLegend"
    assert entry.deck_selection == "collection"
    assert entry.game_mode is not None
    assert entry.game_mode.name == "Ranked1v1"
    assert entry.battle_datetime == datetime(2026, 12, 24, 5, 30, 12, tzinfo=UTC)
    assert entry.team[0].starting_trophies == 2080
    assert entry.opponent[0].cards[0].normalized_level == 15
    assert entry.opponent[0].support_cards[0].normalized_level == 16


def test_battlelog_null_princess_towers_hit_points_coerced_to_empty_list(
    sample_battlelog_payload: list[dict[str, Any]],
) -> None:
    payload = dict(sample_battlelog_payload[0])
    opponent = dict(payload["opponent"][0])
    opponent["princessTowersHitPoints"] = None
    payload["opponent"] = [opponent]

    entry = BattleLogEntry.model_validate(payload)
    assert entry.opponent[0].princess_towers_hit_points == []


def test_card_catalog_parsing(sample_cards_payload: dict[str, Any]) -> None:
    catalog = CardCatalogResponse.model_validate(sample_cards_payload)
    assert len(catalog.items) == 2
    assert len(catalog.support_items) == 2
    knight = catalog.items[0]
    assert isinstance(knight, CardCatalogItem)
    assert knight.supports_evolution is True
    assert knight.supports_hero is True
    fireball = catalog.items[1]
    assert fireball.supports_evolution is False
    assert fireball.supports_hero is False


def test_fixtures_smoke_validation() -> None:
    fixtures_dir = Path(__file__).parent / "fixtures"

    player_raw = json.loads((fixtures_dir / "player.json").read_text(encoding="utf-8"))
    battlelog_raw = json.loads((fixtures_dir / "battlelog.json").read_text(encoding="utf-8"))
    cards_raw = json.loads((fixtures_dir / "cards.json").read_text(encoding="utf-8"))

    profile = PlayerProfile.model_validate(player_raw)
    assert profile.king_tower_level is not None
    assert profile.cards
    for card in [*profile.cards, *profile.support_cards]:
        level = card.normalized_level
        assert level is not None
        assert 1 <= level <= 16

    catalog = CardCatalogResponse.model_validate(cards_raw)
    assert catalog.items

    assert isinstance(battlelog_raw, list)
    assert battlelog_raw
    for entry_raw in battlelog_raw:
        entry = BattleLogEntry.model_validate(entry_raw)
        for participant in [*entry.team, *entry.opponent]:
            assert participant.cards
            for card in [*participant.cards, *participant.support_cards]:
                level = card.normalized_level
                assert level is not None
                assert 1 <= level <= 16

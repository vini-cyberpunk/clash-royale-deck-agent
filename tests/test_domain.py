"""Offline unit tests for card role registry, substitution groups, and archetype classifier."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cr_agent.domain import (
    CARD_REGISTRY,
    LEVEL_SENSITIVITY_CORE,
    LEVEL_SENSITIVITY_CYCLE,
    LEVEL_SENSITIVITY_HIGH,
    CardRole,
    DeckArchetype,
    classify_deck_archetype,
    deck_average_elixir,
    get_card_metadata,
    get_safe_substitutes,
)
from cr_agent.models import CardCatalogResponse
from cr_agent.optimizer import load_seed_meta_decks

_FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_card_registry_covers_full_catalog_fixture() -> None:
    catalog = CardCatalogResponse.model_validate(
        json.loads((_FIXTURES_DIR / "cards.json").read_text(encoding="utf-8"))
    )
    for item in catalog.items:
        assert item.id in CARD_REGISTRY, f"Missing card {item.id} ({item.name})"
        meta = CARD_REGISTRY[item.id]
        assert meta.name == item.name
        assert meta.elixir_cost == item.elixir_cost


def test_level_sensitivity_weights_match_domain_tiers() -> None:
    high_ids = [
        26000021,  # Hog Rider
        28000004,  # Goblin Barrel
        28000011,  # The Log
        28000000,  # Fireball
        28000009,  # Poison
        28000008,  # Zap
        28000001,  # Arrows
    ]
    core_ids = [
        26000000,  # Knight
        26000014,  # Musketeer
        27000000,  # Cannon
        26000004,  # P.E.K.K.A
    ]
    cycle_ids = [
        26000010,  # Skeletons
        26000030,  # Ice Spirit
        26000084,  # Electro Spirit
        28000012,  # Tornado
    ]
    for cid in high_ids:
        assert get_card_metadata(cid).level_sensitivity == LEVEL_SENSITIVITY_HIGH
    for cid in core_ids:
        assert get_card_metadata(cid).level_sensitivity == LEVEL_SENSITIVITY_CORE
    for cid in cycle_ids:
        assert get_card_metadata(cid).level_sensitivity == LEVEL_SENSITIVITY_CYCLE


def test_unknown_card_metadata_fallback() -> None:
    unknown = get_card_metadata(99999999)
    assert unknown.id == 99999999
    assert unknown.roles == frozenset()
    assert unknown.level_sensitivity == LEVEL_SENSITIVITY_CORE
    assert unknown.elixir_cost is None
    assert unknown.substitution_group is None


def test_safe_substitutes_symmetric_and_excludes_self() -> None:
    fireball_subs = get_safe_substitutes(28000000)
    assert 28000000 not in fireball_subs
    assert 28000009 in fireball_subs  # Poison
    assert 28000003 in fireball_subs  # Rocket
    assert 28000000 in get_safe_substitutes(28000009)

    ice_spirit_subs = get_safe_substitutes(26000030)
    assert 26000084 in ice_spirit_subs  # Electro Spirit
    assert 26000031 in ice_spirit_subs  # Fire Spirit
    assert 28000016 in ice_spirit_subs  # Heal Spirit

    assert CardRole.SMALL_SPELL in get_card_metadata(28000011).roles
    assert CardRole.BIG_SPELL in get_card_metadata(28000000).roles


def test_deck_average_elixir_skips_mirror_none() -> None:
    # 7 cards totaling 21 elixir + Mirror (None) => 21 / 7 = 3.0
    ids = [28000006, 26000000, 26000000, 26000000, 26000000, 26000000, 26000000, 26000000]
    assert deck_average_elixir(ids) == pytest.approx(3.0)
    assert deck_average_elixir([99999999]) == pytest.approx(3.5)


def test_classify_deck_archetype_matches_all_seed_decks() -> None:
    seed_decks = load_seed_meta_decks()
    seen_archetypes: set[DeckArchetype] = set()
    for deck in seed_decks:
        classified = classify_deck_archetype(deck.card_ids)
        assert classified is deck.archetype, f"{deck.deck_id}: {classified} != {deck.archetype}"
        seen_archetypes.add(classified)
    assert seen_archetypes == set(DeckArchetype)

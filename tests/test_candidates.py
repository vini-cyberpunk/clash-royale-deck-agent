"""Offline unit tests for controlled role-equivalent 1-card variant generation."""

from __future__ import annotations

from typing import Any

from cr_agent.models import PlayerProfile
from cr_agent.optimizer import expand_corpus_with_safe_variants, generate_safe_one_card_variants
from cr_agent.scoring import DEFAULT_TOWER_TROOP_ID, MetaDeck, check_deck_feasibility


def _make_profile(card_levels: dict[int, int]) -> PlayerProfile:
    # Map norm level -> API level assuming all test cards have known rarities.
    rarity_info: dict[int, tuple[str, int, int]] = {
        26000021: ("rare", 14, 2),  # Hog Rider
        26000014: ("rare", 14, 2),  # Musketeer
        26000001: ("common", 16, 0),  # Archers (air defense substitute for Musketeer)
        26000040: ("rare", 14, 2),  # Dart Goblin
        27000000: ("common", 16, 0),  # Cannon
        27000006: ("common", 16, 0),  # Tesla
        26000038: ("rare", 14, 2),  # Ice Golem
        26000030: ("common", 16, 0),  # Ice Spirit
        26000084: ("common", 16, 0),  # Electro Spirit
        26000010: ("common", 16, 0),  # Skeletons
        28000000: ("rare", 14, 2),  # Fireball
        28000009: ("epic", 11, 5),  # Poison
        28000011: ("legendary", 8, 8),  # The Log
        28000015: ("epic", 11, 5),  # Barbarian Barrel
    }
    cards: list[dict[str, Any]] = []
    for cid, norm_level in card_levels.items():
        rarity, max_lvl, offset = rarity_info[cid]
        cards.append(
            {
                "id": cid,
                "name": f"C{cid}",
                "level": norm_level - offset,
                "maxLevel": max_lvl,
                "rarity": rarity,
            }
        )
    return PlayerProfile.model_validate(
        {
            "tag": "#2PP",
            "name": "SwapTester",
            "expLevel": 60,
            "kingTowerLevel": 16,
            "trophies": 9000,
            "bestTrophies": 9000,
            "wins": 100,
            "losses": 100,
            "battleCount": 200,
            "cards": cards,
            "supportCards": [
                {
                    "id": DEFAULT_TOWER_TROOP_ID,
                    "name": "Tower Princess",
                    "level": 16,
                    "maxLevel": 16,
                    "rarity": "common",
                }
            ],
        }
    )


def test_generate_safe_one_card_variants_respects_deficit_and_feasibility() -> None:
    # Base deck has 2 air defenses (Musketeer + Archers) so swapping Fireball->Poison or
    # Ice Spirit->Electro Spirit passes structural sanity gates.
    base_deck = MetaDeck(
        deck_id="hog_archers",
        name="Hog Archers",
        card_ids=(26000021, 26000014, 26000001, 27000000, 26000030, 26000010, 28000000, 28000011),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=260,
        matches=500,
        required_evo_card_ids=(28000000,),  # Dropped if Fireball swapped out
    )
    profile = _make_profile(
        {
            26000021: 16,
            26000014: 16,
            26000001: 16,
            27000000: 16,
            26000030: 16,
            26000010: 16,
            28000000: 12,  # Fireball severely under-leveled (-4)
            28000009: 16,  # Poison maxed -> legal big_spell swap!
            28000011: 16,
            28000015: 16,  # Barb Barrel maxed, but Log is already 16 -> should NOT swap Log!
        }
    )

    variants = generate_safe_one_card_variants(base_deck, profile, max_deficit=2.0)
    assert len(variants) == 1
    swap = variants[0]
    assert swap.is_substituted is True
    assert swap.substitutions_count == 1
    assert 28000000 not in swap.card_ids
    assert 28000009 in swap.card_ids
    assert swap.required_evo_card_ids == ()
    assert check_deck_feasibility(swap, profile).feasible is True

    expanded = expand_corpus_with_safe_variants([base_deck], profile, max_deficit=2.0)
    assert len(expanded) == 2
    assert expanded[0].deck_id == base_deck.deck_id
    assert expanded[1].deck_id == swap.deck_id

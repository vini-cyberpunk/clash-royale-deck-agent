"""Offline unit tests for the mode-independent overall Upgrade & Evo/Hero Advisor."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from cr_agent.models import BattleLogEntry, CardCatalogResponse, CardRarity, PlayerProfile
from cr_agent.optimizer import compute_upgrade_roadmap, load_seed_meta_decks
from cr_agent.optimizer.advisor import (
    _compute_breakpoints_rescued,
    _compute_overall_card_score,
    _level_readiness_label,
)
from cr_agent.profiler import profile_playstyle
from cr_agent.scoring import MetaDeck

_FIXTURES_DIR = Path(__file__).parent / "fixtures"
_PARQUET_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "meta_decks.parquet"


def _load_parquet_decks() -> list[MetaDeck]:
    df = pd.read_parquet(_PARQUET_PATH)
    return [
        MetaDeck(
            deck_id=str(row["deck_id"]),
            name=str(row["archetype"]),
            card_ids=tuple(int(x) for x in row["card_ids"]),
            tower_troop_id=int(row["tower_troop_id"]),
            wins=int(row["wins"]),
            matches=int(row["matches"]),
            required_evo_card_ids=tuple(int(x) for x in row["required_evo_card_ids"]),
            required_hero_card_ids=tuple(int(x) for x in row["required_hero_card_ids"]),
        )
        for row in df.to_dict(orient="records")
    ]


def _make_uniform_player(level: int = 13, *, trophies: int = 9000) -> PlayerProfile:
    catalog = CardCatalogResponse.model_validate(
        json.loads((_FIXTURES_DIR / "cards.json").read_text(encoding="utf-8"))
    )
    offsets = {
        "common": 0,
        "rare": 2,
        "epic": 5,
        "legendary": 8,
        "champion": 10,
    }
    cards_payload = [
        {
            "id": item.id,
            "name": item.name,
            "level": max(1, level - offsets[item.rarity.value]),
            "maxLevel": item.max_level,
            "rarity": item.rarity.value,
            "elixirCost": item.elixir_cost,
            "evolutionLevel": 0,
            "maxEvolutionLevel": item.max_evolution_level,
        }
        for item in catalog.items
    ]
    support_payload = [
        {
            "id": item.id,
            "name": item.name,
            "level": item.max_level,
            "maxLevel": item.max_level,
            "rarity": item.rarity.value,
        }
        for item in catalog.support_items
    ]
    return PlayerProfile.model_validate(
        {
            "tag": "#2PP",
            "name": "AdvisorTester",
            "expLevel": 60,
            "kingTowerLevel": 16,
            "trophies": trophies,
            "bestTrophies": trophies,
            "wins": 500,
            "losses": 500,
            "battleCount": 1000,
            "cards": cards_payload,
            "supportCards": support_payload,
        }
    )


def test_overall_roadmap_ranks_versatility_and_evos_fast() -> None:
    player = _make_uniform_player(13)
    playstyle = profile_playstyle(player, [])
    seed_decks = load_seed_meta_decks()

    t0 = time.perf_counter()
    roadmap = compute_upgrade_roadmap(seed_decks, player, playstyle, top_n=5)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    assert roadmap.total_meta_decks == len(seed_decks)
    assert len(roadmap.card_upgrades) == 5
    assert len(roadmap.form_unlocks) == 5
    assert set(roadmap.by_rarity.keys()) == set(CardRarity)
    for rarity in CardRarity:
        picks = roadmap.by_rarity[rarity]
        assert picks, f"Expected upgrade picks for rarity {rarity.value}"
        assert all(p.rarity is rarity for p in picks)
        assert all(p.copies_needed_next > 0 and p.gold_next > 0 for p in picks)
        assert all(p.meta_deck_usage_count > 0 for p in picks)
    scores = [u.overall_score for u in roadmap.card_upgrades]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 < s <= 100.0 for s in scores)
    assert roadmap.evo_unlocks
    assert all(f.form == "evo" for f in roadmap.evo_unlocks)
    assert roadmap.hero_unlocks
    assert all(f.form == "hero" for f in roadmap.hero_unlocks)
    assert [f.overall_score for f in roadmap.form_unlocks] == sorted(
        (f.overall_score for f in roadmap.form_unlocks),
        reverse=True,
    )


def test_overall_roadmap_real_fixture_and_parquet_unlocks_decks() -> None:
    meta_decks = _load_parquet_decks()
    player = PlayerProfile.model_validate(
        json.loads((_FIXTURES_DIR / "player.json").read_text(encoding="utf-8"))
    )
    battlelog = [
        BattleLogEntry.model_validate(entry)
        for entry in json.loads((_FIXTURES_DIR / "battlelog.json").read_text(encoding="utf-8"))
    ]
    playstyle = profile_playstyle(player, battlelog)

    roadmap = compute_upgrade_roadmap(meta_decks, player, playstyle, top_n=6)
    assert roadmap.elapsed_seconds < 1.0
    assert roadmap.total_meta_decks == len(meta_decks)
    assert 0 < roadmap.playable_deck_count < roadmap.total_meta_decks
    assert 0 <= roadmap.maxed_deck_count <= roadmap.playable_deck_count
    assert len(roadmap.card_upgrades) == 6
    assert all(u.current_level < u.target_level for u in roadmap.card_upgrades)
    # Most top-5 overall upgrades span >= 5 archetypes; clean corpora can also surface
    # high-volume specialist staples (e.g., Royal Ghost in Bridge Spam/Control/Cycle).
    assert sum(1 for u in roadmap.card_upgrades[:5] if u.archetype_count >= 5) >= 4
    assert all(u.archetype_count >= 3 for u in roadmap.card_upgrades[:5])
    assert roadmap.ready_now_upgrades
    assert all(u.next_step_ready for u in roadmap.ready_now_upgrades)
    assert roadmap.deck_unlock_upgrades
    assert all(
        u.newly_playable_decks > 0 or u.newly_maxed_decks > 0
        for u in roadmap.deck_unlock_upgrades
    )
    # Top deck-unlocker ordering is strictly non-increasing by newly playable/maxed decks.
    unlock_keys = [
        (u.newly_playable_decks, u.newly_maxed_decks) for u in roadmap.deck_unlock_upgrades
    ]
    assert unlock_keys == sorted(unlock_keys, reverse=True)
    # Evo/Hero unlocks cover real meta breadth and stay strictly non-empty.
    assert roadmap.evo_unlocks
    assert roadmap.hero_unlocks
    assert roadmap.evo_unlocks[0].archetype_count >= 6
    for item in [*roadmap.evo_unlocks, *roadmap.hero_unlocks]:
        assert item.reason_label
        assert item.card_current_level > 0
        assert item.meta_deck_usage_count > 0
        assert 0.0 < item.overall_score <= 100.0


def test_overall_roadmap_surfaces_sole_bottleneck_above_unblocked_card() -> None:
    # Construct 3 decks: A..G maxed (Lv16), X at Lv14 (sole bottleneck in all 3 decks),
    # and a separate card Y at Lv14 appearing in 1 deck full of Lv12 cards.
    player = _make_uniform_player(12, trophies=14000)
    base_deck = [
        26000000,  # Knight
        26000010,  # Skeletons
        26000014,  # Musketeer
        26000021,  # Hog Rider
        26000030,  # Ice Spirit
        27000000,  # Cannon
        28000000,  # Fireball
    ]
    bottleneck_id = 28000011  # The Log (Lv14, blocks all 3 otherwise maxed decks)
    buried_id = 28000004  # Goblin Barrel (Lv14, only in a Lv12 deck)
    offsets = {
        CardRarity.COMMON: 0,
        CardRarity.RARE: 2,
        CardRarity.EPIC: 5,
        CardRarity.LEGENDARY: 8,
        CardRarity.CHAMPION: 10,
    }
    updated_cards = []
    for c in player.cards:
        assert c.rarity is not None
        if c.id in base_deck:
            lvl = 16
        elif c.id in (bottleneck_id, buried_id):
            lvl = 14
        else:
            lvl = 12
        updated_cards.append(c.model_copy(update={"level": max(1, lvl - offsets[c.rarity])}))
    player = player.model_copy(update={"cards": updated_cards})
    playstyle = profile_playstyle(player, [])

    decks = [
        MetaDeck(
            deck_id=f"near_ready_{i}",
            name=f"Near Ready {i}",
            card_ids=(*base_deck, bottleneck_id),
            wins=60,
            matches=100,
        )
        for i in range(3)
    ]
    decks.append(
        MetaDeck(
            deck_id="buried_low",
            name="Buried Low",
            card_ids=(
                26000001,
                26000002,
                26000003,
                26000004,
                26000005,
                26000006,
                26000007,
                buried_id,
            ),
            wins=50,
            matches=100,
        )
    )
    rm = compute_upgrade_roadmap(decks, player, playstyle, top_n=5)
    assert rm.playable_deck_count == 0
    assert rm.card_upgrades[0].card_id == bottleneck_id
    assert rm.card_upgrades[0].newly_playable_decks == 3
    assert rm.card_upgrades[0].newly_maxed_decks == 3
    assert rm.deck_unlock_upgrades[0].card_id == bottleneck_id
    buried = next(u for u in rm.by_rarity[CardRarity.EPIC] if u.card_id == buried_id)
    assert rm.card_upgrades[0].deck_unlock_score > buried.deck_unlock_score
    assert all(u.card_id != buried_id for u in rm.deck_unlock_upgrades)


def test_overall_roadmap_excludes_swap_variant_inflation() -> None:
    meta_decks = _load_parquet_decks()
    swaps = [
        meta_decks[0].model_copy(
            update={
                "deck_id": f"{meta_decks[0].deck_id}__swap_{i}",
                "is_substituted": True,
                "substitutions_count": 1,
            }
        )
        for i in range(5)
    ]
    player = PlayerProfile.model_validate(
        json.loads((_FIXTURES_DIR / "player.json").read_text(encoding="utf-8"))
    )
    playstyle = profile_playstyle(player, [])
    rm_base = compute_upgrade_roadmap(meta_decks, player, playstyle, top_n=5)
    rm_swaps = compute_upgrade_roadmap([*meta_decks, *swaps], player, playstyle, top_n=5)
    assert rm_base.total_meta_decks == rm_swaps.total_meta_decks
    assert [(u.card_id, u.overall_score) for u in rm_base.card_upgrades] == [
        (u.card_id, u.overall_score) for u in rm_swaps.card_upgrades
    ]


def test_overall_roadmap_handles_tiny_collection_gracefully() -> None:
    catalog = CardCatalogResponse.model_validate(
        json.loads((_FIXTURES_DIR / "cards.json").read_text(encoding="utf-8"))
    )
    tiny_player = PlayerProfile.model_validate(
        {
            "tag": "#NEWBIE",
            "name": "Newbie",
            "expLevel": 4,
            "kingTowerLevel": 4,
            "trophies": 150,
            "bestTrophies": 150,
            "wins": 5,
            "losses": 2,
            "battleCount": 7,
            "cards": [
                {
                    "id": item.id,
                    "name": item.name,
                    "level": 1,
                    "maxLevel": item.max_level,
                    "rarity": item.rarity.value,
                    "elixirCost": item.elixir_cost,
                    "evolutionLevel": 0,
                    "maxEvolutionLevel": item.max_evolution_level,
                }
                for item in catalog.items[:8]
            ],
            "supportCards": [
                {
                    "id": 159000000,
                    "name": "Tower Princess",
                    "level": 1,
                    "maxLevel": 16,
                    "rarity": "common",
                }
            ],
        }
    )
    rm = compute_upgrade_roadmap(
        load_seed_meta_decks(),
        tiny_player,
        profile_playstyle(tiny_player, []),
        top_n=5,
    )
    assert rm.playable_deck_count == 0
    assert rm.elapsed_seconds < 1.0
    assert all(u.deck_unlock_score == 0.0 for u in rm.card_upgrades)


def test_breakpoints_and_score_helpers() -> None:
    musk_bp = _compute_breakpoints_rescued(26000014, 15, 16)
    assert musk_bp
    assert "Fireball" in musk_bp[0]

    log_bp = _compute_breakpoints_rescued(28000011, 15, 16)
    assert log_bp
    assert "Princess" in log_bp[0]

    barrel_bp = _compute_breakpoints_rescued(28000004, 15, 16)
    assert barrel_bp
    assert "Zap" in barrel_bp[0]

    assert _compute_breakpoints_rescued(26000014, 16, 16) == []
    assert "needs upgrades" in _level_readiness_label(12, 16)
    assert "playable" in _level_readiness_label(15, 16)
    assert "maxed" in _level_readiness_label(16, 16)

    staple, _, _, staple_lbl = _compute_overall_card_score(
        meta_weight=100.0,
        max_meta_weight=100.0,
        unlock_lift=100.0,
        max_unlock_lift=100.0,
        archetype_count=8,
        breakpoint_count=0,
        newly_playable_decks=4,
        copies_short_target=100,
        next_step_ready=False,
    )
    niche, _, _, niche_lbl = _compute_overall_card_score(
        meta_weight=5.0,
        max_meta_weight=100.0,
        unlock_lift=5.0,
        max_unlock_lift=100.0,
        archetype_count=2,
        breakpoint_count=2,
        newly_playable_decks=0,
        copies_short_target=0,
        next_step_ready=True,
    )
    assert staple > niche
    assert staple_lbl == "Top Versatility · Unlocks Decks"
    assert niche_lbl == "Niche / Specialist"

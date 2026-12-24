"""Offline unit tests for the counterfactual Upgrade & Evo/Hero ROI advisor."""

from __future__ import annotations

import json
import time
from pathlib import Path

from cr_agent.models import BattleLogEntry, CardCatalogResponse, PlayerProfile
from cr_agent.optimizer import GameFormat, compute_upgrade_roadmap, load_seed_meta_decks
from cr_agent.profiler import profile_playstyle
from cr_agent.scoring import ScoringMode

_FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_upgrade_roadmap_ranks_positive_card_and_evo_roi_fast() -> None:
    catalog = CardCatalogResponse.model_validate(
        json.loads((_FIXTURES_DIR / "cards.json").read_text(encoding="utf-8"))
    )
    seed_decks = load_seed_meta_decks()

    # Construct a realistic player with all cards at Lv13 (3 below target 16) and 0 Evolutions.
    cards_payload = []
    for item in catalog.items:
        offset = {
            "common": 0,
            "rare": 2,
            "epic": 5,
            "legendary": 8,
            "champion": 10,
        }[item.rarity.value]
        api_lvl = max(1, 13 - offset)
        cards_payload.append(
            {
                "id": item.id,
                "name": item.name,
                "level": api_lvl,
                "maxLevel": item.max_level,
                "rarity": item.rarity.value,
                "elixirCost": item.elixir_cost,
                "evolutionLevel": 0,
                "maxEvolutionLevel": item.max_evolution_level,
            }
        )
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
    player = PlayerProfile.model_validate(
        {
            "tag": "#2PP",
            "name": "AdvisorTester",
            "expLevel": 60,
            "kingTowerLevel": 16,
            "trophies": 9000,
            "bestTrophies": 9000,
            "wins": 500,
            "losses": 500,
            "battleCount": 1000,
            "cards": cards_payload,
            "supportCards": support_payload,
        }
    )
    playstyle = profile_playstyle(player, [])

    t0 = time.perf_counter()
    roadmap = compute_upgrade_roadmap(
        seed_decks,
        player,
        playstyle,
        mode=ScoringMode.GENERAL,
        top_n=5,
        focus_limit=30,
        max_cards_to_test=12,
        max_forms_to_test=12,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0
    assert len(roadmap.card_upgrades) == 5
    assert len(roadmap.form_unlocks) == 5
    assert roadmap.card_upgrades[0].delta_q_set > 0.0
    assert roadmap.form_unlocks[0].delta_q_set > 0.0
    assert roadmap.card_upgrades[0].delta_q_set >= roadmap.card_upgrades[-1].delta_q_set
    assert roadmap.form_unlocks[0].delta_q_set >= roadmap.form_unlocks[-1].delta_q_set


def test_upgrade_roadmap_runs_on_real_fixtures() -> None:
    player = PlayerProfile.model_validate(
        json.loads((_FIXTURES_DIR / "player.json").read_text(encoding="utf-8"))
    )
    battlelog = [
        BattleLogEntry.model_validate(entry)
        for entry in json.loads((_FIXTURES_DIR / "battlelog.json").read_text(encoding="utf-8"))
    ]
    roadmap = compute_upgrade_roadmap(
        load_seed_meta_decks(),
        player,
        profile_playstyle(player, battlelog),
        mode=ScoringMode.GENERAL,
        top_n=5,
        focus_limit=30,
        max_cards_to_test=10,
        max_forms_to_test=10,
    )
    assert roadmap.baseline_q_set > 0.0
    assert roadmap.elapsed_seconds < 3.0
    assert all(u.current_level < u.target_level for u in roadmap.card_upgrades)


def test_upgrade_roadmap_supports_ladder_and_seasonal_arena() -> None:
    player = PlayerProfile.model_validate(
        json.loads((_FIXTURES_DIR / "player.json").read_text(encoding="utf-8"))
    )
    battlelog = [
        BattleLogEntry.model_validate(entry)
        for entry in json.loads((_FIXTURES_DIR / "battlelog.json").read_text(encoding="utf-8"))
    ]
    playstyle = profile_playstyle(player, battlelog)
    seed_decks = load_seed_meta_decks()

    ladder_roi = compute_upgrade_roadmap(
        seed_decks,
        player,
        playstyle,
        mode=ScoringMode.GENERAL,
        game_format=GameFormat.LADDER,
        top_n=3,
        focus_limit=24,
        max_cards_to_test=8,
        max_forms_to_test=8,
    )
    assert ladder_roi.baseline_q_set > 0.0
    assert all(u.delta_q_set > 0.0 for u in ladder_roi.card_upgrades)
    assert all(f.delta_q_set > 0.0 for f in ladder_roi.form_unlocks)

    seasonal_roi = compute_upgrade_roadmap(
        seed_decks,
        player,
        playstyle,
        mode=ScoringMode.GENERAL,
        game_format=GameFormat.SEASONAL_ARENA,
        top_n=3,
        focus_limit=24,
        max_cards_to_test=8,
        max_forms_to_test=8,
    )
    assert seasonal_roi.baseline_q_set > 0.0
    assert all(u.delta_q_set > 0.0 for u in seasonal_roi.card_upgrades)
    assert all(f.delta_q_set > 0.0 for f in seasonal_roi.form_unlocks)

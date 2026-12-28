"""Offline unit tests for the counterfactual Upgrade & Evo/Hero ROI advisor."""

from __future__ import annotations

import json
import time
from pathlib import Path

from cr_agent.models import BattleLogEntry, CardCatalogResponse, CardRarity, PlayerProfile
from cr_agent.optimizer import GameFormat, compute_upgrade_roadmap, load_seed_meta_decks
from cr_agent.optimizer.advisor import (
    CardUpgradeROI,
    _card_roi_sort_key,
    _compute_breakpoints_rescued,
)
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
    assert elapsed < 4.0
    assert len(roadmap.card_upgrades) == 5
    assert len(roadmap.form_unlocks) == 5
    assert set(roadmap.by_rarity.keys()) == set(CardRarity)
    for rarity in CardRarity:
        picks = roadmap.by_rarity[rarity]
        assert picks, f"Expected upgrade picks for rarity {rarity.value}"
        assert all(p.rarity is rarity for p in picks)
        assert all(p.copies_needed_next > 0 and p.gold_next > 0 for p in picks)
        assert all(p.meta_deck_usage_count >= 0 for p in picks)
    assert roadmap.card_upgrades[0].delta_q_set > 0.0
    assert roadmap.form_unlocks[0].delta_q_set > 0.0
    assert roadmap.card_upgrades[0].delta_q_set >= roadmap.card_upgrades[-1].delta_q_set
    assert roadmap.form_unlocks[0].delta_q_set >= roadmap.form_unlocks[-1].delta_q_set
    assert all(f.form == "evo" for f in roadmap.evo_unlocks)
    assert all(f.form == "hero" for f in roadmap.hero_unlocks)
    assert roadmap.evo_unlocks, "Expected Evolution unlock picks for 0-Evo player"
    assert roadmap.hero_unlocks, "Expected Hero unlock picks for 0-Hero player"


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
    assert roadmap.elapsed_seconds < 4.0
    assert all(u.current_level < u.target_level for u in roadmap.card_upgrades)
    assert set(roadmap.by_rarity.keys()) == set(CardRarity)
    for rarity in CardRarity:
        assert roadmap.by_rarity[rarity], f"Missing real-fixture picks for {rarity.value}"
        for pick in roadmap.by_rarity[rarity]:
            assert pick.rarity is rarity
            assert pick.gold_next > 0
            assert pick.copies_short_next == max(0, pick.copies_needed_next - pick.owned_copies)
    assert all(f.form == "evo" for f in roadmap.evo_unlocks)
    assert all(f.form == "hero" for f in roadmap.hero_unlocks)


def test_breakpoints_rescued_and_versatility_tie_breaking() -> None:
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

    niche = CardUpgradeROI(
        card_id=10,
        card_name="Niche",
        rarity=CardRarity.COMMON,
        current_level=15,
        target_level=16,
        delta_q_set=0.0,
        new_q_set=80.0,
        meta_deck_usage_count=1,
    )
    staple = CardUpgradeROI(
        card_id=20,
        card_name="Staple",
        rarity=CardRarity.COMMON,
        current_level=15,
        target_level=16,
        delta_q_set=0.0,
        new_q_set=80.0,
        meta_deck_usage_count=120,
    )
    rescuer = CardUpgradeROI(
        card_id=30,
        card_name="Rescuer",
        rarity=CardRarity.RARE,
        current_level=15,
        target_level=16,
        delta_q_set=0.0,
        new_q_set=80.0,
        breakpoints_rescued=["Musketeer Lv15 dies to Lv16 Fireball"],
        meta_deck_usage_count=10,
    )
    ranked = sorted([niche, staple, rescuer], key=_card_roi_sort_key, reverse=True)
    assert [r.card_name for r in ranked] == ["Rescuer", "Staple", "Niche"]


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


def test_real_maxed_fixture_and_parquet_returns_non_empty_evos_heroes_and_personalization() -> None:
    import pandas as pd

    from cr_agent.scoring import MetaDeck

    parquet_path = Path(__file__).resolve().parents[1] / "artifacts" / "meta_decks.parquet"
    df = pd.read_parquet(parquet_path)
    meta_decks = [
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
    player = PlayerProfile.model_validate(
        json.loads((_FIXTURES_DIR / "player.json").read_text(encoding="utf-8"))
    )
    battlelog = [
        BattleLogEntry.model_validate(entry)
        for entry in json.loads((_FIXTURES_DIR / "battlelog.json").read_text(encoding="utf-8"))
    ]
    playstyle = profile_playstyle(player, battlelog)

    rm_meta = compute_upgrade_roadmap(
        meta_decks,
        player,
        playstyle,
        mode=ScoringMode.HIGH_LADDER,
        personalization_strength=0.0,
    )
    rm_pers = compute_upgrade_roadmap(
        meta_decks,
        player,
        playstyle,
        mode=ScoringMode.HIGH_LADDER,
        personalization_strength=1.0,
    )

    assert rm_meta.evo_unlocks, "Expected non-empty Evolution picks on maxed fixture"
    assert rm_meta.hero_unlocks, "Expected non-empty Hero picks on maxed fixture"
    assert rm_meta.elapsed_seconds < 4.0
    for item in [*rm_meta.evo_unlocks, *rm_meta.hero_unlocks]:
        assert item.reason_label
        assert item.card_current_level > 0
        assert item.meta_deck_usage_count > 0
    assert rm_meta.baseline_q_set != rm_pers.baseline_q_set


def test_form_meta_expansion_label_reflects_readiness() -> None:
    from cr_agent.optimizer.advisor import _form_meta_expansion_label

    assert "needs upgrades" in _form_meta_expansion_label(10, 12, 16)
    assert "playable" in _form_meta_expansion_label(10, 15, 16)
    assert "maxed" in _form_meta_expansion_label(10, 16, 16)


def test_roadmap_respects_min_card_level_seasonal_boost() -> None:
    import pandas as pd

    from cr_agent.scoring import MetaDeck

    parquet_path = Path(__file__).resolve().parents[1] / "artifacts" / "meta_decks.parquet"
    df = pd.read_parquet(parquet_path)
    meta_decks = [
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
    player = PlayerProfile.model_validate(
        json.loads((_FIXTURES_DIR / "player.json").read_text(encoding="utf-8"))
    )
    playstyle = profile_playstyle(player, [])
    rm_real = compute_upgrade_roadmap(
        meta_decks,
        player,
        playstyle,
        mode=ScoringMode.HIGH_LADDER,
        game_format=GameFormat.SEASONAL_ARENA,
        num_decks=1,
    )
    rm_boosted = compute_upgrade_roadmap(
        meta_decks,
        player,
        playstyle,
        mode=ScoringMode.HIGH_LADDER,
        game_format=GameFormat.SEASONAL_ARENA,
        num_decks=1,
        min_card_level=15,
    )
    assert rm_boosted.baseline_q_set > rm_real.baseline_q_set


def test_roadmap_reports_full_cost_efficiency_and_excludes_swap_inflation() -> None:
    import pandas as pd

    from cr_agent.scoring import MetaDeck

    parquet_path = Path(__file__).resolve().parents[1] / "artifacts" / "meta_decks.parquet"
    df = pd.read_parquet(parquet_path)
    meta_decks = [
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
    rm_base = compute_upgrade_roadmap(
        meta_decks,
        player,
        playstyle,
        mode=ScoringMode.GENERAL,
        game_format=GameFormat.CLAN_WAR,
        min_owned_card_level=14,
    )
    rm_with_swaps = compute_upgrade_roadmap(
        [*meta_decks, *swaps],
        player,
        playstyle,
        mode=ScoringMode.GENERAL,
        game_format=GameFormat.CLAN_WAR,
        min_owned_card_level=14,
    )
    assert rm_base.card_upgrades
    for u in rm_base.card_upgrades:
        assert u.gold_target >= u.gold_next
        if u.delta_q_set > 0.0 and u.gold_target > 0:
            assert u.delta_q_per_100k_gold > 0.0
        assert u.next_step_ready == (u.copies_needed_next > 0 and u.copies_short_next == 0)

    # Synthetic substituted variants must not inflate real meta_deck_usage_count.
    base_usage = {u.card_id: u.meta_deck_usage_count for u in rm_base.card_upgrades}
    for u in rm_with_swaps.card_upgrades:
        if u.card_id in base_usage:
            assert u.meta_deck_usage_count == base_usage[u.card_id]


def test_f2p_long_term_ranks_evergreen_staples_above_niche_cards() -> None:
    import pandas as pd

    from cr_agent.scoring import MetaDeck

    parquet_path = Path(__file__).resolve().parents[1] / "artifacts" / "meta_decks.parquet"
    df = pd.read_parquet(parquet_path)
    meta_decks = [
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
    player = PlayerProfile.model_validate(
        json.loads((_FIXTURES_DIR / "player.json").read_text(encoding="utf-8"))
    )
    playstyle = profile_playstyle(player, [])
    rm = compute_upgrade_roadmap(
        meta_decks,
        player,
        playstyle,
        mode=ScoringMode.GENERAL,
        game_format=GameFormat.CLAN_WAR,
    )
    assert rm.f2p_long_term
    scores = [u.f2p_value_score for u in rm.f2p_long_term]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 < u.f2p_value_score <= 100.0 for u in rm.f2p_long_term)
    assert all(1 <= u.archetype_count <= 8 for u in rm.f2p_long_term)
    assert all(u.f2p_tier_label for u in rm.f2p_long_term)
    # Top F2P pick must be genuinely versatile across multiple archetypes.
    assert rm.f2p_long_term[0].archetype_count >= 5


def test_roadmap_baseline_matches_decks_tab_solver() -> None:
    import pandas as pd

    from cr_agent.optimizer.solver import OptimizerConfig, optimize_deck_sets
    from cr_agent.scoring import MetaDeck

    parquet_path = Path(__file__).resolve().parents[1] / "artifacts" / "meta_decks.parquet"
    df = pd.read_parquet(parquet_path)
    meta_decks = [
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
    player = PlayerProfile.model_validate(
        json.loads((_FIXTURES_DIR / "player.json").read_text(encoding="utf-8"))
    )
    playstyle = profile_playstyle(player, [])

    decks_res = optimize_deck_sets(
        meta_decks,
        player,
        playstyle,
        config=OptimizerConfig(
            game_format=GameFormat.CLAN_WAR,
            num_decks=4,
            mode=ScoringMode.BALANCED,
        ),
    )
    rm = compute_upgrade_roadmap(
        meta_decks,
        player,
        playstyle,
        mode=ScoringMode.BALANCED,
        game_format=GameFormat.CLAN_WAR,
        num_decks=4,
    )
    assert decks_res.solutions
    assert abs(rm.baseline_q_set - decks_res.solutions[0].set_score.total_score) < 1e-2


def test_f2p_value_score_weights_match_volume_and_scales_breakpoints() -> None:
    from cr_agent.optimizer.advisor import _compute_f2p_value_score

    staple_score, staple_label = _compute_f2p_value_score(
        usage=5000,
        max_usage=5000,
        archetype_count=8,
        breakpoint_count=0,
        owned_copies=0,
        copies_short_target=100,
        next_step_ready=False,
        gold_target=210_000,
    )
    niche_bp_score, niche_label = _compute_f2p_value_score(
        usage=250,
        max_usage=5000,
        archetype_count=6,
        breakpoint_count=2,
        owned_copies=100,
        copies_short_target=0,
        next_step_ready=False,
        gold_target=210_000,
    )
    assert staple_score > niche_bp_score
    assert staple_label == "Evergreen · Top Value"
    assert niche_label == "Niche / Deck-Specific"


def test_roadmap_never_credits_phantom_boost_without_affected_decks() -> None:
    import pandas as pd
    import pytest

    from cr_agent.optimizer.solver import OptimizerConfig, optimize_deck_sets
    from cr_agent.scoring import MetaDeck
    from cr_agent.scoring.evaluator import WAR_BALANCED_PRESET

    parquet_path = Path(__file__).resolve().parents[1] / "artifacts" / "meta_decks.parquet"
    df = pd.read_parquet(parquet_path)
    meta_decks = [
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
    player = PlayerProfile.model_validate(
        json.loads((_FIXTURES_DIR / "player.json").read_text(encoding="utf-8"))
    )
    playstyle = profile_playstyle(player, [])
    decks_res = optimize_deck_sets(
        meta_decks,
        player,
        playstyle,
        config=OptimizerConfig(
            game_format=GameFormat.CLAN_WAR,
            num_decks=4,
            mode=WAR_BALANCED_PRESET,
        ),
    )
    pinned = decks_res.solutions[0]
    rm = compute_upgrade_roadmap(
        meta_decks,
        player,
        playstyle,
        mode=WAR_BALANCED_PRESET,
        game_format=GameFormat.CLAN_WAR,
        num_decks=4,
        baseline_solution=pinned,
    )
    assert rm.baseline_q_set == pytest.approx(pinned.set_score.total_score, abs=1e-3)
    for item in (
        *rm.card_upgrades,
        *(x for xs in rm.by_rarity.values() for x in xs),
        *rm.evo_unlocks,
        *rm.hero_unlocks,
    ):
        if item.delta_q_set > 0.0:
            assert item.affected_decks, f"Phantom positive delta for {item.card_name}"

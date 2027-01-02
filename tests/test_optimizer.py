"""Offline unit and integration tests for the OR-Tools CP-SAT 4-deck optimizer."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import pytest

from cr_agent.domain import DeckArchetype
from cr_agent.models import BattleLogEntry, CardCatalogResponse, PlayerProfile
from cr_agent.optimizer import (
    GameFormat,
    OptimizerConfig,
    build_deck_copy_url,
    load_seed_meta_decks,
    optimize_deck_sets,
    order_deck_slots,
    solve_from_breakdowns,
)
from cr_agent.profiler import profile_playstyle
from cr_agent.scoring import DeckScoreBreakdown, ScoringMode, score_deck_set

_FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _synthetic_breakdown(
    deck_id: str,
    card_ids: tuple[int, ...],
    archetype: DeckArchetype,
    score: float,
) -> DeckScoreBreakdown:
    return DeckScoreBreakdown(
        deck_id=deck_id,
        name=deck_id,
        archetype=archetype,
        card_ids=card_ids,
        tower_troop_id=159000000,
        avg_elixir=3.5,
        meta_score=score / 100.0,
        level_score=score / 100.0,
        evo_tower_score=score / 100.0,
        affinity_score=score / 100.0,
        synergy_score=1.0,
        total_score=score,
        smoothed_win_rate=0.5,
        weighted_deficit=0.0,
    )


def test_anti_greedy_global_optimum() -> None:
    """CP-SAT must beat greedy when grabbing the top deck forces a weak Deck 4."""
    # Disjoint globally optimal 4-deck set (32 unique cards, 4 distinct archetypes, all score 80):
    #   opt_1: 1..8, opt_2: 9..16, opt_3: 17..24, opt_4: 25..32
    # Trap greedy deck:
    #   trap_top: overlaps card 1, 9, 17, 25 across ALL 4 optimal decks, score 86!
    # Greedy picks trap_top (86), blocking opt_1..opt_4, leaving only weak_1..weak_3 (score 30)!
    candidates = [
        _synthetic_breakdown(
            "trap_top",
            (1, 9, 17, 25, 101, 102, 103, 104),
            DeckArchetype.CYCLE,
            86.0,
        ),
        _synthetic_breakdown("opt_1", tuple(range(1, 9)), DeckArchetype.CYCLE, 80.0),
        _synthetic_breakdown("opt_2", tuple(range(9, 17)), DeckArchetype.BEATDOWN, 80.0),
        _synthetic_breakdown("opt_3", tuple(range(17, 25)), DeckArchetype.BAIT, 80.0),
        _synthetic_breakdown("opt_4", tuple(range(25, 33)), DeckArchetype.SIEGE, 80.0),
        _synthetic_breakdown("weak_1", tuple(range(201, 209)), DeckArchetype.BEATDOWN, 30.0),
        _synthetic_breakdown("weak_2", tuple(range(209, 217)), DeckArchetype.BAIT, 30.0),
        _synthetic_breakdown("weak_3", tuple(range(217, 225)), DeckArchetype.SIEGE, 30.0),
    ]

    # Simulate naive greedy selection sorted by descending Q(d | P).
    greedy_chosen: list[DeckScoreBreakdown] = []
    used: set[int] = set()
    for deck in sorted(candidates, key=lambda b: b.total_score, reverse=True):
        if len(greedy_chosen) == 4:
            break
        if not (used & set(deck.card_ids)):
            greedy_chosen.append(deck)
            used.update(deck.card_ids)
    assert [d.deck_id for d in greedy_chosen] == ["trap_top", "weak_1", "weak_2", "weak_3"]
    greedy_score = score_deck_set(greedy_chosen).total_score

    solutions, status = solve_from_breakdowns(candidates, OptimizerConfig(max_per_archetype=1))
    assert status == "OPTIMAL"
    assert len(solutions) == 1
    best = solutions[0]
    assert {d.deck_id for d in best.decks} == {"opt_1", "opt_2", "opt_3", "opt_4"}
    assert best.unique_card_count == 32
    assert best.set_score.total_score > greedy_score
    assert best.set_score.total_score == pytest.approx(82.0)


def test_seed_corpus_validity_against_card_catalog() -> None:
    catalog = CardCatalogResponse.model_validate(
        json.loads((_FIXTURES_DIR / "cards.json").read_text(encoding="utf-8"))
    )
    cards_by_id = {item.id: item for item in catalog.items}
    support_ids = {item.id for item in catalog.support_items}

    seed_decks = load_seed_meta_decks()
    assert 24 <= len(seed_decks) <= 40
    for deck in seed_decks:
        assert len(deck.card_ids) == 8
        assert len(set(deck.card_ids)) == 8
        assert deck.tower_troop_id in support_ids
        for cid in deck.card_ids:
            assert cid in cards_by_id
        for cid in deck.required_evo_card_ids:
            assert cid in deck.card_ids
            assert cards_by_id[cid].supports_evolution, f"{deck.deck_id}: {cid} has no Evo"
        for cid in deck.required_hero_card_ids:
            assert cid in deck.card_ids
            assert cards_by_id[cid].supports_hero, f"{deck.deck_id}: {cid} has no Hero"


def test_build_deck_copy_url_format_and_validation() -> None:
    ids = [26000021, 26000014, 27000000, 26000038, 26000030, 26000010, 28000000, 28000011]
    url = build_deck_copy_url(ids, 159000000)
    assert url == (
        "https://link.clashroyale.com/en?clashroyale://copyDeck"
        "?deck=26000021;26000014;27000000;26000038;26000030;26000010;28000000;28000011"
        "&l=Royals&tt=159000000"
    )
    no_tt = build_deck_copy_url(ids)
    assert "&tt=" not in no_tt

    with pytest.raises(ValueError, match="8 unique card IDs"):
        build_deck_copy_url(ids[:7])
    with pytest.raises(ValueError, match="8 unique card IDs"):
        build_deck_copy_url([*ids[:7], ids[0]])


def test_order_deck_slots_places_evo_hero_wild_layout() -> None:
    ids = [10, 20, 30, 40, 50, 60, 70, 80]

    # 2 Evos + 1 Hero -> (Slot 1 = Evo1, Slot 2 = Hero1, Slot 3 = Evo2)
    ordered_2e_1h = order_deck_slots(ids, active_evolutions=[70, 30], active_heroes=[80])
    assert ordered_2e_1h[:3] == (70, 80, 30)
    assert ordered_2e_1h[3:] == (10, 20, 40, 50, 60)

    # 2 Evos + 0 Heroes -> (Slot 1 = Evo1, Slot 2 = filler, Slot 3 = Evo2)
    ordered_2e_0h = order_deck_slots(ids, active_evolutions=[70, 30])
    assert ordered_2e_0h[0] == 70
    assert ordered_2e_0h[1] == 10
    assert ordered_2e_0h[2] == 30
    assert set(ordered_2e_0h) == set(ids)

    # 1 Evo + 1 Hero -> (Slot 1 = Evo1, Slot 2 = Hero1, Slot 3 = remaining)
    ordered_1e_1h = order_deck_slots(ids, active_evolutions=[60], active_heroes=[80])
    assert ordered_1e_1h[:2] == (60, 80)
    assert set(ordered_1e_1h) == set(ids)

    # 0 Evos + 1 Hero -> (Slot 1 = filler, Slot 2 = Hero1)
    ordered_0e_1h = order_deck_slots(ids, active_heroes=[80])
    assert ordered_0e_1h[0] == 10
    assert ordered_0e_1h[1] == 80
    assert set(ordered_0e_1h) == set(ids)

    # 1 Evo + 0 Heroes + 1 Champion -> Champion fills Slot 2
    ordered_champ = order_deck_slots(ids, active_evolutions=[50], champion_ids=[70])
    assert ordered_champ[:2] == (50, 70)
    assert set(ordered_champ) == set(ids)

    # 1 Evo + 1 Hero + 1 Champion -> (Slot 1 = Evo1, Slot 2 = Hero1, Slot 3 = Champion Wild)
    ordered_all_three = order_deck_slots(
        ids,
        active_evolutions=[50],
        active_heroes=[60],
        champion_ids=[70],
    )
    assert ordered_all_three[:3] == (50, 60, 70)
    assert set(ordered_all_three) == set(ids)

    # 0 Evos + 0 Heroes + 0 Champions -> original order preserved
    assert order_deck_slots(ids) == tuple(ids)

    # Dual Evo+Hero card placed once in Slot 1, second Hero in Slot 2
    ordered_overlap = order_deck_slots(ids, active_evolutions=[50], active_heroes=[50, 70])
    assert ordered_overlap[:2] == (50, 70)
    assert len(set(ordered_overlap)) == 8

    url = build_deck_copy_url(ids, 159000000, active_evolutions=[70, 30], active_heroes=[80])
    assert "?deck=70;80;30;10;20;40;50;60&l=Royals&tt=159000000" in url


def test_end_to_end_real_fixtures_and_constraints() -> None:
    player = PlayerProfile.model_validate(
        json.loads((_FIXTURES_DIR / "player.json").read_text(encoding="utf-8"))
    )
    battlelog = [
        BattleLogEntry.model_validate(entry)
        for entry in json.loads((_FIXTURES_DIR / "battlelog.json").read_text(encoding="utf-8"))
    ]
    seed_decks = load_seed_meta_decks()

    playstyle = profile_playstyle(player, battlelog)
    assert playstyle.target_level == 16.0
    # Real fixture contains only Crazy_Arena_Legendary (eventDeck + modifiers), boatBattle, and 2v2;
    # strict competitive filtering excludes all of them and triggers neutral fallback.
    assert playstyle.matches_analyzed == 0
    assert playstyle.is_neutral_fallback is True

    # Top-3 distinct 4-deck sets
    result = optimize_deck_sets(
        seed_decks,
        player,
        playstyle,
        config=OptimizerConfig(top_k=3, max_per_archetype=2, mode=ScoringMode.BALANCED),
    )
    assert result.status == "OPTIMAL"
    assert result.feasible_count == len(seed_decks)
    assert len(result.solutions) == 3

    seen_sets: set[frozenset[str]] = set()
    prev_score = float("inf")
    for sol in result.solutions:
        assert len(sol.decks) == 4
        assert sol.unique_card_count == 32
        all_cards = [cid for deck in sol.decks for cid in deck.card_ids]
        assert len(set(all_cards)) == 32
        rank_score = (
            sol.objective_score
            if sol.objective_score is not None
            else sol.set_score.total_score
        )
        assert rank_score <= prev_score + 1e-6
        prev_score = rank_score
        key = frozenset(deck.deck_id for deck in sol.decks)
        assert key not in seen_sets
        seen_sets.add(key)
        assert set(sol.copy_urls.keys()) == key
        for url in sol.copy_urls.values():
            assert url.startswith("https://link.clashroyale.com/en?clashroyale://copyDeck?deck=")

    # Constraints: must_include, excluded_cards, excluded_archetypes, max_per_archetype=1
    constrained = optimize_deck_sets(
        seed_decks,
        player,
        playstyle,
        config=OptimizerConfig(
            max_per_archetype=1,
            must_include_cards=frozenset({26000021}),  # Hog Rider
            excluded_cards=frozenset({26000009}),  # Golem
            excluded_archetypes=frozenset({DeckArchetype.SIEGE}),
            mode=ScoringMode.LEVEL_CAPPED,
        ),
    )
    assert constrained.status == "OPTIMAL"
    chosen = constrained.solutions[0].decks
    chosen_cards = {cid for d in chosen for cid in d.card_ids}
    assert len(chosen_cards) == 32
    assert 26000021 in chosen_cards
    assert 26000009 not in chosen_cards
    assert DeckArchetype.SIEGE not in {d.archetype for d in chosen}
    assert len({d.archetype for d in chosen}) == 4

    # Infeasible must_include returns empty solutions cleanly
    infeasible = optimize_deck_sets(
        seed_decks,
        player,
        playstyle,
        config=OptimizerConfig(must_include_cards=frozenset({99999999})),
    )
    assert infeasible.status == "INFEASIBLE"
    assert infeasible.solutions == ()


def test_large_candidate_pool_prunes_and_solves_fast() -> None:
    rng = random.Random(21)
    archetypes = list(DeckArchetype)
    candidates: list[DeckScoreBreakdown] = []
    # Guarantee at least one disjoint 4-archetype set across 1,600 overlapping candidates.
    for i in range(4):
        candidates.append(
            _synthetic_breakdown(
                f"anchor_{i}",
                tuple(range(1000 + i * 8, 1000 + (i + 1) * 8)),
                archetypes[i],
                95.0 - i,
            )
        )
    for i in range(1596):
        card_ids = tuple(sorted(rng.sample(range(1, 125), 8)))
        candidates.append(
            _synthetic_breakdown(
                f"pool_{i}",
                card_ids,
                archetypes[i % len(archetypes)],
                rng.uniform(40.0, 90.0),
            )
        )

    t0 = time.perf_counter()
    solutions, status = solve_from_breakdowns(
        candidates,
        OptimizerConfig(max_candidates=300, max_per_archetype=2),
    )
    elapsed = time.perf_counter() - t0
    assert status in ("OPTIMAL", "FEASIBLE")
    assert len(solutions) == 1
    assert solutions[0].unique_card_count == 32
    assert elapsed < 5.0


def test_multi_format_ladder_seasonal_arena2_and_war() -> None:
    player = PlayerProfile.model_validate(
        json.loads((_FIXTURES_DIR / "player.json").read_text(encoding="utf-8"))
    )
    battlelog = [
        BattleLogEntry.model_validate(entry)
        for entry in json.loads((_FIXTURES_DIR / "battlelog.json").read_text(encoding="utf-8"))
    ]
    seed_decks = load_seed_meta_decks()
    playstyle = profile_playstyle(player, battlelog)

    # 1. Ladder (1 deck, Top-3 distinct options, no cross-deck dilution).
    ladder = optimize_deck_sets(
        seed_decks,
        player,
        playstyle,
        config=OptimizerConfig(game_format=GameFormat.LADDER, top_k=3, mode=ScoringMode.GENERAL),
    )
    assert ladder.status == "OPTIMAL"
    assert len(ladder.solutions) == 3
    seen_ladder_ids: set[str] = set()
    prev_q = 101.0
    for sol in ladder.solutions:
        assert len(sol.decks) == 1
        assert sol.unique_card_count == 8
        assert sol.set_score.archetype_diversity == pytest.approx(1.0)
        assert sol.set_score.total_score == pytest.approx(sol.decks[0].total_score)
        assert sol.set_score.total_score <= prev_q + 1e-6
        prev_q = sol.set_score.total_score
        deck = sol.decks[0]
        assert deck.deck_id not in seen_ladder_ids
        seen_ladder_ids.add(deck.deck_id)
        # Verify copy URL uses 2026 3-slot ordering (Slot 1 Evo, Slot 2 Hero/Champ, Slot 3 Wild).
        expected_slots = order_deck_slots(
            deck.card_ids,
            active_evolutions=deck.active_evolutions,
            active_heroes=deck.active_heroes,
        )
        assert f"?deck={';'.join(str(cid) for cid in expected_slots)}&" in sol.copy_urls[
            deck.deck_id
        ]

    # Ladder #1 deck Q >= War #1 deck Q (no disjointness dilution).
    war = optimize_deck_sets(
        seed_decks,
        player,
        playstyle,
        config=OptimizerConfig(game_format=GameFormat.CLAN_WAR, top_k=1, mode=ScoringMode.GENERAL),
    )
    assert war.status == "OPTIMAL"
    assert war.solutions[0].unique_card_count == 32
    assert len(war.solutions[0].decks) == 4
    assert ladder.solutions[0].decks[0].total_score >= max(
        d.total_score for d in war.solutions[0].decks
    ) - 1e-6

    # 2. Seasonal Arena (2 decks, 16 unique disjoint cards).
    seasonal = optimize_deck_sets(
        seed_decks,
        player,
        playstyle,
        config=OptimizerConfig(
            game_format=GameFormat.SEASONAL_ARENA,
            top_k=2,
            mode=ScoringMode.GENERAL,
        ),
    )
    assert seasonal.status == "OPTIMAL"
    assert len(seasonal.solutions) == 2
    for sol in seasonal.solutions:
        assert len(sol.decks) == 2
        assert sol.unique_card_count == 16
        all_cards = [cid for d in sol.decks for cid in d.card_ids]
        assert len(set(all_cards)) == 16

    # 3. Arena-2-only mode: exclude player's Arena 1 (current_deck) cards -> zero overlap.
    arena1_cards = frozenset(c.id for c in player.current_deck)
    assert len(arena1_cards) == 8
    arena2 = optimize_deck_sets(
        seed_decks,
        player,
        playstyle,
        config=OptimizerConfig(
            game_format=GameFormat.SEASONAL_ARENA,
            num_decks=1,
            excluded_cards=arena1_cards,
            top_k=3,
            mode=ScoringMode.GENERAL,
        ),
    )
    assert arena2.status == "OPTIMAL"
    assert arena2.solutions
    for sol in arena2.solutions:
        assert len(sol.decks) == 1
        assert sol.unique_card_count == 8
        assert not (set(sol.decks[0].card_ids) & arena1_cards)


def test_humanize_deck_name_readable() -> None:
    from cr_agent.optimizer import humanize_deck_name

    pekka_bs = (
        26000004,  # P.E.K.K.A
        26000051,  # Ram Rider
        26000046,  # Bandit
        26000050,  # Royal Ghost
        26000042,  # Electro Wizard
        28000008,  # Zap
        28000009,  # Poison
        26000062,  # Magic Archer
    )
    name_bs = humanize_deck_name(pekka_bs, DeckArchetype.BRIDGE_SPAM, "deck_abc123")
    assert "P.E.K.K.A" in name_bs
    assert "Ram Rider" in name_bs
    assert "Bridge Spam" in name_bs
    assert "abc123" not in name_bs

    giant_gy = (
        26000003,  # Giant
        28000010,  # Graveyard
        26000007,  # Witch
        26000034,  # Bowler
        26000025,  # Guards
        26000052,  # Zappies
        28000001,  # Arrows
        28000017,  # Snowball
    )
    name_gy = humanize_deck_name(giant_gy, "graveyard", "deck_d10c3d")
    assert "Giant" in name_gy
    assert "Graveyard" in name_gy
    assert "d10c3d" not in name_gy


def test_diverse_single_and_multi_deck_top_k_and_slot_boost() -> None:
    # Single-deck Top-3 must pick distinct archetypes rather than 3 Bait clones.
    singles = [
        _synthetic_breakdown("bait_1", tuple(range(1, 9)), DeckArchetype.BAIT, 90.0),
        _synthetic_breakdown("bait_2", tuple(range(2, 10)), DeckArchetype.BAIT, 89.0),
        _synthetic_breakdown("bait_3", tuple(range(3, 11)), DeckArchetype.BAIT, 88.0),
        _synthetic_breakdown("cycle_1", tuple(range(21, 29)), DeckArchetype.CYCLE, 85.0),
        _synthetic_breakdown("bs_1", tuple(range(41, 49)), DeckArchetype.BRIDGE_SPAM, 82.0),
    ]
    sols_1, status_1 = solve_from_breakdowns(
        singles,
        OptimizerConfig(game_format=GameFormat.LADDER, top_k=3),
    )
    assert status_1 == "OPTIMAL"
    assert [s.decks[0].deck_id for s in sols_1] == ["bait_1", "cycle_1", "bs_1"]

    # War Top-2 with abundant disjoint pools must change >= 2 decks (at most 2 shared).
    archs = list(DeckArchetype)
    war_pool = [
        _synthetic_breakdown(
            f"d_{i}",
            tuple(range(i * 10, i * 10 + 8)),
            archs[i % len(archs)],
            90.0 - i,
        )
        for i in range(10)
    ]
    sols_w, status_w = solve_from_breakdowns(
        war_pool,
        OptimizerConfig(game_format=GameFormat.CLAN_WAR, top_k=2, diverse_alternatives=True),
    )
    assert status_w == "OPTIMAL"
    assert len(sols_w) == 2
    shared = {d.deck_id for d in sols_w[0].decks} & {d.deck_id for d in sols_w[1].decks}
    assert len(shared) <= 2

    # Seasonal Arena slot_min_card_levels=(None, 15): Arena 1 uses real levels,
    # Arena 2 gets boosted to Min Lv 15, and the two decks remain 16-card disjoint.
    player = PlayerProfile.model_validate(
        json.loads((_FIXTURES_DIR / "player.json").read_text(encoding="utf-8"))
    )
    playstyle = profile_playstyle(player, [])
    seed_decks = load_seed_meta_decks()
    seasonal_split = optimize_deck_sets(
        seed_decks,
        player,
        playstyle,
        config=OptimizerConfig(
            game_format=GameFormat.SEASONAL_ARENA,
            num_decks=2,
            slot_min_card_levels=(None, 15),
            top_k=2,
            mode=ScoringMode.HIGH_LADDER,
        ),
    )
    assert seasonal_split.status == "OPTIMAL"
    assert len(seasonal_split.solutions) == 2
    for sol in seasonal_split.solutions:
        assert len(sol.decks) == 2
        assert sol.unique_card_count == 16
        # Arena 2 slot must have no card deficit larger than 1.0 against target Lv16.
        assert all(v <= 1.0 + 1e-6 for v in sol.decks[1].level_deficits.values())


def test_min_owned_card_level_strict_filter() -> None:
    player = PlayerProfile.model_validate(
        json.loads((_FIXTURES_DIR / "player.json").read_text(encoding="utf-8"))
    )
    playstyle = profile_playstyle(player, [])
    seed_decks = load_seed_meta_decks()
    levels = {c.id: c.normalized_level for c in player.cards if c.normalized_level is not None}

    res = optimize_deck_sets(
        seed_decks,
        player,
        playstyle,
        config=OptimizerConfig(
            game_format=GameFormat.LADDER,
            min_owned_card_level=14,
            top_k=3,
        ),
    )
    assert res.status == "OPTIMAL"
    assert res.solutions
    for sol in res.solutions:
        assert all((levels.get(cid) or 0) >= 14 for cid in sol.decks[0].card_ids)

    res_impossible = optimize_deck_sets(
        seed_decks,
        player,
        playstyle,
        config=OptimizerConfig(
            game_format=GameFormat.CLAN_WAR,
            min_owned_card_level=16,
            top_k=1,
        ),
    )
    assert res_impossible.status == "INFEASIBLE"
    assert res_impossible.solutions == ()


def test_require_complete_deck_filters_zero_spell_decks_with_fallback() -> None:
    from cr_agent.domain.synergy import SynergyReport

    complete = _synthetic_breakdown(
        "complete",
        (26000021, 26000014, 26000001, 27000000, 26000030, 26000010, 28000000, 28000011),
        DeckArchetype.CYCLE,
        62.0,
    ).model_copy(
        update={
            "synergy_report": SynergyReport(
                four_card_cycle_cost=7.0,
                domain_synergy_score=0.7,
            )
        }
    )
    no_spell = _synthetic_breakdown(
        "no_spell",
        (26000000, 26000002, 26000003, 26000004, 26000005, 26000006, 26000007, 26000008),
        DeckArchetype.BAIT,
        95.0,
    ).model_copy(
        update={
            "synergy_report": SynergyReport(
                anti_synergies=("Deck has no spells",),
                four_card_cycle_cost=12.0,
                domain_synergy_score=0.2,
            )
        }
    )

    sols_strict, status_strict = solve_from_breakdowns(
        [no_spell, complete],
        OptimizerConfig(game_format=GameFormat.LADDER, require_complete_deck=True),
    )
    assert status_strict == "OPTIMAL"
    assert sols_strict[0].decks[0].deck_id == "complete"

    sols_allow, _ = solve_from_breakdowns(
        [no_spell, complete],
        OptimizerConfig(game_format=GameFormat.LADDER, require_complete_deck=False),
    )
    assert sols_allow[0].decks[0].deck_id == "no_spell"

    sols_fallback, status_fb = solve_from_breakdowns(
        [no_spell],
        OptimizerConfig(game_format=GameFormat.LADDER, require_complete_deck=True),
    )
    assert status_fb == "OPTIMAL"
    assert sols_fallback[0].decks[0].deck_id == "no_spell"

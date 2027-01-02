"""Regression tests for adoption provenance, War 4-deck quality, and cold-start imports."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from cr_agent.domain import DeckArchetype
from cr_agent.optimizer import (
    DeckPoolMode,
    GameFormat,
    OptimizerConfig,
    solve_from_breakdowns,
)
from cr_agent.scoring import (
    DeckScoreBreakdown,
    MetaDeck,
    classify_adoption_tier,
    compute_corpus_percentiles,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"

_DECK_PROVEN = [26000021, 26000014, 27000000, 26000038, 26000030, 26000010, 28000000, 28000011]
_DECK_EXP = [26000009, 26000048, 26000015, 26000035, 28000012, 28000007, 28000015, 26000039]
_DECK_OTHER = [26000004, 26000051, 26000046, 26000050, 26000042, 28000008, 28000009, 26000062]


def _load_build_corpus_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "build_meta_corpus_prov_mod", _SCRIPTS_DIR / "build_meta_corpus.py"
    )
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_meta_corpus_prov_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def _breakdown(
    deck_id: str,
    card_ids: tuple[int, ...],
    archetype: DeckArchetype,
    score: float,
    *,
    matches: int = 100,
    unique_players: int | None = 20,
    top_player_share: float | None = 0.10,
    adoption_tier: str | None = "proven",
    active_evolutions: tuple[int, ...] = (),
    level_score: float = 0.85,
    is_substituted: bool = False,
    is_synthesized: bool = False,
    source_label: str = "meta",
) -> DeckScoreBreakdown:
    return DeckScoreBreakdown(
        deck_id=deck_id,
        name=deck_id,
        archetype=archetype,
        card_ids=card_ids,
        tower_troop_id=159000000,
        avg_elixir=3.4,
        meta_score=0.70,
        level_score=level_score,
        evo_tower_score=0.90,
        affinity_score=0.50,
        synergy_score=0.70,
        total_score=score,
        smoothed_win_rate=0.53,
        weighted_deficit=0.3,
        active_evolutions=active_evolutions,
        matches=matches,
        unique_players=unique_players,
        top_player_share=top_player_share,
        adoption_tier=adoption_tier,  # type: ignore[arg-type]
        is_substituted=is_substituted,
        is_synthesized=is_synthesized,
        source_label=source_label,
    )


def test_single_player_high_wr_experiment_quarantined_and_penalized() -> None:
    corpus_mod = _load_build_corpus_module()
    rows: list[dict[str, Any]] = []

    # 48 matches: _DECK_PROVEN piloted by 12 distinct players (4 games each, 58% WR),
    # facing _DECK_EXP piloted by 1 single one-trick player (#OT1) in 40 of those matches
    # (and #OT2 in 0), wait: give _DECK_EXP its own 40 games from #OT1 winning 80%.
    for i in range(48):
        rows.append(
            {
                "match_id": f"prov_{i}",
                "battle_time_sec": 1_766_000_000 + i,
                "battle_type": "riverRaceDuel" if i < 6 else "pathOfLegend",
                "game_mode": "CW_Duel_1v1" if i < 6 else "Ranked1v1_NewArena",
                "pool": "equal_level",
                "tag_a": f"#P{i % 12}",
                "tag_b": f"#O{i % 12}",
                "deck_a": _DECK_PROVEN,
                "deck_b": _DECK_OTHER,
                "evo_a": [_DECK_PROVEN[0]],
                "evo_b": [],
                "hero_a": [],
                "hero_b": [],
                "tower_a": 159000000,
                "tower_b": 159000000,
                "winner": 1 if i % 12 < 7 else 0,
            }
        )
    for i in range(30):
        rows.append(
            {
                "match_id": f"exp_{i}",
                "battle_time_sec": 1_766_010_000 + i,
                "battle_type": "pathOfLegend",
                "game_mode": "Ranked1v1_NewArena",
                "pool": "equal_level",
                "tag_a": "#ONE_TRICK",
                "tag_b": f"#F{i % 10}",
                "deck_a": _DECK_EXP,
                "deck_b": _DECK_OTHER,
                "evo_a": [],
                "evo_b": [],
                "hero_a": [],
                "hero_b": [],
                "tower_a": 159000000,
                "tower_b": 159000000,
                "winner": 1 if i < 24 else 0,  # 80% raw WR from 1 player
            }
        )
    df = pd.DataFrame(rows)

    # Default build quarantines the 1-player experiment completely.
    clean = corpus_mod.build_meta_corpus(df, pool_filter="equal_level", min_games=25)
    clean_cores = {tuple(sorted(c)) for c in clean["card_ids"].tolist()}
    assert tuple(sorted(_DECK_PROVEN)) in clean_cores
    assert tuple(sorted(_DECK_EXP)) not in clean_cores

    prov_row = next(
        r
        for r in clean.to_dict(orient="records")
        if tuple(sorted(r["card_ids"])) == tuple(sorted(_DECK_PROVEN))
    )
    assert prov_row["unique_players"] == 12
    assert prov_row["top_player_share"] == pytest.approx(4 / 48)
    assert prov_row["war_matches"] == 6
    assert prov_row["adoption_tier"] == "proven"
    breakdown = json.loads(prov_row["mode_breakdown"])
    assert breakdown["riverRaceDuel"] == 6
    assert breakdown["pathOfLegend"] == 42

    # When experimental decks are retained for analysis, scoring still crushes them.
    with_exp = corpus_mod.build_meta_corpus(
        df,
        pool_filter="equal_level",
        min_games=25,
        include_experimental=True,
    )
    exp_row = next(
        r
        for r in with_exp.to_dict(orient="records")
        if tuple(sorted(r["card_ids"])) == tuple(sorted(_DECK_EXP))
    )
    assert exp_row["unique_players"] == 1
    assert exp_row["top_player_share"] == pytest.approx(1.0)
    assert exp_row["adoption_tier"] == "experimental"

    proven_deck = MetaDeck(
        deck_id="proven_staple",
        name="Proven",
        card_ids=tuple(_DECK_PROVEN),
        wins=270,
        matches=500,  # 54% WR across 45 players
        unique_players=45,
        top_player_share=0.08,
        adoption_tier="proven",
    )
    one_trick_deck = MetaDeck(
        deck_id="one_trick",
        name="One Trick",
        card_ids=tuple(_DECK_EXP),
        wins=24,
        matches=30,  # 80% WR from 1 player
        unique_players=1,
        top_player_share=1.0,
        adoption_tier="experimental",
    )
    emerging_deck = MetaDeck(
        deck_id="emerging_core",
        name="Emerging",
        card_ids=tuple(_DECK_OTHER),
        wins=24,
        matches=42,
        unique_players=5,
        top_player_share=0.40,
        adoption_tier="emerging",
    )
    scores = compute_corpus_percentiles([proven_deck, one_trick_deck, emerging_deck])
    assert scores["proven_staple"] > scores["emerging_core"] > scores["one_trick"]
    assert scores["one_trick"] <= 0.45
    assert (
        classify_adoption_tier(matches=30, unique_players=1, top_player_share=1.0)
        == "experimental"
    )
    assert (
        classify_adoption_tier(matches=50, unique_players=2, top_player_share=0.55)
        == "experimental"
    )
    assert classify_adoption_tier(matches=80, unique_players=12, top_player_share=0.20) == "proven"


def test_war_solver_prefers_proven_cohesive_decks_with_balanced_evos_and_floor() -> None:
    # 4 disjoint proven decks (each with 1-2 Evos, healthy scores 71..73).
    proven_4 = [
        _breakdown(
            "prov_1", tuple(range(1, 9)), DeckArchetype.CYCLE, 73.0, active_evolutions=(1, 2)
        ),
        _breakdown(
            "prov_2", tuple(range(9, 17)), DeckArchetype.BEATDOWN, 72.0, active_evolutions=(9, 10)
        ),
        _breakdown(
            "prov_3", tuple(range(17, 25)), DeckArchetype.BAIT, 71.0, active_evolutions=(17,)
        ),
        _breakdown(
            "prov_4", tuple(range(25, 33)), DeckArchetype.SIEGE, 70.0, active_evolutions=(25,)
        ),
    ]
    # Tempting disjoint noisy synthesized & 1-player experimental decks trying to replace prov_4.
    synth_bait = _breakdown(
        "synth_4",
        tuple(range(25, 33)),
        DeckArchetype.SIEGE,
        74.5,
        matches=0,
        unique_players=None,
        top_player_share=None,
        adoption_tier=None,
        is_synthesized=True,
        source_label="custom",
        active_evolutions=(25,),
    )
    exp_bait = _breakdown(
        "exp_4",
        tuple(range(25, 33)),
        DeckArchetype.SIEGE,
        75.0,
        matches=28,
        unique_players=1,
        top_player_share=1.0,
        adoption_tier="experimental",
        active_evolutions=(25,),
    )
    # Evo-less alternative overlapping prov_4 only marginally higher Q (+0.8).
    evoless_4 = _breakdown(
        "evoless_4",
        tuple(range(25, 33)),
        DeckArchetype.SIEGE,
        70.8,
        active_evolutions=(),
    )

    sols, status = solve_from_breakdowns(
        [*proven_4, synth_bait, exp_bait, evoless_4],
        OptimizerConfig(
            game_format=GameFormat.CLAN_WAR,
            deck_pool_mode=DeckPoolMode.PROVEN,
            synthesized_fallback_only=True,
        ),
    )
    assert status == "OPTIMAL"
    chosen_ids = {d.deck_id for d in sols[0].decks}
    assert chosen_ids == {"prov_1", "prov_2", "prov_3", "prov_4"}
    assert all(len(d.active_evolutions) >= 1 for d in sols[0].decks)

    # Worst-deck floor: b1..b3 (+7 each) all block a4 (72) and force b4 (66).
    # Old min_w=0.20 sacrifices Deck 4; War min_w=0.35 keeps all 4 balanced at 72.
    floor_pool = [
        _breakdown("a1", tuple(range(1, 9)), DeckArchetype.CYCLE, 72.0),
        _breakdown("a2", tuple(range(9, 17)), DeckArchetype.BEATDOWN, 72.0),
        _breakdown("a3", tuple(range(17, 25)), DeckArchetype.BAIT, 72.0),
        _breakdown("a4", tuple(range(25, 33)), DeckArchetype.SIEGE, 72.0),
        _breakdown("b1", (1, 25, 102, 103, 104, 105, 106, 107), DeckArchetype.CYCLE, 79.0),
        _breakdown("b2", (9, 26, 108, 109, 110, 111, 112, 113), DeckArchetype.BEATDOWN, 79.0),
        _breakdown("b3", (17, 27, 114, 115, 116, 117, 118, 119), DeckArchetype.BAIT, 79.0),
        _breakdown("b4", (122, 123, 124, 125, 126, 127, 128, 129), DeckArchetype.SIEGE, 66.0),
    ]
    old_floor_sols, _ = solve_from_breakdowns(
        floor_pool,
        OptimizerConfig(
            game_format=GameFormat.CLAN_WAR,
            deck_pool_mode=DeckPoolMode.PROVEN,
            min_deck_weight=0.20,
        ),
    )
    assert {d.deck_id for d in old_floor_sols[0].decks} == {"b1", "b2", "b3", "b4"}

    floor_sols, _ = solve_from_breakdowns(
        floor_pool,
        OptimizerConfig(game_format=GameFormat.CLAN_WAR, deck_pool_mode=DeckPoolMode.PROVEN),
    )
    assert {d.deck_id for d in floor_sols[0].decks} == {"a1", "a2", "a3", "a4"}

    # Collection-gap fallback: when proven Deck 4 is unplayable (level_score=0.25, Q=40),
    # War Smart Mix activates synthesized fallback to rescue Deck 4.
    gap_pool = [
        proven_4[0],
        proven_4[1],
        proven_4[2],
        _breakdown("gap_prov_4", tuple(range(25, 33)), DeckArchetype.SIEGE, 40.0, level_score=0.25),
        _breakdown(
            "rescue_synth_4",
            tuple(range(200, 208)),
            DeckArchetype.SIEGE,
            64.0,
            level_score=0.80,
            matches=0,
            unique_players=None,
            top_player_share=None,
            adoption_tier=None,
            is_synthesized=True,
            source_label="custom",
        ),
    ]
    fb_sols, fb_status = solve_from_breakdowns(
        gap_pool,
        OptimizerConfig(
            game_format=GameFormat.CLAN_WAR,
            deck_pool_mode=DeckPoolMode.PROVEN,
            synthesized_fallback_only=True,
        ),
    )
    assert fb_status == "OPTIMAL"
    assert "rescue_synth_4" in {d.deck_id for d in fb_sols[0].decks}


def test_legacy_meta_parquet_without_provenance_columns_loads_cleanly(tmp_path: Path) -> None:
    corpus_mod = _load_build_corpus_module()
    legacy_path = tmp_path / "legacy_meta.parquet"
    pd.DataFrame(
        [
            {
                "deck_id": "legacy_1",
                "card_ids": _DECK_PROVEN,
                "required_evo_card_ids": [_DECK_PROVEN[0]],
                "required_hero_card_ids": [],
                "tower_troop_id": 159000000,
                "archetype": "cycle",
                "wins": 55,
                "matches": 100,
                "raw_win_rate": 0.55,
                "smoothed_win_rate": 0.52,
            },
            {
                "deck_id": "legacy_2",
                "card_ids": _DECK_EXP,
                "required_evo_card_ids": [],
                "required_hero_card_ids": [],
                "tower_troop_id": 159000000,
                "archetype": "beatdown",
                "wins": 20,
                "matches": 40,
                "raw_win_rate": 0.50,
                "smoothed_win_rate": 0.50,
            },
        ]
    ).to_parquet(legacy_path, index=False)

    loaded_script = corpus_mod.load_meta_decks_parquet(legacy_path)
    assert len(loaded_script) == 2
    assert loaded_script[0].unique_players is None
    assert loaded_script[0].top_player_share is None
    assert loaded_script[0].war_matches is None
    assert loaded_script[0].mode_breakdown == {}
    assert loaded_script[0].resolved_adoption_tier == "unknown"

    # Legacy provenance-less percentiles stay valid and finite.
    pcts = compute_corpus_percentiles(loaded_script)
    assert set(pcts.keys()) == {"legacy_1", "legacy_2"}
    assert pcts["legacy_1"] > pcts["legacy_2"]

    if importlib.util.find_spec("streamlit") is not None:
        from app.components.data import load_meta_corpus

        loaded_app = load_meta_corpus(legacy_path)
        assert len(loaded_app) == 2
        assert loaded_app[0].resolved_adoption_tier == "unknown"


def test_streamlit_cold_start_defers_heavy_imports() -> None:
    """Importing app/streamlit_app.py and app/components/data.py must defer heavy ML/OR libs."""
    pytest.importorskip("streamlit")
    probe = (
        "import sys\n"
        f"sys.path.insert(0, {str(_REPO_ROOT)!r})\n"
        f"sys.path.insert(0, {str(_REPO_ROOT / 'app')!r})\n"
        "import components.data\n"
        "import streamlit_app\n"
        "heavy = ['ortools', 'lightgbm', 'sklearn', 'pyarrow', 'pandas', 'scipy', 'httpx']\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "assert not loaded, f'Heavy modules imported eagerly: {loaded}'\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK" in proc.stdout


def test_war_objective_ranking_preserved_through_top_k_and_coverage_rerank() -> None:
    """Bug #1: sorting by set_score must not discard War objective_score."""
    from cr_agent.ml.matchups import ArchetypeMatchup, MatchupReport, rerank_lineups_by_coverage

    # Set A: balanced proven + Evos (72 each, 1 Evo each).
    #   set_score = 0.70*72 + 0.20*72 + 0.10*100 = 74.80
    #   War obj (min_w=0.35 + 1.85*4 Evo) = 0.55*72 + 0.35*72 + 10 + 7.4 = 82.20
    set_a = [
        _breakdown("a1", tuple(range(1, 9)), DeckArchetype.CYCLE, 72.0, active_evolutions=(1,)),
        _breakdown("a2", tuple(range(9, 17)), DeckArchetype.BEATDOWN, 72.0, active_evolutions=(9,)),
        _breakdown("a3", tuple(range(17, 25)), DeckArchetype.BAIT, 72.0, active_evolutions=(17,)),
        _breakdown("a4", tuple(range(25, 33)), DeckArchetype.SIEGE, 72.0, active_evolutions=(25,)),
    ]
    # Set B: disjoint, higher raw set_score (79,79,79,66 -> mean 75.75, min 66, div 1.0
    #   -> set_score = 76.225 > 74.80!), BUT 0 Evos and weak Deck 4!
    #   War obj = 0.55*75.75 + 0.35*66 + 10 = 74.7625 << 82.20.
    set_b = [
        _breakdown("b1", tuple(range(101, 109)), DeckArchetype.CYCLE, 79.0),
        _breakdown("b2", tuple(range(109, 117)), DeckArchetype.BEATDOWN, 79.0),
        _breakdown("b3", tuple(range(117, 125)), DeckArchetype.BAIT, 79.0),
        _breakdown("b4", tuple(range(125, 133)), DeckArchetype.SIEGE, 66.0),
    ]
    sols, status = solve_from_breakdowns(
        [*set_a, *set_b],
        OptimizerConfig(
            game_format=GameFormat.CLAN_WAR,
            deck_pool_mode=DeckPoolMode.PROVEN,
            top_k=2,
        ),
    )
    assert status == "OPTIMAL"
    assert len(sols) == 2
    assert sols[0].objective_score is not None
    assert sols[1].objective_score is not None
    assert sols[0].objective_score > sols[1].objective_score
    assert {d.deck_id for d in sols[0].decks} == {"a1", "a2", "a3", "a4"}
    assert sols[0].set_score.total_score < sols[1].set_score.total_score

    # Coverage reranking with equal warnings must still preserve objective_score order.
    even_rep = MatchupReport(
        deck_id="even",
        archetype_matchups=(
            ArchetypeMatchup(
                archetype=DeckArchetype.CYCLE,
                win_probability=0.52,
                sample_count=2,
                representative_deck_name="Hog",
            ),
        ),
    )
    reranked = rerank_lineups_by_coverage(
        sols,
        {1: [even_rep] * 4, 2: [even_rep] * 4},
    )
    assert {d.deck_id for d in reranked[0].decks} == {"a1", "a2", "a3", "a4"}


def test_prune_candidates_protects_pure_meta_against_swap_clones() -> None:
    """Bug #2: 1-swap clones must not crowd out pure meta cores inside max_candidates."""
    from cr_agent.optimizer.solver import _prune_candidates_stratified

    pure_meta = [
        _breakdown(
            f"meta_{i}",
            tuple(range(1 + i, 9 + i)),
            DeckArchetype.CYCLE,
            80.0 - i * 0.5,
        )
        for i in range(6)
    ]
    swaps = [
        _breakdown(
            f"swap_{i}",
            tuple(range(101 + i, 109 + i)),
            DeckArchetype.CYCLE,
            85.0 - i * 0.1,
            is_substituted=True,
            source_label="1-swap",
        )
        for i in range(12)
    ]
    pruned = _prune_candidates_stratified([*pure_meta, *swaps], max_candidates=10)
    assert len(pruned) == 10
    pure_kept = [d for d in pruned if not d.is_substituted]
    assert len(pure_kept) == 6  # >= 60% reserved -> all 6 pure meta cores survive


def test_slot_assigned_respects_min_weight_and_card_overlap_diversity() -> None:
    """Bug #3: slot-assigned solver honors min_deck_weight and avoids 14/16 clones."""
    from cr_agent.optimizer.solver import solve_slot_assigned_from_breakdowns

    base_a = tuple(range(1, 9))
    base_b = tuple(range(9, 17))
    # 1-card swap clone of base_b (shares 7/8 cards with base_b -> 15/16 total overlap!).
    clone_b = (9, 10, 11, 12, 13, 14, 15, 99)
    # Fully distinct pair.
    alt_a = tuple(range(201, 209))
    alt_b = tuple(range(209, 217))

    slot0 = [
        _breakdown("s0_a", base_a, DeckArchetype.CYCLE, 80.0),
        _breakdown("s0_alt", alt_a, DeckArchetype.BAIT, 72.0),
    ]
    slot1 = [
        _breakdown("s1_b", base_b, DeckArchetype.BEATDOWN, 79.0),
        _breakdown("s1_clone", clone_b, DeckArchetype.BEATDOWN, 78.5, is_substituted=True),
        _breakdown("s1_alt", alt_b, DeckArchetype.SIEGE, 71.0),
    ]
    sols, status = solve_slot_assigned_from_breakdowns(
        [slot0, slot1],
        OptimizerConfig(
            game_format=GameFormat.SEASONAL_ARENA,
            num_decks=2,
            top_k=2,
            diverse_alternatives=True,
        ),
    )
    assert status == "OPTIMAL"
    assert len(sols) == 2
    assert {d.deck_id for d in sols[0].decks} == {"s0_a", "s1_b"}
    # Card-overlap cap (<= 12/16) blocks the 15/16 clone pair {"s0_a", "s1_clone"}.
    sol0_cards = {cid for d in sols[0].decks for cid in d.card_ids}
    sol1_cards = {cid for d in sols[1].decks for cid in d.card_ids}
    assert len(sol0_cards & sol1_cards) <= 12
    assert {d.deck_id for d in sols[1].decks} != {"s0_a", "s1_clone"}
    assert "s0_alt" in {d.deck_id for d in sols[1].decks}
    assert sols[0].objective_score is not None

    # Honor effective_min_deck_weight: skew_0 blocks bal_1 via card 9, skew_1 blocks bal_0 via
    # card 1, forcing (bal_0, bal_1)=(70, 70) vs (skew_0, skew_1)=(80, 64).
    # min_w=0.20 picks (80, 64): 0.70*72 + 0.20*64 = 63.2 > 63.0.
    # min_w=0.35 picks (70, 70): 0.55*72 + 0.35*64 = 62.0 < 63.0.
    bal_slots = [
        [
            _breakdown("bal_0", tuple(range(1, 9)), DeckArchetype.CYCLE, 70.0),
            _breakdown("skew_0", (9, 22, 23, 24, 25, 26, 27, 28), DeckArchetype.CYCLE, 80.0),
        ],
        [
            _breakdown("bal_1", tuple(range(9, 17)), DeckArchetype.BEATDOWN, 70.0),
            _breakdown("skew_1", (1, 30, 31, 32, 33, 34, 35, 36), DeckArchetype.BEATDOWN, 64.0),
        ],
    ]
    old_bal_sols, _ = solve_slot_assigned_from_breakdowns(
        bal_slots,
        OptimizerConfig(
            game_format=GameFormat.SEASONAL_ARENA,
            num_decks=2,
            min_deck_weight=0.20,
        ),
    )
    assert {d.deck_id for d in old_bal_sols[0].decks} == {"skew_0", "skew_1"}

    bal_sols, _ = solve_slot_assigned_from_breakdowns(
        bal_slots,
        OptimizerConfig(
            game_format=GameFormat.SEASONAL_ARENA,
            num_decks=2,
            min_deck_weight=0.35,
        ),
    )
    assert {d.deck_id for d in bal_sols[0].decks} == {"bal_0", "bal_1"}


def test_provenance_schema_gate_tower_boost_and_smoothed_wr() -> None:
    """Bug #5: refresh gate blocks missing provenance; Tower boost & shrunk WR displayed."""
    import sys

    sys.path.insert(0, str(_SCRIPTS_DIR))
    import refresh_artifacts as ra
    from cr_agent.models import PlayerProfile
    from cr_agent.profiler import profile_playstyle
    from cr_agent.scoring import evaluate_deck

    tagged_matches = pd.DataFrame(
        [{"match_id": "m1", "pool": "equal_level", "tag_a": "#A", "tag_b": "#B"}]
    )
    missing_cols = pd.DataFrame([{"deck_id": "d1", "matches": 50}])
    assert any(
        "missing_provenance_columns" in f
        for f in ra.validate_corpus_provenance_schema(tagged_matches, missing_cols)
    )
    all_unknown = pd.DataFrame(
        [{"deck_id": "d1", "unique_players": None, "adoption_tier": "unknown"}]
    )
    assert "unique_players_all_null" in ra.validate_corpus_provenance_schema(
        tagged_matches, all_unknown
    )
    valid_corpus = pd.DataFrame(
        [{"deck_id": "d1", "unique_players": 12, "adoption_tier": "proven"}]
    )
    assert ra.validate_corpus_provenance_schema(tagged_matches, valid_corpus) == []

    # Tower Troop boost label shows Lv 15↑ when below boost_min_level.
    if importlib.util.find_spec("streamlit") is not None:
        sys.path.insert(0, str(_REPO_ROOT / "app"))
        from components.deck_card import render_deck_card_html

        bd = _breakdown("t1", tuple(_DECK_PROVEN), DeckArchetype.CYCLE, 72.0)
        html_out = render_deck_card_html(
            bd,
            tuple(_DECK_PROVEN),
            {cid: 13 for cid in _DECK_PROVEN},
            {159000000: 13},
            {},
            boost_min_level=15,
        )
        assert "Tower Princess Lv 15↑" in html_out

    # Evaluate_deck uses provenance-shrunk WR for smoothed_win_rate when provenance exists.
    profile = PlayerProfile.model_validate(
        json.loads((_REPO_ROOT / "tests" / "fixtures" / "player.json").read_text(encoding="utf-8"))
    )
    ps = profile_playstyle(profile, [])
    one_trick = MetaDeck(
        deck_id="ot",
        name="OT",
        card_ids=tuple(_DECK_PROVEN),
        wins=24,
        matches=30,
        unique_players=1,
        top_player_share=1.0,
        adoption_tier="experimental",
    )
    res = evaluate_deck(one_trick, profile, ps, meta_percentile=0.2)
    # Effective N=1, raw WR=0.80 -> (0.80 + 150) / 301 = 0.5010 (far below un-adjusted m=150).
    assert res.smoothed_win_rate == pytest.approx((0.80 + 150.0) / 301.0, abs=1e-6)


def test_disjoint_war_synthesizer_builds_4_lv15_decks_without_meta_match() -> None:
    """Player with 36 Lv15+ cards not matching 4 meta decks gets 4 disjoint Lv15+ War decks."""
    from cr_agent.domain.cards import deck_average_elixir, get_card_metadata
    from cr_agent.models import PlayerProfile
    from cr_agent.optimizer import (
        expand_corpus_with_safe_variants,
        optimize_deck_sets,
        synthesize_disjoint_war_pool,
    )
    from cr_agent.profiler import profile_playstyle
    from cr_agent.scoring import WAR_LEVEL_SAFE_PRESET

    # Choose 36 diverse cards spanning WCs, small/big spells, air def, buildings, mini-tanks, cycle.
    lv15_plus_ids = {
        # 5 Win conditions
        26000021,  # Hog Rider
        26000003,  # Giant
        26000009,  # Golem
        26000024,  # Royal Giant
        26000036,  # Battle Ram
        # 5 Small spells
        28000011,  # The Log
        28000008,  # Zap
        28000001,  # Arrows
        28000015,  # Barbarian Barrel
        28000017,  # Giant Snowball
        # 4 Big spells
        28000000,  # Fireball
        28000009,  # Poison
        28000007,  # Lightning
        28000003,  # Rocket
        # 8 Air defenses
        26000014,  # Musketeer
        26000001,  # Archers
        26000042,  # Electro Wizard
        26000015,  # Baby Dragon
        26000049,  # Bats
        26000005,  # Minions
        26000040,  # Dart Goblin
        26000064,  # Firecracker
        # 4 Buildings / Tank killers
        27000000,  # Cannon
        27000006,  # Tesla
        26000018,  # Mini P.E.K.K.A
        26000004,  # P.E.K.K.A
        # 5 Mini-tanks
        26000000,  # Knight
        26000011,  # Valkyrie
        26000027,  # Dark Prince
        26000038,  # Ice Golem
        26000046,  # Bandit
        # 5 Cycle / support
        26000010,  # Skeletons
        26000030,  # Ice Spirit
        26000084,  # Electro Spirit
        26000025,  # Guards
        26000041,  # Goblin Gang
    }
    assert len(lv15_plus_ids) == 36

    raw = json.loads(
        (_REPO_ROOT / "tests" / "fixtures" / "player.json").read_text(encoding="utf-8")
    )
    offsets = {"common": 0, "rare": 2, "epic": 5, "legendary": 8, "champion": 10}
    for card in raw["cards"]:
        off = offsets[card["rarity"].lower()]
        norm_lv = 15 if card["id"] in lv15_plus_ids else 11
        card["level"] = max(1, norm_lv - off)
    # Give player 1 meta deck only at Lv15? No: supply unrelated meta decks whose cards are Lv11!
    unrelated_meta = [
        MetaDeck(
            deck_id="unrel_1",
            name="Unrelated 1",
            card_ids=(
                26000055,
                26000051,
                26000050,
                26000062,
                26000048,
                26000063,
                28000012,
                28000014,
            ),
            wins=300,
            matches=500,
            unique_players=40,
            top_player_share=0.10,
            adoption_tier="proven",
        ),
        MetaDeck(
            deck_id="unrel_2",
            name="Unrelated 2",
            card_ids=(
                26000028,
                26000067,
                26000068,
                26000074,
                26000083,
                27000003,
                28000002,
                28000005,
            ),
            wins=290,
            matches=500,
            unique_players=35,
            top_player_share=0.12,
            adoption_tier="proven",
        ),
    ]
    profile = PlayerProfile.model_validate(raw)
    ps = profile_playstyle(profile, [])
    levels = {c.id: c.normalized_level for c in profile.cards if c.normalized_level is not None}

    # expand_corpus_with_safe_variants must NOT emit any card below min_owned_card_level=15.
    expanded = expand_corpus_with_safe_variants(
        unrelated_meta,
        profile,
        target_level=16.0,
        min_owned_card_level=15,
    )
    for d in expanded:
        if d.is_substituted:
            assert all((levels.get(cid) or 0) >= 15 for cid in d.card_ids)

    synth_pool = synthesize_disjoint_war_pool(
        unrelated_meta,
        profile,
        ps,
        target_level=16.0,
        min_owned_card_level=15,
        num_decks=4,
    )
    assert len(synth_pool) >= 4
    for d in synth_pool:
        assert all((levels.get(cid) or 0) >= 15 for cid in d.card_ids)

    res = optimize_deck_sets(
        [*expanded, *synth_pool],
        profile,
        ps,
        config=OptimizerConfig(
            game_format=GameFormat.CLAN_WAR,
            num_decks=4,
            mode=WAR_LEVEL_SAFE_PRESET,
            min_owned_card_level=15,
            synthesized_fallback_only=False,
        ),
    )
    assert res.status in ("OPTIMAL", "FEASIBLE")
    assert res.solutions
    best = res.solutions[0]
    assert len(best.decks) == 4
    assert best.unique_card_count == 32
    for d in best.decks:
        assert all((levels.get(cid) or 0) >= 15 for cid in d.card_ids)
        metas = [get_card_metadata(cid) for cid in d.card_ids]
        assert sum(1 for m in metas if m.is_win_condition) >= 1
        assert sum(1 for m in metas if m.is_spell) >= 1
        assert 2.2 <= deck_average_elixir(d.card_ids) <= 4.7


def test_war_presets_are_distinct_and_prune_protects_synth_cores() -> None:
    """Bug #2: Best Overall vs Level-Safe War presets differ; synth cores protected."""
    from cr_agent.optimizer.solver import _prune_candidates_stratified
    from cr_agent.scoring import WAR_BALANCED_PRESET, WAR_LEVEL_SAFE_PRESET, ScoringMode

    assert WAR_BALANCED_PRESET != WAR_LEVEL_SAFE_PRESET
    assert WAR_LEVEL_SAFE_PRESET.level > WAR_BALANCED_PRESET.level
    assert WAR_BALANCED_PRESET.meta > WAR_LEVEL_SAFE_PRESET.meta

    if importlib.util.find_spec("streamlit") is not None:
        sys.path.insert(0, str(_REPO_ROOT / "app"))
        import streamlit_app as app_mod

        _, eff_overall = app_mod._resolve_scoring_mode(GameFormat.CLAN_WAR, "best_overall")
        _, eff_safe = app_mod._resolve_scoring_mode(GameFormat.CLAN_WAR, "level_safe")
        _, eff_meta = app_mod._resolve_scoring_mode(GameFormat.CLAN_WAR, "pure_meta")
        _, eff_tourn = app_mod._resolve_scoring_mode(GameFormat.CLAN_WAR, "tournament")
        assert eff_overall == WAR_BALANCED_PRESET
        assert eff_safe == WAR_LEVEL_SAFE_PRESET
        assert eff_meta == ScoringMode.HIGH_LADDER
        assert eff_tourn == ScoringMode.LEVEL_CAPPED
        assert eff_overall != eff_safe

    # Pruning protects synthesized cores against 1-swap clones when min_synth_frac > 0.
    pure = [
        _breakdown(f"m{i}", tuple(range(1 + i, 9 + i)), DeckArchetype.CYCLE, 75.0 - i)
        for i in range(5)
    ]
    synth = [
        _breakdown(
            f"sy{i}",
            tuple(range(50 + i, 58 + i)),
            DeckArchetype.CYCLE,
            74.0 - i,
            matches=0,
            unique_players=None,
            top_player_share=None,
            adoption_tier=None,
            is_synthesized=True,
            source_label="custom",
        )
        for i in range(4)
    ]
    swaps = [
        _breakdown(
            f"sw{i}",
            tuple(range(100 + i, 108 + i)),
            DeckArchetype.CYCLE,
            85.0 - i * 0.1,
            is_substituted=True,
            source_label="1-swap",
        )
        for i in range(10)
    ]
    pruned = _prune_candidates_stratified(
        [*pure, *synth, *swaps],
        max_candidates=10,
        min_pure_meta_frac=0.50,
        min_synth_frac=0.35,
    )
    assert len(pruned) == 10
    assert sum(1 for d in pruned if d.is_synthesized) == 4
    assert sum(1 for d in pruned if not d.is_substituted and not d.is_synthesized) == 5


def test_evo_tower_score_penalizes_empty_slots_for_meta_and_synthesized() -> None:
    """2E+1H > 2E+0H > 1E+0H > 0E+0H for both meta and synthesized decks (no fake 1.0)."""
    from cr_agent.models import PlayerProfile
    from cr_agent.profiler import profile_playstyle
    from cr_agent.scoring import evaluate_deck

    deck_ids = (26000021, 26000014, 27000000, 26000001, 26000030, 26000010, 28000000, 28000011)
    offsets = {"common": 0, "rare": 2, "epic": 5, "legendary": 8, "champion": 10}

    def _profile_with_forms(evo_map: dict[int, int]) -> PlayerProfile:
        cards = []
        for cid in deck_ids:
            rarity = (
                "legendary"
                if cid == 28000011
                else ("rare" if cid in (26000021, 26000014, 28000000) else "common")
            )
            cards.append(
                {
                    "id": cid,
                    "name": f"C{cid}",
                    "level": 16 - offsets[rarity],
                    "maxLevel": 16 - offsets[rarity],
                    "rarity": rarity,
                    "evolutionLevel": evo_map.get(cid, 0),
                }
            )
        # Ensure player always owns at least one Evo & Hero outside or inside the deck.
        cards.append(
            {
                "id": 26000000,
                "name": "Knight",
                "level": 16,
                "maxLevel": 16,
                "rarity": "common",
                "evolutionLevel": 3,
            }
        )
        return PlayerProfile.model_validate(
            {
                "tag": "#FORMS",
                "name": "FormTester",
                "expLevel": 60,
                "kingTowerLevel": 16,
                "trophies": 9000,
                "bestTrophies": 9000,
                "wins": 500,
                "losses": 500,
                "battleCount": 1000,
                "cards": cards,
                "supportCards": [
                    {
                        "id": 159000000,
                        "name": "Tower Princess",
                        "level": 16,
                        "maxLevel": 16,
                        "rarity": "common",
                    }
                ],
            }
        )

    for is_synth in (False, True):
        # Even if required_evo/hero lists are empty or match only owned forms, empty slots lose.
        base_deck = MetaDeck(
            deck_id=f"d_{is_synth}",
            name="Test",
            card_ids=deck_ids,
            wins=0 if is_synth else 250,
            matches=0 if is_synth else 500,
            is_synthesized=is_synth,
            required_evo_card_ids=(27000000, 26000010) if not is_synth else (),
            required_hero_card_ids=(),
        )
        p_2e1h = _profile_with_forms({27000000: 1, 26000010: 1, 26000014: 2})
        p_2e0h = _profile_with_forms({27000000: 1, 26000010: 1})
        p_1e0h = _profile_with_forms({27000000: 1})
        p_0e0h = _profile_with_forms({})
        ps = profile_playstyle(p_2e1h, [])

        s_2e1h = evaluate_deck(base_deck, p_2e1h, ps, meta_percentile=0.5).evo_tower_score
        s_2e0h = evaluate_deck(base_deck, p_2e0h, ps, meta_percentile=0.5).evo_tower_score
        s_1e0h = evaluate_deck(base_deck, p_1e0h, ps, meta_percentile=0.5).evo_tower_score
        s_0e0h = evaluate_deck(base_deck, p_0e0h, ps, meta_percentile=0.5).evo_tower_score

        assert s_2e1h > s_2e0h > s_1e0h > s_0e0h
        assert s_2e0h < 0.99
        assert s_1e0h < 0.80


def test_war_synthesizer_and_solver_cover_evos_and_heroes_across_all_4_decks() -> None:
    """Player with >=8 Evos and >=4 Heroes/Champs at Lv15+ fills Evos & HC in all 4 War decks."""
    from cr_agent.domain.cards import get_card_metadata
    from cr_agent.models import PlayerProfile
    from cr_agent.optimizer import optimize_deck_sets, synthesize_disjoint_war_pool
    from cr_agent.profiler import profile_playstyle
    from cr_agent.scoring import WAR_BALANCED_PRESET

    lv15_ids = {
        26000021, 26000003, 26000009, 26000024, 26000036,  # 5 WCs
        28000011, 28000008, 28000001, 28000015, 28000017,  # 5 small spells
        28000000, 28000009, 28000007, 28000003,  # 4 big spells
        26000014, 26000001, 26000042, 26000015, 26000049, 26000005, 26000040, 26000064,  # 8 AD
        27000000, 27000006, 26000018, 26000004,  # 4 buildings/tank killers
        26000000, 26000011, 26000027, 26000038, 26000046,  # 5 mini-tanks
        26000010, 26000030, 26000084, 26000025, 26000041,  # 5 cycle/support
    }
    evo_owned = {
        27000000, 27000006, 26000010, 26000030,
        26000049, 26000001, 26000040, 26000064,
        26000000, 26000011,  # 10 Evos at Lv15+
    }
    hero_owned = {
        26000014, 26000021, 26000036, 26000024, 26000003,  # 5 Heroes at Lv15+
    }

    raw = json.loads(
        (_REPO_ROOT / "tests" / "fixtures" / "player.json").read_text(encoding="utf-8")
    )
    offsets = {"common": 0, "rare": 2, "epic": 5, "legendary": 8, "champion": 10}
    for card in raw["cards"]:
        off = offsets[card["rarity"].lower()]
        cid = card["id"]
        norm_lv = 15 if cid in lv15_ids else 11
        card["level"] = max(1, norm_lv - off)
        mask = (1 if cid in evo_owned else 0) | (2 if cid in hero_owned else 0)
        card["evolutionLevel"] = mask

    profile = PlayerProfile.model_validate(raw)
    ps = profile_playstyle(profile, [])
    pool = synthesize_disjoint_war_pool(
        [],
        profile,
        ps,
        target_level=16.0,
        min_owned_card_level=15,
        num_decks=4,
    )
    res = optimize_deck_sets(
        pool,
        profile,
        ps,
        config=OptimizerConfig(
            game_format=GameFormat.CLAN_WAR,
            num_decks=4,
            mode=WAR_BALANCED_PRESET,
            min_owned_card_level=15,
            synthesized_fallback_only=False,
        ),
    )
    assert res.status in ("OPTIMAL", "FEASIBLE")
    best = res.solutions[0]
    assert best.unique_card_count == 32
    for d in best.decks:
        hc_cnt = len(d.active_heroes) + sum(
            1 for cid in d.card_ids if get_card_metadata(cid).is_champion
        )
        assert len(d.active_evolutions) >= 1, f"{d.name} left Evo slot empty"
        assert hc_cnt >= 1, f"{d.name} left Hero/Champ slot empty"


def test_path_a_residual_repair_never_swaps_cycle_for_heavy_card() -> None:
    """Path A must not leak ordered[:12] heavy cards into a missing cycle/spell slot."""
    from cr_agent.domain.cards import get_card_metadata
    from cr_agent.optimizer.candidates import _build_residual_deck

    # Hog 2.6 skeleton missing only Ice Spirit (1 elixir cycle), with ONLY heavy cards
    # (Golem=8, P.E.K.K.A=7, Lava Hound=7) plus unrelated high-priority cards remaining.
    hog_26 = (26000021, 26000014, 27000000, 26000038, 26000030, 26000010, 28000000, 28000011)
    skel = MetaDeck(
        deck_id="hog26",
        name="Hog 2.6",
        card_ids=hog_26,
        wins=300,
        matches=500,
        unique_players=40,
        top_player_share=0.10,
        adoption_tier="proven",
    )
    # Remove Ice Spirit (26000030); provide ONLY Golem (8), P.E.K.K.A (7), Electro Giant (7).
    # No valid 1-2 elixir cycle replacement exists, so Path A on strict_pass=0 must NOT
    # shove Golem/P.E.K.K.A into the cycle slot!
    residual = [c for c in hog_26 if c != 26000030] + [26000009, 26000004, 26000085]
    prio = {c: 0.5 for c in residual}
    prio[26000009] = 1.5  # Golem has highest priority (would be picked by ordered[:12]!)
    prio[26000004] = 1.4
    prio[26000085] = 1.3
    out = _build_residual_deck(
        residual,
        [skel],
        prio,
        None,
        rem_decks=1,
        slot_limits=(2, 2, 3),
        evo_ids=frozenset(),
        hc_ids=frozenset(),
        champ_ids=frozenset(),
        tower_troop_id=159000000,
        forced_cards=(),
        excluded_archetypes=frozenset(),
        strict_pass=0,
    )
    if out is not None:
        chosen_cards, _ = out
        # Heavy 7-8 elixir tanks must never replace the 1-elixir Ice Spirit slot.
        for heavy in (26000009, 26000004, 26000085):
            assert heavy not in chosen_cards, (
                f"Path A leaked {get_card_metadata(heavy).name} into cycle slot"
            )


def test_advisor_demotes_low_level_hero_and_redundant_ready_now() -> None:
    """Hero unlocks favor playable cards over Lv13; Best Value/Ready Now skip dead low levels."""
    from cr_agent.models import PlayerProfile
    from cr_agent.optimizer.advisor import compute_upgrade_roadmap
    from cr_agent.profiler import profile_playstyle

    base_a = (26000021, 26000014, 27000000, 26000001, 26000030, 26000010, 28000000, 28000015)
    base_b = (26000021, 26000023, 27000000, 26000001, 26000030, 26000061, 28000000, 28000011)
    decks = [
        MetaDeck(
            deck_id="da",
            name="A",
            card_ids=base_a,
            wins=150,
            matches=250,
            required_hero_card_ids=(28000015,),
        ),
        MetaDeck(
            deck_id="db",
            name="B",
            card_ids=base_b,
            wins=180,
            matches=300,
            required_hero_card_ids=(26000023,),
        ),
    ]
    offsets = {"common": 0, "rare": 2, "epic": 5, "legendary": 8, "champion": 10}
    rarity_map = {
        26000021: "rare",
        26000014: "rare",
        27000000: "common",
        26000001: "common",
        26000030: "common",
        26000010: "common",
        28000000: "rare",
        28000015: "epic",
        26000023: "legendary",
        26000061: "legendary",
        28000011: "legendary",
    }
    lvl_map = {
        26000021: 16,
        26000014: 16,
        27000000: 16,
        26000001: 16,
        26000030: 16,
        26000010: 14,
        28000000: 16,
        28000015: 16,
        26000023: 13,
        26000061: 11,
        28000011: 16,
    }
    cards = [
        {
            "id": cid,
            "name": f"C{cid}",
            "level": max(1, lvl - offsets[rarity_map[cid]]),
            "maxLevel": 16 - offsets[rarity_map[cid]],
            "rarity": rarity_map[cid],
            "count": 10000,
        }
        for cid, lvl in lvl_map.items()
    ]
    player = PlayerProfile.model_validate(
        {
            "tag": "#ADVTEST",
            "name": "AdvTester",
            "expLevel": 60,
            "kingTowerLevel": 16,
            "trophies": 12000,
            "bestTrophies": 12000,
            "wins": 100,
            "losses": 100,
            "battleCount": 200,
            "cards": cards,
            "supportCards": [
                {
                    "id": 159000000,
                    "name": "Tower Princess",
                    "level": 16,
                    "maxLevel": 16,
                    "rarity": "common",
                }
            ],
        }
    )
    rm = compute_upgrade_roadmap(decks, player, profile_playstyle(player, []), top_n=5)
    assert rm.hero_unlocks[0].card_id == 28000015
    assert rm.best_value_upgrades[0].card_id == 26000010
    assert rm.ready_now_upgrades[0].card_id == 26000010


def test_deck_card_hides_skewed_wr_pill_only_for_maxed_proven_meta() -> None:
    """Hide misleading <47% Est. pill on maxed proven meta decks; keep on underleveled decks."""
    pytest.importorskip("streamlit")
    import sys

    if str(_REPO_ROOT / "app") not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT / "app"))
    from components.deck_card import render_deck_card_html

    from cr_agent.domain.cards import DeckArchetype
    from cr_agent.scoring.evaluator import DeckScoreBreakdown

    card_ids = (26000021, 26000014, 27000000, 26000001, 26000030, 26000010, 28000000, 28000011)
    maxed_bd = DeckScoreBreakdown(
        deck_id="d_meta",
        name="Meta Test",
        card_ids=card_ids,
        tower_troop_id=159000000,
        archetype=DeckArchetype.CYCLE,
        avg_elixir=2.6,
        smoothed_win_rate=0.55,
        weighted_deficit=0.0,
        meta_score=0.90,
        level_score=1.0,
        evo_tower_score=1.0,
        affinity_score=0.0,
        synergy_score=0.60,
        total_score=88.0,
        source_label="meta",
        adoption_tier="proven",
        matches=500,
    )
    low_bd = maxed_bd.model_copy(update={"level_score": 0.60})
    plv = dict.fromkeys(card_ids, 16)
    tlv = {159000000: 16}

    html_maxed = render_deck_card_html(maxed_bd, card_ids, plv, tlv, {}, est_meta_wr=0.45)
    html_low = render_deck_card_html(low_bd, card_ids, plv, tlv, {}, est_meta_wr=0.31)
    assert "Est. 45% vs meta" not in html_maxed
    assert "Est. 31% vs meta" in html_low

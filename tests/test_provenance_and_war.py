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

    from app.components.data import load_meta_corpus

    loaded_app = load_meta_corpus(legacy_path)
    assert len(loaded_app) == 2
    assert loaded_app[0].resolved_adoption_tier == "unknown"

    # Legacy provenance-less percentiles stay valid and finite.
    pcts = compute_corpus_percentiles(loaded_app)
    assert set(pcts.keys()) == {"legacy_1", "legacy_2"}
    assert pcts["legacy_1"] > pcts["legacy_2"]


def test_streamlit_cold_start_defers_heavy_imports() -> None:
    """Importing app/streamlit_app.py and app/components/data.py must defer heavy ML/OR libs."""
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

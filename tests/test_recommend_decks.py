"""Offline tests for the recommend_decks.py CLI script."""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from typer.testing import CliRunner

from cr_agent.ml import DeckValidityGate, SynergyLightGBMModel
from cr_agent.optimizer import load_seed_meta_decks

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
_FIXTURES_DIR = Path(__file__).resolve().parents[1] / "tests" / "fixtures"


def _load_recommend_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "recommend_decks_test_mod", _SCRIPTS_DIR / "recommend_decks.py"
    )
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["recommend_decks_test_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_recommend_decks_cli_with_parquet_corpus(tmp_path: Path) -> None:
    mod = _load_recommend_module()
    seed_decks = load_seed_meta_decks()
    parquet_path = tmp_path / "meta_decks.parquet"
    rows = [
        {
            "deck_id": d.deck_id,
            "name": d.name,
            "card_ids": list(d.card_ids),
            "required_evo_card_ids": list(d.required_evo_card_ids),
            "required_hero_card_ids": list(d.required_hero_card_ids),
            "tower_troop_id": d.tower_troop_id,
            "archetype": d.resolved_archetype.value,
            "wins": d.wins,
            "matches": d.matches,
        }
        for d in seed_decks
    ]
    pd.DataFrame(rows).to_parquet(parquet_path, index=False)

    runner = CliRunner()
    cli_result = runner.invoke(
        mod.app,
        [
            "--player-json",
            str(_FIXTURES_DIR / "player.json"),
            "--battlelog-json",
            str(_FIXTURES_DIR / "battlelog.json"),
            "--meta-decks",
            str(parquet_path),
            "--mode",
            "balanced",
            "--no-expand-variants",
            "--top-k",
            "2",
            "--synergy-model",
            str(tmp_path / "missing_synergy.joblib"),
            "--validity-gate",
            str(tmp_path / "missing_gate.joblib"),
        ],
    )
    assert cli_result.exit_code == 0, cli_result.output
    assert "Using DefaultSynergyScorer fallback" in cli_result.output
    assert "Solver status: OPTIMAL" in cli_result.output
    assert "Set #1 | Q_set=" in cli_result.output
    assert "Set #2 | Q_set=" in cli_result.output
    assert "unique_cards=32" in cli_result.output
    assert "Pillars: M=" in cli_result.output
    assert "(Lv" in cli_result.output
    assert "https://link.clashroyale.com/en?clashroyale://copyDeck?deck=" in cli_result.output

    # When both artifacts exist, CLI automatically uses HybridSynergyScorer.
    rng = random.Random(5)
    match_rows = []
    for idx in range(60):
        d_a, d_b = rng.sample(seed_decks, 2)
        match_rows.append(
            {
                "match_id": f"m_{idx}",
                "battle_time_sec": 1_766_000_000 + idx * 60,
                "pool": "equal_level",
                "deck_a": sorted(d_a.card_ids),
                "deck_b": sorted(d_b.card_ids),
                "evo_a": sorted(d_a.required_evo_card_ids),
                "evo_b": sorted(d_b.required_evo_card_ids),
                "hero_a": sorted(d_a.required_hero_card_ids),
                "hero_b": sorted(d_b.required_hero_card_ids),
                "levels_a": [16] * 8,
                "levels_b": [16] * 8,
                "tower_a": d_a.tower_troop_id,
                "tower_b": d_b.tower_troop_id,
                "tower_level_a": 16,
                "tower_level_b": 16,
                "winner": rng.randint(0, 1),
            }
        )
    equal_df = pd.DataFrame(match_rows)
    model_a = SynergyLightGBMModel(lgbm_params={"n_estimators": 15, "num_leaves": 15})
    train_df, _ = model_a.fit(equal_df, val_fraction=0.2)
    gate = DeckValidityGate().fit(train_df)
    model_path = tmp_path / "synergy_lgbm.joblib"
    gate_path = tmp_path / "validity_gate.joblib"
    model_a.save(model_path)
    gate.save(gate_path)

    hybrid_result = runner.invoke(
        mod.app,
        [
            "--player-json",
            str(_FIXTURES_DIR / "player.json"),
            "--battlelog-json",
            str(_FIXTURES_DIR / "battlelog.json"),
            "--meta-decks",
            str(parquet_path),
            "--mode",
            "general",
            "--synergy-model",
            str(model_path),
            "--validity-gate",
            str(gate_path),
        ],
    )
    assert hybrid_result.exit_code == 0, hybrid_result.output
    assert "Using HybridSynergyScorer" in hybrid_result.output
    assert "Solver status: OPTIMAL" in hybrid_result.output
    assert "EVO" in hybrid_result.output or "HERO" in hybrid_result.output

    # Multi-format CLI: Ladder (default top-3) and Seasonal Arena with --exclude-current-deck.
    ladder_result = runner.invoke(
        mod.app,
        [
            "--player-json",
            str(_FIXTURES_DIR / "player.json"),
            "--battlelog-json",
            str(_FIXTURES_DIR / "battlelog.json"),
            "--meta-decks",
            str(parquet_path),
            "--format",
            "ladder",
            "--mode",
            "general",
            "--no-expand-variants",
            "--synergy-model",
            str(tmp_path / "missing_synergy.joblib"),
            "--validity-gate",
            str(tmp_path / "missing_gate.joblib"),
        ],
    )
    assert ladder_result.exit_code == 0, ladder_result.output
    assert "Option #1 | Q=" in ladder_result.output
    assert "Option #3 | Q=" in ladder_result.output
    assert "unique_cards=8" in ladder_result.output

    arena2_result = runner.invoke(
        mod.app,
        [
            "--player-json",
            str(_FIXTURES_DIR / "player.json"),
            "--battlelog-json",
            str(_FIXTURES_DIR / "battlelog.json"),
            "--meta-decks",
            str(parquet_path),
            "--format",
            "seasonal_arena",
            "--exclude-current-deck",
            "--mode",
            "general",
            "--no-expand-variants",
            "--synergy-model",
            str(tmp_path / "missing_synergy.joblib"),
            "--validity-gate",
            str(tmp_path / "missing_gate.joblib"),
        ],
    )
    assert arena2_result.exit_code == 0, arena2_result.output
    assert "Excluding 8 current-deck card(s)" in arena2_result.output
    assert "unique_cards=16" in arena2_result.output
    for excluded_name in (
        "Goblin Drill",
        "Knight",
        "Giant Snowball",
        "Goblin Demolisher",
        "Fire Spirit",
        "Skeletons",
        "Poison",
        "Tesla",
    ):
        assert f"{excluded_name} (Lv" not in arena2_result.output

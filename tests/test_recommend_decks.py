"""Offline tests for the recommend_decks.py CLI script."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from typer.testing import CliRunner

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
        ],
    )
    assert cli_result.exit_code == 0, cli_result.output
    assert "Solver status: OPTIMAL" in cli_result.output
    assert "Set #1 | Q_set=" in cli_result.output
    assert "Set #2 | Q_set=" in cli_result.output
    assert "unique_cards=32" in cli_result.output
    assert "Pillars: M=" in cli_result.output
    assert "https://link.clashroyale.com/en?clashroyale://copyDeck?deck=" in cli_result.output

"""Offline unit tests for LightGBM Model A, Model B calibrator, and error analysis."""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cr_agent.domain import classify_deck_archetype
from cr_agent.ml import (
    LEVEL_DIFF_FEATURE_NAMES,
    LevelCalibratorModel,
    LightGBMSynergyScorer,
    SynergyLightGBMModel,
    compute_level_diff_features,
    run_error_analysis,
)
from cr_agent.models import PlayerProfile
from cr_agent.optimizer import load_seed_meta_decks
from cr_agent.profiler import profile_playstyle
from cr_agent.scoring import evaluate_deck

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _build_synthetic_matches(
    *,
    n_equal: int = 120,
    n_unequal: int = 80,
    seed: int = 7,
) -> pd.DataFrame:
    rng = random.Random(seed)
    decks = load_seed_meta_decks()
    # Give first half of seed corpus higher intrinsic equal-level win bias for learnable signal.
    strength = {
        deck.deck_id: (1.2 if idx < len(decks) // 2 else -1.2)
        for idx, deck in enumerate(decks)
    }
    rows: list[dict[str, Any]] = []
    base_ts = 1_766_000_000

    for i in range(n_equal):
        d_a, d_b = rng.sample(decks, 2)
        logit_val = strength[d_a.deck_id] - strength[d_b.deck_id]
        prob = 1.0 / (1.0 + np.exp(-logit_val))
        winner = 1 if rng.random() < prob else 0
        rows.append(
            {
                "match_id": f"eq_{i}",
                "battle_time_sec": base_ts + i * 60,
                "pool": "equal_level",
                "tag_a": "#A",
                "tag_b": "#B",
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
                "winner": winner,
                "archetype_a": classify_deck_archetype(d_a.card_ids).value,
                "archetype_b": classify_deck_archetype(d_b.card_ids).value,
            }
        )

    for i in range(n_unequal):
        d_a, d_b = rng.sample(decks, 2)
        lvl_a = rng.choice([12, 13, 14, 15, 16])
        lvl_b = rng.choice([12, 13, 14, 15, 16])
        if lvl_a == lvl_b:
            lvl_a = min(16, lvl_a + 1)
        level_gap = lvl_a - lvl_b
        logit_val = 0.6 * (strength[d_a.deck_id] - strength[d_b.deck_id]) + 0.8 * level_gap
        prob = 1.0 / (1.0 + np.exp(-logit_val))
        winner = 1 if rng.random() < prob else 0
        rows.append(
            {
                "match_id": f"un_{i}",
                "battle_time_sec": base_ts + (n_equal + i) * 60,
                "pool": "unequal_level",
                "tag_a": "#A",
                "tag_b": "#B",
                "deck_a": sorted(d_a.card_ids),
                "deck_b": sorted(d_b.card_ids),
                "evo_a": sorted(d_a.required_evo_card_ids),
                "evo_b": sorted(d_b.required_evo_card_ids),
                "hero_a": sorted(d_a.required_hero_card_ids),
                "hero_b": sorted(d_b.required_hero_card_ids),
                "levels_a": [lvl_a] * 8,
                "levels_b": [lvl_b] * 8,
                "tower_a": d_a.tower_troop_id,
                "tower_b": d_b.tower_troop_id,
                "tower_level_a": lvl_a,
                "tower_level_b": lvl_b,
                "winner": winner,
                "archetype_a": classify_deck_archetype(d_a.card_ids).value,
                "archetype_b": classify_deck_archetype(d_b.card_ids).value,
            }
        )

    return pd.DataFrame(rows)


def _swap_sides(df: pd.DataFrame) -> pd.DataFrame:
    swapped = df.copy()
    for a_col, b_col in (
        ("deck_a", "deck_b"),
        ("evo_a", "evo_b"),
        ("hero_a", "hero_b"),
        ("levels_a", "levels_b"),
        ("tower_a", "tower_b"),
        ("tower_level_a", "tower_level_b"),
        ("archetype_a", "archetype_b"),
    ):
        swapped[a_col] = df[b_col]
        swapped[b_col] = df[a_col]
    return swapped


def test_model_a_symmetry_persistence_and_evaluator_plugin(tmp_path: Path) -> None:
    matches = _build_synthetic_matches(n_equal=120, n_unequal=60)
    equal_df = matches[matches["pool"] == "equal_level"].reset_index(drop=True)

    model_a = SynergyLightGBMModel(
        calibration_method="temperature",
        lgbm_params={"n_estimators": 40, "num_leaves": 15},
    )
    _, val_eq = model_a.fit(equal_df, val_fraction=0.2)
    assert not val_eq.empty

    probs_ab = model_a.predict_proba(val_eq)
    probs_ba = model_a.predict_proba(_swap_sides(val_eq))
    assert np.allclose(probs_ab + probs_ba, 1.0, atol=1e-9)

    save_path = tmp_path / "synergy_lgbm.joblib"
    model_a.save(save_path)
    scorer = LightGBMSynergyScorer.from_path(save_path)

    seed_decks = load_seed_meta_decks()
    sample_deck = seed_decks[0]
    score = scorer.score(sample_deck)
    assert 0.0 <= score <= 1.0

    # Plug directly into Phase 2 evaluator via SynergyScorer protocol.
    player = PlayerProfile.model_validate(
        {
            "tag": "#2PP",
            "name": "Tester",
            "expLevel": 60,
            "kingTowerLevel": 16,
            "trophies": 9000,
            "bestTrophies": 9000,
            "wins": 100,
            "losses": 100,
            "battleCount": 200,
            "cards": [
                {
                    "id": cid,
                    "name": f"C{cid}",
                    "level": 16,
                    "maxLevel": 16,
                    "rarity": "common",
                }
                for cid in sample_deck.card_ids
            ],
            "supportCards": [
                {
                    "id": sample_deck.tower_troop_id,
                    "name": "Tower Princess",
                    "level": 16,
                    "maxLevel": 16,
                    "rarity": "common",
                }
            ],
        }
    )
    # Wait: sample_deck has mixed rarities, so normalize using cards.json rarities would be cleaner;
    # here use evaluate_deck directly with a simple common deck from cards fixture check.
    _ = player
    common_deck = sample_deck.model_copy(
        update={
            "card_ids": tuple(range(26000000, 26000008)),
            "required_evo_card_ids": (),
            "required_hero_card_ids": (),
        }
    )
    common_player = PlayerProfile.model_validate(
        {
            "tag": "#2PP",
            "name": "Tester",
            "expLevel": 60,
            "kingTowerLevel": 16,
            "trophies": 9000,
            "bestTrophies": 9000,
            "wins": 100,
            "losses": 100,
            "battleCount": 200,
            "cards": [
                {
                    "id": cid,
                    "name": f"C{cid}",
                    "level": 16,
                    "maxLevel": 16,
                    "rarity": "common",
                }
                for cid in common_deck.card_ids
            ],
            "supportCards": [
                {
                    "id": common_deck.tower_troop_id,
                    "name": "Tower Princess",
                    "level": 16,
                    "maxLevel": 16,
                    "rarity": "common",
                }
            ],
        }
    )
    breakdown = evaluate_deck(
        common_deck,
        common_player,
        profile_playstyle(common_player, []),
        meta_percentile=0.5,
        synergy_scorer=scorer,
    )
    assert breakdown.synergy_report is not None
    raw_s = scorer.score(common_deck)
    severe_penalty = 0.0
    for msg in breakdown.synergy_report.anti_synergies:
        if msg.startswith(("Deck lacks a win condition", "Deck has no spells")):
            severe_penalty += 0.20
        elif msg.startswith(
            (
                "Deck lacks a tank killer, reset, or defensive building",
                "Heavy deck lacks reset or defensive building",
                "Heavy elixir curve",
                "High starting-hand brick risk",
            )
        ):
            severe_penalty += 0.08
    expected_s = (
        raw_s
        if raw_s < 0.05
        else max(
            0.0,
            min(
                1.0,
                0.75 * raw_s
                + 0.25 * breakdown.synergy_report.domain_synergy_score
                - severe_penalty,
            ),
        )
    )
    assert breakdown.synergy_score == pytest.approx(expected_s, abs=1e-4)


@pytest.mark.parametrize("backend", ["lightgbm", "logistic"])
def test_model_b_monotonicity_and_error_analysis(tmp_path: Path, backend: str) -> None:
    matches = _build_synthetic_matches(n_equal=100, n_unequal=80)
    equal_df = matches[matches["pool"] == "equal_level"].reset_index(drop=True)
    unequal_df = matches[matches["pool"] == "unequal_level"].reset_index(drop=True)

    model_a = SynergyLightGBMModel(lgbm_params={"n_estimators": 30, "num_leaves": 15})
    _, val_eq = model_a.fit(equal_df, val_fraction=0.2)

    model_b = LevelCalibratorModel(model_a, backend=backend)  # type: ignore[arg-type]
    _, val_un = model_b.fit(unequal_df, val_fraction=0.2)

    # Monotonicity check: strictly larger positive level/evo advantage cannot reduce delta logit.
    n_feats = len(LEVEL_DIFF_FEATURE_NAMES)
    grid = np.array(
        [
            [-2.0] * n_feats,
            [0.0] * n_feats,
            [2.0] * n_feats,
        ],
        dtype=np.float32,
    )
    deltas = model_b.predict_delta_logit_from_features(grid)
    assert deltas[0] <= deltas[1] + 1e-9 <= deltas[2] + 2e-9

    assert compute_level_diff_features(val_un).shape == (len(val_un), n_feats)

    save_path = tmp_path / f"cal_{backend}.joblib"
    model_b.save(save_path)
    reloaded = LevelCalibratorModel.load(save_path)
    assert np.allclose(reloaded.predict_proba(val_un), model_b.predict_proba(val_un))

    report = run_error_analysis(
        model_a,
        model_b,
        val_eq,
        val_un,
        load_seed_meta_decks(),
        sanity_count=30,
    )
    for key in ("n", "log_loss", "brier", "ece", "auroc"):
        assert key in report["model_a_equal_val"]
        assert key in report["model_b_unequal_val"]
    assert 0.0 <= report["anti_bullshit"]["auroc"] <= 1.0
    assert set(report["slices"].keys()) == {
        "by_archetype",
        "by_evo_count",
        "by_seen_status",
        "by_level_gap",
    }


def test_train_baseline_script_end_to_end(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "train_baseline_test_mod", _SCRIPTS_DIR / "train_baseline.py"
    )
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_baseline_test_mod"] = mod
    spec.loader.exec_module(mod)

    matches = _build_synthetic_matches(n_equal=80, n_unequal=60)
    parquet_path = tmp_path / "matches.parquet"
    matches.to_parquet(parquet_path, index=False)
    reloaded_matches = pd.read_parquet(parquet_path)

    report = mod.train_and_evaluate(
        reloaded_matches,
        load_seed_meta_decks(),
        models_dir=tmp_path / "models",
    )
    assert (tmp_path / "models" / "synergy_lgbm.joblib").exists()
    assert (tmp_path / "models" / "validity_gate.joblib").exists()
    assert (tmp_path / "models" / "level_calibrator.joblib").exists()
    assert (tmp_path / "models" / "error_analysis.json").exists()
    assert report["anti_bullshit"]["n_broken"] == 50

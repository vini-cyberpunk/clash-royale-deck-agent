"""Offline unit tests for DeckValidityGate and HybridSynergyScorer."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cr_agent.ml import (
    DeckValidityGate,
    HybridSynergyScorer,
    SynergyLightGBMModel,
    build_anti_bullshit_benchmark,
)
from cr_agent.optimizer import load_seed_meta_decks


def _synthetic_equal_df(n_matches: int = 120, seed: int = 13) -> pd.DataFrame:
    rng = random.Random(seed)
    decks = load_seed_meta_decks()
    rows: list[dict[str, Any]] = []
    for i in range(n_matches):
        d_a, d_b = rng.sample(decks, 2)
        rows.append(
            {
                "match_id": f"eq_{i}",
                "battle_time_sec": 1_766_000_000 + i * 60,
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
    return pd.DataFrame(rows)


def test_validity_gate_separates_real_from_broken_and_persists(tmp_path: Path) -> None:
    equal_df = _synthetic_equal_df(n_matches=120)
    gate = DeckValidityGate().fit(equal_df)

    seed_decks = load_seed_meta_decks()
    real_decks, broken_decks = build_anti_bullshit_benchmark(seed_decks, count=40, seed=42)

    real_probs = gate.predict_proba_decks(real_decks)
    broken_probs = gate.predict_proba_decks(broken_decks)
    assert float(real_probs.mean()) > float(broken_probs.mean()) + 0.30
    assert float(real_probs.mean()) > 0.70
    assert float(broken_probs.mean()) < 0.30

    save_path = tmp_path / "validity_gate.joblib"
    gate.save(save_path)
    reloaded = DeckValidityGate.load(save_path)
    assert np.allclose(reloaded.predict_proba_decks(real_decks), real_probs)


def test_hybrid_synergy_scorer_gates_matchup_scores(tmp_path: Path) -> None:
    equal_df = _synthetic_equal_df(n_matches=100)
    model_a = SynergyLightGBMModel(lgbm_params={"n_estimators": 20, "num_leaves": 15})
    train_df, val_df = model_a.fit(equal_df, val_fraction=0.2)
    gate = DeckValidityGate().fit(train_df)

    model_path = tmp_path / "synergy_lgbm.joblib"
    gate_path = tmp_path / "validity_gate.joblib"
    model_a.save(model_path)
    gate.save(gate_path)

    hybrid = HybridSynergyScorer.from_paths(model_path, gate_path)
    assert hybrid.seen_deck_keys == model_a.seen_deck_keys
    assert np.allclose(hybrid.predict_proba(val_df), model_a.predict_proba(val_df))

    seed_decks = load_seed_meta_decks()
    real_decks, broken_decks = build_anti_bullshit_benchmark(seed_decks, count=20, seed=7)
    real_scores = [hybrid.score(d) for d in real_decks]
    broken_scores = [hybrid.score(d) for d in broken_decks]
    assert all(0.0 <= s <= 1.0 for s in real_scores + broken_scores)
    assert sum(real_scores) / len(real_scores) > sum(broken_scores) / len(broken_scores)
    assert hybrid.score(seed_decks[0]) == pytest.approx(
        model_a.score_single_deck(seed_decks[0]) * gate.predict_proba_cards(seed_decks[0].card_ids)
    )


def test_validity_gate_scale_invariant_with_repeated_popular_decks() -> None:
    """Repeating popular decks 40x in raw logs must yield identical validity probabilities."""
    base_df = _synthetic_equal_df(n_matches=80, seed=19)
    repeated_df = pd.concat([base_df] + [base_df.iloc[:10]] * 40, ignore_index=True)

    gate_base = DeckValidityGate().fit(base_df)
    gate_repeated = DeckValidityGate().fit(repeated_df)

    seed_decks = load_seed_meta_decks()
    real_decks, broken_decks = build_anti_bullshit_benchmark(seed_decks, count=30, seed=42)
    base_probs = gate_base.predict_proba_decks(real_decks)
    rep_probs = gate_repeated.predict_proba_decks(real_decks)
    broken_probs = gate_repeated.predict_proba_decks(broken_decks)

    assert np.allclose(rep_probs, base_probs, atol=1e-6)
    assert float(rep_probs.mean()) > 0.65
    assert float(np.median(rep_probs)) > 0.70
    assert float(broken_probs.mean()) < 0.25


def test_score_batch_matches_single_deck_score_within_1e6() -> None:
    equal_df = _synthetic_equal_df(n_matches=100, seed=29)
    model_a = SynergyLightGBMModel(lgbm_params={"n_estimators": 20, "num_leaves": 15})
    train_df, _ = model_a.fit(equal_df, val_fraction=0.2)
    gate = DeckValidityGate().fit(train_df)
    hybrid = HybridSynergyScorer(model_a, gate)

    seed_decks = load_seed_meta_decks()
    assert model_a.score_batch([]) == []
    assert gate.score_batch([]) == []
    assert hybrid.score_batch([]) == []

    m_batch = model_a.score_batch(seed_decks)
    m_single = [model_a.score_single_deck(d) for d in seed_decks]
    assert np.allclose(m_batch, m_single, atol=1e-6)

    g_batch = gate.score_batch(seed_decks)
    g_single = [gate.predict_proba_cards(d.card_ids) for d in seed_decks]
    assert np.allclose(g_batch, g_single, atol=1e-6)

    h_batch = hybrid.score_batch(seed_decks)
    h_single = [hybrid.score(d) for d in seed_decks]
    assert np.allclose(h_batch, h_single, atol=1e-6)

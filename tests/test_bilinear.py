"""Offline unit tests for the skew-symmetric bilinear equal-level matchup model."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from cr_agent.ml import (
    DeckValidityGate,
    HybridSynergyScorer,
    SkewSymmetricBilinearModel,
    SynergyLightGBMModel,
)
from cr_agent.scoring import MetaDeck

# Three disjoint 8-card synthetic decks to construct a pure rock-paper-scissors cycle:
# D0 beats D1, D1 beats D2, D2 beats D0 (main effects are all mathematically 0!).
_D0 = [26000000, 26000001, 26000002, 26000003, 26000004, 26000005, 26000006, 26000007]
_D1 = [26000008, 26000009, 26000010, 26000011, 26000012, 26000013, 26000014, 26000015]
_D2 = [26000016, 26000017, 26000018, 26000019, 26000020, 26000021, 26000022, 26000023]
_RPS_DECKS = (_D0, _D1, _D2)


def _rps_df(*, n_matches: int = 360, seed: int = 11) -> pd.DataFrame:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    base_ts = 1_766_000_000
    for i in range(n_matches):
        idx_a, idx_b = rng.sample((0, 1, 2), 2)
        # Cyclic dominance: 0 > 1 > 2 > 0
        a_beats_b = (idx_a - idx_b) % 3 == 2
        prob_a = 0.85 if a_beats_b else 0.15
        rows.append(
            {
                "match_id": f"rps_{i}",
                "battle_time_sec": base_ts + i * 60,
                "pool": "equal_level",
                "tag_a": "#A",
                "tag_b": "#B",
                "deck_a": list(_RPS_DECKS[idx_a]),
                "deck_b": list(_RPS_DECKS[idx_b]),
                "evo_a": [_RPS_DECKS[idx_a][0]],
                "evo_b": [_RPS_DECKS[idx_b][0]],
                "hero_a": [],
                "hero_b": [],
                "tower_a": 159000000,
                "tower_b": 159000000,
                "winner": 1 if rng.random() < prob_a else 0,
                "archetype_a": "cycle",
                "archetype_b": "cycle",
            }
        )
    return pd.DataFrame(rows)


def _swap_sides(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for a_col, b_col in (
        ("deck_a", "deck_b"),
        ("evo_a", "evo_b"),
        ("hero_a", "hero_b"),
        ("tower_a", "tower_b"),
        ("archetype_a", "archetype_b"),
    ):
        out[a_col], out[b_col] = df[b_col].copy(), df[a_col].copy()
    out["winner"] = 1 - df["winner"]
    return out


def test_bilinear_learns_pure_rock_paper_scissors_and_is_antisymmetric() -> None:
    df = _rps_df(n_matches=360, seed=11)
    model = SkewSymmetricBilinearModel()
    _, test_df = model.fit(df, val_fraction=0.2)

    probs = model.predict_proba(test_df)
    swapped_probs = model.predict_proba(_swap_sides(test_df))
    assert np.allclose(probs + swapped_probs, 1.0, atol=1e-12)

    y_test = test_df["winner"].to_numpy(dtype=np.int64)
    # Oracle AUROC ceiling for 0.85/0.15 labels is 0.85; verify both AUC and all 3 cyclic edges.
    assert roc_auc_score(y_test, probs) > 0.75
    edges = pd.DataFrame(
        [
            {
                "deck_a": list(_RPS_DECKS[a]),
                "deck_b": list(_RPS_DECKS[b]),
                "evo_a": [_RPS_DECKS[a][0]],
                "evo_b": [_RPS_DECKS[b][0]],
                "hero_a": [],
                "hero_b": [],
                "tower_a": 159000000,
                "tower_b": 159000000,
                "archetype_a": "cycle",
                "archetype_b": "cycle",
            }
            for a, b in ((0, 1), (1, 2), (2, 0))
        ]
    )
    edge_probs = model.predict_proba(edges)
    assert all(p > 0.80 for p in edge_probs)


def test_bilinear_closed_form_score_batch_matches_exact_opponent_average() -> None:
    df = _rps_df(n_matches=180, seed=19)
    model = SkewSymmetricBilinearModel(refit_on_dev=False)
    dev_df, _ = model.fit(df, val_fraction=0.2)

    cand = MetaDeck(
        deck_id="d0",
        name="D0",
        card_ids=tuple(_D0),
        tower_troop_id=159000000,
        wins=10,
        matches=20,
    )
    # Recompute exact mean logit against all inner-train opponent decks using predict_raw_logit.
    train_len = int(len(dev_df) * 0.75)
    inner_train = dev_df.sort_values("battle_time_sec", kind="mergesort").iloc[:train_len]
    opp_rows: list[dict[str, Any]] = []
    for side in ("a", "b"):
        for row in inner_train.itertuples(index=False):
            opp_rows.append(
                {
                    "deck_a": list(_D0),
                    "deck_b": list(getattr(row, f"deck_{side}")),
                    "evo_a": [],
                    "evo_b": list(getattr(row, f"evo_{side}")),
                    "hero_a": [],
                    "hero_b": list(getattr(row, f"hero_{side}")),
                    "tower_a": 159000000,
                    "tower_b": int(getattr(row, f"tower_{side}")),
                    "archetype_a": cand.resolved_archetype.value,
                    "archetype_b": str(getattr(row, f"archetype_{side}")),
                }
            )
    expected_prob = float(1.0 / (1.0 + np.exp(-model.predict_logit(pd.DataFrame(opp_rows)).mean())))
    got_prob = model.score_batch([cand])[0]
    assert got_prob == pytest.approx(expected_prob, abs=1e-9)


def test_hybrid_scorer_loads_bilinear_and_legacy_lgbm(tmp_path: Path) -> None:
    df = _rps_df(n_matches=150, seed=5)
    gate = DeckValidityGate().fit(df)
    gate_path = tmp_path / "validity_gate.joblib"
    gate.save(gate_path)

    bi = SkewSymmetricBilinearModel()
    bi.fit(df, val_fraction=0.2)
    bi_path = tmp_path / "bi.joblib"
    bi.save(bi_path)

    lgb = SynergyLightGBMModel(lgbm_params={"n_estimators": 10})
    lgb.fit(df, val_fraction=0.2)
    lgb_path = tmp_path / "lgb.joblib"
    lgb.save(lgb_path)

    hs_bi = HybridSynergyScorer.from_paths(bi_path, gate_path)
    hs_lgb = HybridSynergyScorer.from_paths(lgb_path, gate_path)
    cand = MetaDeck(
        deck_id="d1",
        name="D1",
        card_ids=tuple(_D1),
        tower_troop_id=159000000,
        wins=10,
        matches=20,
    )
    assert 0.0 <= hs_bi.score(cand) <= 1.0
    assert 0.0 <= hs_lgb.score(cand) <= 1.0


def test_level_calibrator_estimate_win_rate_vs_meta_monotonic() -> None:
    from cr_agent.ml.level_calibrator import LevelCalibratorModel

    eq_df = _rps_df(n_matches=120, seed=3)
    bi = SkewSymmetricBilinearModel()
    bi.fit(eq_df, val_fraction=0.2)

    rng = random.Random(7)
    un_rows: list[dict[str, Any]] = []
    for i in range(160):
        lvl_a = rng.choice([12, 13, 14, 15, 16])
        lvl_b = rng.choice([12, 13, 14, 15, 16])
        if lvl_a == lvl_b:
            lvl_a = min(16, lvl_a + 1)
        prob_a = float(1.0 / (1.0 + np.exp(-0.9 * (lvl_a - lvl_b))))
        un_rows.append(
            {
                "match_id": f"un_{i}",
                "battle_time_sec": 1_766_100_000 + i * 60,
                "pool": "unequal_level",
                "tag_a": "#A",
                "tag_b": "#B",
                "deck_a": list(_D0),
                "deck_b": list(_D1),
                "evo_a": [_D0[0]],
                "evo_b": [_D1[0]],
                "hero_a": [],
                "hero_b": [],
                "levels_a": [lvl_a] * 8,
                "levels_b": [lvl_b] * 8,
                "tower_a": 159000000,
                "tower_b": 159000000,
                "tower_level_a": lvl_a,
                "tower_level_b": lvl_b,
                "winner": 1 if rng.random() < prob_a else 0,
                "archetype_a": "cycle",
                "archetype_b": "cycle",
            }
        )
    cal = LevelCalibratorModel(bi, backend="logistic")
    cal.fit(pd.DataFrame(un_rows), val_fraction=0.2)

    cand = MetaDeck(
        deck_id="d0",
        name="D0",
        card_ids=tuple(_D0),
        tower_troop_id=159000000,
        wins=10,
        matches=20,
    )
    opp = MetaDeck(
        deck_id="d1",
        name="D1",
        card_ids=tuple(_D1),
        tower_troop_id=159000000,
        wins=10,
        matches=20,
    )
    wr_16 = cal.estimate_win_rate_vs_meta(
        cand, [opp], {c: 16 for c in _D0}, {159000000: 16}, target_level=16
    )
    wr_13 = cal.estimate_win_rate_vs_meta(
        cand, [opp], {c: 13 for c in _D0}, {159000000: 13}, target_level=16
    )
    wr_boost = cal.estimate_win_rate_vs_meta(
        cand, [opp], {c: 13 for c in _D0}, {159000000: 13}, target_level=16, min_card_level=15
    )
    assert wr_16 is not None
    assert wr_13 is not None
    assert wr_boost is not None
    assert wr_16 > wr_boost > wr_13


def test_estimate_win_rate_aligns_unsorted_cards_and_picks_by_volume() -> None:
    from cr_agent.ml.level_calibrator import LevelCalibratorModel

    eq_df = _rps_df(n_matches=120, seed=3)
    bi = SkewSymmetricBilinearModel()
    bi.fit(eq_df, val_fraction=0.2)

    rng = random.Random(9)
    un_rows: list[dict[str, Any]] = []
    for i in range(160):
        lvl_a = rng.choice([12, 14, 16])
        lvl_b = rng.choice([12, 14, 16])
        if lvl_a == lvl_b:
            lvl_a = min(16, lvl_a + 1)
        prob_a = float(1.0 / (1.0 + np.exp(-0.9 * (lvl_a - lvl_b))))
        un_rows.append(
            {
                "match_id": f"un_align_{i}",
                "battle_time_sec": 1_766_100_000 + i * 60,
                "pool": "unequal_level",
                "tag_a": "#A",
                "tag_b": "#B",
                "deck_a": list(_D0),
                "deck_b": list(_D1),
                "evo_a": [_D0[0]],
                "evo_b": [_D1[0]],
                "hero_a": [],
                "hero_b": [],
                "levels_a": [lvl_a] * 8,
                "levels_b": [lvl_b] * 8,
                "tower_a": 159000000,
                "tower_b": 159000000,
                "tower_level_a": lvl_a,
                "tower_level_b": lvl_b,
                "winner": 1 if rng.random() < prob_a else 0,
                "archetype_a": "cycle",
                "archetype_b": "cycle",
            }
        )
    cal = LevelCalibratorModel(bi, backend="logistic")
    cal.fit(pd.DataFrame(un_rows), val_fraction=0.2)

    # Unsorted card_ids with varying levels must match sorted card_ids identically.
    levels = {cid: 12 + (idx % 5) for idx, cid in enumerate(_D0)}
    cand_sorted = MetaDeck(
        deck_id="ds", name="S", card_ids=tuple(sorted(_D0)), tower_troop_id=159000000,
        wins=10, matches=20,
    )
    cand_rev = cand_sorted.model_copy(
        update={"deck_id": "dr", "card_ids": tuple(reversed(sorted(_D0)))}
    )
    low_vol_outlier = MetaDeck(
        deck_id="outlier", name="Out", card_ids=tuple(_D2), tower_troop_id=159000000,
        wins=19, matches=20,
    )
    high_vol_staple = MetaDeck(
        deck_id="staple", name="Sta", card_ids=tuple(_D1), tower_troop_id=159000000,
        wins=1000, matches=2000,
    )
    wr_sorted = cal.estimate_win_rate_vs_meta(
        cand_sorted, [low_vol_outlier, high_vol_staple], levels, {159000000: 16},
        target_level=16, max_opponents=1,
    )
    wr_rev = cal.estimate_win_rate_vs_meta(
        cand_rev, [low_vol_outlier, high_vol_staple], levels, {159000000: 16},
        target_level=16, max_opponents=1,
    )
    wr_only_staple = cal.estimate_win_rate_vs_meta(
        cand_sorted, [high_vol_staple], levels, {159000000: 16},
        target_level=16, max_opponents=1,
    )
    assert wr_sorted is not None
    assert wr_rev is not None
    assert wr_only_staple is not None
    assert wr_sorted == pytest.approx(wr_rev, abs=1e-9)
    assert wr_sorted == pytest.approx(wr_only_staple, abs=1e-9)

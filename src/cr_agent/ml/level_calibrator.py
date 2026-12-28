"""Model B: monotonic level & Evo disparity calibrator anchored on Model A logits."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from cr_agent.ml.bilinear import SkewSymmetricBilinearModel
from cr_agent.ml.features import (
    LEVEL_DIFF_FEATURE_NAMES,
    Float32Array,
    Float64Array,
    compute_level_diff_features,
    sigmoid,
    temporal_train_val_split,
)
from cr_agent.ml.synergy_lgbm import SynergyLightGBMModel

CalibratorBackend = Literal["lightgbm", "logistic"]
BaseMatchupModel = SynergyLightGBMModel | SkewSymmetricBilinearModel


class LevelCalibratorModel:
    """Monotonic level & Evo disparity model using Model A logit as ``init_score``."""

    def __init__(
        self,
        base_model: BaseMatchupModel,
        *,
        backend: CalibratorBackend = "lightgbm",
        random_state: int = 42,
        l2_reg: float = 1.0,
    ) -> None:
        self.base_model = base_model
        self.backend: CalibratorBackend = backend
        self.random_state = random_state
        self.l2_reg = l2_reg
        self.lgb_model: lgb.Booster | None = None
        self.logistic_weights: Float64Array | None = None

    def fit(
        self,
        unequal_level_df: pd.DataFrame,
        *,
        val_fraction: float = 0.2,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fit Model B on unequal-level matches with Model A logit as ``init_score``."""
        if unequal_level_df.empty:
            raise ValueError("Cannot fit LevelCalibratorModel on an empty DataFrame")

        train_df, val_df = temporal_train_val_split(unequal_level_df, val_fraction=val_fraction)
        x_train_raw = compute_level_diff_features(train_df)
        y_train_raw = train_df["winner"].to_numpy(dtype=np.int64)
        init_train_raw = self.base_model.predict_logit(train_df)

        # Symmetrize so level advantage is strictly anti-symmetric.
        x_train = np.vstack([x_train_raw, -x_train_raw])
        y_train = np.concatenate([y_train_raw, 1 - y_train_raw])
        init_train = np.concatenate([init_train_raw, -init_train_raw])

        if self.backend == "logistic":
            self._fit_monotonic_logistic(x_train, y_train, init_train)
            self.lgb_model = None
            return train_df, val_df

        train_ds = lgb.Dataset(
            x_train,
            label=y_train,
            init_score=init_train,
            feature_name=list(LEVEL_DIFF_FEATURE_NAMES),
        )
        params: dict[str, Any] = {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.05,
            "num_leaves": 15,
            "min_data_in_leaf": max(5, min(25, max(1, len(x_train) // 8))),
            "monotone_constraints": [1] * len(LEVEL_DIFF_FEATURE_NAMES),
            "lambda_l2": self.l2_reg,
            "seed": self.random_state,
            "num_threads": 1,
            "verbose": -1,
        }

        valid_sets: list[lgb.Dataset] = []
        callbacks: list[Any] = []
        if not val_df.empty and len(val_df) >= 10 and int(val_df["winner"].nunique()) == 2:
            x_val_raw = compute_level_diff_features(val_df)
            y_val_raw = val_df["winner"].to_numpy(dtype=np.int64)
            init_val_raw = self.base_model.predict_logit(val_df)
            x_val = np.vstack([x_val_raw, -x_val_raw])
            y_val = np.concatenate([y_val_raw, 1 - y_val_raw])
            init_val = np.concatenate([init_val_raw, -init_val_raw])
            valid_sets = [
                lgb.Dataset(
                    x_val,
                    label=y_val,
                    init_score=init_val,
                    reference=train_ds,
                    feature_name=list(LEVEL_DIFF_FEATURE_NAMES),
                )
            ]
            callbacks = [lgb.early_stopping(stopping_rounds=20, verbose=False)]

        self.lgb_model = lgb.train(
            params,
            train_ds,
            num_boost_round=150,
            valid_sets=valid_sets if valid_sets else None,
            callbacks=callbacks if callbacks else None,
        )
        self.logistic_weights = None
        return train_df, val_df

    def _fit_monotonic_logistic(
        self,
        x_mat: Float32Array,
        y: np.ndarray[Any, Any],
        init_score: Float64Array,
    ) -> None:
        x64 = np.asarray(x_mat, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64)
        n_features = x64.shape[1]

        def _loss_and_grad(w: Float64Array) -> tuple[float, Float64Array]:
            logits = init_score + x64 @ w
            probs = sigmoid(logits)
            nll = -np.mean(
                y64 * np.log(np.clip(probs, 1e-6, 1.0))
                + (1.0 - y64) * np.log(np.clip(1.0 - probs, 1e-6, 1.0))
            )
            penalty = 0.5 * self.l2_reg * float(np.dot(w, w)) / max(1, len(y64))
            grad = (x64.T @ (probs - y64)) / max(1, len(y64)) + (
                self.l2_reg * w / max(1, len(y64))
            )
            return float(nll + penalty), np.asarray(grad, dtype=np.float64)

        result = minimize(
            _loss_and_grad,
            x0=np.zeros(n_features, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, None)] * n_features,
        )
        self.logistic_weights = np.asarray(result.x, dtype=np.float64)

    def predict_delta_logit_from_features(self, level_diffs: Float32Array) -> Float64Array:
        """Predict additive level/Evo disparity logit adjustment from feature matrix."""
        if self.backend == "logistic":
            if self.logistic_weights is None:
                raise RuntimeError("LevelCalibratorModel has not been fitted yet")
            return np.asarray(
                np.asarray(level_diffs, dtype=np.float64) @ self.logistic_weights,
                dtype=np.float64,
            )
        if self.lgb_model is None:
            raise RuntimeError("LevelCalibratorModel has not been fitted yet")
        return np.asarray(
            self.lgb_model.predict(level_diffs, raw_score=True),
            dtype=np.float64,
        )

    def predict_logit(self, df: pd.DataFrame) -> Float64Array:
        """Predict total calibrated log-odds: ``ModelA_logit + delta_level_logit``."""
        base_logits = self.base_model.predict_logit(df)
        level_diffs = compute_level_diff_features(df)
        return np.asarray(
            base_logits + self.predict_delta_logit_from_features(level_diffs),
            dtype=np.float64,
        )

    def predict_proba(self, df: pd.DataFrame) -> Float64Array:
        """Predict win probability ``P(A beats B)`` accounting for level/Evo disparity."""
        return sigmoid(self.predict_logit(df))

    def estimate_win_rate_vs_meta(
        self,
        deck: Any,
        meta_decks: Sequence[Any],
        player_levels: Mapping[int, int],
        tower_levels: Mapping[int, int],
        *,
        target_level: int = 16,
        min_card_level: int | None = None,
        max_opponents: int = 16,
    ) -> float | None:
        """Estimate real-level expected win rate vs. top meta decks by match volume."""
        if not meta_decks:
            return None
        real_opps = [
            opp for opp in meta_decks if not getattr(opp, "is_substituted", False)
        ]
        pool = real_opps if real_opps else list(meta_decks)
        # Sample highest-volume real meta decks (not tiny-sample win-rate outliers).
        opps = sorted(
            pool,
            key=lambda d: (
                int(getattr(d, "matches", 0)),
                int(getattr(d, "wins", 0)),
                str(getattr(d, "deck_id", "")),
            ),
            reverse=True,
        )[: max(1, max_opponents)]
        # Keep card IDs and levels aligned by sorting pairs together on card_id.
        sorted_pairs = sorted((int(cid), player_levels.get(int(cid), 11)) for cid in deck.card_ids)
        deck_a_sorted = [cid for cid, _ in sorted_pairs]
        lvl_a = [
            max(raw_lvl, min_card_level) if min_card_level is not None else raw_lvl
            for _, raw_lvl in sorted_pairs
        ]
        tt_raw = tower_levels.get(int(deck.tower_troop_id), 11)
        tt_lvl_a = max(tt_raw, min_card_level) if min_card_level is not None else tt_raw
        rows: list[dict[str, object]] = []
        weights: list[float] = []
        for opp in opps:
            rows.append(
                {
                    "deck_a": deck_a_sorted,
                    "deck_b": sorted(int(c) for c in opp.card_ids),
                    "evo_a": sorted(int(c) for c in getattr(deck, "active_evolutions", ())),
                    "evo_b": sorted(int(c) for c in getattr(opp, "required_evo_card_ids", ())),
                    "hero_a": sorted(int(c) for c in getattr(deck, "active_heroes", ())),
                    "hero_b": sorted(int(c) for c in getattr(opp, "required_hero_card_ids", ())),
                    "levels_a": lvl_a,
                    "levels_b": [target_level] * 8,
                    "tower_a": int(deck.tower_troop_id),
                    "tower_b": int(opp.tower_troop_id),
                    "tower_level_a": tt_lvl_a,
                    "tower_level_b": target_level,
                }
            )
            weights.append(float(max(1, int(getattr(opp, "matches", 1)))))
        probs = self.predict_proba(pd.DataFrame(rows))
        if probs.size == 0:
            return None
        w_arr = np.asarray(weights, dtype=np.float64)
        return float(np.clip(np.average(probs, weights=w_arr), 0.0, 1.0))

    def save(self, path: Path) -> None:
        """Persist fitted calibrator artifact with ``joblib``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> LevelCalibratorModel:
        """Load a previously saved ``LevelCalibratorModel`` artifact."""
        loaded = joblib.load(path)
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected {cls.__name__} in {path}, got {type(loaded).__name__}")
        return loaded


__all__ = [
    "CalibratorBackend",
    "LevelCalibratorModel",
]

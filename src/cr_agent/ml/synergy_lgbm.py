"""Model A: pure-CPU anti-symmetric LightGBM equal-level synergy & matchup model."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import KFold

from cr_agent.ml.features import (
    DECK_FEATURE_DIM,
    Float32Array,
    Float64Array,
    PairwiseSynergyStats,
    build_deck_feature_vector,
    build_deck_matrix,
    build_matchup_features,
    logit,
    sigmoid,
    temporal_train_val_split,
)
from cr_agent.scoring.evaluator import MetaDeck

CalibrationMethod = Literal["temperature", "isotonic"]


def _build_oof_matchup_features(
    train_df: pd.DataFrame,
    *,
    n_splits: int = 5,
    random_state: int = 42,
) -> Float32Array:
    """Build anti-symmetric train features with strictly out-of-fold pairwise stats."""
    n_rows = len(train_df)
    if n_rows < 4:
        neutral = PairwiseSynergyStats()
        return build_matchup_features(train_df, neutral)

    effective_splits = min(n_splits, n_rows)
    kf = KFold(n_splits=effective_splits, shuffle=True, random_state=random_state)
    features = np.zeros((n_rows, DECK_FEATURE_DIM), dtype=np.float32)

    for fold_train_idx, fold_val_idx in kf.split(np.arange(n_rows)):
        fold_stats = PairwiseSynergyStats.fit(train_df.iloc[fold_train_idx])
        features[fold_val_idx] = build_matchup_features(train_df.iloc[fold_val_idx], fold_stats)
    return features


class SynergyLightGBMModel:
    """Anti-symmetric LightGBM binary classifier predicting equal-level ``P(A beats B)``."""

    def __init__(
        self,
        *,
        calibration_method: CalibrationMethod = "temperature",
        n_oof_folds: int = 5,
        random_state: int = 42,
        lgbm_params: dict[str, Any] | None = None,
    ) -> None:
        self.calibration_method: CalibrationMethod = calibration_method
        self.n_oof_folds = n_oof_folds
        self.random_state = random_state
        self.lgbm_params: dict[str, Any] = lgbm_params or {}
        self.synergy_stats: PairwiseSynergyStats = PairwiseSynergyStats()
        self.model: lgb.LGBMClassifier | None = None
        self.temperature: float = 1.0
        self.isotonic: IsotonicRegression | None = None
        self.reference_deck_vector: Float32Array = np.zeros(DECK_FEATURE_DIM, dtype=np.float32)
        self.seen_deck_keys: set[tuple[int, ...]] = set()

    def fit(
        self,
        equal_level_df: pd.DataFrame,
        *,
        val_fraction: float = 0.2,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fit Model A using a strict temporal train/val split. Returns ``(train_df, val_df)``."""
        if equal_level_df.empty:
            raise ValueError("Cannot fit SynergyLightGBMModel on an empty DataFrame")

        train_df, val_df = temporal_train_val_split(equal_level_df, val_fraction=val_fraction)
        self.seen_deck_keys = {
            tuple(sorted(int(c) for c in deck))
            for col in ("deck_a", "deck_b")
            for deck in train_df[col].tolist()
        }

        # Strictly out-of-fold pairwise stats for train; train-only stats for inference.
        x_train_raw = _build_oof_matchup_features(
            train_df,
            n_splits=self.n_oof_folds,
            random_state=self.random_state,
        )
        y_train_raw = train_df["winner"].to_numpy(dtype=np.int64)
        self.synergy_stats = PairwiseSynergyStats.fit(train_df)

        # Reference mean deck vector across train decks for single-deck synergy scoring.
        mat_a = build_deck_matrix(train_df, "a", self.synergy_stats)
        mat_b = build_deck_matrix(train_df, "b", self.synergy_stats)
        self.reference_deck_vector = np.asarray(
            np.vstack([mat_a, mat_b]).mean(axis=0),
            dtype=np.float32,
        )

        # Symmetrize pairs: (A, B) -> y and (B, A) -> 1 - y.
        x_train = np.vstack([x_train_raw, -x_train_raw])
        y_train = np.concatenate([y_train_raw, 1 - y_train_raw])

        default_params: dict[str, Any] = {
            "objective": "binary",
            "n_estimators": 250,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": max(5, min(20, max(1, len(x_train) // 10))),
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": self.random_state,
            "n_jobs": 1,
            "verbose": -1,
        }
        default_params.update(self.lgbm_params)
        classifier = lgb.LGBMClassifier(**default_params)

        use_early_stopping = (
            not val_df.empty
            and len(val_df) >= 10
            and int(val_df["winner"].nunique()) == 2
        )
        if use_early_stopping:
            x_val_raw = build_matchup_features(val_df, self.synergy_stats)
            y_val_raw = val_df["winner"].to_numpy(dtype=np.int64)
            x_val = np.vstack([x_val_raw, -x_val_raw])
            y_val = np.concatenate([y_val_raw, 1 - y_val_raw])
            classifier.fit(
                x_train,
                y_train,
                eval_X=x_val,
                eval_y=y_val,
                callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
            )
        else:
            classifier.fit(x_train, y_train)

        self.model = classifier

        # Fit post-hoc calibration strictly on the temporal validation slice.
        if not val_df.empty and int(val_df["winner"].nunique()) == 2:
            val_raw_logits = self.predict_raw_logit(val_df)
            y_val_cal = val_df["winner"].to_numpy(dtype=np.int64)
            self._fit_calibrator(val_raw_logits, y_val_cal)
        else:
            self.temperature = 1.0
            self.isotonic = None

        return train_df, val_df

    def _fit_calibrator(self, raw_logits: Float64Array, y_true: np.ndarray[Any, Any]) -> None:
        if self.calibration_method == "isotonic":
            iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1.0 - 1e-4)
            iso.fit(raw_logits, y_true)
            self.isotonic = iso
            self.temperature = 1.0
            return

        def _nll(temp: float) -> float:
            probs = np.clip(sigmoid(raw_logits / temp), 1e-6, 1.0 - 1e-6)
            return float(log_loss(y_true, probs, labels=[0, 1]))

        res = minimize_scalar(_nll, bounds=(0.25, 10.0), method="bounded")
        self.temperature = float(res.x) if res.success else 1.0
        self.isotonic = None

    def _require_model(self) -> lgb.LGBMClassifier:
        if self.model is None:
            raise RuntimeError("SynergyLightGBMModel has not been fitted yet")
        return self.model

    def predict_raw_logit_from_matrix(self, x_mat: Float32Array) -> Float64Array:
        """Predict strictly anti-symmetric raw margin logits: ``0.5 * (f(x) - f(-x))``."""
        model = self._require_model()
        raw_pos = np.asarray(model.predict(x_mat, raw_score=True), dtype=np.float64)
        raw_neg = np.asarray(model.predict(-x_mat, raw_score=True), dtype=np.float64)
        return np.asarray(0.5 * (raw_pos - raw_neg), dtype=np.float64)

    def predict_raw_logit(self, df: pd.DataFrame) -> Float64Array:
        """Predict uncalibrated margin logits for matches in ``df``."""
        x_mat = build_matchup_features(df, self.synergy_stats)
        return self.predict_raw_logit_from_matrix(x_mat)

    def calibrate_logits(self, raw_logits: Float64Array) -> Float64Array:
        """Apply post-hoc temperature or isotonic calibration to raw logits."""
        if self.isotonic is not None:
            probs = np.asarray(self.isotonic.predict(raw_logits), dtype=np.float64)
            return logit(probs)
        return np.asarray(raw_logits / max(self.temperature, 1e-6), dtype=np.float64)

    def predict_logit(self, df: pd.DataFrame) -> Float64Array:
        """Predict calibrated equal-level log-odds for ``df``."""
        return self.calibrate_logits(self.predict_raw_logit(df))

    def predict_proba(self, df: pd.DataFrame) -> Float64Array:
        """Predict calibrated equal-level win probabilities ``P(A beats B)``."""
        return sigmoid(self.predict_logit(df))

    def score_single_deck(self, deck: MetaDeck) -> float:
        """Score a single deck vs. the train-fold average deck reference in ``[0, 1]``."""
        return self.score_batch([deck])[0]

    def score_batch(self, decks: Sequence[MetaDeck]) -> list[float]:
        """Vectorized batch synergy scoring for ``decks`` in ``[0, 1]``."""
        if not decks:
            return []
        vecs = [
            build_deck_feature_vector(
                deck.card_ids,
                deck.required_evo_card_ids,
                deck.required_hero_card_ids,
                deck.tower_troop_id,
                self.synergy_stats,
            )
            - self.reference_deck_vector
            for deck in decks
        ]
        diffs = np.asarray(np.vstack(vecs), dtype=np.float32)
        raw_logits = self.predict_raw_logit_from_matrix(diffs)
        probs = np.clip(sigmoid(self.calibrate_logits(raw_logits)), 0.0, 1.0)
        return [float(p) for p in probs]

    def save(self, path: Path) -> None:
        """Persist fitted model artifact with ``joblib``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> SynergyLightGBMModel:
        """Load a previously saved ``SynergyLightGBMModel`` artifact."""
        loaded = joblib.load(path)
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected {cls.__name__} in {path}, got {type(loaded).__name__}")
        return loaded


class LightGBMSynergyScorer:
    """Adapter exposing ``SynergyLightGBMModel`` via Phase 2's ``SynergyScorer`` protocol."""

    def __init__(self, model: SynergyLightGBMModel) -> None:
        self._model = model

    @classmethod
    def from_path(cls, path: Path) -> LightGBMSynergyScorer:
        """Load Model A from disk and wrap it as a ``SynergyScorer``."""
        return cls(SynergyLightGBMModel.load(path))

    def score(self, deck: MetaDeck) -> float:
        """Return Model A synergy score in ``[0.0, 1.0]`` for ``deck``."""
        return self._model.score_single_deck(deck)

    def score_batch(self, decks: Sequence[MetaDeck]) -> list[float]:
        """Return vectorized Model A synergy scores for ``decks``."""
        return self._model.score_batch(decks)


__all__ = [
    "CalibrationMethod",
    "LightGBMSynergyScorer",
    "SynergyLightGBMModel",
]

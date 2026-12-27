"""Pure-CPU skew-symmetric bilinear equal-level Clash Royale matchup model."""

from __future__ import annotations

import inspect
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from cr_agent.domain.cards import DeckArchetype, classify_deck_archetype
from cr_agent.ml.features import (
    CARD_IDS_VOCAB,
    TOWER_TROOP_IDS_VOCAB,
    Float64Array,
    sigmoid,
    temporal_train_val_split,
)
from cr_agent.scoring.evaluator import MetaDeck

_ARCH_VOCAB: Final[tuple[str, ...]] = tuple(sorted(a.value for a in DeckArchetype))
_CARD_INDEX: Final[dict[int, int]] = {cid: idx for idx, cid in enumerate(CARD_IDS_VOCAB)}
_TOWER_INDEX: Final[dict[int, int]] = {tid: idx for idx, tid in enumerate(TOWER_TROOP_IDS_VOCAB)}
_ARCH_INDEX: Final[dict[str, int]] = {arch: idx for idx, arch in enumerate(_ARCH_VOCAB)}

_N_CARDS: Final[int] = len(CARD_IDS_VOCAB)
_N_TOWERS: Final[int] = len(TOWER_TROOP_IDS_VOCAB)
_N_ARCHS: Final[int] = len(_ARCH_VOCAB)

_PAIR_INDEX: Final[dict[tuple[int, int], int]] = {}
for _i in range(_N_CARDS):
    for _j in range(_i + 1, _N_CARDS):
        _PAIR_INDEX[(CARD_IDS_VOCAB[_i], CARD_IDS_VOCAB[_j])] = len(_PAIR_INDEX)
_N_PAIRS: Final[int] = len(_PAIR_INDEX)

_OFF_TOWER: Final[int] = _N_CARDS
_OFF_EVO: Final[int] = _OFF_TOWER + _N_TOWERS
_OFF_HERO: Final[int] = _OFF_EVO + _N_CARDS
_OFF_ARCH: Final[int] = _OFF_HERO + _N_CARDS
_OFF_CROSS: Final[int] = _OFF_ARCH + _N_ARCHS
_TOTAL_FEATURES: Final[int] = _OFF_CROSS + _N_PAIRS

_DEFAULT_C_GRID: Final[tuple[float, ...]] = (0.001, 0.002, 0.004, 0.008, 0.015, 0.03)
_SUPPORTS_ALPHA: Final[bool] = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


def _make_logreg(c_reg: float, *, max_iter: int = 500) -> LogisticRegression:
    kwargs: dict[str, Any] = {
        "fit_intercept": False,
        "max_iter": max_iter,
    }
    if _SUPPORTS_ALPHA:
        kwargs["alpha"] = 1.0 / max(c_reg, 1e-9)
    else:
        kwargs["C"] = c_reg
    return LogisticRegression(**kwargs)


def _encode_matchups_sparse(df: pd.DataFrame) -> csr_matrix:
    """Encode matches into strictly anti-symmetric main + cross-card sparse features."""
    rows_i: list[int] = []
    cols_i: list[int] = []
    vals_i: list[float] = []

    decks_a = df["deck_a"].tolist()
    decks_b = df["deck_b"].tolist()
    evos_a = df["evo_a"].tolist()
    evos_b = df["evo_b"].tolist()
    heroes_a = df["hero_a"].tolist()
    heroes_b = df["hero_b"].tolist()
    towers_a = df["tower_a"].tolist()
    towers_b = df["tower_b"].tolist()
    archs_a = (
        df["archetype_a"].tolist()
        if "archetype_a" in df.columns
        else [classify_deck_archetype(d).value for d in decks_a]
    )
    archs_b = (
        df["archetype_b"].tolist()
        if "archetype_b" in df.columns
        else [classify_deck_archetype(d).value for d in decks_b]
    )

    for r in range(len(df)):
        sa = [int(c) for c in decks_a[r]]
        sb = [int(c) for c in decks_b[r]]
        set_a = set(sa)
        set_b = set(sb)
        for cid in set_a - set_b:
            idx = _CARD_INDEX.get(cid)
            if idx is not None:
                rows_i.append(r)
                cols_i.append(idx)
                vals_i.append(1.0)
        for cid in set_b - set_a:
            idx = _CARD_INDEX.get(cid)
            if idx is not None:
                rows_i.append(r)
                cols_i.append(idx)
                vals_i.append(-1.0)

        ta = int(towers_a[r])
        tb = int(towers_b[r])
        if ta != tb:
            ia = _TOWER_INDEX.get(ta)
            ib = _TOWER_INDEX.get(tb)
            if ia is not None:
                rows_i.append(r)
                cols_i.append(_OFF_TOWER + ia)
                vals_i.append(1.0)
            if ib is not None:
                rows_i.append(r)
                cols_i.append(_OFF_TOWER + ib)
                vals_i.append(-1.0)

        ea = {int(c) for c in evos_a[r]}
        eb = {int(c) for c in evos_b[r]}
        for cid in ea - eb:
            idx = _CARD_INDEX.get(cid)
            if idx is not None:
                rows_i.append(r)
                cols_i.append(_OFF_EVO + idx)
                vals_i.append(1.0)
        for cid in eb - ea:
            idx = _CARD_INDEX.get(cid)
            if idx is not None:
                rows_i.append(r)
                cols_i.append(_OFF_EVO + idx)
                vals_i.append(-1.0)

        ha = {int(c) for c in heroes_a[r]}
        hb = {int(c) for c in heroes_b[r]}
        for cid in ha - hb:
            idx = _CARD_INDEX.get(cid)
            if idx is not None:
                rows_i.append(r)
                cols_i.append(_OFF_HERO + idx)
                vals_i.append(1.0)
        for cid in hb - ha:
            idx = _CARD_INDEX.get(cid)
            if idx is not None:
                rows_i.append(r)
                cols_i.append(_OFF_HERO + idx)
                vals_i.append(-1.0)

        aa = str(archs_a[r])
        ab = str(archs_b[r])
        if aa != ab:
            ia_arch = _ARCH_INDEX.get(aa)
            ib_arch = _ARCH_INDEX.get(ab)
            if ia_arch is not None:
                rows_i.append(r)
                cols_i.append(_OFF_ARCH + ia_arch)
                vals_i.append(1.0)
            if ib_arch is not None:
                rows_i.append(r)
                cols_i.append(_OFF_ARCH + ib_arch)
                vals_i.append(-1.0)

        # Cross-deck skew-symmetric card-vs-card counter matrix (exact cancellation on overlap).
        cross_counts: dict[int, float] = defaultdict(float)
        for ca_id in set_a:
            for cb_id in set_b:
                if ca_id == cb_id:
                    continue
                if ca_id < cb_id:
                    p_idx = _PAIR_INDEX.get((ca_id, cb_id))
                    if p_idx is not None:
                        cross_counts[_OFF_CROSS + p_idx] += 1.0
                else:
                    p_idx = _PAIR_INDEX.get((cb_id, ca_id))
                    if p_idx is not None:
                        cross_counts[_OFF_CROSS + p_idx] -= 1.0
        for col, val in cross_counts.items():
            if val != 0.0:
                rows_i.append(r)
                cols_i.append(col)
                vals_i.append(val)

    return csr_matrix(
        (vals_i, (rows_i, cols_i)),
        shape=(len(df), _TOTAL_FEATURES),
        dtype=np.float32,
    )


def _compute_mean_frequencies(df: pd.DataFrame) -> Float64Array:
    """Compute empirical opponent deck feature means for closed-form single-deck scoring."""
    means = np.zeros(_OFF_CROSS, dtype=np.float64)
    n_decks = 2 * len(df)
    if n_decks == 0:
        return means

    for side in ("a", "b"):
        decks = df[f"deck_{side}"].tolist()
        evos = df[f"evo_{side}"].tolist()
        heroes = df[f"hero_{side}"].tolist()
        towers = df[f"tower_{side}"].tolist()
        arch_col = f"archetype_{side}"
        archs = (
            df[arch_col].tolist()
            if arch_col in df.columns
            else [classify_deck_archetype(d).value for d in decks]
        )
        for r in range(len(df)):
            for raw_cid in set(int(c) for c in decks[r]):
                idx = _CARD_INDEX.get(raw_cid)
                if idx is not None:
                    means[idx] += 1.0
            t_idx = _TOWER_INDEX.get(int(towers[r]))
            if t_idx is not None:
                means[_OFF_TOWER + t_idx] += 1.0
            for raw_cid in set(int(c) for c in evos[r]):
                idx = _CARD_INDEX.get(raw_cid)
                if idx is not None:
                    means[_OFF_EVO + idx] += 1.0
            for raw_cid in set(int(c) for c in heroes[r]):
                idx = _CARD_INDEX.get(raw_cid)
                if idx is not None:
                    means[_OFF_HERO + idx] += 1.0
            a_idx = _ARCH_INDEX.get(str(archs[r]))
            if a_idx is not None:
                means[_OFF_ARCH + a_idx] += 1.0

    means /= float(n_decks)
    return means


class SkewSymmetricBilinearModel:
    """Convex anti-symmetric card-vs-card bilinear model for equal-level matchups.

    Models ``logit P(A beats B) = w^T (x_A - x_B) + x_A^T M x_B`` where ``M = -M^T``
    directly learns rock-paper-scissors card counters with exact anti-symmetry.
    """

    def __init__(
        self,
        *,
        c_grid: tuple[float, ...] = _DEFAULT_C_GRID,
        cal_fraction: float = 0.25,
        refit_on_dev: bool = True,
    ) -> None:
        self.c_grid = c_grid
        self.cal_fraction = cal_fraction
        self.refit_on_dev = refit_on_dev
        self.best_c: float = 0.004
        self.temperature: float = 1.0
        self.weights: Float64Array = np.zeros(_TOTAL_FEATURES, dtype=np.float64)
        self.mean_opponent_freqs: Float64Array = np.zeros(_OFF_CROSS, dtype=np.float64)
        self.card_meta_counter_scores: Float64Array = np.zeros(_N_CARDS, dtype=np.float64)
        self.seen_deck_keys: set[tuple[int, ...]] = set()

    def _refresh_card_counter_cache(self) -> None:
        """Precompute ``(M @ mean_card_freq)`` for O(8) closed-form single-deck scoring."""
        mean_cards = self.mean_opponent_freqs[:_N_CARDS]
        w_cross = self.weights[_OFF_CROSS:]
        scores = np.zeros(_N_CARDS, dtype=np.float64)
        for (c1, c2), p_idx in _PAIR_INDEX.items():
            w = w_cross[p_idx]
            if w == 0.0:
                continue
            i1 = _CARD_INDEX[c1]
            i2 = _CARD_INDEX[c2]
            scores[i1] += w * mean_cards[i2]
            scores[i2] -= w * mean_cards[i1]
        self.card_meta_counter_scores = scores

    def _fit_temperature(self, raw_logits: Float64Array, y_true: np.ndarray[Any, Any]) -> float:
        def _nll(temp: float) -> float:
            probs = np.clip(sigmoid(raw_logits / temp), 1e-6, 1.0 - 1e-6)
            return float(log_loss(y_true, probs, labels=[0, 1]))

        res = minimize_scalar(_nll, bounds=(0.25, 10.0), method="bounded")
        return float(res.x) if res.success else 1.0

    def fit(
        self,
        equal_level_df: pd.DataFrame,
        *,
        val_fraction: float = 0.2,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fit using an honest 3-way chronological split ``(inner_train / cal / untouched test)``.

        Returns ``(dev_df, untouched_test_df)`` so downstream error analysis evaluates
        strictly out-of-sample with zero hyperparameter or temperature leakage.
        """
        if equal_level_df.empty:
            raise ValueError("Cannot fit SkewSymmetricBilinearModel on an empty DataFrame")

        dev_df, test_df = temporal_train_val_split(equal_level_df, val_fraction=val_fraction)
        self.seen_deck_keys = {
            tuple(sorted(int(c) for c in deck))
            for col in ("deck_a", "deck_b")
            for deck in dev_df[col].tolist()
        }

        inner_train_df, cal_df = temporal_train_val_split(dev_df, val_fraction=self.cal_fraction)
        can_tune = (
            len(inner_train_df) >= 20
            and len(cal_df) >= 10
            and int(inner_train_df["winner"].nunique()) == 2
            and int(cal_df["winner"].nunique()) == 2
        )

        if can_tune:
            x_in = _encode_matchups_sparse(inner_train_df)
            y_in = inner_train_df["winner"].to_numpy(dtype=np.int64)
            x_cal = _encode_matchups_sparse(cal_df)
            y_cal = cal_df["winner"].to_numpy(dtype=np.int64)

            best_c = self.c_grid[0]
            best_ll = float("inf")
            best_coef: Float64Array | None = None
            best_cal_logits: Float64Array | None = None

            for c_val in self.c_grid:
                clf = _make_logreg(c_val)
                clf.fit(x_in, y_in)
                coef = np.asarray(clf.coef_[0], dtype=np.float64)
                raw_cal = np.asarray(x_cal @ coef, dtype=np.float64)
                probs_cal = np.clip(sigmoid(raw_cal), 1e-6, 1.0 - 1e-6)
                ll_val = float(log_loss(y_cal, probs_cal, labels=[0, 1]))
                if ll_val < best_ll:
                    best_ll = ll_val
                    best_c = c_val
                    best_coef = coef
                    best_cal_logits = raw_cal

            self.best_c = best_c
            assert best_cal_logits is not None
            self.temperature = self._fit_temperature(best_cal_logits, y_cal)

            if self.refit_on_dev:
                x_dev = _encode_matchups_sparse(dev_df)
                y_dev = dev_df["winner"].to_numpy(dtype=np.int64)
                clf_dev = _make_logreg(best_c)
                clf_dev.fit(x_dev, y_dev)
                self.weights = np.asarray(clf_dev.coef_[0], dtype=np.float64)
                self.mean_opponent_freqs = _compute_mean_frequencies(dev_df)
            else:
                assert best_coef is not None
                self.weights = best_coef
                self.mean_opponent_freqs = _compute_mean_frequencies(inner_train_df)
        else:
            x_dev = _encode_matchups_sparse(dev_df)
            y_dev = dev_df["winner"].to_numpy(dtype=np.int64)
            if int(pd.Series(y_dev).nunique()) == 2:
                clf_dev = _make_logreg(0.004)
                clf_dev.fit(x_dev, y_dev)
                self.weights = np.asarray(clf_dev.coef_[0], dtype=np.float64)
            else:
                self.weights = np.zeros(_TOTAL_FEATURES, dtype=np.float64)
            self.best_c = 0.004
            self.temperature = 1.0
            self.mean_opponent_freqs = _compute_mean_frequencies(dev_df)

        self._refresh_card_counter_cache()
        return dev_df, test_df

    def predict_raw_logit(self, df: pd.DataFrame) -> Float64Array:
        """Predict strictly anti-symmetric uncalibrated logits ``P(A beats B)``."""
        if df.empty:
            return np.zeros(0, dtype=np.float64)
        x_mat = _encode_matchups_sparse(df)
        return np.asarray(x_mat @ self.weights, dtype=np.float64)

    def calibrate_logits(self, raw_logits: Float64Array) -> Float64Array:
        """Apply post-hoc temperature scaling fit strictly on the inner calibration fold."""
        return np.asarray(raw_logits / max(self.temperature, 1e-6), dtype=np.float64)

    def predict_logit(self, df: pd.DataFrame) -> Float64Array:
        """Predict calibrated equal-level log-odds."""
        return self.calibrate_logits(self.predict_raw_logit(df))

    def predict_proba(self, df: pd.DataFrame) -> Float64Array:
        """Predict calibrated equal-level win probabilities ``P(A beats B)``."""
        return sigmoid(self.predict_logit(df))

    def score_single_deck(self, deck: MetaDeck) -> float:
        """Score a single deck's expected win rate vs. the empirical training meta distribution."""
        return self.score_batch([deck])[0]

    def score_batch(self, decks: Sequence[MetaDeck]) -> list[float]:
        """Exact closed-form expected ``P(deck beats random training opponent)``."""
        if not decks:
            return []
        w_main = self.weights[:_OFF_CROSS]
        baseline_offset = -float(np.dot(w_main, self.mean_opponent_freqs))
        raw_logits = np.empty(len(decks), dtype=np.float64)

        for idx, deck in enumerate(decks):
            val = baseline_offset
            card_set = {int(c) for c in deck.card_ids}
            for cid in card_set:
                c_idx = _CARD_INDEX.get(cid)
                if c_idx is not None:
                    val += w_main[c_idx] + self.card_meta_counter_scores[c_idx]
            t_idx = _TOWER_INDEX.get(int(deck.tower_troop_id))
            if t_idx is not None:
                val += w_main[_OFF_TOWER + t_idx]
            for cid in {int(c) for c in deck.required_evo_card_ids}:
                c_idx = _CARD_INDEX.get(cid)
                if c_idx is not None:
                    val += w_main[_OFF_EVO + c_idx]
            for cid in {int(c) for c in deck.required_hero_card_ids}:
                c_idx = _CARD_INDEX.get(cid)
                if c_idx is not None:
                    val += w_main[_OFF_HERO + c_idx]
            arch = deck.resolved_archetype.value
            a_idx = _ARCH_INDEX.get(arch)
            if a_idx is not None:
                val += w_main[_OFF_ARCH + a_idx]
            raw_logits[idx] = val

        probs = np.clip(sigmoid(self.calibrate_logits(raw_logits)), 0.0, 1.0)
        return [float(p) for p in probs]

    def save(self, path: Path) -> None:
        """Persist fitted model artifact with ``joblib``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> SkewSymmetricBilinearModel:
        """Load a previously saved ``SkewSymmetricBilinearModel`` artifact."""
        loaded = joblib.load(path)
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected {cls.__name__} in {path}, got {type(loaded).__name__}")
        return loaded


__all__ = [
    "SkewSymmetricBilinearModel",
]

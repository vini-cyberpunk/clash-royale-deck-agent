"""Pure-CPU deck-validity gate separating competitive decks from broken decks."""

from __future__ import annotations

import inspect
import itertools
import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cr_agent.domain.cards import CARD_REGISTRY, CardRole, deck_average_elixir, get_card_metadata
from cr_agent.domain.synergy import four_card_cycle_cost as _four_card_cycle_cost
from cr_agent.ml.bilinear import SkewSymmetricBilinearModel
from cr_agent.ml.features import Float32Array, Float64Array
from cr_agent.ml.synergy_lgbm import SynergyLightGBMModel
from cr_agent.scoring.evaluator import MetaDeck

EqualLevelBackend = SynergyLightGBMModel | SkewSymmetricBilinearModel

VALIDITY_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "avg_elixir",
    "four_card_cycle",
    "win_con_count",
    "small_spell_count",
    "big_spell_count",
    "total_spell_count",
    "air_defense_count",
    "building_count",
    "tank_killer_count",
    "splash_count",
    "cycle_count",
    "champion_count",
    "has_win_con",
    "has_spell",
    "has_two_air_defense",
    "unique_ratio",
    "zero_cooccur_pair_frac",
    "mean_log_pair_support",
    "min_log_pair_support",
    "mean_pmi",
    "min_pmi",
)


@dataclass(frozen=True)
class PairwiseCooccurrenceStats:
    """Card and unordered pair co-occurrence statistics fit strictly on real train decks."""

    num_decks: int = 0
    card_counts: Counter[int] = field(default_factory=Counter)
    pair_counts: Counter[tuple[int, int]] = field(default_factory=Counter)
    smoothing_eps: float = 0.5

    @classmethod
    def fit_from_decks(
        cls,
        decks: Sequence[Sequence[int]],
        *,
        smoothing_eps: float = 0.5,
    ) -> PairwiseCooccurrenceStats:
        """Fit card/pair co-occurrence frequencies across ``decks``."""
        card_counts: Counter[int] = Counter()
        pair_counts: Counter[tuple[int, int]] = Counter()
        for deck in decks:
            unique_sorted = sorted({int(c) for c in deck})
            for cid in unique_sorted:
                card_counts[cid] += 1
            for c1, c2 in itertools.combinations(unique_sorted, 2):
                pair_counts[(c1, c2)] += 1
        return cls(
            num_decks=len(decks),
            card_counts=card_counts,
            pair_counts=pair_counts,
            smoothing_eps=smoothing_eps,
        )

    def deck_pair_features(
        self,
        card_ids: Sequence[int],
    ) -> tuple[float, float, float, float, float]:
        """Return scale-invariant ``(zero_frac, mean_log_sup, min_log_sup, mean_pmi, min_pmi)``."""
        unique_sorted = sorted({int(c) for c in card_ids})
        if self.num_decks <= 0 or len(unique_sorted) < 2:
            return (1.0, 0.0, 0.0, 0.0, 0.0)

        eps = self.smoothing_eps
        denom_n = float(self.num_decks) + 2.0 * eps
        # Scale pair counts per 1,000 decks so support stays invariant across corpus sizes.
        support_scale = 1000.0 / float(self.num_decks)
        zero_count = 0
        log_supports: list[float] = []
        pmis: list[float] = []
        for c1, c2 in itertools.combinations(unique_sorted, 2):
            pair_c = self.pair_counts.get((c1, c2), 0)
            if pair_c == 0:
                zero_count += 1
            log_supports.append(math.log1p(float(pair_c) * support_scale))
            c1_c = float(self.card_counts.get(c1, 0)) + eps
            c2_c = float(self.card_counts.get(c2, 0)) + eps
            pmi = math.log(((float(pair_c) + eps) * denom_n) / (c1_c * c2_c))
            pmis.append(pmi)

        n_pairs = len(log_supports)
        return (
            zero_count / n_pairs,
            sum(log_supports) / n_pairs,
            min(log_supports),
            sum(pmis) / n_pairs,
            min(pmis),
        )


def build_validity_feature_vector(
    card_ids: Sequence[int],
    cooccur_stats: PairwiseCooccurrenceStats,
) -> Float32Array:
    """Build a compact structural + co-occurrence PMI feature vector for ``card_ids``."""
    ids = [int(c) for c in card_ids]
    unique_count = len(set(ids))
    win_con = 0
    small_spell = 0
    big_spell = 0
    air_def = 0
    building = 0
    tank_killer = 0
    splash = 0
    cycle = 0
    champion = 0

    for cid in ids:
        roles = get_card_metadata(cid).roles
        if CardRole.WIN_CONDITION in roles:
            win_con += 1
        if CardRole.SMALL_SPELL in roles:
            small_spell += 1
        if CardRole.BIG_SPELL in roles:
            big_spell += 1
        if CardRole.AIR_DEFENSE in roles:
            air_def += 1
        if CardRole.BUILDING in roles:
            building += 1
        if CardRole.TANK_KILLER in roles:
            tank_killer += 1
        if CardRole.SPLASH in roles:
            splash += 1
        if CardRole.CYCLE in roles:
            cycle += 1
        if CardRole.CHAMPION in roles:
            champion += 1

    total_spell = small_spell + big_spell
    zero_frac, mean_ls, min_ls, mean_pmi, min_pmi = cooccur_stats.deck_pair_features(ids)
    return np.array(
        [
            float(deck_average_elixir(ids)),
            float(_four_card_cycle_cost(ids)),
            float(win_con),
            float(small_spell),
            float(big_spell),
            float(total_spell),
            float(air_def),
            float(building),
            float(tank_killer),
            float(splash),
            float(cycle),
            float(champion),
            1.0 if win_con >= 1 else 0.0,
            1.0 if total_spell >= 1 else 0.0,
            1.0 if air_def >= 2 else 0.0,
            unique_count / 8.0,
            zero_frac,
            mean_ls,
            min_ls,
            mean_pmi,
            min_pmi,
        ],
        dtype=np.float32,
    )


def _sample_negative_decks(
    real_decks: Sequence[tuple[int, ...]],
    count: int,
    rng: random.Random,
) -> list[tuple[int, ...]]:
    all_ids = sorted(CARD_REGISTRY.keys())
    spells = [cid for cid in all_ids if get_card_metadata(cid).is_spell]
    non_spells = [cid for cid in all_ids if not get_card_metadata(cid).is_spell]
    win_cons = [cid for cid in all_ids if get_card_metadata(cid).is_win_condition]
    non_air = [cid for cid in all_ids if not get_card_metadata(cid).is_air_defense]
    non_wc_non_spell = [
        cid for cid in non_spells if not get_card_metadata(cid).is_win_condition
    ]
    non_air_non_spell_non_wc = [
        cid for cid in non_wc_non_spell if not get_card_metadata(cid).is_air_defense
    ]

    negatives: list[tuple[int, ...]] = []
    for idx in range(count):
        pattern = idx % 6
        if pattern == 0:
            picked = rng.sample(all_ids, 8)
        elif pattern == 1:
            picked = rng.sample(non_spells, 8)
        elif pattern == 2:
            n_wc = rng.choice((3, 4))
            picked = rng.sample(win_cons, n_wc) + rng.sample(non_wc_non_spell, 8 - n_wc)
        elif pattern == 3:
            picked = rng.sample(non_air, 8)
        elif pattern == 4:
            # All-spell or no-wc/no-spell/no-air extreme corruption.
            picked = (
                rng.sample(spells, 8)
                if rng.random() < 0.5
                else rng.sample(non_air_non_spell_non_wc, 8)
            )
        else:
            # Random 2-card swap into a real deck.
            base = list(rng.choice(real_decks))
            existing = set(base)
            pool = [cid for cid in all_ids if cid not in existing]
            for pos, new_cid in zip(rng.sample(range(8), 2), rng.sample(pool, 2), strict=True):
                base[pos] = new_cid
            picked = base
        negatives.append(tuple(sorted(picked)))
    return negatives


class DeckValidityGate:
    """Lightweight pure-CPU classifier scoring whether a deck looks structurally valid."""

    def __init__(self, *, c_reg: float = 2.0, random_state: int = 42) -> None:
        self.c_reg = c_reg
        self.random_state = random_state
        self.cooccur_stats: PairwiseCooccurrenceStats = PairwiseCooccurrenceStats()
        self.pipeline: Pipeline | None = None

    def fit(
        self,
        real_matches_df: pd.DataFrame,
        *,
        neg_per_pos: int = 1,
        n_oof_folds: int = 5,
    ) -> DeckValidityGate:
        """Fit strictly on real decks from ``real_matches_df`` (train fold only)."""
        real_decks: list[tuple[int, ...]] = [
            tuple(sorted(int(c) for c in deck))
            for col in ("deck_a", "deck_b")
            for deck in real_matches_df[col].tolist()
        ]
        unique_real = list(dict.fromkeys(real_decks))
        if not unique_real:
            raise ValueError("Cannot fit DeckValidityGate with no real decks")

        rng = random.Random(self.random_state)
        neg_count = max(len(unique_real) * max(1, neg_per_pos), 30)
        neg_decks = _sample_negative_decks(unique_real, neg_count, rng)

        # Out-of-fold co-occurrence stats for BOTH positives and negatives so they share
        # the exact same distribution at every corpus size (no memorization or OOF skew).
        n_pos = len(unique_real)
        n_neg = len(neg_decks)
        x_pos = np.zeros((n_pos, len(VALIDITY_FEATURE_NAMES)), dtype=np.float32)
        x_neg = np.zeros((n_neg, len(VALIDITY_FEATURE_NAMES)), dtype=np.float32)
        # Use OOF co-occurrence stats when the corpus is large enough (>= 50 unique decks);
        # on tiny (< 50) corpora, 5-fold splits drop too many pairs and invert LR signs.
        if n_pos >= 50:
            n_splits = min(n_oof_folds, n_pos)
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
            for fold_id, (fold_train_idx, fold_val_idx) in enumerate(kf.split(np.arange(n_pos))):
                fold_decks = [unique_real[int(i)] for i in fold_train_idx]
                fold_stats = PairwiseCooccurrenceStats.fit_from_decks(fold_decks)
                for idx in fold_val_idx:
                    x_pos[int(idx)] = build_validity_feature_vector(
                        unique_real[int(idx)], fold_stats
                    )
                for neg_idx in range(fold_id, n_neg, n_splits):
                    x_neg[neg_idx] = build_validity_feature_vector(
                        neg_decks[neg_idx], fold_stats
                    )
        else:
            full_stats = PairwiseCooccurrenceStats.fit_from_decks(unique_real)
            for idx, deck in enumerate(unique_real):
                x_pos[idx] = build_validity_feature_vector(deck, full_stats)
            for neg_idx, deck in enumerate(neg_decks):
                x_neg[neg_idx] = build_validity_feature_vector(deck, full_stats)

        self.cooccur_stats = PairwiseCooccurrenceStats.fit_from_decks(unique_real)

        x_all = np.vstack([x_pos, x_neg])
        y_all = np.concatenate(
            [
                np.ones(len(x_pos), dtype=np.int64),
                np.zeros(len(x_neg), dtype=np.int64),
            ]
        )

        lr_params: dict[str, Any] = {
            "class_weight": "balanced",
            "max_iter": 1000,
            "random_state": self.random_state,
        }
        if "alpha" in inspect.signature(LogisticRegression.__init__).parameters:
            lr_params["alpha"] = 1.0 / max(self.c_reg, 1e-9)
        else:
            lr_params["C"] = self.c_reg

        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(**lr_params)),
            ]
        )
        pipe.fit(x_all, y_all)
        self.pipeline = pipe
        return self

    def predict_proba_cards(self, card_ids: Sequence[int]) -> float:
        """Return calibrated validity probability in ``[0.0, 1.0]`` for a single deck."""
        if self.pipeline is None:
            raise RuntimeError("DeckValidityGate has not been fitted yet")
        vec = build_validity_feature_vector(card_ids, self.cooccur_stats).reshape(1, -1)
        prob = float(self.pipeline.predict_proba(vec)[0, 1])
        return max(0.0, min(1.0, prob))

    def predict_proba_decks(self, decks: Sequence[MetaDeck]) -> Float64Array:
        """Return validity probabilities for a sequence of ``MetaDeck`` objects."""
        if self.pipeline is None:
            raise RuntimeError("DeckValidityGate has not been fitted yet")
        if not decks:
            return np.zeros(0, dtype=np.float64)
        mat = np.vstack(
            [build_validity_feature_vector(d.card_ids, self.cooccur_stats) for d in decks]
        )
        probs = np.asarray(self.pipeline.predict_proba(mat)[:, 1], dtype=np.float64)
        return np.clip(probs, 0.0, 1.0)

    def score_batch(self, decks: Sequence[MetaDeck]) -> list[float]:
        """Return vectorized validity probabilities in ``[0.0, 1.0]`` for ``decks``."""
        return [float(p) for p in self.predict_proba_decks(decks)]

    def save(self, path: Path) -> None:
        """Persist fitted validity gate artifact with ``joblib``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> DeckValidityGate:
        """Load a previously saved ``DeckValidityGate`` artifact."""
        loaded = joblib.load(path)
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected {cls.__name__} in {path}, got {type(loaded).__name__}")
        return loaded


class HybridSynergyScorer:
    """Combines equal-level matchup strength with ``DeckValidityGate`` gating.

    Supports both ``SkewSymmetricBilinearModel`` (default) and legacy
    ``SynergyLightGBMModel`` artifacts. Implements Phase 2's ``SynergyScorer``
    protocol and Phase 3A's ``EqualLevelMatchupModel`` protocol.
    """

    def __init__(
        self,
        matchup_model: EqualLevelBackend,
        validity_gate: DeckValidityGate,
    ) -> None:
        self.matchup_model = matchup_model
        self.validity_gate = validity_gate

    @property
    def seen_deck_keys(self) -> set[tuple[int, ...]]:
        """Expose train-fold deck keys from the underlying matchup model."""
        return self.matchup_model.seen_deck_keys

    @classmethod
    def from_paths(
        cls,
        synergy_model_path: Path,
        validity_gate_path: Path,
    ) -> HybridSynergyScorer:
        """Load both joblib artifacts from disk and construct a ``HybridSynergyScorer``."""
        loaded = joblib.load(synergy_model_path)
        if not isinstance(loaded, (SkewSymmetricBilinearModel, SynergyLightGBMModel)):
            raise TypeError(
                f"Expected SkewSymmetricBilinearModel or SynergyLightGBMModel in "
                f"{synergy_model_path}, got {type(loaded).__name__}"
            )
        return cls(
            loaded,
            DeckValidityGate.load(validity_gate_path),
        )

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray[Any, Any]:
        """Delegate equal-level matchup probabilities to the underlying LightGBM model."""
        return self.matchup_model.predict_proba(df)

    def score_single_deck(self, deck: MetaDeck) -> float:
        """Return ``matchup_score * validity_prob`` in ``[0.0, 1.0]``."""
        matchup_score = self.matchup_model.score_single_deck(deck)
        validity_prob = self.validity_gate.predict_proba_cards(deck.card_ids)
        return max(0.0, min(1.0, matchup_score * validity_prob))

    def score(self, deck: MetaDeck) -> float:
        """Phase 2 ``SynergyScorer`` protocol entrypoint."""
        return self.score_single_deck(deck)

    def score_batch(self, decks: Sequence[MetaDeck]) -> list[float]:
        """Vectorized batch scoring returning ``matchup_score * validity_prob`` per deck."""
        if not decks:
            return []
        matchup_scores = self.matchup_model.score_batch(decks)
        validity_probs = self.validity_gate.predict_proba_decks(decks)
        return [
            max(0.0, min(1.0, matchup_score * float(validity_prob)))
            for matchup_score, validity_prob in zip(matchup_scores, validity_probs, strict=True)
        ]


__all__ = [
    "VALIDITY_FEATURE_NAMES",
    "DeckValidityGate",
    "HybridSynergyScorer",
    "PairwiseCooccurrenceStats",
    "build_validity_feature_vector",
]

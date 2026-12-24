"""Leak-free anti-symmetric feature engineering for LightGBM deck models."""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from cr_agent.domain.cards import (
    CARD_REGISTRY,
    LEVEL_SENSITIVITY_CORE,
    LEVEL_SENSITIVITY_CYCLE,
    TOWER_TROOP_NAMES,
    CardRole,
    deck_average_elixir,
    get_card_metadata,
)

Float32Array = npt.NDArray[np.float32]
Float64Array = npt.NDArray[np.float64]
Int64Array = npt.NDArray[np.int64]

CARD_IDS_VOCAB: Final[tuple[int, ...]] = tuple(sorted(CARD_REGISTRY.keys()))
_CARD_INDEX: Final[dict[int, int]] = {cid: idx for idx, cid in enumerate(CARD_IDS_VOCAB)}

TOWER_TROOP_IDS_VOCAB: Final[tuple[int, ...]] = tuple(sorted(TOWER_TROOP_NAMES.keys()))
_TOWER_INDEX: Final[dict[int, int]] = {tid: idx for idx, tid in enumerate(TOWER_TROOP_IDS_VOCAB)}

_ROLE_ORDER: Final[tuple[CardRole, ...]] = (
    CardRole.WIN_CONDITION,
    CardRole.SMALL_SPELL,
    CardRole.BIG_SPELL,
    CardRole.AIR_DEFENSE,
    CardRole.BUILDING,
    CardRole.TANK_KILLER,
    CardRole.SPLASH,
    CardRole.CYCLE,
    CardRole.CHAMPION,
)

LEVEL_DIFF_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "wincon_level_diff",
    "spell_level_diff",
    "core_level_diff",
    "cycle_level_diff",
    "tower_level_diff",
    "king_level_diff",
    "evo_count_diff",
    "hero_count_diff",
)

DECK_FEATURE_DIM: Final[int] = (
    len(CARD_IDS_VOCAB) * 3 + len(TOWER_TROOP_IDS_VOCAB) + 2 + len(_ROLE_ORDER) + 3
)


def sigmoid(logits: Float64Array) -> Float64Array:
    """Numerically stable sigmoid over a float64 array."""
    clipped = np.clip(logits, -35.0, 35.0)
    return np.asarray(1.0 / (1.0 + np.exp(-clipped)), dtype=np.float64)


def logit(probs: Float64Array, eps: float = 1e-6) -> Float64Array:
    """Numerically stable inverse sigmoid over probabilities."""
    clipped = np.clip(probs, eps, 1.0 - eps)
    return np.asarray(np.log(clipped / (1.0 - clipped)), dtype=np.float64)


@dataclass(frozen=True)
class PairwiseSynergyStats:
    """Smoothed pairwise in-deck card win-rate lookup fit strictly on train rows."""

    pair_win_rates: dict[tuple[int, int], float] = field(default_factory=dict)
    prior_matches: float = 30.0
    prior_winrate: float = 0.50

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        *,
        prior_matches: float = 30.0,
        prior_winrate: float = 0.50,
    ) -> PairwiseSynergyStats:
        """Fit unordered in-deck card pair win rates from ``df``."""
        counts: dict[tuple[int, int], list[int]] = defaultdict(lambda: [0, 0])
        for deck_a, deck_b, winner in zip(
            df["deck_a"].tolist(),
            df["deck_b"].tolist(),
            df["winner"].tolist(),
            strict=True,
        ):
            y = int(winner)
            for c1, c2 in itertools.combinations(sorted(int(c) for c in deck_a), 2):
                entry = counts[(c1, c2)]
                entry[0] += y
                entry[1] += 1
            for c1, c2 in itertools.combinations(sorted(int(c) for c in deck_b), 2):
                entry = counts[(c1, c2)]
                entry[0] += 1 - y
                entry[1] += 1

        rates = {
            pair: (wins + prior_matches * prior_winrate) / (games + prior_matches)
            for pair, (wins, games) in counts.items()
        }
        return cls(
            pair_win_rates=rates,
            prior_matches=prior_matches,
            prior_winrate=prior_winrate,
        )

    def deck_summary(self, card_ids: Sequence[int]) -> tuple[float, float, float]:
        """Return ``(mean_pair_wr, min_pair_wr, max_pair_wr)`` across pairs in ``card_ids``."""
        sorted_ids = sorted(int(c) for c in card_ids)
        if len(sorted_ids) < 2:
            return (self.prior_winrate, self.prior_winrate, self.prior_winrate)
        vals = [
            self.pair_win_rates.get((c1, c2), self.prior_winrate)
            for c1, c2 in itertools.combinations(sorted_ids, 2)
        ]
        return (sum(vals) / len(vals), min(vals), max(vals))


def _four_card_cycle_cost(card_ids: Sequence[int]) -> float:
    costs = sorted(
        float(cost)
        for cid in card_ids
        if (cost := get_card_metadata(int(cid)).elixir_cost) is not None
    )
    if not costs:
        return 14.0
    cheapest = costs[:4]
    if len(cheapest) < 4:
        mean_cost = sum(cheapest) / len(cheapest)
        return sum(cheapest) + mean_cost * (4 - len(cheapest))
    return sum(cheapest)


def build_deck_feature_vector(
    card_ids: Sequence[int],
    evo_ids: Sequence[int],
    hero_ids: Sequence[int],
    tower_troop_id: int,
    synergy_stats: PairwiseSynergyStats,
) -> Float32Array:
    """Encode a single deck into a fixed-length float32 vector ``x(d)``."""
    vec = np.zeros(DECK_FEATURE_DIM, dtype=np.float32)
    n_cards = len(CARD_IDS_VOCAB)
    n_towers = len(TOWER_TROOP_IDS_VOCAB)

    evo_set = {int(c) for c in evo_ids}
    hero_set = {int(c) for c in hero_ids}
    role_counts = dict.fromkeys(_ROLE_ORDER, 0.0)

    for raw_cid in card_ids:
        cid = int(raw_cid)
        idx = _CARD_INDEX.get(cid)
        if idx is not None:
            vec[idx] = 1.0
            if cid in evo_set:
                vec[n_cards + idx] = 1.0
            if cid in hero_set:
                vec[2 * n_cards + idx] = 1.0
        meta = get_card_metadata(cid)
        for role in meta.roles:
            role_counts[role] += 1.0

    tower_idx = _TOWER_INDEX.get(int(tower_troop_id))
    offset = 3 * n_cards
    if tower_idx is not None:
        vec[offset + tower_idx] = 1.0

    offset += n_towers
    vec[offset] = float(deck_average_elixir([int(c) for c in card_ids]))
    vec[offset + 1] = float(_four_card_cycle_cost(card_ids))
    offset += 2

    for role in _ROLE_ORDER:
        vec[offset] = role_counts[role]
        offset += 1

    mean_wr, min_wr, max_wr = synergy_stats.deck_summary(card_ids)
    vec[offset] = mean_wr
    vec[offset + 1] = min_wr
    vec[offset + 2] = max_wr
    return vec


def build_deck_matrix(
    df: pd.DataFrame,
    side: str,
    synergy_stats: PairwiseSynergyStats,
) -> Float32Array:
    """Build feature matrix for side ``'a'`` or ``'b'`` of ``df``."""
    rows = len(df)
    mat = np.zeros((rows, DECK_FEATURE_DIM), dtype=np.float32)
    decks = df[f"deck_{side}"].tolist()
    evos = df[f"evo_{side}"].tolist()
    heroes = df[f"hero_{side}"].tolist()
    towers = df[f"tower_{side}"].tolist()
    for i in range(rows):
        mat[i] = build_deck_feature_vector(
            decks[i],
            evos[i],
            heroes[i],
            int(towers[i]),
            synergy_stats,
        )
    return mat


def build_matchup_features(
    df: pd.DataFrame,
    synergy_stats: PairwiseSynergyStats,
) -> Float32Array:
    """Build anti-symmetric matchup matrix ``x(A) - x(B)``."""
    mat_a = build_deck_matrix(df, "a", synergy_stats)
    mat_b = build_deck_matrix(df, "b", synergy_stats)
    return np.asarray(mat_a - mat_b, dtype=np.float32)


def _bucket_mean_levels(
    card_ids: Sequence[int],
    levels: Sequence[int],
) -> tuple[float, float, float, float]:
    buckets: list[list[float]] = [[], [], [], []]  # wincon, spell, core, cycle
    for raw_cid, raw_lvl in zip(card_ids, levels, strict=True):
        meta = get_card_metadata(int(raw_cid))
        lvl = float(raw_lvl)
        if meta.is_win_condition:
            buckets[0].append(lvl)
        elif meta.is_spell:
            buckets[1].append(lvl)
        elif meta.level_sensitivity <= LEVEL_SENSITIVITY_CYCLE:
            buckets[3].append(lvl)
        else:
            if meta.level_sensitivity >= LEVEL_SENSITIVITY_CORE:
                buckets[2].append(lvl)
    overall = (
        sum(float(lvl) for lvl in levels) / len(levels) if len(levels) > 0 else 11.0
    )
    return (
        sum(buckets[0]) / len(buckets[0]) if buckets[0] else overall,
        sum(buckets[1]) / len(buckets[1]) if buckets[1] else overall,
        sum(buckets[2]) / len(buckets[2]) if buckets[2] else overall,
        sum(buckets[3]) / len(buckets[3]) if buckets[3] else overall,
    )


def compute_level_diff_features(df: pd.DataFrame) -> Float32Array:
    """Compute monotonic role-bucketed level and Evo/Hero count differentials (A - B)."""
    rows = len(df)
    out = np.zeros((rows, len(LEVEL_DIFF_FEATURE_NAMES)), dtype=np.float32)

    decks_a = df["deck_a"].tolist()
    decks_b = df["deck_b"].tolist()
    levels_a = df["levels_a"].tolist()
    levels_b = df["levels_b"].tolist()
    evos_a = df["evo_a"].tolist()
    evos_b = df["evo_b"].tolist()
    heroes_a = df["hero_a"].tolist()
    heroes_b = df["hero_b"].tolist()
    towers_a = df["tower_level_a"].tolist()
    towers_b = df["tower_level_b"].tolist()
    kings_a = df["king_level_a"].tolist() if "king_level_a" in df.columns else towers_a
    kings_b = df["king_level_b"].tolist() if "king_level_b" in df.columns else towers_b

    for i in range(rows):
        wc_a, sp_a, core_a, cy_a = _bucket_mean_levels(decks_a[i], levels_a[i])
        wc_b, sp_b, core_b, cy_b = _bucket_mean_levels(decks_b[i], levels_b[i])
        tower_diff = float(towers_a[i]) - float(towers_b[i])
        ka = kings_a[i]
        kb = kings_b[i]
        has_kings = (
            ka is not None
            and kb is not None
            and not (math.isnan(float(ka)) or math.isnan(float(kb)))
        )
        king_diff = float(ka) - float(kb) if has_kings else tower_diff
        out[i, 0] = wc_a - wc_b
        out[i, 1] = sp_a - sp_b
        out[i, 2] = core_a - core_b
        out[i, 3] = cy_a - cy_b
        out[i, 4] = tower_diff
        out[i, 5] = king_diff
        out[i, 6] = float(len(evos_a[i]) - len(evos_b[i]))
        out[i, 7] = float(len(heroes_a[i]) - len(heroes_b[i]))
    return out


def temporal_train_val_split(
    df: pd.DataFrame,
    *,
    val_fraction: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronologically split ``df`` so validation contains only strictly later matches."""
    if df.empty:
        return df.copy(), df.copy()
    ordered = df.sort_values("battle_time_sec", kind="mergesort").reset_index(drop=True)
    if len(ordered) == 1:
        return ordered.copy(), ordered.iloc[0:0].copy()
    split_idx = max(1, min(len(ordered) - 1, int(len(ordered) * (1.0 - val_fraction))))
    return ordered.iloc[:split_idx].reset_index(drop=True), ordered.iloc[split_idx:].reset_index(
        drop=True
    )


def compute_ece(
    y_true: Sequence[int] | npt.NDArray[np.integer[Any]],
    y_prob: Sequence[float] | Float64Array,
    *,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if yt.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for idx in range(n_bins):
        low, high = bins[idx], bins[idx + 1]
        mask = (yp >= low) & (yp <= high) if idx == n_bins - 1 else (yp >= low) & (yp < high)
        count = int(mask.sum())
        if count == 0:
            continue
        acc = float(yt[mask].mean())
        conf = float(yp[mask].mean())
        ece += (count / yt.size) * abs(acc - conf)
    return float(ece)


def compute_classification_metrics(
    y_true: Sequence[int] | npt.NDArray[np.integer[Any]],
    y_prob: Sequence[float] | Float64Array,
) -> dict[str, float]:
    """Compute Log-Loss, Brier Score, ECE, and AUROC safely."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if yt.size == 0:
        return {
            "n": 0.0,
            "log_loss": float("nan"),
            "brier": float("nan"),
            "ece": float("nan"),
            "auroc": float("nan"),
        }
    unique_classes = np.unique(yt)
    auroc = float(roc_auc_score(yt, yp)) if unique_classes.size == 2 else float("nan")
    return {
        "n": float(yt.size),
        "log_loss": float(log_loss(yt, yp, labels=[0, 1])),
        "brier": float(brier_score_loss(yt, yp)),
        "ece": compute_ece(yt, yp),
        "auroc": auroc,
    }


__all__ = [
    "CARD_IDS_VOCAB",
    "DECK_FEATURE_DIM",
    "LEVEL_DIFF_FEATURE_NAMES",
    "TOWER_TROOP_IDS_VOCAB",
    "Float32Array",
    "Float64Array",
    "Int64Array",
    "PairwiseSynergyStats",
    "build_deck_feature_vector",
    "build_deck_matrix",
    "build_matchup_features",
    "compute_classification_metrics",
    "compute_ece",
    "compute_level_diff_features",
    "logit",
    "sigmoid",
    "temporal_train_val_split",
]

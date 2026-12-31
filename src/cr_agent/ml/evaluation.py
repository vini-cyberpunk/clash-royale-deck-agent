"""Structured error analysis and anti-bullshit sanity check for Phase 3A models."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cr_agent.domain.cards import CARD_REGISTRY, get_card_metadata
from cr_agent.ml.features import compute_classification_metrics
from cr_agent.ml.level_calibrator import LevelCalibratorModel
from cr_agent.scoring.evaluator import DEFAULT_TOWER_TROOP_ID, MetaDeck


class EqualLevelMatchupModel(Protocol):
    """Structural interface shared by Model A implementations for error analysis."""

    @property
    def seen_deck_keys(self) -> set[tuple[int, ...]]:
        """Return train-fold canonical deck keys."""
        ...

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray[Any, Any]:
        """Return calibrated equal-level win probabilities ``P(A beats B)``."""

    def score_single_deck(self, deck: MetaDeck) -> float:
        """Return single-deck quality/synergy score in ``[0.0, 1.0]``."""


def _sample_broken_deck(rng: random.Random, pattern_idx: int) -> MetaDeck:
    all_ids = sorted(CARD_REGISTRY.keys())
    non_spell_non_air = [
        cid
        for cid in all_ids
        if not get_card_metadata(cid).is_spell and not get_card_metadata(cid).is_air_defense
    ]
    win_cons = [cid for cid in all_ids if get_card_metadata(cid).is_win_condition]
    non_air_non_wc = [
        cid for cid in non_spell_non_air if not get_card_metadata(cid).is_win_condition
    ]

    mode = pattern_idx % 3
    if mode == 0:
        # No spells, no air defense, bloated 4 win conditions.
        picked = rng.sample(win_cons, 4) + rng.sample(non_air_non_wc, 4)
        label = "4wc_no_spell_no_air"
    elif mode == 1:
        # All spells (8 spells — cannot pressure or defend consistently).
        spells = [cid for cid in all_ids if get_card_metadata(cid).is_spell]
        picked = rng.sample(spells, 8)
        label = "all_spells"
    else:
        # Zero spells, zero air defense, zero win conditions.
        picked = rng.sample(non_air_non_wc, 8)
        label = "no_wc_no_spell_no_air"

    return MetaDeck(
        deck_id=f"broken_{pattern_idx}_{label}",
        name=f"Broken {label} #{pattern_idx}",
        card_ids=tuple(sorted(picked)),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=0,
        matches=1,
    )


def build_anti_bullshit_benchmark(
    meta_decks: Sequence[MetaDeck],
    *,
    count: int = 50,
    seed: int = 42,
) -> tuple[list[MetaDeck], list[MetaDeck]]:
    """Build paired lists of real meta decks vs. intentionally broken decks."""
    if not meta_decks:
        raise ValueError("meta_decks must not be empty")
    rng = random.Random(seed)
    real_count = min(count, len(meta_decks))
    real_decks = rng.sample(list(meta_decks), real_count)
    broken_decks = [_sample_broken_deck(rng, idx) for idx in range(count)]
    return real_decks, broken_decks


def _slice_metrics(
    df: pd.DataFrame,
    y_true: np.ndarray[Any, Any],
    y_prob: np.ndarray[Any, Any],
    slice_labels: Sequence[str],
) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    labels_arr = np.asarray(slice_labels, dtype=object)
    for label in sorted(set(slice_labels)):
        mask = labels_arr == label
        results[label] = compute_classification_metrics(y_true[mask], y_prob[mask])
    _ = df
    return results


def _evo_bucket(evo_a: Sequence[int], evo_b: Sequence[int]) -> str:
    total = len(evo_a) + len(evo_b)
    if total == 0:
        return "0"
    if total == 1:
        return "1"
    if total == 2:
        return "2"
    return "3+"


def _level_gap_bucket(levels_a: Sequence[int], levels_b: Sequence[int]) -> str:
    if len(levels_a) == 0 or len(levels_b) == 0:
        return "unknown"
    mean_diff = abs(
        (sum(float(x) for x in levels_a) / len(levels_a))
        - (sum(float(x) for x in levels_b) / len(levels_b))
    )
    if mean_diff < 1e-6:
        return "0"
    if mean_diff < 1.0:
        return "0-1"
    if mean_diff < 2.0:
        return "1-2"
    return "2+"


def _seen_status(
    deck_a: Sequence[int],
    deck_b: Sequence[int],
    seen_deck_keys: set[tuple[int, ...]],
) -> str:
    seen_a = tuple(sorted(int(c) for c in deck_a)) in seen_deck_keys
    seen_b = tuple(sorted(int(c) for c in deck_b)) in seen_deck_keys
    if seen_a and seen_b:
        return "both_seen"
    if seen_a or seen_b:
        return "one_unseen"
    return "both_unseen"


def run_error_analysis(
    model_a: EqualLevelMatchupModel,
    model_b: LevelCalibratorModel | None,
    val_equal_df: pd.DataFrame,
    val_unequal_df: pd.DataFrame,
    meta_decks: Sequence[MetaDeck],
    *,
    seen_deck_keys: set[tuple[int, ...]] | None = None,
    sanity_count: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Produce structured overall metrics, anti-bullshit AUROC, and diagnostic error slices."""
    known_keys = seen_deck_keys if seen_deck_keys is not None else model_a.seen_deck_keys

    report: dict[str, Any] = {
        "model_a_equal_val": {},
        "model_b_unequal_val": {},
        "model_a_on_unequal_val": {},
        "anti_bullshit": {},
        "slices": {},
    }

    if not val_equal_df.empty:
        y_eq = val_equal_df["winner"].to_numpy(dtype=np.int64)
        p_eq = model_a.predict_proba(val_equal_df)
        report["model_a_equal_val"] = compute_classification_metrics(y_eq, p_eq)

        evo_labels = [
            _evo_bucket(ea, eb)
            for ea, eb in zip(val_equal_df["evo_a"], val_equal_df["evo_b"], strict=True)
        ]
        seen_labels = [
            _seen_status(da, db, known_keys)
            for da, db in zip(val_equal_df["deck_a"], val_equal_df["deck_b"], strict=True)
        ]
        arch_labels = [str(a) for a in val_equal_df["archetype_a"].tolist()]
        report["slices"]["by_archetype"] = _slice_metrics(val_equal_df, y_eq, p_eq, arch_labels)
        report["slices"]["by_evo_count"] = _slice_metrics(val_equal_df, y_eq, p_eq, evo_labels)
        report["slices"]["by_seen_status"] = _slice_metrics(val_equal_df, y_eq, p_eq, seen_labels)

    if not val_unequal_df.empty:
        y_un = val_unequal_df["winner"].to_numpy(dtype=np.int64)
        p_un_a = model_a.predict_proba(val_unequal_df)
        report["model_a_on_unequal_val"] = compute_classification_metrics(y_un, p_un_a)

        gap_labels = [
            _level_gap_bucket(la, lb)
            for la, lb in zip(val_unequal_df["levels_a"], val_unequal_df["levels_b"], strict=True)
        ]
        if model_b is not None:
            p_un_b = model_b.predict_proba(val_unequal_df)
            report["model_b_unequal_val"] = compute_classification_metrics(y_un, p_un_b)
            report["slices"]["by_level_gap"] = _slice_metrics(
                val_unequal_df, y_un, p_un_b, gap_labels
            )
        else:
            report["slices"]["by_level_gap"] = _slice_metrics(
                val_unequal_df, y_un, p_un_a, gap_labels
            )

    if meta_decks:
        real_decks, broken_decks = build_anti_bullshit_benchmark(
            meta_decks,
            count=sanity_count,
            seed=seed,
        )
        real_scores = [model_a.score_single_deck(deck) for deck in real_decks]
        broken_scores = [model_a.score_single_deck(deck) for deck in broken_decks]
        labels = [1] * len(real_scores) + [0] * len(broken_scores)
        scores = real_scores + broken_scores
        report["anti_bullshit"] = {
            "n_real": len(real_scores),
            "n_broken": len(broken_scores),
            "real_mean_score": float(np.mean(real_scores)),
            "broken_mean_score": float(np.mean(broken_scores)),
            "auroc": float(roc_auc_score(labels, scores)),
        }

    return report


__all__ = [
    "EqualLevelMatchupModel",
    "build_anti_bullshit_benchmark",
    "run_error_analysis",
]

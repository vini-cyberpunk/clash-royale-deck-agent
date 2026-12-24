"""Pure-CPU LightGBM synergy, matchup, and level-disparity baseline models."""

from cr_agent.ml.evaluation import build_anti_bullshit_benchmark, run_error_analysis
from cr_agent.ml.features import (
    CARD_IDS_VOCAB,
    LEVEL_DIFF_FEATURE_NAMES,
    TOWER_TROOP_IDS_VOCAB,
    PairwiseSynergyStats,
    build_deck_feature_vector,
    build_matchup_features,
    compute_classification_metrics,
    compute_ece,
    compute_level_diff_features,
    temporal_train_val_split,
)
from cr_agent.ml.level_calibrator import LevelCalibratorModel
from cr_agent.ml.synergy_lgbm import LightGBMSynergyScorer, SynergyLightGBMModel

__all__ = [
    "CARD_IDS_VOCAB",
    "LEVEL_DIFF_FEATURE_NAMES",
    "TOWER_TROOP_IDS_VOCAB",
    "LevelCalibratorModel",
    "LightGBMSynergyScorer",
    "PairwiseSynergyStats",
    "SynergyLightGBMModel",
    "build_anti_bullshit_benchmark",
    "build_deck_feature_vector",
    "build_matchup_features",
    "compute_classification_metrics",
    "compute_ece",
    "compute_level_diff_features",
    "run_error_analysis",
    "temporal_train_val_split",
]

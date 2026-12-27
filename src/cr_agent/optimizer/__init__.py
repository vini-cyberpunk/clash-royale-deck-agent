"""OR-Tools CP-SAT 4-unique-deck (32-card disjoint) optimizer."""

from cr_agent.optimizer.advisor import (
    CardUpgradeROI,
    FormKind,
    FormUnlockROI,
    UpgradeRoadmap,
    compute_upgrade_roadmap,
)
from cr_agent.optimizer.candidates import (
    expand_corpus_with_safe_variants,
    generate_safe_one_card_variants,
)
from cr_agent.optimizer.scout import (
    CounterDeckResult,
    CounterLineupResult,
    OpponentDossier,
    ScoutedDeck,
    format_scouted_deck_label,
    scout_opponent,
    solve_counter_lineup,
)
from cr_agent.optimizer.solver import (
    DEFAULT_SEED_CORPUS_PATH,
    FORMAT_DEFAULT_NUM_DECKS,
    GameFormat,
    OptimizationResult,
    OptimizedDeckSet,
    OptimizerConfig,
    build_deck_copy_url,
    humanize_deck_name,
    load_seed_meta_decks,
    optimize_deck_sets,
    order_deck_slots,
    solve_from_breakdowns,
    solve_slot_assigned_from_breakdowns,
)

__all__ = [
    "DEFAULT_SEED_CORPUS_PATH",
    "FORMAT_DEFAULT_NUM_DECKS",
    "CardUpgradeROI",
    "CounterDeckResult",
    "CounterLineupResult",
    "FormKind",
    "FormUnlockROI",
    "GameFormat",
    "OpponentDossier",
    "OptimizationResult",
    "OptimizedDeckSet",
    "OptimizerConfig",
    "ScoutedDeck",
    "UpgradeRoadmap",
    "build_deck_copy_url",
    "compute_upgrade_roadmap",
    "expand_corpus_with_safe_variants",
    "format_scouted_deck_label",
    "generate_safe_one_card_variants",
    "humanize_deck_name",
    "load_seed_meta_decks",
    "optimize_deck_sets",
    "order_deck_slots",
    "scout_opponent",
    "solve_counter_lineup",
    "solve_from_breakdowns",
    "solve_slot_assigned_from_breakdowns",
]

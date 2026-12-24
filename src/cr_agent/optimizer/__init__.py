"""OR-Tools CP-SAT 4-unique-deck (32-card disjoint) optimizer."""

from cr_agent.optimizer.solver import (
    DEFAULT_SEED_CORPUS_PATH,
    OptimizationResult,
    OptimizedDeckSet,
    OptimizerConfig,
    build_deck_copy_url,
    load_seed_meta_decks,
    optimize_deck_sets,
    solve_from_breakdowns,
)

__all__ = [
    "DEFAULT_SEED_CORPUS_PATH",
    "OptimizationResult",
    "OptimizedDeckSet",
    "OptimizerConfig",
    "build_deck_copy_url",
    "load_seed_meta_decks",
    "optimize_deck_sets",
    "solve_from_breakdowns",
]

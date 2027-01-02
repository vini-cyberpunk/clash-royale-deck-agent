"""Live meta matchup and lineup hard-counter analyzer backed by Model A."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from cr_agent.domain.cards import DeckArchetype
from cr_agent.ml.evaluation import EqualLevelMatchupModel
from cr_agent.scoring.evaluator import DeckScoreBreakdown, MetaDeck, empirical_bayes_win_rate


class ArchetypeMatchup(BaseModel):
    """Expected equal-level win rate of a candidate deck vs. one meta archetype."""

    model_config = ConfigDict(frozen=True)

    archetype: DeckArchetype
    win_probability: float = Field(ge=0.0, le=1.0)
    sample_count: int = Field(ge=1)
    representative_deck_name: str

    @property
    def sample_decks(self) -> int:
        """Number of representative meta decks backing this archetype probability."""
        return self.sample_count


class MatchupReport(BaseModel):
    """Per-archetype matchup spread with best matchups and hardest counters."""

    model_config = ConfigDict(frozen=True)

    deck_id: str
    archetype_matchups: tuple[ArchetypeMatchup, ...] = ()
    best_matchups: tuple[ArchetypeMatchup, ...] = ()
    hardest_counters: tuple[ArchetypeMatchup, ...] = ()


def _select_representatives_by_archetype(
    meta_decks: Sequence[MetaDeck],
    *,
    max_per_archetype: int = 3,
) -> dict[DeckArchetype, list[MetaDeck]]:
    grouped: dict[DeckArchetype, list[MetaDeck]] = defaultdict(list)
    for deck in meta_decks:
        grouped[deck.resolved_archetype].append(deck)

    reps: dict[DeckArchetype, list[MetaDeck]] = {}
    for arch, decks in grouped.items():
        # Prefer high-volume meta staples over tiny-sample win-rate flukes.
        ranked = sorted(
            decks,
            key=lambda d: (d.matches, empirical_bayes_win_rate(d.wins, d.matches), d.deck_id),
            reverse=True,
        )
        reps[arch] = ranked[: max(1, max_per_archetype)]
    return reps


def _deck_inputs(
    deck: MetaDeck | DeckScoreBreakdown,
) -> tuple[str, list[int], list[int], list[int], int]:
    if isinstance(deck, DeckScoreBreakdown):
        return (
            deck.deck_id,
            sorted(deck.card_ids),
            sorted(deck.active_evolutions),
            sorted(deck.active_heroes),
            deck.tower_troop_id,
        )
    return (
        deck.deck_id,
        sorted(deck.card_ids),
        sorted(deck.required_evo_card_ids),
        sorted(deck.required_hero_card_ids),
        deck.tower_troop_id,
    )


def compute_archetype_matchups(
    deck: MetaDeck | DeckScoreBreakdown,
    meta_decks: Sequence[MetaDeck],
    matchup_model: EqualLevelMatchupModel,
    *,
    max_per_archetype: int = 3,
) -> MatchupReport:
    """Compute equal-level expected win probabilities of ``deck`` vs. meta archetypes."""
    deck_id, cards_a, evo_a, hero_a, tower_a = _deck_inputs(deck)
    reps_by_arch = _select_representatives_by_archetype(
        meta_decks,
        max_per_archetype=max_per_archetype,
    )
    if not reps_by_arch:
        return MatchupReport(deck_id=deck_id)

    rows: list[dict[str, object]] = []
    row_archetypes: list[DeckArchetype] = []
    for arch in sorted(reps_by_arch.keys(), key=lambda a: a.value):
        for opp in reps_by_arch[arch]:
            rows.append(
                {
                    "deck_a": cards_a,
                    "deck_b": sorted(opp.card_ids),
                    "evo_a": evo_a,
                    "evo_b": sorted(opp.required_evo_card_ids),
                    "hero_a": hero_a,
                    "hero_b": sorted(opp.required_hero_card_ids),
                    "levels_a": [16] * 8,
                    "levels_b": [16] * 8,
                    "tower_a": tower_a,
                    "tower_b": opp.tower_troop_id,
                    "tower_level_a": 16,
                    "tower_level_b": 16,
                }
            )
            row_archetypes.append(arch)

    batch_df = pd.DataFrame(rows)
    probs = np.clip(np.asarray(matchup_model.predict_proba(batch_df), dtype=np.float64), 0.0, 1.0)

    probs_by_arch: dict[DeckArchetype, list[float]] = defaultdict(list)
    for arch, prob in zip(row_archetypes, probs.tolist(), strict=True):
        probs_by_arch[arch].append(float(prob))

    matchups: list[ArchetypeMatchup] = []
    for arch in sorted(probs_by_arch.keys(), key=lambda a: a.value):
        vals = probs_by_arch[arch]
        mean_wp = sum(vals) / len(vals)
        matchups.append(
            ArchetypeMatchup(
                archetype=arch,
                win_probability=round(mean_wp, 4),
                sample_count=len(vals),
                representative_deck_name=reps_by_arch[arch][0].name,
            )
        )

    sorted_desc = sorted(
        matchups,
        key=lambda m: (m.win_probability, m.archetype.value),
        reverse=True,
    )
    sorted_asc = sorted(matchups, key=lambda m: (m.win_probability, m.archetype.value))
    return MatchupReport(
        deck_id=deck_id,
        archetype_matchups=tuple(matchups),
        best_matchups=tuple(sorted_desc[:2]),
        hardest_counters=tuple(sorted_asc[:2]),
    )


def analyze_lineup_coverage(
    deck_matchups: Sequence[MatchupReport],
    *,
    counter_threshold: float = 0.47,
) -> list[str]:
    """Flag any meta archetype where every deck in a 2+ deck lineup scores below threshold."""
    if len(deck_matchups) < 2:
        return []

    by_arch: dict[DeckArchetype, list[float]] = defaultdict(list)
    for report in deck_matchups:
        for entry in report.archetype_matchups:
            by_arch[entry.archetype].append(entry.win_probability)

    warnings: list[str] = []
    n_decks = len(deck_matchups)
    for arch in sorted(by_arch.keys(), key=lambda a: a.value):
        wps = by_arch[arch]
        if len(wps) == n_decks and all(wp < counter_threshold for wp in wps):
            best_wp = max(wps)
            warnings.append(
                f"All {n_decks} decks are weak vs {arch.value} "
                f"(best {best_wp:.1%} < {counter_threshold:.0%})"
            )
    return warnings


def rerank_lineups_by_coverage(
    solutions: Sequence[Any],
    matchup_reports_by_rank: Mapping[int, Sequence[MatchupReport]],
    *,
    counter_threshold: float = 0.47,
    blind_spot_penalty: float = 1.5,
) -> list[Any]:
    """Reorder multi-deck solutions to penalize shared meta-archetype blind spots.

    Leaves each solution's underlying ``set_score`` untouched for transparency,
    re-ranking only the returned display order with ``rank`` updated ``1..K``.
    """
    if len(solutions) < 2:
        return list(solutions)

    scored: list[tuple[float, float, Any]] = []
    for sol in solutions:
        reports = matchup_reports_by_rank.get(sol.rank, ())
        warnings = analyze_lineup_coverage(reports, counter_threshold=counter_threshold)
        obj_q = getattr(sol, "objective_score", None)
        raw_q = float(obj_q) if obj_q is not None else float(sol.set_score.total_score)
        effective_q = raw_q - blind_spot_penalty * len(warnings)
        scored.append((effective_q, raw_q, sol))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [
        item[2].model_copy(update={"rank": new_rank})
        for new_rank, item in enumerate(scored, start=1)
    ]


__all__ = [
    "ArchetypeMatchup",
    "MatchupReport",
    "analyze_lineup_coverage",
    "compute_archetype_matchups",
    "rerank_lineups_by_coverage",
]

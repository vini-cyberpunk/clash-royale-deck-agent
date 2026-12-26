"""Multi-format disjoint deck optimizer using Google OR-Tools CP-SAT."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Final

from ortools.sat.python import cp_model
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cr_agent.domain.cards import DeckArchetype, get_card_metadata
from cr_agent.models.clash import PlayerProfile
from cr_agent.profiler.playstyle import PlayerPlaystyle, profile_playstyle
from cr_agent.scoring.evaluator import (
    DeckScoreBreakdown,
    DeckSetScore,
    FeasibilityResult,
    MetaDeck,
    ScoringMode,
    SynergyScorer,
    WeightPreset,
    evaluate_corpus,
    score_deck_set,
)

_SCORE_SCALE: Final[int] = 1000
_BIG_M: Final[int] = 100 * _SCORE_SCALE
_MAX_DECKS: Final[int] = 4
_DEFAULT_COPY_URL_BASE: Final[str] = "https://link.clashroyale.com/en?clashroyale://copyDeck"
DEFAULT_SEED_CORPUS_PATH: Final[Path] = (
    Path(__file__).resolve().parents[3] / "data" / "seed_meta_decks.json"
)


class GameFormat(StrEnum):
    """Supported Clash Royale competitive deck-building formats."""

    LADDER = "ladder"
    SEASONAL_ARENA = "seasonal_arena"
    CLAN_WAR = "clan_war"


FORMAT_DEFAULT_NUM_DECKS: Final[dict[GameFormat, int]] = {
    GameFormat.LADDER: 1,
    GameFormat.SEASONAL_ARENA: 2,
    GameFormat.CLAN_WAR: 4,
}


class OptimizerConfig(BaseModel):
    """Constraints and search parameters for multi-format CP-SAT optimization."""

    model_config = ConfigDict(frozen=True)

    game_format: GameFormat = GameFormat.CLAN_WAR
    num_decks: int | None = Field(default=None, ge=1, le=_MAX_DECKS)
    max_per_archetype: int = Field(default=2, ge=1, le=_MAX_DECKS)
    must_include_cards: frozenset[int] = frozenset()
    excluded_cards: frozenset[int] = frozenset()
    excluded_archetypes: frozenset[DeckArchetype] = frozenset()
    mode: ScoringMode | WeightPreset = ScoringMode.BALANCED
    personalization_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    min_card_level: int | None = Field(default=None, ge=1, le=16)
    top_k: int = Field(default=1, ge=1)
    max_candidates: int = Field(default=300, ge=1)
    max_time_seconds: float = Field(default=10.0, gt=0.0)

    @model_validator(mode="after")
    def _resolve_num_decks(self) -> OptimizerConfig:
        if self.num_decks is None:
            object.__setattr__(self, "num_decks", FORMAT_DEFAULT_NUM_DECKS[self.game_format])
        return self

    @property
    def effective_num_decks(self) -> int:
        """Resolved number of unique decks to select (1, 2, 3, or 4)."""
        if self.num_decks is not None:
            return self.num_decks
        return FORMAT_DEFAULT_NUM_DECKS[self.game_format]


class OptimizedDeckSet(BaseModel):
    """Single 4-unique-deck solution with full scoring breakdowns and copy URLs."""

    model_config = ConfigDict(frozen=True)

    rank: int = Field(ge=1)
    decks: tuple[DeckScoreBreakdown, ...]
    set_score: DeckSetScore
    copy_urls: dict[str, str]
    unique_card_count: int = Field(ge=0)


class OptimizationResult(BaseModel):
    """Result container returned by the CP-SAT optimizer."""

    model_config = ConfigDict(frozen=True)

    solutions: tuple[OptimizedDeckSet, ...]
    status: str
    candidate_count: int = Field(ge=0)
    feasible_count: int = Field(ge=0)
    rejected_decks: dict[str, FeasibilityResult] = Field(default_factory=dict)


def order_deck_slots(
    card_ids: Sequence[int],
    active_evolutions: Sequence[int] = (),
    active_heroes: Sequence[int] = (),
    champion_ids: Sequence[int] = (),
) -> tuple[int, ...]:
    """Order 8 unique card IDs for Clash Royale's 3-form import slot layout.

    Placement matches in-game import slots:
    - Slot 1 (index 0 - Evo slot): 1st active Evolution (or non-form filler).
    - Slot 2 (index 1 - Hero/Champion slot): 1st active Hero or Champion not in Slot 1
      (or non-form filler).
    - Slot 3 (index 2 - Wild slot): next unplaced active Evolution, active Hero, or
      Champion (or remaining card).
    - Slots 4-8 (indices 3-7): remaining cards in original order.
    """
    if len(card_ids) != 8 or len(set(card_ids)) != 8:
        raise ValueError(f"Expected 8 unique card IDs for copy URL, got {len(card_ids)}")

    card_set = set(card_ids)
    evos = list(dict.fromkeys(cid for cid in active_evolutions if cid in card_set))
    heroes = list(dict.fromkeys(cid for cid in active_heroes if cid in card_set))
    champs = list(dict.fromkeys(cid for cid in champion_ids if cid in card_set))
    if not evos and not heroes and not champs:
        return tuple(card_ids)

    form_set = set(evos) | set(heroes) | set(champs)
    used: set[int] = set()

    def _pick(pool: Sequence[int]) -> int | None:
        for cid in pool:
            if cid not in used:
                used.add(cid)
                return cid
        return None

    def _pick_filler() -> int:
        for cid in card_ids:
            if cid not in used and cid not in form_set:
                used.add(cid)
                return cid
        for cid in card_ids:
            if cid not in used:
                used.add(cid)
                return cid
        raise AssertionError("Expected 8 unique card IDs")

    slot_1 = _pick(evos)
    slot_2 = _pick(heroes) or _pick(champs)
    slot_3 = _pick(evos) or _pick(heroes) or _pick(champs)

    # Pad any empty special slot before an occupied later slot so indices stay aligned.
    if slot_1 is None and (slot_2 is not None or slot_3 is not None):
        slot_1 = _pick_filler()
    if slot_2 is None and slot_3 is not None:
        slot_2 = _pick_filler()

    ordered: list[int] = [s for s in (slot_1, slot_2, slot_3) if s is not None]
    ordered.extend(cid for cid in card_ids if cid not in used)
    return tuple(ordered)


def build_deck_copy_url(
    card_ids: Sequence[int],
    tower_troop_id: int | None = None,
    *,
    active_evolutions: Sequence[int] = (),
    active_heroes: Sequence[int] = (),
    champion_ids: Sequence[int] = (),
) -> str:
    """Generate a Clash Royale copy URL aligned to Evo (1), Hero/Champ (2), Wild (3)."""
    resolved_champs = (
        champion_ids
        if champion_ids
        else tuple(cid for cid in card_ids if get_card_metadata(cid).is_champion)
    )
    ordered = order_deck_slots(
        card_ids,
        active_evolutions=active_evolutions,
        active_heroes=active_heroes,
        champion_ids=resolved_champs,
    )
    deck_param = ";".join(str(cid) for cid in ordered)
    url = f"{_DEFAULT_COPY_URL_BASE}?deck={deck_param}&l=Royals"
    if tower_troop_id is not None:
        url = f"{url}&tt={tower_troop_id}"
    return url


def load_seed_meta_decks(path: Path | None = None) -> list[MetaDeck]:
    """Load the curated seed meta-deck corpus from JSON."""
    corpus_path = path if path is not None else DEFAULT_SEED_CORPUS_PATH
    payload = json.loads(corpus_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON array of decks in {corpus_path}")
    return [MetaDeck.model_validate(item) for item in payload]


def _filter_candidates(
    breakdowns: Sequence[DeckScoreBreakdown],
    config: OptimizerConfig,
) -> list[DeckScoreBreakdown]:
    return [
        b
        for b in breakdowns
        if b.archetype not in config.excluded_archetypes
        and not (set(b.card_ids) & config.excluded_cards)
    ]


def _prune_candidates_stratified(
    candidates: list[DeckScoreBreakdown],
    max_candidates: int,
) -> list[DeckScoreBreakdown]:
    """Keep top-scoring candidates stratified across archetypes for fast CP-SAT solves."""
    if len(candidates) <= max_candidates:
        return candidates

    by_archetype: dict[DeckArchetype, list[DeckScoreBreakdown]] = defaultdict(list)
    for deck in candidates:
        by_archetype[deck.archetype].append(deck)
    for group in by_archetype.values():
        group.sort(key=lambda b: (b.total_score, b.deck_id), reverse=True)

    n_groups = max(1, len(by_archetype))
    per_arch_quota = max(1, max_candidates // n_groups)

    selected: list[DeckScoreBreakdown] = []
    selected_ids: set[str] = set()
    for archetype in sorted(by_archetype.keys(), key=lambda a: a.value):
        for deck in by_archetype[archetype][:per_arch_quota]:
            if len(selected) >= max_candidates:
                return selected
            selected.append(deck)
            selected_ids.add(deck.deck_id)

    remaining = sorted(
        (d for d in candidates if d.deck_id not in selected_ids),
        key=lambda b: (b.total_score, b.deck_id),
        reverse=True,
    )
    for deck in remaining:
        if len(selected) >= max_candidates:
            break
        selected.append(deck)
    return selected


def solve_from_breakdowns(
    breakdowns: Sequence[DeckScoreBreakdown],
    config: OptimizerConfig | None = None,
) -> tuple[list[OptimizedDeckSet], str]:
    """Solve for Top-K disjoint ``num_decks`` sets directly from pre-scored breakdowns."""
    cfg = config if config is not None else OptimizerConfig()
    n_decks = cfg.effective_num_decks
    filtered = _filter_candidates(breakdowns, cfg)

    if n_decks == 1:
        single_candidates = [
            b
            for b in filtered
            if cfg.must_include_cards.issubset(b.card_ids)
        ]
        if not single_candidates:
            return [], "INFEASIBLE"
        single_candidates.sort(key=lambda b: (b.total_score, b.deck_id), reverse=True)
        solutions: list[OptimizedDeckSet] = []
        for rank, deck in enumerate(single_candidates[: cfg.top_k], start=1):
            copy_url = build_deck_copy_url(
                deck.card_ids,
                deck.tower_troop_id,
                active_evolutions=deck.active_evolutions,
                active_heroes=deck.active_heroes,
            )
            solutions.append(
                OptimizedDeckSet(
                    rank=rank,
                    decks=(deck,),
                    set_score=DeckSetScore(
                        mean_score=deck.total_score,
                        min_score=deck.total_score,
                        archetype_diversity=1.0,
                        total_score=deck.total_score,
                    ),
                    copy_urls={deck.deck_id: copy_url},
                    unique_card_count=len(set(deck.card_ids)),
                )
            )
        return solutions, "OPTIMAL"

    candidates = _prune_candidates_stratified(
        filtered,
        max(n_decks, cfg.max_candidates),
    )
    if len(candidates) < n_decks:
        return [], "INFEASIBLE"

    model = cp_model.CpModel()
    x_vars = [model.new_bool_var(f"deck_{idx}") for idx in range(len(candidates))]
    model.add(sum(x_vars) == n_decks)

    # Hard 8 * n_decks unique-card disjointness constraint.
    card_to_indices: dict[int, list[int]] = defaultdict(list)
    archetype_to_indices: dict[DeckArchetype, list[int]] = defaultdict(list)
    for idx, deck in enumerate(candidates):
        for card_id in deck.card_ids:
            card_to_indices[card_id].append(idx)
        archetype_to_indices[deck.archetype].append(idx)

    for indices in card_to_indices.values():
        if len(indices) > 1:
            model.add(sum(x_vars[i] for i in indices) <= 1)

    for required_card in sorted(cfg.must_include_cards):
        indices = card_to_indices.get(required_card, [])
        if not indices:
            return [], "INFEASIBLE"
        model.add(sum(x_vars[i] for i in indices) == 1)

    # Archetype diversity indicator variables y[a] and max_per_archetype cap.
    effective_max_per_arch = min(cfg.max_per_archetype, n_decks)
    y_vars: list[cp_model.IntVar] = []
    for archetype, indices in archetype_to_indices.items():
        model.add(sum(x_vars[i] for i in indices) <= effective_max_per_arch)
        y_var = model.new_bool_var(f"arch_{archetype.value}")
        model.add(y_var <= sum(x_vars[i] for i in indices))
        model.add(sum(x_vars[i] for i in indices) <= effective_max_per_arch * y_var)
        y_vars.append(y_var)

    # Auxiliary variable z <= Q(d_i) for every selected deck i (exact floor linearization).
    q_ints = [round(deck.total_score * _SCORE_SCALE) for deck in candidates]
    z_var = model.new_int_var(0, _BIG_M, "min_deck_score")
    for idx, q_val in enumerate(q_ints):
        model.add(z_var <= q_val + _BIG_M * (1 - x_vars[idx]))

    # Exact integer linearization of (10 * n_decks * SCALE) * Q_set(D | P):
    #   Q_set = 0.70 * (sum q_i x_i)/n + 0.20 * z + 0.10 * 100 * (sum y_a)/n
    #   10 * n * SCALE * Q_set = 7 * sum(q_int[i] * x_i) + (2 * n) * z + 100 * SCALE * sum(y_a)
    objective_terms = (
        7 * sum(q_ints[i] * x_vars[i] for i in range(len(candidates)))
        + (2 * n_decks) * z_var
        + (100 * _SCORE_SCALE) * sum(y_vars)
    )
    model.maximize(objective_terms)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = cfg.max_time_seconds
    solver.parameters.num_search_workers = min(4, os.cpu_count() or 2)

    solutions = []
    final_status = "UNKNOWN"

    for rank in range(1, cfg.top_k + 1):
        status = solver.solve(model)
        status_name = solver.status_name(status)
        if rank == 1:
            final_status = status_name
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            break

        chosen_indices = [idx for idx, var in enumerate(x_vars) if solver.boolean_value(var)]
        chosen_decks = tuple(
            sorted(
                (candidates[idx] for idx in chosen_indices),
                key=lambda b: b.total_score,
                reverse=True,
            )
        )
        unique_cards = {cid for deck in chosen_decks for cid in deck.card_ids}
        copy_urls = {
            deck.deck_id: build_deck_copy_url(
                deck.card_ids,
                deck.tower_troop_id,
                active_evolutions=deck.active_evolutions,
                active_heroes=deck.active_heroes,
            )
            for deck in chosen_decks
        }
        solutions.append(
            OptimizedDeckSet(
                rank=rank,
                decks=chosen_decks,
                set_score=score_deck_set(chosen_decks),
                copy_urls=copy_urls,
                unique_card_count=len(unique_cards),
            )
        )

        # No-good cut: forbid selecting the exact same deck set again.
        if rank < cfg.top_k:
            model.add(sum(x_vars[idx] for idx in chosen_indices) <= n_decks - 1)

    return solutions, final_status


def optimize_deck_sets(
    decks: Sequence[MetaDeck],
    profile: PlayerProfile,
    playstyle: PlayerPlaystyle | None = None,
    *,
    config: OptimizerConfig | None = None,
    synergy_scorer: SynergyScorer | None = None,
    elixir_overrides: Mapping[int, int] | None = None,
) -> OptimizationResult:
    """Gate, score, and optimize Top-K disjoint deck sets for ``profile``."""
    cfg = config if config is not None else OptimizerConfig()
    resolved_playstyle = (
        playstyle if playstyle is not None else profile_playstyle(profile, [])
    )
    scored, rejected = evaluate_corpus(
        decks,
        profile,
        resolved_playstyle,
        mode=cfg.mode,
        synergy_scorer=synergy_scorer,
        elixir_overrides=elixir_overrides,
        personalization_strength=cfg.personalization_strength,
        min_card_level=cfg.min_card_level,
    )
    solutions, status = solve_from_breakdowns(scored, config=cfg)
    return OptimizationResult(
        solutions=tuple(solutions),
        status=status,
        candidate_count=len(decks),
        feasible_count=len(scored),
        rejected_decks=rejected,
    )


__all__ = [
    "DEFAULT_SEED_CORPUS_PATH",
    "FORMAT_DEFAULT_NUM_DECKS",
    "GameFormat",
    "OptimizationResult",
    "OptimizedDeckSet",
    "OptimizerConfig",
    "build_deck_copy_url",
    "load_seed_meta_decks",
    "optimize_deck_sets",
    "order_deck_slots",
    "solve_from_breakdowns",
]

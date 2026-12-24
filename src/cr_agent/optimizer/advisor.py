"""Counterfactual Upgrade and Evolution/Hero Unlock ROI Advisor."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from cr_agent.domain.cards import get_card_metadata
from cr_agent.models.clash import (
    EVOLUTION_BIT,
    HERO_BIT,
    RARITY_LEVEL_OFFSETS,
    PlayerCard,
    PlayerProfile,
)
from cr_agent.optimizer.solver import (
    FORMAT_DEFAULT_NUM_DECKS,
    GameFormat,
    OptimizerConfig,
    _prune_candidates_stratified,
    solve_from_breakdowns,
)
from cr_agent.profiler.playstyle import PlayerPlaystyle
from cr_agent.scoring.evaluator import (
    DeckScoreBreakdown,
    MetaDeck,
    ScoringMode,
    SynergyScorer,
    WeightPreset,
    compute_corpus_percentiles,
    evaluate_corpus,
    evaluate_deck,
)

FormKind = Literal["evo", "hero"]


class CardUpgradeROI(BaseModel):
    """Estimated 4-deck set gain from upgrading one card to ``target_level``."""

    model_config = ConfigDict(frozen=True)

    card_id: int
    card_name: str
    current_level: int
    target_level: int
    delta_q_set: float
    new_q_set: float
    affected_decks: tuple[str, ...] = ()


class FormUnlockROI(BaseModel):
    """Estimated 4-deck set gain from unlocking one Evolution or Hero form."""

    model_config = ConfigDict(frozen=True)

    card_id: int
    card_name: str
    form: FormKind
    delta_q_set: float
    new_q_set: float
    affected_decks: tuple[str, ...] = ()


class UpgradeRoadmap(BaseModel):
    """Ranked counterfactual card upgrade and Evo/Hero unlock recommendations."""

    model_config = ConfigDict(frozen=True)

    baseline_q_set: float = Field(ge=0.0, le=100.0)
    target_level: float = Field(ge=1.0, le=16.0)
    card_upgrades: tuple[CardUpgradeROI, ...] = ()
    form_unlocks: tuple[FormUnlockROI, ...] = ()
    elapsed_seconds: float = Field(default=0.0, ge=0.0)


def _with_upgraded_card(
    profile: PlayerProfile,
    card_id: int,
    new_norm_level: int,
) -> PlayerProfile:
    updated_cards: list[PlayerCard] = []
    for card in profile.cards:
        if card.id == card_id and card.rarity is not None:
            offset = RARITY_LEVEL_OFFSETS[card.rarity]
            api_level = max(1, new_norm_level - offset)
            updated_cards.append(
                card.model_copy(
                    update={
                        "level": api_level,
                        "max_level": max(card.max_level, api_level),
                    }
                )
            )
        else:
            updated_cards.append(card)
    return profile.model_copy(update={"cards": updated_cards})


def _with_unlocked_form(
    profile: PlayerProfile,
    card_id: int,
    form: FormKind,
) -> PlayerProfile:
    bit = EVOLUTION_BIT if form == "evo" else HERO_BIT
    updated_cards: list[PlayerCard] = []
    for card in profile.cards:
        if card.id == card_id:
            new_mask = (card.evolution_level or 0) | bit
            new_max_mask = max(card.max_evolution_level or 0, new_mask)
            updated_cards.append(
                card.model_copy(
                    update={
                        "evolution_level": new_mask,
                        "max_evolution_level": new_max_mask,
                    }
                )
            )
        else:
            updated_cards.append(card)
    return profile.model_copy(update={"cards": updated_cards})


def compute_upgrade_roadmap(
    decks: Sequence[MetaDeck],
    profile: PlayerProfile,
    playstyle: PlayerPlaystyle,
    *,
    mode: ScoringMode | WeightPreset = ScoringMode.GENERAL,
    synergy_scorer: SynergyScorer | None = None,
    top_n: int = 5,
    focus_limit: int = 60,
    max_cards_to_test: int = 24,
    max_forms_to_test: int = 24,
    max_per_archetype: int = 2,
    must_include_cards: frozenset[int] = frozenset(),
    excluded_cards: frozenset[int] = frozenset(),
    excluded_archetypes: frozenset[str] | None = None,
    elixir_overrides: Mapping[int, int] | None = None,
    game_format: GameFormat = GameFormat.CLAN_WAR,
    num_decks: int | None = None,
) -> UpgradeRoadmap:
    """Rank Top-N highest-ROI card upgrades and Evo/Hero unlocks via counterfactual solves."""
    t0 = time.perf_counter()
    n_decks = num_decks if num_decks is not None else FORMAT_DEFAULT_NUM_DECKS[game_format]
    target_int = max(1, min(16, round(playstyle.target_level)))
    percentiles = compute_corpus_percentiles(decks)
    deck_by_id = {d.deck_id: d for d in decks}
    excluded_arch_set = excluded_archetypes or frozenset()

    scored, _ = evaluate_corpus(
        decks,
        profile,
        playstyle,
        mode=mode,
        synergy_scorer=synergy_scorer,
        elixir_overrides=elixir_overrides,
    )
    filtered = [
        b
        for b in scored
        if b.archetype.value not in excluded_arch_set
        and not (set(b.card_ids) & excluded_cards)
        and (n_decks > 1 or must_include_cards.issubset(b.card_ids))
    ]
    focus_breakdowns = _prune_candidates_stratified(filtered, max(n_decks, focus_limit))
    if len(focus_breakdowns) < n_decks:
        return UpgradeRoadmap(
            baseline_q_set=0.0,
            target_level=playstyle.target_level,
            card_upgrades=(),
            form_unlocks=(),
            elapsed_seconds=time.perf_counter() - t0,
        )

    solve_cfg = OptimizerConfig(
        game_format=game_format,
        num_decks=n_decks,
        max_per_archetype=max_per_archetype,
        must_include_cards=must_include_cards,
        excluded_cards=excluded_cards,
        max_candidates=max(n_decks, focus_limit),
        max_time_seconds=0.5,
    )
    base_solutions, _ = solve_from_breakdowns(focus_breakdowns, solve_cfg)
    if not base_solutions:
        return UpgradeRoadmap(
            baseline_q_set=0.0,
            target_level=playstyle.target_level,
            card_upgrades=(),
            form_unlocks=(),
            elapsed_seconds=time.perf_counter() - t0,
        )

    baseline_sol = base_solutions[0]
    baseline_q_set = baseline_sol.set_score.total_score
    baseline_deck_ids = {d.deck_id for d in baseline_sol.decks}
    cards_by_id = {c.id: c for c in profile.cards}

    # --- 1. Counterfactual Card Upgrade ROI ---
    card_priority: Counter[int] = Counter()
    sorted_focus = sorted(focus_breakdowns, key=lambda b: b.total_score, reverse=True)
    for b in sorted_focus[: max(24, len(baseline_sol.decks))]:
        weight = 3 if b.deck_id in baseline_deck_ids else 1
        for cid in b.card_ids:
            owned = cards_by_id.get(cid)
            if owned is None or owned.normalized_level is None or owned.rarity is None:
                continue
            if owned.normalized_level < target_int:
                card_priority[cid] += weight

    card_rois: list[CardUpgradeROI] = []
    index_by_card: dict[int, list[int]] = {}
    for idx, b in enumerate(focus_breakdowns):
        for cid in b.card_ids:
            index_by_card.setdefault(cid, []).append(idx)

    for cid, _ in card_priority.most_common(max_cards_to_test):
        owned = cards_by_id[cid]
        cur_lvl = owned.normalized_level
        if cur_lvl is None or cur_lvl >= target_int:
            continue

        mutated_profile = _with_upgraded_card(profile, cid, target_int)
        mutated_breakdowns: list[DeckScoreBreakdown] = list(focus_breakdowns)
        for idx in index_by_card.get(cid, []):
            base_b = focus_breakdowns[idx]
            mutated_breakdowns[idx] = evaluate_deck(
                deck_by_id[base_b.deck_id],
                mutated_profile,
                playstyle,
                meta_percentile=percentiles[base_b.deck_id],
                mode=mode,
                synergy_scorer=synergy_scorer,
                elixir_overrides=elixir_overrides,
            )

        sols, _ = solve_from_breakdowns(mutated_breakdowns, solve_cfg)
        if not sols:
            continue
        new_sol = sols[0]
        new_q = new_sol.set_score.total_score
        delta = new_q - baseline_q_set
        if delta <= 0.0:
            continue
        affected = tuple(d.name for d in new_sol.decks if cid in d.card_ids)
        card_rois.append(
            CardUpgradeROI(
                card_id=cid,
                card_name=get_card_metadata(cid).name,
                current_level=cur_lvl,
                target_level=target_int,
                delta_q_set=round(delta, 4),
                new_q_set=round(new_q, 4),
                affected_decks=affected,
            )
        )

    card_rois.sort(key=lambda r: (r.delta_q_set, -r.card_id), reverse=True)

    # --- 2. Counterfactual Evolution / Hero Unlock ROI ---
    form_priority: Counter[tuple[int, FormKind]] = Counter()
    form_to_indices: dict[tuple[int, FormKind], list[int]] = {}
    for idx, b in enumerate(focus_breakdowns):
        meta_deck = deck_by_id[b.deck_id]
        weight = 3 if b.deck_id in baseline_deck_ids else 1
        for cid in meta_deck.required_evo_card_ids:
            owned = cards_by_id.get(cid)
            if owned is not None and not owned.has_evolution:
                key: tuple[int, FormKind] = (cid, "evo")
                form_priority[key] += weight
                form_to_indices.setdefault(key, []).append(idx)
        for cid in meta_deck.required_hero_card_ids:
            owned = cards_by_id.get(cid)
            if owned is not None and not owned.has_hero:
                key = (cid, "hero")
                form_priority[key] += weight
                form_to_indices.setdefault(key, []).append(idx)

    form_rois: list[FormUnlockROI] = []
    for (cid, form), _ in form_priority.most_common(max_forms_to_test):
        mutated_profile = _with_unlocked_form(profile, cid, form)
        mutated_breakdowns = list(focus_breakdowns)
        for idx in form_to_indices.get((cid, form), []):
            base_b = focus_breakdowns[idx]
            mutated_breakdowns[idx] = evaluate_deck(
                deck_by_id[base_b.deck_id],
                mutated_profile,
                playstyle,
                meta_percentile=percentiles[base_b.deck_id],
                mode=mode,
                synergy_scorer=synergy_scorer,
                elixir_overrides=elixir_overrides,
            )

        sols, _ = solve_from_breakdowns(mutated_breakdowns, solve_cfg)
        if not sols:
            continue
        new_sol = sols[0]
        new_q = new_sol.set_score.total_score
        delta = new_q - baseline_q_set
        if delta <= 0.0:
            continue
        affected = tuple(
            d.name
            for d in new_sol.decks
            if (
                cid in d.active_evolutions
                if form == "evo"
                else cid in d.active_heroes
            )
        )
        form_rois.append(
            FormUnlockROI(
                card_id=cid,
                card_name=get_card_metadata(cid).name,
                form=form,
                delta_q_set=round(delta, 4),
                new_q_set=round(new_q, 4),
                affected_decks=affected,
            )
        )

    form_rois.sort(key=lambda r: (r.delta_q_set, -r.card_id), reverse=True)

    return UpgradeRoadmap(
        baseline_q_set=round(baseline_q_set, 4),
        target_level=playstyle.target_level,
        card_upgrades=tuple(card_rois[:top_n]),
        form_unlocks=tuple(form_rois[:top_n]),
        elapsed_seconds=round(time.perf_counter() - t0, 4),
    )


__all__ = [
    "CardUpgradeROI",
    "FormKind",
    "FormUnlockROI",
    "UpgradeRoadmap",
    "compute_upgrade_roadmap",
]

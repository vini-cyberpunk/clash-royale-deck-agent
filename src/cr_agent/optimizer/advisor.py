"""Counterfactual Upgrade and Evolution/Hero Unlock ROI Advisor."""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from cr_agent.domain.cards import get_card_metadata
from cr_agent.domain.economy import compute_upgrade_cost
from cr_agent.domain.interactions import analyze_deck_breakpoints
from cr_agent.models.clash import (
    EVOLUTION_BIT,
    HERO_BIT,
    RARITY_LEVEL_OFFSETS,
    CardRarity,
    PlayerCard,
    PlayerProfile,
)
from cr_agent.optimizer.solver import (
    FORMAT_DEFAULT_NUM_DECKS,
    GameFormat,
    OptimizedDeckSet,
    OptimizerConfig,
    _filter_breakdowns_by_min_owned_level,
    _is_incomplete_deck,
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

_MAX_INJECTED_DECKS_PER_FORM = 4
_MAX_INJECTED_DECKS_PER_CARD = 2


def _empty_by_rarity() -> dict[CardRarity, list[CardUpgradeROI]]:
    return {rarity: [] for rarity in CardRarity}


def _compute_breakpoints_rescued(
    card_id: int,
    current_level: int,
    target_level: int,
) -> list[str]:
    """Return fatal breakpoint summaries eliminated when raising ``card_id`` to target."""
    if current_level >= target_level:
        return []
    before = analyze_deck_breakpoints((card_id,), {card_id: current_level}, target_level)
    if not before.alerts:
        return []
    after = analyze_deck_breakpoints((card_id,), {card_id: target_level}, target_level)
    remaining = {alert.summary for alert in after.alerts}
    return [alert.summary for alert in before.alerts if alert.summary not in remaining]


def _card_roi_sort_key(roi: CardUpgradeROI) -> tuple[float, int, int, int]:
    return (
        roi.delta_q_set,
        len(roi.breakpoints_rescued),
        roi.meta_deck_usage_count,
        -roi.card_id,
    )


def _form_roi_sort_key(roi: FormUnlockROI) -> tuple[float, int, int]:
    return (
        roi.delta_q_set,
        roi.meta_deck_usage_count,
        -roi.card_id,
    )


def _form_meta_expansion_label(
    usage: int,
    card_level: int,
    target_int: int = 16,
) -> str:
    deck_noun = "deck" if usage == 1 else "decks"
    if card_level >= target_int:
        readiness = f"Lv{card_level} maxed"
    elif card_level >= target_int - 1:
        readiness = f"Lv{card_level} playable"
    else:
        readiness = f"Lv{card_level} (needs upgrades)"
    return f"Unlocks {usage} meta {deck_noun} · {readiness}"


class CardUpgradeROI(BaseModel):
    """Estimated deck-set gain and economy cost for upgrading one card to ``target_level``."""

    model_config = ConfigDict(frozen=True)

    card_id: int
    card_name: str
    rarity: CardRarity
    current_level: int
    target_level: int
    delta_q_set: float
    new_q_set: float
    owned_copies: int = 0
    copies_needed_next: int = 0
    copies_short_next: int = 0
    gold_next: int = 0
    copies_short_target: int = 0
    gold_target: int = 0
    next_step_ready: bool = False
    delta_q_per_100k_gold: float = 0.0
    breakpoints_rescued: list[str] = Field(default_factory=list)
    meta_deck_usage_count: int = 0
    archetype_count: int = 0
    f2p_value_score: float = 0.0
    f2p_tier_label: str = ""
    affected_decks: tuple[str, ...] = ()


class FormUnlockROI(BaseModel):
    """Estimated deck-set gain (or meta expansion value) from unlocking one Evo or Hero."""

    model_config = ConfigDict(frozen=True)

    card_id: int
    card_name: str
    form: FormKind
    delta_q_set: float
    new_q_set: float
    meta_deck_usage_count: int = 0
    affected_decks: tuple[str, ...] = ()
    reason_label: str = ""
    card_current_level: int = 0


class UpgradeRoadmap(BaseModel):
    """Ranked counterfactual card upgrade and Evo/Hero unlock recommendations."""

    model_config = ConfigDict(frozen=True)

    baseline_q_set: float = Field(ge=0.0, le=100.0)
    target_level: float = Field(ge=1.0, le=16.0)
    card_upgrades: tuple[CardUpgradeROI, ...] = ()
    f2p_long_term: tuple[CardUpgradeROI, ...] = ()
    by_rarity: dict[CardRarity, list[CardUpgradeROI]] = Field(default_factory=_empty_by_rarity)
    evo_unlocks: list[FormUnlockROI] = Field(default_factory=list)
    hero_unlocks: list[FormUnlockROI] = Field(default_factory=list)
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


def _select_stratified_card_candidates(
    eligible_ids: Sequence[int],
    cards_by_id: Mapping[int, PlayerCard],
    card_priority: Mapping[int, int],
    breakpoints_by_card: Mapping[int, list[str]],
    meta_usage_counts: Mapping[int, int],
    max_cards_to_test: int,
) -> list[int]:
    """Select cards guaranteeing representation for every rarity before filling globally."""
    if max_cards_to_test <= 0 or not eligible_ids:
        return []

    def _prio_key(cid: int) -> tuple[int, int, int, int]:
        return (
            card_priority.get(cid, 0),
            len(breakpoints_by_card.get(cid, ())),
            meta_usage_counts.get(cid, 0),
            -cid,
        )

    by_rarity: dict[CardRarity, list[int]] = _empty_by_rarity()  # type: ignore[assignment]
    for cid in eligible_ids:
        rarity = cards_by_id[cid].rarity
        if rarity is not None:
            by_rarity[rarity].append(cid)

    min_per_rarity = max(1, min(3, max_cards_to_test // len(CardRarity)))
    selected: list[int] = []
    seen: set[int] = set()

    for rarity in CardRarity:
        ranked = sorted(by_rarity[rarity], key=_prio_key, reverse=True)
        for cid in ranked[:min_per_rarity]:
            if len(selected) >= max_cards_to_test:
                return selected
            if cid not in seen:
                selected.append(cid)
                seen.add(cid)

    remaining = sorted(
        (cid for cid in eligible_ids if cid not in seen),
        key=_prio_key,
        reverse=True,
    )
    for cid in remaining:
        if len(selected) >= max_cards_to_test:
            break
        selected.append(cid)
    return selected


def _select_balanced_form_candidates(
    evo_priority: Mapping[int, int],
    hero_priority: Mapping[int, int],
    evo_usage_counts: Mapping[int, int],
    hero_usage_counts: Mapping[int, int],
    max_forms_to_test: int,
) -> list[tuple[int, FormKind]]:
    """Allocate form testing budget fairly across Evolutions and Heroes."""
    if max_forms_to_test <= 0:
        return []

    ranked_evos = sorted(
        evo_priority.keys(),
        key=lambda cid: (evo_priority[cid], evo_usage_counts.get(cid, 0), -cid),
        reverse=True,
    )
    ranked_heroes = sorted(
        hero_priority.keys(),
        key=lambda cid: (hero_priority[cid], hero_usage_counts.get(cid, 0), -cid),
        reverse=True,
    )

    half = max_forms_to_test // 2
    evo_take = ranked_evos[:half]
    hero_take = ranked_heroes[: max_forms_to_test - half]

    selected: list[tuple[int, FormKind]] = [
        *((cid, "evo") for cid in evo_take),
        *((cid, "hero") for cid in hero_take),
    ]
    leftover = max_forms_to_test - len(selected)
    if leftover > 0:
        extra_evos = ranked_evos[len(evo_take) :]
        extra_heroes = ranked_heroes[len(hero_take) :]
        extras = sorted(
            [
                *(
                    (evo_priority[cid], evo_usage_counts.get(cid, 0), -cid, cid, "evo")
                    for cid in extra_evos
                ),
                *(
                    (hero_priority[cid], hero_usage_counts.get(cid, 0), -cid, cid, "hero")
                    for cid in extra_heroes
                ),
            ],
            reverse=True,
        )
        for _, _, _, cid, kind in extras[:leftover]:
            selected.append((cid, kind))  # type: ignore[arg-type]
    return selected


def _compute_f2p_value_score(
    *,
    usage: int,
    max_usage: int,
    archetype_count: int,
    breakpoint_count: int,
    owned_copies: int,
    copies_short_target: int,
    next_step_ready: bool,
    gold_target: int,
) -> tuple[float, str]:
    """Compute a 0-100 long-term F2P investment score anchored on real meta volume.

    Weights:
      - 50%: sqrt-scaled real meta match volume (separates staples from 4%-pick spirits)
      - 20%: archetype breadth out of 8 (survives balance patches / meta shifts)
      - 15%: fatal level breakpoints rescued, scaled by meta relevance
      - 10%: copy readiness (rewards cards upgradable right now / next step ready)
      -  5%: Gold cost efficiency to reach target level (favors 1-step Lv15->16 finishes)
    """
    if usage <= 0 or max_usage <= 0:
        return 0.0, "Niche / Deck-Specific"

    share = min(1.0, usage / float(max_usage))
    meta_share_norm = math.sqrt(share)
    breadth_norm = min(1.0, archetype_count / 8.0)
    raw_bp_norm = min(1.0, breakpoint_count / 2.0)
    # Weight breakpoints by meta relevance so a niche 1-elixir spirit can't beat staples.
    bp_norm = raw_bp_norm * (0.25 + 0.75 * meta_share_norm)

    if copies_short_target == 0:
        readiness_norm = 1.0
    elif next_step_ready:
        readiness_norm = 0.65
    else:
        total_needed = owned_copies + copies_short_target
        frac_owned = owned_copies / float(total_needed) if total_needed > 0 else 0.0
        readiness_norm = 0.30 * min(1.0, max(0.0, frac_owned))

    if gold_target <= 120_000:
        cost_norm = 1.0
    elif gold_target <= 210_000:
        cost_norm = 0.65
    elif gold_target <= 270_000:
        cost_norm = 0.35
    else:
        cost_norm = 0.15

    score = round(
        100.0
        * (
            0.50 * meta_share_norm
            + 0.20 * breadth_norm
            + 0.15 * bp_norm
            + 0.10 * readiness_norm
            + 0.05 * cost_norm
        ),
        1,
    )
    if copies_short_target == 0 and archetype_count >= 5 and share >= 0.15:
        label = "Evergreen · Ready Now"
    elif archetype_count >= 6 and share >= 0.20 and score >= 55.0:
        label = "Evergreen · Top Value"
    elif archetype_count >= 5 and share >= 0.12 and score >= 42.0:
        label = "Core Staple"
    else:
        label = "Niche / Deck-Specific"
    return score, label


def _build_card_roi(
    owned: PlayerCard,
    target_int: int,
    *,
    delta_q_set: float,
    new_q_set: float,
    breakpoints_rescued: list[str],
    meta_deck_usage_count: int,
    meta_match_volume: int | None = None,
    archetype_count: int = 0,
    max_meta_volume: int = 1,
    affected_decks: tuple[str, ...] = (),
) -> CardUpgradeROI:
    assert owned.rarity is not None
    assert owned.normalized_level is not None
    cost = compute_upgrade_cost(
        owned.rarity,
        owned.normalized_level,
        target_int,
        owned_copies=owned.count or 0,
    )
    efficiency = (
        round((delta_q_set / float(cost.gold_target)) * 100_000.0, 2)
        if delta_q_set > 0.0 and cost.gold_target > 0
        else 0.0
    )
    next_ready = cost.copies_needed_next > 0 and cost.copies_short_next == 0
    f2p_score, f2p_label = _compute_f2p_value_score(
        usage=meta_match_volume if meta_match_volume is not None else meta_deck_usage_count,
        max_usage=max_meta_volume,
        archetype_count=archetype_count,
        breakpoint_count=len(breakpoints_rescued),
        owned_copies=cost.owned_copies,
        copies_short_target=cost.copies_short_target,
        next_step_ready=next_ready,
        gold_target=cost.gold_target,
    )
    return CardUpgradeROI(
        card_id=owned.id,
        card_name=get_card_metadata(owned.id).name,
        rarity=owned.rarity,
        current_level=owned.normalized_level,
        target_level=target_int,
        delta_q_set=round(delta_q_set, 4),
        new_q_set=round(new_q_set, 4),
        owned_copies=cost.owned_copies,
        copies_needed_next=cost.copies_needed_next,
        copies_short_next=cost.copies_short_next,
        gold_next=cost.gold_next,
        copies_short_target=cost.copies_short_target,
        gold_target=cost.gold_target,
        next_step_ready=next_ready,
        delta_q_per_100k_gold=efficiency,
        breakpoints_rescued=list(breakpoints_rescued),
        meta_deck_usage_count=meta_deck_usage_count,
        archetype_count=archetype_count,
        f2p_value_score=f2p_score,
        f2p_tier_label=f2p_label,
        affected_decks=affected_decks,
    )


def _backfill_form_unlocks(
    tier1_rois: Sequence[FormUnlockROI],
    candidate_ids: Sequence[int],
    form: FormKind,
    usage_counts: Mapping[int, int],
    cards_by_id: Mapping[int, PlayerCard],
    *,
    target_int: int,
    baseline_q_set: float,
    top_n: int,
) -> list[FormUnlockROI]:
    """Rank Tier 1 (+Score Boost) first, then backfill with Tier 2 Meta Expansion picks."""
    results = list(sorted(tier1_rois, key=_form_roi_sort_key, reverse=True))[:top_n]
    if len(results) >= top_n:
        return results

    seen_ids = {roi.card_id for roi in results}
    tier2_candidates: list[tuple[float, int, int, int]] = []
    for cid in candidate_ids:
        if cid in seen_ids:
            continue
        owned = cards_by_id.get(cid)
        if owned is None:
            continue
        cur_lvl = owned.normalized_level or 0
        readiness = min(1.0, cur_lvl / float(target_int)) if target_int > 0 else 0.0
        usage = usage_counts.get(cid, 0)
        if usage <= 0:
            continue
        tier2_candidates.append((round(readiness * usage, 6), usage, -cid, cid))

    tier2_candidates.sort(reverse=True)
    need = top_n - len(results)
    for _, usage, _, cid in tier2_candidates[:need]:
        cur_lvl = cards_by_id[cid].normalized_level or 0
        results.append(
            FormUnlockROI(
                card_id=cid,
                card_name=get_card_metadata(cid).name,
                form=form,
                delta_q_set=0.0,
                new_q_set=round(baseline_q_set, 4),
                meta_deck_usage_count=usage,
                affected_decks=(),
                reason_label=_form_meta_expansion_label(usage, cur_lvl, target_int),
                card_current_level=cur_lvl,
            )
        )
    return results


class _CachedSynergyScorer:
    """Memoizes ``SynergyScorer.score`` per ``deck_id`` within one roadmap computation."""

    def __init__(self, inner: SynergyScorer) -> None:
        self._inner = inner
        self._cache: dict[str, float] = {}

    def score(self, deck: MetaDeck) -> float:
        cached = self._cache.get(deck.deck_id)
        if cached is not None:
            return cached
        val = self._inner.score(deck)
        self._cache[deck.deck_id] = val
        return val


def compute_upgrade_roadmap(
    decks: Sequence[MetaDeck],
    profile: PlayerProfile,
    playstyle: PlayerPlaystyle,
    *,
    mode: ScoringMode | WeightPreset = ScoringMode.GENERAL,
    synergy_scorer: SynergyScorer | None = None,
    top_n: int = 5,
    focus_limit: int = 48,
    max_cards_to_test: int = 28,
    max_forms_to_test: int = 16,
    max_per_archetype: int = 2,
    must_include_cards: frozenset[int] = frozenset(),
    excluded_cards: frozenset[int] = frozenset(),
    excluded_archetypes: frozenset[str] | None = None,
    elixir_overrides: Mapping[int, int] | None = None,
    game_format: GameFormat = GameFormat.CLAN_WAR,
    num_decks: int | None = None,
    personalization_strength: float = 0.0,
    min_card_level: int | None = None,
    min_owned_card_level: int | None = None,
    require_complete_deck: bool = True,
    baseline_solution: OptimizedDeckSet | None = None,
) -> UpgradeRoadmap:
    """Rank overall and per-rarity card upgrades plus separate Evo/Hero unlocks."""
    t0 = time.perf_counter()
    cached_scorer: SynergyScorer | None = (
        _CachedSynergyScorer(synergy_scorer) if synergy_scorer is not None else None
    )
    n_decks = num_decks if num_decks is not None else FORMAT_DEFAULT_NUM_DECKS[game_format]
    target_int = max(1, min(16, round(playstyle.target_level)))
    percentiles = compute_corpus_percentiles(decks)
    deck_by_id = {d.deck_id: d for d in decks}
    excluded_arch_set = excluded_archetypes or frozenset()

    # Count meta usage strictly over real unsubstituted decks so 1-card swap variants
    # never inflate usage frequencies for common substitute cards.
    real_decks = [d for d in decks if not d.is_substituted and d.substitutions_count == 0]
    usage_source = real_decks if real_decks else list(decks)
    meta_usage_counts: Counter[int] = Counter()
    meta_match_volumes: Counter[int] = Counter()
    card_archetypes: dict[int, set[str]] = {}
    evo_usage_counts: Counter[int] = Counter()
    hero_usage_counts: Counter[int] = Counter()
    for deck in usage_source:
        arch_val = deck.resolved_archetype.value
        vol = max(1, int(deck.matches))
        for cid in set(deck.card_ids):
            meta_usage_counts[cid] += 1
            meta_match_volumes[cid] += vol
            card_archetypes.setdefault(cid, set()).add(arch_val)
        for cid in set(deck.required_evo_card_ids):
            evo_usage_counts[cid] += 1
        for cid in set(deck.required_hero_card_ids):
            hero_usage_counts[cid] += 1
    max_meta_volume = max(meta_match_volumes.values(), default=1)

    scored, _ = evaluate_corpus(
        decks,
        profile,
        playstyle,
        mode=mode,
        synergy_scorer=cached_scorer,
        elixir_overrides=elixir_overrides,
        personalization_strength=personalization_strength,
        min_card_level=min_card_level,
    )
    base_filtered = [
        b
        for b in scored
        if b.archetype.value not in excluded_arch_set
        and not (set(b.card_ids) & excluded_cards)
        and (n_decks > 1 or must_include_cards.issubset(b.card_ids))
    ]
    if require_complete_deck:
        complete_filtered = [b for b in base_filtered if not _is_incomplete_deck(b)]
        if len(complete_filtered) >= n_decks:
            base_filtered = complete_filtered
    filtered = _filter_breakdowns_by_min_owned_level(base_filtered, profile, min_owned_card_level)
    # Solve baseline against the FULL solver candidate pool (up to 300, matching the Decks tab)
    # so counterfactual deltas never report phantom jumps caused by omitting optimal decks.
    baseline_pool = _prune_candidates_stratified(filtered, max(n_decks, 300, focus_limit))
    if len(baseline_pool) < n_decks:
        return UpgradeRoadmap(
            baseline_q_set=0.0,
            target_level=playstyle.target_level,
            card_upgrades=(),
            by_rarity=_empty_by_rarity(),
            evo_unlocks=[],
            hero_unlocks=[],
            form_unlocks=(),
            elapsed_seconds=round(time.perf_counter() - t0, 4),
        )

    baseline_solve_cfg = OptimizerConfig(
        game_format=game_format,
        num_decks=n_decks,
        max_per_archetype=max_per_archetype,
        must_include_cards=must_include_cards,
        excluded_cards=excluded_cards,
        min_card_level=min_card_level,
        min_owned_card_level=min_owned_card_level,
        require_complete_deck=require_complete_deck,
        max_candidates=max(n_decks, len(baseline_pool)),
        max_time_seconds=2.50,
    )
    if baseline_solution is not None and len(baseline_solution.decks) == n_decks:
        baseline_sol = baseline_solution
    else:
        base_solutions, _ = solve_from_breakdowns(baseline_pool, baseline_solve_cfg)
        if not base_solutions:
            return UpgradeRoadmap(
                baseline_q_set=0.0,
                target_level=playstyle.target_level,
                card_upgrades=(),
                by_rarity=_empty_by_rarity(),
                evo_unlocks=[],
                hero_unlocks=[],
                form_unlocks=(),
                elapsed_seconds=round(time.perf_counter() - t0, 4),
            )
        baseline_sol = base_solutions[0]

    baseline_q_set = baseline_sol.set_score.total_score
    baseline_deck_ids = {d.deck_id for d in baseline_sol.decks}
    cards_by_id = {c.id: c for c in profile.cards}

    # Pin all true baseline decks into focus_breakdowns so every counterfactual starts from
    # the EXACT same optimum shown on the Decks tab (zero phantom deltas!).
    focus_raw = _prune_candidates_stratified(filtered, max(n_decks, focus_limit))
    focus_seen_ids = {b.deck_id for b in focus_raw}
    focus_breakdowns = list(focus_raw)
    for b_deck in baseline_sol.decks:
        if b_deck.deck_id not in focus_seen_ids:
            focus_breakdowns.append(b_deck)
            focus_seen_ids.add(b_deck.deck_id)

    solve_cfg = baseline_solve_cfg.model_copy(
        update={
            "max_candidates": max(n_decks, len(focus_breakdowns)),
            "max_time_seconds": 0.80,
        }
    )

    # --- 1. Counterfactual Card Upgrade ROI (stratified across all 5 rarities) ---
    index_by_card: dict[int, list[int]] = {}
    for idx, b in enumerate(focus_breakdowns):
        for cid in set(b.card_ids):
            index_by_card.setdefault(cid, []).append(idx)

    def _effective_lvl(owned: PlayerCard) -> int | None:
        raw = owned.normalized_level
        if raw is None:
            return None
        return max(raw, min_card_level) if min_card_level is not None else raw

    card_priority: Counter[int] = Counter()
    sorted_focus = sorted(focus_breakdowns, key=lambda b: b.total_score, reverse=True)
    for b in sorted_focus[: max(24, len(baseline_sol.decks))]:
        weight = 3 if b.deck_id in baseline_deck_ids else 1
        for cid in b.card_ids:
            owned = cards_by_id.get(cid)
            if owned is None or owned.rarity is None:
                continue
            eff_lvl = _effective_lvl(owned)
            if eff_lvl is not None and eff_lvl < target_int:
                card_priority[cid] += weight

    eligible_focus_ids = [
        cid
        for cid in index_by_card
        if (owned := cards_by_id.get(cid)) is not None
        and owned.rarity is not None
        and (eff := _effective_lvl(owned)) is not None
        and eff < target_int
    ]
    breakpoints_by_card: dict[int, list[str]] = {
        cid: _compute_breakpoints_rescued(
            cid,
            _effective_lvl(cards_by_id[cid]) or 1,
            target_int,
        )
        for cid in eligible_focus_ids
    }
    selected_card_ids = _select_stratified_card_candidates(
        eligible_focus_ids,
        cards_by_id,
        card_priority,
        breakpoints_by_card,
        meta_usage_counts,
        max_cards_to_test,
    )

    positive_card_rois: list[CardUpgradeROI] = []
    tested_roi_by_id: dict[int, CardUpgradeROI] = {}
    per_rarity_pool: dict[CardRarity, list[CardUpgradeROI]] = _empty_by_rarity()
    evaluated_cids: set[int] = set()

    # Map each card to outside-focus real meta decks so upgrading a buried staple
    # (e.g. Lv12 Fireball) can inject decks it unlocks during counterfactual solving.
    focus_deck_ids_set = {b.deck_id for b in focus_breakdowns}
    card_to_outside_decks: dict[int, list[str]] = {}
    for b in filtered:
        if b.deck_id in focus_deck_ids_set:
            continue
        m_deck = deck_by_id[b.deck_id]
        if m_deck.is_substituted or m_deck.substitutions_count > 0:
            continue
        for cid in set(b.card_ids):
            card_to_outside_decks.setdefault(cid, []).append(b.deck_id)

    for cid in selected_card_ids:
        owned = cards_by_id[cid]
        cur_lvl = owned.normalized_level
        if cur_lvl is None or owned.rarity is None or cur_lvl >= target_int:
            continue
        evaluated_cids.add(cid)

        mutated_profile = _with_upgraded_card(profile, cid, target_int)
        mutated_breakdowns: list[DeckScoreBreakdown] = list(focus_breakdowns)
        changed = False
        for idx in index_by_card.get(cid, []):
            base_b = focus_breakdowns[idx]
            new_b = evaluate_deck(
                deck_by_id[base_b.deck_id],
                mutated_profile,
                playstyle,
                meta_percentile=percentiles[base_b.deck_id],
                mode=mode,
                synergy_scorer=cached_scorer,
                elixir_overrides=elixir_overrides,
                personalization_strength=personalization_strength,
                min_card_level=min_card_level,
            )
            mutated_breakdowns[idx] = new_b
            if not math.isclose(new_b.total_score, base_b.total_score, abs_tol=1e-9):
                changed = True

        # Inject up to 2 highest-meta outside-focus real decks using this card.
        outside_cids = sorted(
            card_to_outside_decks.get(cid, ()),
            key=lambda did: (percentiles[did], did),
            reverse=True,
        )
        for did in outside_cids[:_MAX_INJECTED_DECKS_PER_CARD]:
            injected_b = evaluate_deck(
                deck_by_id[did],
                mutated_profile,
                playstyle,
                meta_percentile=percentiles[did],
                mode=mode,
                synergy_scorer=cached_scorer,
                elixir_overrides=elixir_overrides,
                personalization_strength=personalization_strength,
                min_card_level=min_card_level,
            )
            mutated_breakdowns.append(injected_b)
            changed = True

        delta = 0.0
        new_q = baseline_q_set
        affected: tuple[str, ...] = ()
        if changed:
            solve_cfg_card = (
                solve_cfg.model_copy(
                    update={
                        "max_candidates": max(solve_cfg.max_candidates, len(mutated_breakdowns))
                    }
                )
                if len(mutated_breakdowns) > solve_cfg.max_candidates
                else solve_cfg
            )
            sols, _ = solve_from_breakdowns(mutated_breakdowns, solve_cfg_card)
            if sols:
                new_sol = sols[0]
                candidate_affected = tuple(d.name for d in new_sol.decks if cid in d.card_ids)
                raw_delta = new_sol.set_score.total_score - baseline_q_set
                # Only credit gain when the upgraded card is actually in the winning lineup
                # (prevents timeout discrepancies from creating phantom boosts).
                if raw_delta > 0.0 and candidate_affected:
                    delta = raw_delta
                    new_q = new_sol.set_score.total_score
                    affected = candidate_affected
                else:
                    new_q = baseline_q_set

        roi = _build_card_roi(
            owned,
            target_int,
            delta_q_set=delta,
            new_q_set=new_q,
            breakpoints_rescued=breakpoints_by_card.get(cid, []),
            meta_deck_usage_count=meta_usage_counts.get(cid, 0),
            meta_match_volume=meta_match_volumes.get(cid, 0),
            archetype_count=len(card_archetypes.get(cid, ())),
            max_meta_volume=max_meta_volume,
            affected_decks=affected,
        )
        tested_roi_by_id[cid] = roi
        per_rarity_pool[owned.rarity].append(roi)
        if roi.delta_q_set > 0.0:
            positive_card_rois.append(roi)

    # Backfill any rarity short of top_n with corpus-wide versatility/breakpoint staples
    # (zero extra CP-SAT solves; delta_q_set=0.0).
    for rarity in CardRarity:
        if len(per_rarity_pool[rarity]) >= top_n:
            continue
        extras: list[tuple[int, int, int, int]] = []
        for cid, usage in meta_usage_counts.items():
            if cid in evaluated_cids or cid in excluded_cards:
                continue
            owned = cards_by_id.get(cid)
            if (
                owned is None
                or owned.rarity is not rarity
                or owned.normalized_level is None
                or owned.normalized_level >= target_int
            ):
                continue
            bp = breakpoints_by_card.get(cid)
            if bp is None:
                bp = _compute_breakpoints_rescued(cid, owned.normalized_level, target_int)
                breakpoints_by_card[cid] = bp
            extras.append((len(bp), usage, -cid, cid))
        extras.sort(reverse=True)
        need = top_n - len(per_rarity_pool[rarity])
        for _, usage, _, cid in extras[:need]:
            owned = cards_by_id[cid]
            per_rarity_pool[rarity].append(
                _build_card_roi(
                    owned,
                    target_int,
                    delta_q_set=0.0,
                    new_q_set=baseline_q_set,
                    breakpoints_rescued=breakpoints_by_card.get(cid, []),
                    meta_deck_usage_count=usage,
                    meta_match_volume=meta_match_volumes.get(cid, 0),
                    archetype_count=len(card_archetypes.get(cid, ())),
                    max_meta_volume=max_meta_volume,
                    affected_decks=(),
                )
            )

    # Full-corpus F2P Long-Term Investment ranking (0 extra CP-SAT solves).
    f2p_candidates: list[CardUpgradeROI] = []
    for cid, usage in meta_usage_counts.items():
        if cid in excluded_cards or usage <= 0:
            continue
        owned = cards_by_id.get(cid)
        if (
            owned is None
            or owned.rarity is None
            or owned.normalized_level is None
            or owned.normalized_level >= target_int
        ):
            continue
        existing = tested_roi_by_id.get(cid)
        if existing is not None:
            f2p_candidates.append(existing)
            continue
        bp = breakpoints_by_card.get(cid)
        if bp is None:
            bp = _compute_breakpoints_rescued(cid, owned.normalized_level, target_int)
            breakpoints_by_card[cid] = bp
        f2p_candidates.append(
            _build_card_roi(
                owned,
                target_int,
                delta_q_set=0.0,
                new_q_set=baseline_q_set,
                breakpoints_rescued=bp,
                meta_deck_usage_count=usage,
                meta_match_volume=meta_match_volumes.get(cid, 0),
                archetype_count=len(card_archetypes.get(cid, ())),
                max_meta_volume=max_meta_volume,
                affected_decks=(),
            )
        )
    f2p_candidates.sort(
        key=lambda r: (
            r.f2p_value_score,
            r.meta_deck_usage_count,
            r.archetype_count,
            len(r.breakpoints_rescued),
            -r.card_id,
        ),
        reverse=True,
    )
    f2p_long_term = tuple(f2p_candidates[: max(top_n, 8)])

    positive_card_rois.sort(key=_card_roi_sort_key, reverse=True)
    by_rarity_ranked: dict[CardRarity, list[CardUpgradeROI]] = {
        rarity: sorted(per_rarity_pool[rarity], key=_card_roi_sort_key, reverse=True)[:top_n]
        for rarity in CardRarity
    }

    # --- 2. Full-Corpus Evolution & Hero Unlock ROI (with deck injection + Tier 2 backfill) ---
    focus_pos_by_id = {b.deck_id: idx for idx, b in enumerate(focus_breakdowns)}
    filtered_score_by_id = {b.deck_id: b.total_score for b in filtered}
    evo_priority: Counter[int] = Counter()
    hero_priority: Counter[int] = Counter()
    form_to_deck_ids: dict[tuple[int, FormKind], set[str]] = {}

    for b in filtered:
        meta_deck = deck_by_id[b.deck_id]
        deck_id = b.deck_id
        weight = 3 if deck_id in baseline_deck_ids else (1 if deck_id in focus_pos_by_id else 0)
        for cid in set(meta_deck.required_evo_card_ids):
            owned = cards_by_id.get(cid)
            if owned is not None and not owned.has_evolution:
                evo_priority[cid] += weight
                form_to_deck_ids.setdefault((cid, "evo"), set()).add(deck_id)
        for cid in set(meta_deck.required_hero_card_ids):
            owned = cards_by_id.get(cid)
            if owned is not None and not owned.has_hero:
                hero_priority[cid] += weight
                form_to_deck_ids.setdefault((cid, "hero"), set()).add(deck_id)

    selected_forms = _select_balanced_form_candidates(
        evo_priority,
        hero_priority,
        evo_usage_counts,
        hero_usage_counts,
        max_forms_to_test,
    )

    tier1_evo_rois: list[FormUnlockROI] = []
    tier1_hero_rois: list[FormUnlockROI] = []
    for cid, form in selected_forms:
        matching_deck_ids = sorted(
            form_to_deck_ids.get((cid, form), ()),
            key=lambda did: (percentiles[did], filtered_score_by_id[did], did),
            reverse=True,
        )
        if not matching_deck_ids:
            continue

        mutated_profile = _with_unlocked_form(profile, cid, form)
        mutated_breakdowns = list(focus_breakdowns)
        changed = False

        # Re-evaluate unique in-focus decks requiring this form.
        in_focus_ids = [did for did in matching_deck_ids if did in focus_pos_by_id]
        for did in in_focus_ids:
            idx = focus_pos_by_id[did]
            base_b = focus_breakdowns[idx]
            new_b = evaluate_deck(
                deck_by_id[did],
                mutated_profile,
                playstyle,
                meta_percentile=percentiles[did],
                mode=mode,
                synergy_scorer=cached_scorer,
                elixir_overrides=elixir_overrides,
                personalization_strength=personalization_strength,
                min_card_level=min_card_level,
            )
            mutated_breakdowns[idx] = new_b
            if not math.isclose(new_b.total_score, base_b.total_score, abs_tol=1e-9):
                changed = True

        # Inject top 4 highest-meta decks requiring this form from outside focus_limit.
        outside_ids = [did for did in matching_deck_ids if did not in focus_pos_by_id]
        for did in outside_ids[:_MAX_INJECTED_DECKS_PER_FORM]:
            injected_b = evaluate_deck(
                deck_by_id[did],
                mutated_profile,
                playstyle,
                meta_percentile=percentiles[did],
                mode=mode,
                synergy_scorer=cached_scorer,
                elixir_overrides=elixir_overrides,
                personalization_strength=personalization_strength,
                min_card_level=min_card_level,
            )
            mutated_breakdowns.append(injected_b)
            changed = True

        if not changed:
            continue

        solve_cfg_form = (
            solve_cfg.model_copy(
                update={"max_candidates": max(solve_cfg.max_candidates, len(mutated_breakdowns))}
            )
            if len(mutated_breakdowns) > solve_cfg.max_candidates
            else solve_cfg
        )
        sols, _ = solve_from_breakdowns(mutated_breakdowns, solve_cfg_form)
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
            if (cid in d.active_evolutions if form == "evo" else cid in d.active_heroes)
        )
        # Never credit a form unlock if the winning lineup does not even slot that form.
        if not affected:
            continue
        form_usage = (
            evo_usage_counts.get(cid, 0) if form == "evo" else hero_usage_counts.get(cid, 0)
        )
        cur_lvl = cards_by_id[cid].normalized_level or 0
        roi_item = FormUnlockROI(
            card_id=cid,
            card_name=get_card_metadata(cid).name,
            form=form,
            delta_q_set=round(delta, 4),
            new_q_set=round(new_q, 4),
            meta_deck_usage_count=form_usage,
            affected_decks=affected,
            reason_label=f"+{delta:.2f} Score Boost",
            card_current_level=cur_lvl,
        )
        if form == "evo":
            tier1_evo_rois.append(roi_item)
        else:
            tier1_hero_rois.append(roi_item)

    # Sort Evo/Hero Tier 1 strictly by score boost, then real meta breadth — AND exclude
    # outside-focus deck injections whose un-mutated score already existed in baseline_pool
    # (already prevented by pinning the true 300-candidate baseline above!).
    tier1_evo_rois.sort(key=_form_roi_sort_key, reverse=True)
    tier1_hero_rois.sort(key=_form_roi_sort_key, reverse=True)
    combined_tier1 = sorted(
        (*tier1_evo_rois, *tier1_hero_rois),
        key=_form_roi_sort_key,
        reverse=True,
    )

    evo_unlocks = _backfill_form_unlocks(
        tier1_evo_rois,
        list(evo_priority.keys()),
        "evo",
        evo_usage_counts,
        cards_by_id,
        target_int=target_int,
        baseline_q_set=baseline_q_set,
        top_n=top_n,
    )
    hero_unlocks = _backfill_form_unlocks(
        tier1_hero_rois,
        list(hero_priority.keys()),
        "hero",
        hero_usage_counts,
        cards_by_id,
        target_int=target_int,
        baseline_q_set=baseline_q_set,
        top_n=top_n,
    )

    return UpgradeRoadmap(
        baseline_q_set=round(baseline_q_set, 4),
        target_level=playstyle.target_level,
        card_upgrades=tuple(positive_card_rois[:top_n]),
        f2p_long_term=f2p_long_term,
        by_rarity=by_rarity_ranked,
        evo_unlocks=evo_unlocks,
        hero_unlocks=hero_unlocks,
        form_unlocks=tuple(combined_tier1[:top_n]),
        elapsed_seconds=round(time.perf_counter() - t0, 4),
    )


__all__ = [
    "CardUpgradeROI",
    "FormKind",
    "FormUnlockROI",
    "UpgradeRoadmap",
    "compute_upgrade_roadmap",
]

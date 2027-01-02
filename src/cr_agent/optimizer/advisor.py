"""Overall meta versatility and deck-unlocking Upgrade & Evo/Hero Advisor."""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from cr_agent.domain.cards import SUBSTITUTION_GROUPS, get_card_metadata
from cr_agent.domain.economy import compute_upgrade_cost
from cr_agent.domain.interactions import analyze_deck_breakpoints
from cr_agent.models.clash import CardRarity, PlayerCard, PlayerProfile
from cr_agent.profiler.playstyle import (
    NEUTRAL_MASTERY_PRIOR,
    PlayerPlaystyle,
    compute_debiased_mastery,
    compute_skill_transfer,
)
from cr_agent.scoring.evaluator import (
    DEFAULT_LEVEL_DECAY_LAMBDA,
    DeckScoreBreakdown,
    MetaDeck,
    compute_corpus_percentiles,
    get_form_slot_limits,
)

FormKind = Literal["evo", "hero"]
UpgradeFocus = Literal["overall", "for_my_decks", "best_value", "my_playstyle"]

_REDUNDANCY_GROUP_LABELS: Final[dict[str, str]] = {
    "small_spell": "small spells",
    "big_spell": "big spells",
    "defensive_building": "defensive buildings",
    "cycle_spirit": "cycle spirits",
}


def _card_redundancy_note(
    card_id: int,
    cards_by_id: Mapping[int, PlayerCard],
    playable_floor: int,
) -> str | None:
    """Flag when the player already owns 2+ playable substitutes in the same utility role."""
    for group_name, label in _REDUNDANCY_GROUP_LABELS.items():
        group = SUBSTITUTION_GROUPS.get(group_name)
        if not group or card_id not in group:
            continue
        ready_others = sum(
            1
            for other_id in group
            if other_id != card_id
            and (other := cards_by_id.get(other_id)) is not None
            and (other.normalized_level or 0) >= playable_floor
        )
        if ready_others >= 2:
            return f"You already have {ready_others} {label} at Lv{playable_floor}+"
    return None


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


def _card_overall_sort_key(roi: CardUpgradeROI) -> tuple[float, int, int, int, int, int]:
    return (
        roi.overall_score,
        roi.newly_playable_decks,
        roi.newly_maxed_decks,
        roi.meta_deck_usage_count,
        roi.archetype_count,
        -roi.card_id,
    )


def _deck_unlock_sort_key(roi: CardUpgradeROI) -> tuple[int, int, float, int, int]:
    return (
        roi.newly_playable_decks,
        roi.newly_maxed_decks,
        roi.overall_score,
        roi.meta_deck_usage_count,
        -roi.card_id,
    )


def _form_overall_sort_key(roi: FormUnlockROI) -> tuple[float, int, int, int, int]:
    return (
        roi.overall_score,
        roi.playable_decks_now,
        roi.meta_deck_usage_count,
        roi.archetype_count,
        -roi.card_id,
    )


def _level_readiness_label(card_level: int, target_int: int) -> str:
    if card_level >= target_int:
        return f"Lv{card_level} maxed"
    if card_level >= target_int - 1:
        return f"Lv{card_level} playable"
    return f"Lv{card_level} (needs upgrades)"


def _form_reason_label(
    usage: int,
    archetype_count: int,
    playable_now: int,
    card_level: int,
    target_int: int,
) -> str:
    deck_noun = "deck" if usage == 1 else "decks"
    readiness = _level_readiness_label(card_level, target_int)
    parts: list[str] = []
    if playable_now > 0:
        p_noun = "deck" if playable_now == 1 else "decks"
        parts.append(f"{playable_now} playable {p_noun} ready now")
    parts.append(f"{usage} meta {deck_noun} ({archetype_count}/8 archetypes)")
    parts.append(readiness)
    return " · ".join(parts)


class CardUpgradeROI(BaseModel):
    """Account-wide versatility, marginal Gold ROI, and active-deck upgrade value."""

    model_config = ConfigDict(frozen=True)

    card_id: int
    card_name: str
    rarity: CardRarity
    current_level: int
    target_level: int
    overall_score: float = Field(ge=0.0, le=100.0)
    versatility_score: float = Field(default=0.0, ge=0.0, le=100.0)
    deck_unlock_score: float = Field(default=0.0, ge=0.0, le=100.0)
    focus_score: float = Field(default=0.0, ge=0.0, le=100.0)
    marginal_score_next: float = Field(default=0.0, ge=0.0)
    roi_per_100k_gold: float = Field(default=0.0, ge=0.0)
    in_active_decks: bool = False
    active_deck_count: int = Field(default=0, ge=0)
    newly_playable_decks: int = Field(default=0, ge=0)
    newly_playable_next_step: int = Field(default=0, ge=0)
    newly_maxed_decks: int = Field(default=0, ge=0)
    unlocked_archetypes: tuple[str, ...] = ()
    owned_copies: int = 0
    copies_needed_next: int = 0
    copies_short_next: int = 0
    gold_next: int = 0
    copies_short_target: int = 0
    gold_target: int = 0
    next_step_ready: bool = False
    breakpoints_rescued: list[str] = Field(default_factory=list)
    breakpoints_next_step: list[str] = Field(default_factory=list)
    meta_deck_usage_count: int = 0
    archetype_count: int = 0
    tier_label: str = ""
    redundancy_note: str | None = None
    reason_note: str | None = None


class FormUnlockROI(BaseModel):
    """Account-wide versatility and deck-unlocking value for unlocking one Evo or Hero."""

    model_config = ConfigDict(frozen=True)

    card_id: int
    card_name: str
    form: FormKind
    overall_score: float = Field(ge=0.0, le=100.0)
    meta_deck_usage_count: int = 0
    archetype_count: int = 0
    playable_decks_now: int = 0
    card_current_level: int = 0
    reason_label: str = ""


class UpgradeRoadmap(BaseModel):
    """Account upgrade and Evo/Hero unlock recommendations across multiple goals."""

    model_config = ConfigDict(frozen=True)

    target_level: float = Field(ge=1.0, le=16.0)
    playable_floor: int = Field(default=1, ge=1, le=16)
    focus: UpgradeFocus = "overall"
    total_meta_decks: int = Field(default=0, ge=0)
    playable_deck_count: int = Field(default=0, ge=0)
    maxed_deck_count: int = Field(default=0, ge=0)
    card_upgrades: tuple[CardUpgradeROI, ...] = ()
    ready_now_upgrades: tuple[CardUpgradeROI, ...] = ()
    deck_unlock_upgrades: tuple[CardUpgradeROI, ...] = ()
    active_deck_upgrades: tuple[CardUpgradeROI, ...] = ()
    best_value_upgrades: tuple[CardUpgradeROI, ...] = ()
    playstyle_upgrades: tuple[CardUpgradeROI, ...] = ()
    by_rarity: dict[CardRarity, list[CardUpgradeROI]] = Field(default_factory=_empty_by_rarity)
    evo_unlocks: list[FormUnlockROI] = Field(default_factory=list)
    hero_unlocks: list[FormUnlockROI] = Field(default_factory=list)
    form_unlocks: tuple[FormUnlockROI, ...] = ()
    elapsed_seconds: float = Field(default=0.0, ge=0.0)


def _compute_overall_card_score(
    *,
    meta_weight: float,
    max_meta_weight: float,
    unlock_lift: float,
    max_unlock_lift: float,
    archetype_count: int,
    breakpoint_count: int,
    newly_playable_decks: int,
    copies_short_target: int,
    next_step_ready: bool,
) -> tuple[float, float, float, str]:
    """Compute mode-independent ``(overall, versatility, unlock, tier_label)`` scores.

    When complete 8-card meta decks are owned (``max_unlock_lift > 0``):
      - 40%: near-ready meta deck unlock lift (weighted by quality & other-7 readiness)
      - 30%: sqrt-scaled quality-weighted meta presence
      - 15%: archetype breadth (distinct archetypes / 8)
      - 10%: fatal level breakpoints rescued, scaled by meta relevance
      -  5%: copy readiness (nudges cards ready to upgrade without hiding staples)

    If no complete 8-card meta deck is owned yet, weight re-normalizes smoothly
    onto versatility, archetype breadth, breakpoints, and copy readiness.
    """
    if meta_weight <= 0.0 or max_meta_weight <= 0.0:
        return 0.0, 0.0, 0.0, "Niche / Specialist"

    meta_norm = math.sqrt(min(1.0, meta_weight / max_meta_weight))
    breadth_norm = min(1.0, archetype_count / 8.0)
    raw_bp_norm = min(1.0, breakpoint_count / 2.0)
    bp_norm = raw_bp_norm * (0.25 + 0.75 * meta_norm)

    if copies_short_target == 0:
        readiness_norm = 1.0
    elif next_step_ready:
        readiness_norm = 0.60
    else:
        readiness_norm = 0.0

    versatility_score = round(100.0 * (0.70 * meta_norm + 0.30 * breadth_norm), 1)
    if max_unlock_lift > 0.0:
        lift_norm = math.sqrt(min(1.0, unlock_lift / max_unlock_lift))
        unlock_score = round(100.0 * lift_norm, 1)
        overall_score = round(
            100.0
            * (
                0.40 * lift_norm
                + 0.30 * meta_norm
                + 0.15 * breadth_norm
                + 0.10 * bp_norm
                + 0.05 * readiness_norm
            ),
            1,
        )
    else:
        unlock_score = 0.0
        overall_score = round(
            100.0
            * (
                0.50 * meta_norm
                + 0.25 * breadth_norm
                + 0.15 * bp_norm
                + 0.10 * readiness_norm
            ),
            1,
        )

    if newly_playable_decks >= 3 and next_step_ready:
        label = "Deck Unlocker · Ready Now"
    elif newly_playable_decks >= 3 and archetype_count >= 5:
        label = "Top Versatility · Unlocks Decks"
    elif newly_playable_decks >= 3:
        label = "Deck Unlocker"
    elif copies_short_target == 0 and archetype_count >= 5 and meta_norm >= 0.40:
        label = "Evergreen · Ready Now"
    elif archetype_count >= 6 and meta_norm >= 0.45 and overall_score >= 58.0:
        label = "Evergreen Staple"
    elif archetype_count >= 5 and meta_norm >= 0.35 and overall_score >= 45.0:
        label = "Core Staple"
    else:
        label = "Niche / Specialist"

    return overall_score, versatility_score, unlock_score, label


def _rank_form_unlocks(
    form: FormKind,
    raw_weights: Mapping[int, float],
    usage_counts: Mapping[int, int],
    arch_sets: Mapping[int, set[str]],
    playable_counts: Mapping[int, int],
    cards_by_id: Mapping[int, PlayerCard],
    *,
    target_int: int,
    top_n: int,
) -> list[FormUnlockROI]:
    if not raw_weights or top_n <= 0:
        return []
    max_raw = max(raw_weights.values(), default=1.0)
    results: list[FormUnlockROI] = []
    for cid, raw in raw_weights.items():
        owned = cards_by_id.get(cid)
        if owned is None:
            continue
        usage = usage_counts.get(cid, 0)
        if usage <= 0:
            continue
        arch_count = len(arch_sets.get(cid, ()))
        playable_now = playable_counts.get(cid, 0)
        cur_lvl = owned.normalized_level or 0
        r_norm = math.sqrt(min(1.0, raw / max_raw)) if max_raw > 0.0 else 0.0
        b_norm = min(1.0, arch_count / 8.0)
        playable_floor = max(1, target_int - 1)
        if cur_lvl >= target_int:
            lvl_factor = 1.0
        elif cur_lvl >= playable_floor:
            lvl_factor = 0.95
        elif cur_lvl == playable_floor - 1:
            lvl_factor = 0.65
        else:
            lvl_factor = 0.35
        score = round(100.0 * lvl_factor * (0.75 * r_norm + 0.25 * b_norm), 1)
        results.append(
            FormUnlockROI(
                card_id=cid,
                card_name=get_card_metadata(cid).name,
                form=form,
                overall_score=score,
                meta_deck_usage_count=usage,
                archetype_count=arch_count,
                playable_decks_now=playable_now,
                card_current_level=cur_lvl,
                reason_label=_form_reason_label(
                    usage,
                    arch_count,
                    playable_now,
                    cur_lvl,
                    target_int,
                ),
            )
        )
    results.sort(key=_form_overall_sort_key, reverse=True)
    return results[:top_n]


def compute_upgrade_roadmap(
    decks: Sequence[MetaDeck],
    profile: PlayerProfile,
    playstyle: PlayerPlaystyle,
    *,
    top_n: int = 5,
    focus_decks: Sequence[DeckScoreBreakdown | MetaDeck] = (),
    focus: UpgradeFocus = "overall",
) -> UpgradeRoadmap:
    """Rank card upgrades and Evo/Hero unlocks across global, active-deck, ROI, and playstyle views.

    Always populates ``card_upgrades`` / ``ready_now_upgrades`` / ``deck_unlock_upgrades`` /
    ``by_rarity`` using the global versatility & deck-unlock formula (mode-independent),
    and additionally populates:
      - ``active_deck_upgrades``: upgrades fixing ``focus_decks`` (or ``profile.current_deck``).
      - ``best_value_upgrades``: marginal ``+1`` level impact per 100k Gold spent.
      - ``playstyle_upgrades``: personalized by archetype affinity, skill transfer, mastery,
        and non-redundant utility-role coverage.
    """
    t0 = time.perf_counter()
    target_int = max(1, min(16, round(playstyle.target_level)))
    playable_floor = max(1, target_int - 1)
    max_evos, max_hc, _ = get_form_slot_limits(profile.trophies)

    # Strictly use real unsubstituted/unsynthesized decks so variants never skew meta counts.
    real_decks = [
        d
        for d in decks
        if not d.is_substituted and not d.is_synthesized and d.substitutions_count == 0
    ]
    source_decks = real_decks if real_decks else list(decks)
    if not source_decks or top_n <= 0:
        return UpgradeRoadmap(
            target_level=playstyle.target_level,
            playable_floor=playable_floor,
            focus=focus,
            total_meta_decks=len(source_decks),
            elapsed_seconds=round(time.perf_counter() - t0, 4),
        )

    percentiles = compute_corpus_percentiles(source_decks)
    cards_by_id = {c.id: c for c in profile.cards}

    # Resolve player's active deck cards (recommended lineup if provided, else current deck).
    active_deck_card_lists: list[tuple[int, ...]] = [
        tuple(dict.fromkeys(int(c) for c in d.card_ids)) for d in focus_decks if d.card_ids
    ]
    if not active_deck_card_lists and profile.current_deck:
        active_deck_card_lists = [
            tuple(dict.fromkeys(int(c.id) for c in profile.current_deck))
        ]
    active_card_counts: Counter[int] = Counter(
        cid for clist in active_deck_card_lists for cid in clist
    )

    card_meta_weight: defaultdict[int, float] = defaultdict(float)
    card_deck_count: Counter[int] = Counter()
    card_archetypes: dict[int, set[str]] = {}
    card_unlock_lift: defaultdict[int, float] = defaultdict(float)
    card_marginal_lift: defaultdict[int, float] = defaultdict(float)
    card_playstyle_weight: defaultdict[int, float] = defaultdict(float)
    hard_playable: Counter[int] = Counter()
    hard_playable_next: Counter[int] = Counter()
    hard_maxed: Counter[int] = Counter()
    unlocked_archs: dict[int, set[str]] = {}

    evo_raw_weight: defaultdict[int, float] = defaultdict(float)
    evo_usage_counts: Counter[int] = Counter()
    evo_archetypes: dict[int, set[str]] = {}
    evo_playable_now: Counter[int] = Counter()

    hero_raw_weight: defaultdict[int, float] = defaultdict(float)
    hero_usage_counts: Counter[int] = Counter()
    hero_archetypes: dict[int, set[str]] = {}
    hero_playable_now: Counter[int] = Counter()

    playable_deck_count = 0
    maxed_deck_count = 0
    arch_aff_values = [max(0.0, v) for v in playstyle.archetype_affinity.values()]
    max_arch_aff = max(arch_aff_values, default=1.0) or 1.0
    active_card_set = set(active_card_counts.keys())

    for deck in source_decks:
        dw = (0.35 + 0.65 * percentiles[deck.deck_id]) * math.sqrt(max(1, deck.matches))
        arch_enum = deck.resolved_archetype
        arch_val = arch_enum.value
        unique_cards = tuple(dict.fromkeys(deck.card_ids))

        if playstyle.is_neutral_fallback:
            deck_ps_fit = 1.0
        else:
            aff_norm = max(0.0, playstyle.archetype_affinity.get(arch_enum, 0.0)) / max_arch_aff
            skill_fit = compute_skill_transfer(unique_cards, playstyle)
            mast_fit = compute_debiased_mastery(unique_cards, playstyle)
            deck_ps_fit = 0.25 + 0.75 * (0.45 * aff_norm + 0.35 * skill_fit + 0.20 * mast_fit)

        lvls: dict[int, int] = {}
        all_owned = True
        owned_evo_count_in_deck = 0
        owned_hero_count_in_deck = 0
        for cid in unique_cards:
            card_meta_weight[cid] += dw
            card_deck_count[cid] += 1
            card_archetypes.setdefault(cid, set()).add(arch_val)
            card_playstyle_weight[cid] += dw * deck_ps_fit
            owned = cards_by_id.get(cid)
            if owned is None or owned.normalized_level is None:
                all_owned = False
            else:
                lvls[cid] = owned.normalized_level
                if owned.has_evolution:
                    owned_evo_count_in_deck += 1
                if owned.has_hero:
                    owned_hero_count_in_deck += 1

        deck_ready = 0.0
        deck_is_playable = False
        if all_owned and unique_cards:
            sens = {cid: get_card_metadata(cid).level_sensitivity for cid in unique_cards}
            below_floor = [cid for cid in unique_cards if lvls[cid] < playable_floor]
            below_target = [cid for cid in unique_cards if lvls[cid] < target_int]

            if not below_floor:
                playable_deck_count += 1
                deck_is_playable = True
            elif len(below_floor) == 1:
                bcid = below_floor[0]
                hard_playable[bcid] += 1
                unlocked_archs.setdefault(bcid, set()).add(arch_val)
                if lvls[bcid] + 1 >= playable_floor:
                    hard_playable_next[bcid] += 1

            if not below_target:
                maxed_deck_count += 1
            elif len(below_target) == 1:
                bcid = below_target[0]
                hard_maxed[bcid] += 1
                unlocked_archs.setdefault(bcid, set()).add(arch_val)

            total_sens = sum(sens.values())
            weighted_def = sum(
                sens[cid] * (max(0.0, float(target_int - lvls[cid])) ** 1.5)
                for cid in unique_cards
            )
            deck_ready = (
                math.exp(-DEFAULT_LEVEL_DECAY_LAMBDA * (weighted_def / total_sens))
                if total_sens > 0.0
                else 1.0
            )

            for cid in unique_cards:
                if lvls[cid] >= target_int:
                    continue
                other_sens = total_sens - sens[cid]
                own_def = sens[cid] * (max(0.0, float(target_int - lvls[cid])) ** 1.5)
                next_def = sens[cid] * (max(0.0, float(target_int - (lvls[cid] + 1))) ** 1.5)
                other_def = max(0.0, weighted_def - own_def)
                other7_ready = (
                    math.exp(-DEFAULT_LEVEL_DECAY_LAMBDA * (other_def / other_sens))
                    if other_sens > 0.0
                    else 1.0
                )
                delta_r = 1.0 - math.exp(
                    -DEFAULT_LEVEL_DECAY_LAMBDA * (max(0.0, float(target_int - lvls[cid])) ** 1.5)
                )
                delta_r_next = math.exp(
                    -DEFAULT_LEVEL_DECAY_LAMBDA * (next_def / max(1e-6, total_sens))
                ) - math.exp(
                    -DEFAULT_LEVEL_DECAY_LAMBDA * (own_def / max(1e-6, total_sens))
                )
                sens_factor = 0.60 + 0.40 * (sens[cid] / 1.5)
                card_unlock_lift[cid] += dw * (other7_ready**2.0) * delta_r * sens_factor
                card_marginal_lift[cid] += dw * (0.35 + 0.65 * other7_ready) * max(
                    0.0, delta_r_next
                )

        # Respect Arena slot saturation and active-deck alignment for Evo/Hero unlocks.
        in_active_bonus = 1.45 if (set(unique_cards) & active_card_set) else 1.0
        evo_sat = 0.35 if (max_evos > 0 and owned_evo_count_in_deck >= max_evos) else 1.0
        hero_sat = 0.35 if (max_hc > 0 and owned_hero_count_in_deck >= max_hc) else 1.0
        form_weight = dw * (0.25 + 0.75 * (deck_ready**2.0)) * in_active_bonus

        if max_evos > 0:
            for cid in set(deck.required_evo_card_ids):
                owned = cards_by_id.get(cid)
                if owned is not None and not owned.has_evolution:
                    evo_usage_counts[cid] += 1
                    evo_archetypes.setdefault(cid, set()).add(arch_val)
                    evo_raw_weight[cid] += form_weight * evo_sat
                    if deck_is_playable:
                        evo_playable_now[cid] += 1
        if max_hc > 0:
            for cid in set(deck.required_hero_card_ids):
                owned = cards_by_id.get(cid)
                if owned is not None and not owned.has_hero:
                    hero_usage_counts[cid] += 1
                    hero_archetypes.setdefault(cid, set()).add(arch_val)
                    hero_raw_weight[cid] += form_weight * hero_sat
                    if deck_is_playable:
                        hero_playable_now[cid] += 1

    max_meta_weight = max(card_meta_weight.values(), default=0.0)
    max_unlock_lift = max(card_unlock_lift.values(), default=0.0)

    all_rois: list[CardUpgradeROI] = []
    by_rarity_pool: dict[CardRarity, list[CardUpgradeROI]] = _empty_by_rarity()
    value_scored: list[tuple[float, CardUpgradeROI]] = []
    playstyle_scored: list[tuple[float, CardUpgradeROI]] = []
    active_scored: list[tuple[float, CardUpgradeROI]] = []

    raw_roi_metrics: dict[int, tuple[float, float]] = {}  # cid -> (marginal_gain, roi_per_100k)
    for cid, owned in cards_by_id.items():
        cur_lvl = owned.normalized_level
        if owned.rarity is None or cur_lvl is None or cur_lvl >= target_int:
            continue
        in_active_cnt = active_card_counts.get(cid, 0)
        if card_deck_count[cid] <= 0 and in_active_cnt <= 0:
            continue
        bp_rescued = _compute_breakpoints_rescued(cid, cur_lvl, target_int)
        bp_next = _compute_breakpoints_rescued(cid, cur_lvl, cur_lvl + 1)
        cost = compute_upgrade_cost(
            owned.rarity,
            cur_lvl,
            target_int,
            owned_copies=owned.count or 0,
        )
        next_ready = cost.copies_needed_next > 0 and cost.copies_short_next == 0
        arch_count = len(card_archetypes.get(cid, ()))
        n_playable = hard_playable.get(cid, 0)
        n_playable_next = hard_playable_next.get(cid, 0)
        n_maxed = hard_maxed.get(cid, 0)

        overall_sc, vers_sc, unlock_sc, tier_lbl = _compute_overall_card_score(
            meta_weight=card_meta_weight[cid],
            max_meta_weight=max_meta_weight,
            unlock_lift=card_unlock_lift.get(cid, 0.0),
            max_unlock_lift=max_unlock_lift,
            archetype_count=arch_count,
            breakpoint_count=len(bp_rescued),
            newly_playable_decks=n_playable,
            copies_short_target=cost.copies_short_target,
            next_step_ready=next_ready,
        )
        redundancy_note = _card_redundancy_note(cid, cards_by_id, playable_floor)

        # True marginal +1-level impact per 100k Gold (not full cur -> target jump).
        card_sens = get_card_metadata(cid).level_sensitivity
        marginal_gain = card_marginal_lift.get(cid, 0.0) + (
            4.5 * len(bp_next) + 1.2 * card_sens * max(0, target_int - cur_lvl)
        )
        if in_active_cnt > 0:
            marginal_gain *= 1.0 + 0.35 * min(2, in_active_cnt)
        if redundancy_note is not None:
            marginal_gain *= 0.72
        gold_100k = max(0.05, cost.gold_next / 100_000.0)
        roi_per_100k = marginal_gain / gold_100k
        raw_roi_metrics[cid] = (marginal_gain, roi_per_100k)

        roi = CardUpgradeROI(
            card_id=cid,
            card_name=get_card_metadata(cid).name,
            rarity=owned.rarity,
            current_level=cur_lvl,
            target_level=target_int,
            overall_score=overall_sc,
            versatility_score=vers_sc,
            deck_unlock_score=unlock_sc,
            focus_score=overall_sc,
            marginal_score_next=round(marginal_gain, 3),
            roi_per_100k_gold=round(roi_per_100k, 2),
            in_active_decks=in_active_cnt > 0,
            active_deck_count=in_active_cnt,
            newly_playable_decks=n_playable,
            newly_playable_next_step=n_playable_next,
            newly_maxed_decks=n_maxed,
            unlocked_archetypes=tuple(sorted(unlocked_archs.get(cid, ()))),
            owned_copies=cost.owned_copies,
            copies_needed_next=cost.copies_needed_next,
            copies_short_next=cost.copies_short_next,
            gold_next=cost.gold_next,
            copies_short_target=cost.copies_short_target,
            gold_target=cost.gold_target,
            next_step_ready=next_ready,
            breakpoints_rescued=bp_rescued,
            breakpoints_next_step=bp_next,
            meta_deck_usage_count=card_deck_count[cid],
            archetype_count=arch_count,
            tier_label=tier_lbl,
            redundancy_note=redundancy_note,
        )
        if card_deck_count[cid] > 0:
            all_rois.append(roi)
            by_rarity_pool[owned.rarity].append(roi)

    max_roi_100k = max((m[1] for m in raw_roi_metrics.values()), default=1.0) or 1.0
    max_ps_weight = max(card_playstyle_weight.values(), default=1.0) or 1.0
    has_playable_step_cand = any(r.current_level + 1 >= playable_floor for r in all_rois)

    for roi in all_rois:
        cid = roi.card_id
        _, roi_100k = raw_roi_metrics[cid]
        val_norm = math.sqrt(min(1.0, roi_100k / max_roi_100k))
        ready_boost = 0.14 if roi.next_step_ready else 0.0
        bp_next_boost = min(0.16, 0.08 * len(roi.breakpoints_next_step))
        unlock_boost = min(0.16, 0.04 * roi.newly_playable_decks) + min(
            0.20, 0.10 * roi.newly_playable_next_step
        )
        # On high-level accounts, don't let cheap Lv11->12/12->13 steps with 0 unlocks
        # crowd out upgrades that actually bring cards into playable range.
        play_factor = (
            0.25
            if (has_playable_step_cand and roi.current_level + 1 < playable_floor)
            else 1.0
        )
        val_red_factor = 0.65 if roi.redundancy_note is not None else 1.0
        val_score = round(
            min(
                100.0,
                100.0
                * play_factor
                * val_red_factor
                * (0.64 * val_norm + ready_boost + bp_next_boost + unlock_boost),
            ),
            1,
        )
        bp_fix_note = (
            f" · Fixes {len(roi.breakpoints_next_step)} BP next lv"
            if roi.breakpoints_next_step
            else ""
        )
        val_reason = (
            f"+1 step ROI: {roi.gold_next:,}g"
            + (" · Ready now" if roi.next_step_ready else "")
            + bp_fix_note
        )
        value_scored.append(
            (
                val_score,
                roi.model_copy(
                    update={"focus_score": val_score, "reason_note": val_reason}
                ),
            )
        )

        ps_norm = math.sqrt(min(1.0, card_playstyle_weight[cid] / max_ps_weight))
        mast_val = playstyle.debiased_mastery_scores.get(cid, NEUTRAL_MASTERY_PRIOR)
        comfort_bonus = 0.18 if cid in playstyle.comfort_card_ids else 0.0
        red_factor = 0.72 if roi.redundancy_note is not None else 1.0
        ps_score = round(
            min(
                100.0,
                100.0
                * red_factor
                * (
                    0.50 * ps_norm
                    + 0.25 * mast_val
                    + 0.15 * (roi.deck_unlock_score / 100.0)
                    + comfort_bonus
                ),
            ),
            1,
        )
        ps_bits: list[str] = []
        if cid in playstyle.comfort_card_ids:
            ps_bits.append("Comfort card")
        if mast_val > NEUTRAL_MASTERY_PRIOR + 0.05:
            ps_bits.append(f"Mastery {mast_val:.0%}")
        ps_bits.append(f"{roi.archetype_count}/8 archs")
        playstyle_scored.append(
            (
                ps_score,
                roi.model_copy(
                    update={"focus_score": ps_score, "reason_note": " · ".join(ps_bits)}
                ),
            )
        )

    # Active-deck upgrades (includes cards in active_deck_card_lists even if rare in meta!).
    active_raw_map: dict[int, float] = {}
    for cid, cnt in active_card_counts.items():
        owned = cards_by_id.get(cid)
        if owned is None or owned.rarity is None or owned.normalized_level is None:
            continue
        cur_lvl = owned.normalized_level
        if cur_lvl >= target_int:
            continue
        card_sens = get_card_metadata(cid).level_sensitivity
        deficit = float(target_int - cur_lvl)
        bp_next = _compute_breakpoints_rescued(cid, cur_lvl, cur_lvl + 1)
        bp_all = _compute_breakpoints_rescued(cid, cur_lvl, target_int)
        cost = compute_upgrade_cost(
            owned.rarity, cur_lvl, target_int, owned_copies=owned.count or 0
        )
        next_ready = cost.copies_needed_next > 0 and cost.copies_short_next == 0
        n_play_cid = hard_playable.get(cid, 0)
        red_note_cid = _card_redundancy_note(cid, cards_by_id, playable_floor)
        shortage_factor = (
            1.0
            if (n_play_cid > 0 or bp_next or next_ready)
            else (1.0 / (1.0 + 0.0012 * cost.copies_short_next))
        )
        act_red_factor = 0.60 if red_note_cid is not None else 1.0
        urgency = (
            (
                (deficit**1.3) * card_sens * (1.0 + 0.30 * (cnt - 1))
                + 2.4 * len(bp_next)
                + 1.0 * len(bp_all)
                + 1.6 * math.sqrt(n_play_cid)
                + (1.5 if get_card_metadata(cid).is_win_condition and deficit >= 2.0 else 0.0)
                + (1.4 if next_ready else 0.0)
            )
            * shortage_factor
            * act_red_factor
        ) / max(0.35, (cost.gold_next / 100_000.0) ** 0.35)
        active_raw_map[cid] = urgency

    max_active_urg = max(active_raw_map.values(), default=1.0) or 1.0
    roi_by_id = {r.card_id: r for r in all_rois}
    for cid, urg in active_raw_map.items():
        owned = cards_by_id[cid]
        assert owned.rarity is not None
        assert owned.normalized_level is not None
        cur_lvl = owned.normalized_level
        act_score = round(min(100.0, 100.0 * math.sqrt(min(1.0, urg / max_active_urg))), 1)
        base_roi = roi_by_id.get(cid)
        if base_roi is None:
            bp_all = _compute_breakpoints_rescued(cid, cur_lvl, target_int)
            bp_next = _compute_breakpoints_rescued(cid, cur_lvl, cur_lvl + 1)
            cost = compute_upgrade_cost(
                owned.rarity, cur_lvl, target_int, owned_copies=owned.count or 0
            )
            next_ready = cost.copies_needed_next > 0 and cost.copies_short_next == 0
            base_roi = CardUpgradeROI(
                card_id=cid,
                card_name=get_card_metadata(cid).name,
                rarity=owned.rarity,
                current_level=cur_lvl,
                target_level=target_int,
                overall_score=act_score,
                focus_score=act_score,
                in_active_decks=True,
                active_deck_count=active_card_counts[cid],
                owned_copies=cost.owned_copies,
                copies_needed_next=cost.copies_needed_next,
                copies_short_next=cost.copies_short_next,
                gold_next=cost.gold_next,
                copies_short_target=cost.copies_short_target,
                gold_target=cost.gold_target,
                next_step_ready=next_ready,
                breakpoints_rescued=bp_all,
                breakpoints_next_step=bp_next,
                tier_label="Active Deck Pick",
            )
        reason_bits = [f"In {active_card_counts[cid]} active deck(s)"]
        if base_roi.breakpoints_next_step:
            reason_bits.append(f"Fixes {len(base_roi.breakpoints_next_step)} BP next lv")
        elif base_roi.breakpoints_rescued:
            reason_bits.append(f"{len(base_roi.breakpoints_rescued)} BP to Lv{target_int}")
        if base_roi.next_step_ready:
            reason_bits.append("Ready now")
        active_scored.append(
            (
                act_score,
                base_roi.model_copy(
                    update={
                        "focus_score": act_score,
                        "in_active_decks": True,
                        "active_deck_count": active_card_counts[cid],
                        "reason_note": " · ".join(reason_bits),
                    }
                ),
            )
        )

    all_rois.sort(key=_card_overall_sort_key, reverse=True)
    has_non_redundant_ready = any(
        (r.redundancy_note is None or r.newly_playable_decks > 0)
        for r in all_rois
        if r.next_step_ready
    )
    ready_now = sorted(
        (r for r in all_rois if r.next_step_ready),
        key=lambda r: (
            0
            if (
                not has_non_redundant_ready
                or r.redundancy_note is None
                or r.newly_playable_decks > 0
            )
            else -1,
            1 if (r.current_level + 1 >= playable_floor) else 0,
            r.newly_playable_next_step,
            r.newly_playable_decks,
            *_card_overall_sort_key(r),
        ),
        reverse=True,
    )
    deck_unlocks = sorted(
        (r for r in all_rois if r.newly_playable_decks > 0 or r.newly_maxed_decks > 0),
        key=_deck_unlock_sort_key,
        reverse=True,
    )
    value_scored.sort(
        key=lambda item: (item[0], item[1].next_step_ready, -item[1].gold_next),
        reverse=True,
    )
    playstyle_scored.sort(
        key=lambda item: (item[0], item[1].overall_score, -item[1].card_id),
        reverse=True,
    )
    active_scored.sort(
        key=lambda item: (item[0], item[1].next_step_ready, -item[1].card_id),
        reverse=True,
    )
    by_rarity_ranked: dict[CardRarity, list[CardUpgradeROI]] = {
        rarity: sorted(items, key=_card_overall_sort_key, reverse=True)[:top_n]
        for rarity, items in by_rarity_pool.items()
    }

    evo_unlocks = _rank_form_unlocks(
        "evo",
        evo_raw_weight,
        evo_usage_counts,
        evo_archetypes,
        evo_playable_now,
        cards_by_id,
        target_int=target_int,
        top_n=top_n,
    )
    hero_unlocks = _rank_form_unlocks(
        "hero",
        hero_raw_weight,
        hero_usage_counts,
        hero_archetypes,
        hero_playable_now,
        cards_by_id,
        target_int=target_int,
        top_n=top_n,
    )
    combined_forms = sorted(
        (*evo_unlocks, *hero_unlocks),
        key=_form_overall_sort_key,
        reverse=True,
    )

    return UpgradeRoadmap(
        target_level=playstyle.target_level,
        playable_floor=playable_floor,
        focus=focus,
        total_meta_decks=len(source_decks),
        playable_deck_count=playable_deck_count,
        maxed_deck_count=maxed_deck_count,
        card_upgrades=tuple(all_rois[:top_n]),
        ready_now_upgrades=tuple(ready_now[:top_n]),
        deck_unlock_upgrades=tuple(deck_unlocks[:top_n]),
        active_deck_upgrades=tuple(item[1] for item in active_scored[:top_n]),
        best_value_upgrades=tuple(item[1] for item in value_scored[:top_n]),
        playstyle_upgrades=tuple(item[1] for item in playstyle_scored[:top_n]),
        by_rarity=by_rarity_ranked,
        evo_unlocks=evo_unlocks,
        hero_unlocks=hero_unlocks,
        form_unlocks=tuple(combined_forms[:top_n]),
        elapsed_seconds=round(time.perf_counter() - t0, 4),
    )


__all__ = [
    "CardUpgradeROI",
    "FormKind",
    "FormUnlockROI",
    "UpgradeFocus",
    "UpgradeRoadmap",
    "compute_upgrade_roadmap",
]

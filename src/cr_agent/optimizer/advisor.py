"""Overall meta versatility and deck-unlocking Upgrade & Evo/Hero Advisor."""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from cr_agent.domain.cards import get_card_metadata
from cr_agent.domain.economy import compute_upgrade_cost
from cr_agent.domain.interactions import analyze_deck_breakpoints
from cr_agent.models.clash import CardRarity, PlayerCard, PlayerProfile
from cr_agent.profiler.playstyle import PlayerPlaystyle
from cr_agent.scoring.evaluator import (
    DEFAULT_LEVEL_DECAY_LAMBDA,
    MetaDeck,
    compute_corpus_percentiles,
)

FormKind = Literal["evo", "hero"]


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
    """Account-wide versatility and deck-unlocking value for upgrading one card."""

    model_config = ConfigDict(frozen=True)

    card_id: int
    card_name: str
    rarity: CardRarity
    current_level: int
    target_level: int
    overall_score: float = Field(ge=0.0, le=100.0)
    versatility_score: float = Field(default=0.0, ge=0.0, le=100.0)
    deck_unlock_score: float = Field(default=0.0, ge=0.0, le=100.0)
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
    meta_deck_usage_count: int = 0
    archetype_count: int = 0
    tier_label: str = ""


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
    """Mode-independent account upgrade and Evo/Hero unlock recommendations."""

    model_config = ConfigDict(frozen=True)

    target_level: float = Field(ge=1.0, le=16.0)
    playable_floor: int = Field(default=1, ge=1, le=16)
    total_meta_decks: int = Field(default=0, ge=0)
    playable_deck_count: int = Field(default=0, ge=0)
    maxed_deck_count: int = Field(default=0, ge=0)
    card_upgrades: tuple[CardUpgradeROI, ...] = ()
    ready_now_upgrades: tuple[CardUpgradeROI, ...] = ()
    deck_unlock_upgrades: tuple[CardUpgradeROI, ...] = ()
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
        score = round(100.0 * (0.75 * r_norm + 0.25 * b_norm), 1)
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
) -> UpgradeRoadmap:
    """Rank overall card upgrades and Evo/Hero unlocks across the full meta corpus.

    Intentionally mode-independent: evaluates every owned card below ``target_level``
    against all real unsubstituted meta decks to maximize versatility and unlock
    more playable, higher-quality decks across archetypes.
    """
    t0 = time.perf_counter()
    target_int = max(1, min(16, round(playstyle.target_level)))
    playable_floor = max(1, target_int - 1)

    # Strictly use real unsubstituted decks so 1-card swap variants never skew meta counts.
    real_decks = [d for d in decks if not d.is_substituted and d.substitutions_count == 0]
    source_decks = real_decks if real_decks else list(decks)
    if not source_decks or top_n <= 0:
        return UpgradeRoadmap(
            target_level=playstyle.target_level,
            playable_floor=playable_floor,
            total_meta_decks=len(source_decks),
            elapsed_seconds=round(time.perf_counter() - t0, 4),
        )

    percentiles = compute_corpus_percentiles(source_decks)
    cards_by_id = {c.id: c for c in profile.cards}

    card_meta_weight: defaultdict[int, float] = defaultdict(float)
    card_deck_count: Counter[int] = Counter()
    card_archetypes: dict[int, set[str]] = {}
    card_unlock_lift: defaultdict[int, float] = defaultdict(float)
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

    for deck in source_decks:
        dw = (0.35 + 0.65 * percentiles[deck.deck_id]) * math.sqrt(max(1, deck.matches))
        arch_val = deck.resolved_archetype.value
        unique_cards = tuple(dict.fromkeys(deck.card_ids))

        lvls: dict[int, int] = {}
        all_owned = True
        for cid in unique_cards:
            card_meta_weight[cid] += dw
            card_deck_count[cid] += 1
            card_archetypes.setdefault(cid, set()).add(arch_val)
            owned = cards_by_id.get(cid)
            if owned is None or owned.normalized_level is None:
                all_owned = False
            else:
                lvls[cid] = owned.normalized_level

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
                other_def = max(0.0, weighted_def - own_def)
                other7_ready = (
                    math.exp(-DEFAULT_LEVEL_DECAY_LAMBDA * (other_def / other_sens))
                    if other_sens > 0.0
                    else 1.0
                )
                delta_r = 1.0 - math.exp(
                    -DEFAULT_LEVEL_DECAY_LAMBDA * (max(0.0, float(target_int - lvls[cid])) ** 1.5)
                )
                sens_factor = 0.60 + 0.40 * (sens[cid] / 1.5)
                card_unlock_lift[cid] += dw * (other7_ready**2.0) * delta_r * sens_factor

        form_weight = dw * (0.25 + 0.75 * (deck_ready**2.0))
        for cid in set(deck.required_evo_card_ids):
            owned = cards_by_id.get(cid)
            if owned is not None and not owned.has_evolution:
                evo_usage_counts[cid] += 1
                evo_archetypes.setdefault(cid, set()).add(arch_val)
                evo_raw_weight[cid] += form_weight
                if deck_is_playable:
                    evo_playable_now[cid] += 1
        for cid in set(deck.required_hero_card_ids):
            owned = cards_by_id.get(cid)
            if owned is not None and not owned.has_hero:
                hero_usage_counts[cid] += 1
                hero_archetypes.setdefault(cid, set()).add(arch_val)
                hero_raw_weight[cid] += form_weight
                if deck_is_playable:
                    hero_playable_now[cid] += 1

    max_meta_weight = max(card_meta_weight.values(), default=0.0)
    max_unlock_lift = max(card_unlock_lift.values(), default=0.0)

    all_rois: list[CardUpgradeROI] = []
    by_rarity_pool: dict[CardRarity, list[CardUpgradeROI]] = _empty_by_rarity()
    for cid, owned in cards_by_id.items():
        cur_lvl = owned.normalized_level
        if (
            owned.rarity is None
            or cur_lvl is None
            or cur_lvl >= target_int
            or card_deck_count[cid] <= 0
        ):
            continue
        bp_rescued = _compute_breakpoints_rescued(cid, cur_lvl, target_int)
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
        roi = CardUpgradeROI(
            card_id=cid,
            card_name=get_card_metadata(cid).name,
            rarity=owned.rarity,
            current_level=cur_lvl,
            target_level=target_int,
            overall_score=overall_sc,
            versatility_score=vers_sc,
            deck_unlock_score=unlock_sc,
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
            meta_deck_usage_count=card_deck_count[cid],
            archetype_count=arch_count,
            tier_label=tier_lbl,
        )
        all_rois.append(roi)
        by_rarity_pool[owned.rarity].append(roi)

    all_rois.sort(key=_card_overall_sort_key, reverse=True)
    ready_now = sorted(
        (r for r in all_rois if r.next_step_ready),
        key=_card_overall_sort_key,
        reverse=True,
    )
    deck_unlocks = sorted(
        (r for r in all_rois if r.newly_playable_decks > 0 or r.newly_maxed_decks > 0),
        key=_deck_unlock_sort_key,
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
        total_meta_decks=len(source_decks),
        playable_deck_count=playable_deck_count,
        maxed_deck_count=maxed_deck_count,
        card_upgrades=tuple(all_rois[:top_n]),
        ready_now_upgrades=tuple(ready_now[:top_n]),
        deck_unlock_upgrades=tuple(deck_unlocks[:top_n]),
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
    "UpgradeRoadmap",
    "compute_upgrade_roadmap",
]

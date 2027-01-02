"""Controlled role-equivalent 1-card safe substitution candidate generator."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any, Final

from cr_agent.domain.cards import (
    CardRole,
    DeckArchetype,
    classify_deck_archetype,
    deck_average_elixir,
    get_card_metadata,
    get_safe_substitutes,
)
from cr_agent.domain.interactions import analyze_deck_breakpoints
from cr_agent.domain.synergy import (
    analyze_deck_synergy,
    compute_brick_probability,
    get_locked_card_ids,
)
from cr_agent.models.clash import CardRarity, PlayerProfile
from cr_agent.profiler.playstyle import PlayerPlaystyle, compute_target_level
from cr_agent.scoring.evaluator import (
    DEFAULT_TOWER_TROOP_ID,
    MetaDeck,
    SynergyScorer,
    check_deck_feasibility,
    get_form_slot_limits,
)

# Ranged stun/reset units must never be swapped out for non-reset heavy splash or fragile bait.
_RESET_RANGED_IDS: Final[frozenset[int]] = frozenset(
    {
        26000042,  # Electro Wizard
        26000063,  # Electro Dragon
        26000052,  # Zappies
    }
)
_NON_RESET_HEAVY_SPLASH_IDS: Final[frozenset[int]] = frozenset(
    {
        26000017,  # Wizard
        26000007,  # Witch
        26000045,  # Executioner
    }
)
_FRAGILE_BAIT_RANGED_IDS: Final[frozenset[int]] = frozenset(
    {
        26000026,  # Princess
        26000040,  # Dart Goblin
        26000064,  # Firecracker
    }
)
_ALL_RESET_IDS: Final[frozenset[int]] = frozenset(
    {
        28000008,  # Zap
        26000042,  # Electro Wizard
        26000084,  # Electro Spirit
        26000063,  # Electro Dragon
        26000052,  # Zappies
        28000007,  # Lightning
        28000005,  # Freeze
    }
)
_BRIDGE_SPAM_PUNISH_IDS: Final[frozenset[int]] = frozenset(
    {
        26000046,  # Bandit
        26000050,  # Royal Ghost
    }
)
_PASSIVE_MINI_TANKS: Final[frozenset[int]] = frozenset(
    {
        26000000,  # Knight
        26000038,  # Ice Golem
    }
)
_GROUND_CHEAP_CYCLE: Final[frozenset[int]] = frozenset(
    {
        26000010,  # Skeletons
        26000002,  # Goblins
        26000019,  # Spear Goblins
        26000102,  # Berserker
    }
)
_FLYING_CHEAP_CYCLE: Final[frozenset[int]] = frozenset(
    {
        26000049,  # Bats
    }
)
_GROUND_DISTRACTION_SWARMS: Final[frozenset[int]] = frozenset(
    {
        26000012,  # Skeleton Army
        26000025,  # Guards
        26000041,  # Goblin Gang
    }
)


def generate_safe_one_card_variants(
    deck: MetaDeck,
    profile: PlayerProfile,
    *,
    max_deficit: float = 1.0,
    max_variants_per_deck: int = 8,
    target_level: float | None = None,
    elixir_overrides: Mapping[int, int] | None = None,
    min_card_level: int | None = None,
) -> list[MetaDeck]:
    """Generate legal, role-equivalent 1-card substitutions for under-leveled slots.

    For every card in ``deck`` that is unowned or trails ``target_level`` by at
    least ``max_deficit``, substitutes higher-level cards from the same curated
    substitution group and validates each variant through ``check_deck_feasibility``.
    """
    if max_variants_per_deck < 1:
        return []

    target = target_level if target_level is not None else compute_target_level(profile)
    owned_by_id = {
        card.id: card for card in profile.cards if card.normalized_level is not None
    }
    deck_card_set = set(deck.card_ids)
    locked_ids = get_locked_card_ids(deck.card_ids)
    parent_archetype = deck.resolved_archetype
    parent_anti_synergies = set(
        analyze_deck_synergy(
            deck.card_ids,
            parent_archetype,
            is_substituted=deck.is_substituted,
            elixir_overrides=elixir_overrides,
        ).anti_synergies
    )

    candidates: list[tuple[float, float, int, int, MetaDeck]] = []
    for slot_idx, old_id in enumerate(deck.card_ids):
        owned_old = owned_by_id.get(old_id)
        old_level = (
            float(
                max(owned_old.normalized_level, min_card_level)
                if min_card_level is not None
                else owned_old.normalized_level
            )
            if (owned_old is not None and owned_old.normalized_level is not None)
            else None
        )

        # Never break a protected core pair or sole win condition if the player owns it.
        if old_id in locked_ids and owned_old is not None:
            continue

        if old_level is not None and (target - old_level) < max_deficit:
            continue

        old_meta = get_card_metadata(old_id)
        for new_id in sorted(get_safe_substitutes(old_id)):
            if new_id in deck_card_set:
                continue
            owned_new = owned_by_id.get(new_id)
            if owned_new is None or owned_new.normalized_level is None:
                continue
            new_level = float(
                max(owned_new.normalized_level, min_card_level)
                if min_card_level is not None
                else owned_new.normalized_level
            )
            if old_level is not None and new_level <= old_level:
                continue

            # Preserve reset/stun sub-role on ranged air defenses and sole Zap reset.
            if old_id in _RESET_RANGED_IDS:
                if new_id in (_NON_RESET_HEAVY_SPLASH_IDS | _FRAGILE_BAIT_RANGED_IDS):
                    continue
                other_cards = deck_card_set - {old_id}
                if not (other_cards & _ALL_RESET_IDS) and new_id not in _ALL_RESET_IDS:
                    continue
            elif old_id in (28000008, 26000084) and new_id not in _ALL_RESET_IDS:
                other_cards = deck_card_set - {old_id}
                if not (other_cards & _ALL_RESET_IDS):
                    continue
            elif old_id == 26000044:
                # Hunter serves as both ranged air defense and tank killer; never drop sole role.
                other_roles = [get_card_metadata(cid).roles for cid in deck_card_set - {old_id}]
                new_roles = get_card_metadata(new_id).roles
                if (
                    not any(CardRole.TANK_KILLER in r for r in other_roles)
                    and CardRole.TANK_KILLER not in new_roles
                ):
                    continue

            # Preserve bridge-spam dual-lane punish pressure.
            if (
                parent_archetype is DeckArchetype.BRIDGE_SPAM
                and old_id in _BRIDGE_SPAM_PUNISH_IDS
                and new_id in _PASSIVE_MINI_TANKS
            ):
                continue

            # Preserve cheap ground pull/surround defense on Cycle & Siege decks.
            if (
                parent_archetype in (DeckArchetype.CYCLE, DeckArchetype.SIEGE)
                and old_id in _GROUND_CHEAP_CYCLE
                and new_id in _FLYING_CHEAP_CYCLE
            ):
                other_cards = deck_card_set - {old_id}
                if not (other_cards & (_GROUND_CHEAP_CYCLE | _GROUND_DISTRACTION_SWARMS)):
                    continue

            swapped_cards = list(deck.card_ids)
            swapped_cards[slot_idx] = new_id
            new_meta = get_card_metadata(new_id)

            # Reject large elixir swings (> 1 elixir) that break deck tempo.
            old_elixir = (
                elixir_overrides[old_id]
                if elixir_overrides is not None and old_id in elixir_overrides
                else (
                    owned_old.elixir_cost
                    if owned_old is not None and owned_old.elixir_cost is not None
                    else old_meta.elixir_cost
                )
            )
            new_elixir = (
                elixir_overrides[new_id]
                if elixir_overrides is not None and new_id in elixir_overrides
                else (
                    owned_new.elixir_cost
                    if owned_new.elixir_cost is not None
                    else new_meta.elixir_cost
                )
            )
            if (
                old_elixir is not None
                and new_elixir is not None
                and abs(new_elixir - old_elixir) > 1
            ):
                continue
            req_evos = tuple(cid for cid in deck.required_evo_card_ids if cid != old_id)
            req_heroes = tuple(cid for cid in deck.required_hero_card_ids if cid != old_id)
            parent_tier = (
                deck.resolved_adoption_tier
                if (deck.adoption_tier is not None or deck.unique_players is not None)
                else None
            )
            variant = MetaDeck(
                deck_id=f"{deck.deck_id}__swap_{old_id}_{new_id}",
                name=f"{deck.name} ({new_meta.name} for {old_meta.name})",
                card_ids=tuple(swapped_cards),
                tower_troop_id=deck.tower_troop_id,
                wins=deck.wins,
                matches=deck.matches,
                archetype=None,
                is_substituted=True,
                substitutions_count=deck.substitutions_count + 1,
                required_evo_card_ids=req_evos,
                required_hero_card_ids=req_heroes,
                unique_players=deck.unique_players,
                top_player_share=deck.top_player_share,
                war_matches=deck.war_matches,
                mode_breakdown=dict(deck.mode_breakdown),
                adoption_tier=parent_tier,
            )
            if not check_deck_feasibility(
                variant, profile, elixir_overrides=elixir_overrides
            ).feasible:
                continue

            variant_anti_synergies = set(
                analyze_deck_synergy(
                    variant.card_ids,
                    parent_archetype,
                    is_substituted=True,
                    elixir_overrides=elixir_overrides,
                ).anti_synergies
            )
            if variant_anti_synergies - parent_anti_synergies:
                continue

            level_gain = new_level if old_level is None else (new_level - old_level)
            new_bp = analyze_deck_breakpoints((new_id,), {new_id: int(new_level)}, target)
            old_bp_pen = (
                analyze_deck_breakpoints((old_id,), {old_id: int(old_level)}, target).total_penalty
                if old_level is not None
                else 0.0
            )
            # Lower breakpoint penalty delta ranks higher (prefer breakpoint-clean substitutes).
            bp_improvement = round(old_bp_pen - new_bp.total_penalty, 4)
            # Prioritize unowned replacements, larger level gains, and cleaner breakpoints.
            candidates.append(
                (level_gain, bp_improvement, 1 if old_level is None else 0, -new_id, variant)
            )

    candidates.sort(key=lambda item: (item[2], item[0], item[1], item[3]), reverse=True)
    seen_card_sets: set[frozenset[int]] = set()
    results: list[MetaDeck] = []
    for _, _, _, _, variant in candidates:
        key = frozenset(variant.card_ids)
        if key in seen_card_sets:
            continue
        seen_card_sets.add(key)
        results.append(variant)
        if len(results) >= max_variants_per_deck:
            break
    return results


def expand_corpus_with_safe_variants(
    decks: Sequence[MetaDeck],
    profile: PlayerProfile,
    *,
    max_deficit: float = 1.0,
    max_variants_per_deck: int = 4,
    target_level: float | None = None,
    elixir_overrides: Mapping[int, int] | None = None,
    min_card_level: int | None = None,
) -> list[MetaDeck]:
    """Return base ``decks`` plus deduplicated safe 1-card substituted variants."""
    target = target_level if target_level is not None else compute_target_level(profile)
    combined: list[MetaDeck] = list(decks)
    seen: set[tuple[frozenset[int], int]] = {
        (frozenset(d.card_ids), d.tower_troop_id) for d in decks
    }
    for deck in decks:
        for variant in generate_safe_one_card_variants(
            deck,
            profile,
            max_deficit=max_deficit,
            max_variants_per_deck=max_variants_per_deck,
            target_level=target,
            elixir_overrides=elixir_overrides,
            min_card_level=min_card_level,
        ):
            key = (frozenset(variant.card_ids), variant.tower_troop_id)
            if key in seen:
                continue
            seen.add(key)
            combined.append(variant)
    return combined


_DAMAGING_SMALL_SPELLS: Final[frozenset[int]] = frozenset(
    {
        28000001,  # Arrows
        28000002,  # Rage
        28000008,  # Zap
        28000011,  # The Log
        28000015,  # Barbarian Barrel
        28000017,  # Giant Snowball
        28000018,  # Royal Delivery
    }
)
_MINI_TANK_POOL: Final[frozenset[int]] = frozenset(
    {
        26000000,  # Knight
        26000011,  # Valkyrie
        26000027,  # Dark Prince
        26000035,  # Lumberjack
        26000038,  # Ice Golem
        26000046,  # Bandit
        26000050,  # Royal Ghost
        26000069,  # Skeleton King
    }
)
_SYNTH_FATAL_MARKERS: Final[tuple[str, ...]] = (
    "Deck lacks a win condition",
    "Deck has no spells",
    "Deck has weak air defense",
    "Deck lacks a tank killer, reset, or defensive building",
)


def _deck_role_bucket_flags(card_ids: Sequence[int]) -> dict[str, int]:
    counts = {
        "wc": 0,
        "small_spell": 0,
        "big_spell": 0,
        "air_def": 0,
        "tank_killer": 0,
        "building": 0,
        "splash": 0,
        "reset": 0,
        "cycle": 0,
        "mini_tank": 0,
    }
    for cid in card_ids:
        meta = get_card_metadata(cid)
        if meta.is_win_condition:
            counts["wc"] += 1
        if cid in _DAMAGING_SMALL_SPELLS:
            counts["small_spell"] += 1
        if CardRole.BIG_SPELL in meta.roles:
            counts["big_spell"] += 1
        if meta.is_air_defense:
            counts["air_def"] += 1
        if CardRole.TANK_KILLER in meta.roles:
            counts["tank_killer"] += 1
        if CardRole.BUILDING in meta.roles:
            counts["building"] += 1
        if CardRole.SPLASH in meta.roles and not meta.is_spell:
            counts["splash"] += 1
        if cid in _ALL_RESET_IDS:
            counts["reset"] += 1
        if CardRole.CYCLE in meta.roles or (meta.elixir_cost is not None and meta.elixir_cost <= 2):
            counts["cycle"] += 1
        if cid in _MINI_TANK_POOL:
            counts["mini_tank"] += 1
    return counts


def _pick_owned_forms_for_deck(
    card_ids: Sequence[int],
    profile: PlayerProfile,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    cards_by_id = {c.id: c for c in profile.cards}
    max_evos, max_hc, max_total = get_form_slot_limits(profile.trophies)
    champ_ids = {
        cid
        for cid in card_ids
        if get_card_metadata(cid).is_champion
        or (cid in cards_by_id and cards_by_id[cid].rarity is CardRarity.CHAMPION)
    }
    rem_evo = max_evos
    rem_hc = max(0, max_hc - len(champ_ids))
    rem_total = max(0, max_total - len(champ_ids))

    evos: list[int] = []
    heroes: list[int] = []
    slotted: set[int] = set()
    evo_cands = sorted(
        (
            cid
            for cid in dict.fromkeys(card_ids)
            if cid in cards_by_id and cards_by_id[cid].has_evolution
        ),
        key=lambda cid: (-(cards_by_id[cid].normalized_level or 0), cid),
    )
    for cid in evo_cands:
        if rem_evo <= 0 or rem_total <= 0:
            break
        evos.append(cid)
        slotted.add(cid)
        rem_evo -= 1
        rem_total -= 1

    hero_cands = sorted(
        (
            cid
            for cid in dict.fromkeys(card_ids)
            if cid not in slotted
            and cid not in champ_ids
            and cid in cards_by_id
            and cards_by_id[cid].has_hero
        ),
        key=lambda cid: (-(cards_by_id[cid].normalized_level or 0), cid),
    )
    for cid in hero_cands:
        if rem_hc <= 0 or rem_total <= 0:
            break
        heroes.append(cid)
        rem_hc -= 1
        rem_total -= 1
    return tuple(evos), tuple(heroes)


def _best_owned_tower_id(profile: PlayerProfile) -> int:
    usable = [t for t in profile.support_cards if t.normalized_level is not None]
    if not usable:
        return DEFAULT_TOWER_TROOP_ID
    best = max(
        usable,
        key=lambda t: (
            t.normalized_level or 0,
            1 if t.id == DEFAULT_TOWER_TROOP_ID else 0,
            -t.id,
        ),
    )
    return best.id


def _custom_deck_name(card_ids: Sequence[int], deck_id: str) -> str:
    from cr_agent.optimizer.solver import humanize_deck_name

    arch = classify_deck_archetype(card_ids)
    return f"Custom · {humanize_deck_name(card_ids, arch, deck_id)}"


def _synth_deck_id(card_ids: Sequence[int], tower_troop_id: int) -> str:
    sorted_ids = tuple(sorted(int(c) for c in card_ids))
    digest = hashlib.sha1(f"{sorted_ids}|{tower_troop_id}".encode()).hexdigest()[:10]
    return f"custom_{digest}"


def _build_card_priority_map(
    profile: PlayerProfile,
    playstyle: PlayerPlaystyle | None,
    *,
    target_level: float,
    min_card_level: int | None,
    excluded_cards: frozenset[int],
    comfort_weight: float,
) -> dict[int, float]:
    comfort = playstyle.comfort_card_ids if playstyle is not None else frozenset()
    mastery = playstyle.debiased_mastery_scores if playstyle is not None else {}
    scores: dict[int, float] = {}
    for card in profile.cards:
        if card.id in excluded_cards or card.normalized_level is None:
            continue
        eff_lv = (
            max(card.normalized_level, min_card_level)
            if min_card_level is not None
            else card.normalized_level
        )
        lv_ratio = max(0.0, min(1.0, (float(eff_lv) - max(1.0, target_level - 5.0)) / 5.0))
        form_bonus = 0.14 if card.has_evolution else (0.10 if card.has_hero else 0.0)
        comfort_bonus = comfort_weight if card.id in comfort else 0.0
        mastery_bonus = 0.10 * max(0.0, mastery.get(card.id, 0.5) - 0.5)
        scores[card.id] = lv_ratio + form_bonus + comfort_bonus + mastery_bonus
    return scores


def _pair_pmi_bonus(
    card_id: int,
    existing: Sequence[int],
    cooccur_stats: Any,
) -> float:
    if cooccur_stats is None or not existing:
        return 0.0
    num_decks = getattr(cooccur_stats, "num_decks", 0)
    if num_decks <= 0:
        return 0.0
    card_counts = cooccur_stats.card_counts
    pair_counts = cooccur_stats.pair_counts
    eps = float(getattr(cooccur_stats, "smoothing_eps", 0.5))
    denom_n = float(num_decks) + 2.0 * eps

    total = 0.0
    for other in existing:
        c1, c2 = (card_id, other) if card_id < other else (other, card_id)
        p_c = float(pair_counts.get((c1, c2), 0))
        a_c = float(card_counts.get(c1, 0)) + eps
        b_c = float(card_counts.get(c2, 0)) + eps
        pmi = math.log(((p_c + eps) * denom_n) / (a_c * b_c))
        total += max(-2.5, min(2.5, pmi))
    return total / (2.5 * len(existing))


def synthesize_custom_decks(
    meta_decks: Sequence[MetaDeck],
    profile: PlayerProfile,
    playstyle: PlayerPlaystyle | None = None,
    *,
    synergy_scorer: SynergyScorer | None = None,
    target_level: float | None = None,
    min_card_level: int | None = None,
    must_include_cards: frozenset[int] = frozenset(),
    excluded_cards: frozenset[int] = frozenset(),
    excluded_archetypes: frozenset[DeckArchetype] = frozenset(),
    max_swaps: int = 3,
    max_custom_decks: int = 28,
    beam_width: int = 6,
    comfort_weight: float = 0.18,
    min_validity_prob: float = 0.45,
) -> list[MetaDeck]:
    """Synthesize bespoke 8-card decks tailored to a player's actual collection.

    Combines two deterministic pure-CPU paths:
      1. **Multi-swap mutations (depth 2-3)** starting from meta skeletons that already
         overlap heavily with the player's highest-level / comfort cards.
      2. **Beam-search constructive building** seeded directly from the player's strongest
         owned win conditions (plus ``must_include_cards``), completing essential roles
         with level readiness, comfort/mastery, and pairwise co-occurrence PMI.

    Every candidate passes ``check_deck_feasibility``, structural sanity checks, and
    ``DeckValidityGate`` (when ``synergy_scorer`` exposes one), and is returned with
    ``is_synthesized=True`` so ``evaluate_corpus`` scores it fairly using Model A
    rather than shrinking a parent deck's win rate.
    """
    if max_custom_decks < 1:
        return []

    target = target_level if target_level is not None else compute_target_level(profile)
    owned_by_id = {
        c.id: c
        for c in profile.cards
        if c.normalized_level is not None and c.id not in excluded_cards
    }
    if len(owned_by_id) < 8:
        return []
    if not must_include_cards.issubset(owned_by_id):
        return []

    _, max_hc, _ = get_form_slot_limits(profile.trophies)
    base_tower_id = _best_owned_tower_id(profile)
    card_priority = _build_card_priority_map(
        profile,
        playstyle,
        target_level=target,
        min_card_level=min_card_level,
        excluded_cards=excluded_cards,
        comfort_weight=comfort_weight,
    )
    validity_gate = getattr(synergy_scorer, "validity_gate", None)
    cooccur_stats = getattr(validity_gate, "cooccur_stats", None) if validity_gate else None

    real_core_sets = {frozenset(d.card_ids) for d in meta_decks}
    candidate_sets: dict[frozenset[int], tuple[int, int]] = {}  # cards -> (tower_id, swaps)

    def _effective_lvl(cid: int) -> float:
        card = owned_by_id.get(cid)
        if card is None or card.normalized_level is None:
            return 0.0
        lv = (
            max(card.normalized_level, min_card_level)
            if min_card_level is not None
            else card.normalized_level
        )
        return float(lv)

    def _record(cards: Sequence[int], tower_id: int, swaps: int) -> None:
        key = frozenset(cards)
        if len(key) != 8 or key in real_core_sets:
            return
        if key & excluded_cards or not must_include_cards.issubset(key):
            return
        if sum(1 for c in key if get_card_metadata(c).is_champion) > max_hc:
            return
        if key not in candidate_sets:
            candidate_sets[key] = (tower_id, swaps)

    # --- Path A: Multi-swap mutation (depth 2..max_swaps) of closest meta skeletons ---
    eligible_meta = [
        d
        for d in meta_decks
        if not (set(d.card_ids) & excluded_cards)
        and d.resolved_archetype not in excluded_archetypes
        and len(set(d.card_ids) & set(owned_by_id)) >= 4
    ]
    eligible_meta.sort(
        key=lambda d: (
            sum(card_priority.get(c, -0.5) for c in d.card_ids) / 8.0
            + (0.25 if must_include_cards and must_include_cards.issubset(d.card_ids) else 0.0),
            d.matches,
        ),
        reverse=True,
    )
    role_pools_all: dict[str, list[int]] = {
        "wc": [],
        "small_spell": [],
        "big_spell": [],
        "air_def": [],
        "tank_killer": [],
        "building": [],
        "splash": [],
        "cycle": [],
        "mini_tank": [],
    }
    for cid, _ in sorted(card_priority.items(), key=lambda kv: (-kv[1], kv[0])):
        meta = get_card_metadata(cid)
        if meta.is_win_condition:
            role_pools_all["wc"].append(cid)
        if cid in _DAMAGING_SMALL_SPELLS:
            role_pools_all["small_spell"].append(cid)
        if CardRole.BIG_SPELL in meta.roles:
            role_pools_all["big_spell"].append(cid)
        if meta.is_air_defense:
            role_pools_all["air_def"].append(cid)
        if CardRole.TANK_KILLER in meta.roles:
            role_pools_all["tank_killer"].append(cid)
        if CardRole.BUILDING in meta.roles:
            role_pools_all["building"].append(cid)
        if CardRole.SPLASH in meta.roles and not meta.is_spell:
            role_pools_all["splash"].append(cid)
        if CardRole.CYCLE in meta.roles or (meta.elixir_cost is not None and meta.elixir_cost <= 2):
            role_pools_all["cycle"].append(cid)
        if cid in _MINI_TANK_POOL:
            role_pools_all["mini_tank"].append(cid)

    for seed in eligible_meta[:24]:
        current = list(seed.card_ids)
        swaps_done = 0
        for _step in range(max_swaps):
            # Pick the lowest-priority replaceable slot (prefer unowned/under-leveled non-forced).
            replaceable = [
                (idx, cid)
                for idx, cid in enumerate(current)
                if cid not in must_include_cards
                and (cid not in owned_by_id or _effective_lvl(cid) < target - 0.5)
            ]
            if not replaceable:
                break
            replaceable.sort(
                key=lambda pair: (_effective_lvl(pair[1]), card_priority.get(pair[1], -1.0))
            )
            best_move: tuple[float, int, int] | None = None
            for idx, old_id in replaceable[:3]:
                old_lv = _effective_lvl(old_id)
                old_meta = get_card_metadata(old_id)
                old_elix = old_meta.elixir_cost
                cur_set = set(current)
                cur_champs = sum(1 for c in current if get_card_metadata(c).is_champion)
                # Candidate pool: curated substitutes first, plus top same-role owned cards.
                sub_pool: list[int] = list(get_safe_substitutes(old_id))
                if old_meta.is_win_condition:
                    sub_pool.extend(role_pools_all["wc"][:6])
                if old_id in _DAMAGING_SMALL_SPELLS:
                    sub_pool.extend(role_pools_all["small_spell"][:5])
                if CardRole.BIG_SPELL in old_meta.roles:
                    sub_pool.extend(role_pools_all["big_spell"][:5])
                if old_meta.is_air_defense:
                    sub_pool.extend(role_pools_all["air_def"][:6])
                if CardRole.TANK_KILLER in old_meta.roles:
                    sub_pool.extend(role_pools_all["tank_killer"][:5])
                if old_id in _MINI_TANK_POOL:
                    sub_pool.extend(role_pools_all["mini_tank"][:5])
                if CardRole.CYCLE in old_meta.roles:
                    sub_pool.extend(role_pools_all["cycle"][:5])

                for new_id in dict.fromkeys(sub_pool):
                    if new_id in cur_set or new_id not in owned_by_id:
                        continue
                    new_lv = _effective_lvl(new_id)
                    if new_lv <= old_lv:
                        continue
                    new_meta = get_card_metadata(new_id)
                    if (
                        old_elix is not None
                        and new_meta.elixir_cost is not None
                        and abs(new_meta.elixir_cost - old_elix) > 1
                    ):
                        continue
                    new_champs = (
                        cur_champs
                        - (1 if old_meta.is_champion else 0)
                        + (1 if new_meta.is_champion else 0)
                    )
                    if new_champs > max_hc:
                        continue
                    trial = list(current)
                    trial[idx] = new_id
                    flags = _deck_role_bucket_flags(trial)
                    if flags["wc"] < 1 or (flags["small_spell"] + flags["big_spell"]) < 1:
                        continue
                    if flags["air_def"] < 2:
                        continue
                    others = [c for j, c in enumerate(current) if j != idx]
                    move_score = (
                        0.60 * card_priority.get(new_id, 0.0)
                        + 0.40 * _pair_pmi_bonus(new_id, others, cooccur_stats)
                    )
                    if best_move is None or move_score > best_move[0]:
                        best_move = (move_score, idx, new_id)
            if best_move is None:
                break
            _, rep_idx, rep_new = best_move
            current[rep_idx] = rep_new
            swaps_done += 1
            if swaps_done >= 2 and all(c in owned_by_id for c in current):
                _record(current, seed.tower_troop_id, swaps_done)

    # --- Path B: Constructive beam search seeded directly from player's best owned win-cons ---
    must_list = sorted(must_include_cards)
    seed_wcs: list[int] = []
    if any(get_card_metadata(c).is_win_condition for c in must_list):
        seed_wcs = [must_list[0]]  # placeholder; must_list already holds a win-con
        init_states: list[tuple[int, ...]] = [tuple(must_list[:8])]
    else:
        for wc in role_pools_all["wc"][:6]:
            if wc not in must_list:
                seed_wcs.append(wc)
        init_states = [tuple(dict.fromkeys((*must_list, wc)))[:8] for wc in seed_wcs]

    top_general_pool = [
        cid for cid, _ in sorted(card_priority.items(), key=lambda kv: (-kv[1], kv[0]))[:28]
    ]

    for start_cards in init_states:
        if len(start_cards) == 8:
            _record(start_cards, base_tower_id, 0)
            continue
        beam: list[tuple[float, tuple[int, ...]]] = [(0.0, start_cards)]
        for _slot in range(len(start_cards), 8):
            next_beam: list[tuple[float, tuple[int, ...]]] = []
            seen_states: set[frozenset[int]] = set()
            for _, state in beam:
                flags = _deck_role_bucket_flags(state)
                needed_pool: list[int] = []
                if flags["wc"] == 0:
                    needed_pool.extend(role_pools_all["wc"][:8])
                elif flags["small_spell"] == 0:
                    needed_pool.extend(role_pools_all["small_spell"][:6])
                elif flags["air_def"] < 2:
                    needed_pool.extend(role_pools_all["air_def"][:10])
                elif flags["big_spell"] == 0:
                    needed_pool.extend(role_pools_all["big_spell"][:6])
                elif flags["tank_killer"] == 0 and flags["building"] == 0:
                    needed_pool.extend(role_pools_all["tank_killer"][:6])
                    needed_pool.extend(role_pools_all["building"][:6])
                elif flags["cycle"] == 0:
                    needed_pool.extend(role_pools_all["cycle"][:8])
                elif flags["mini_tank"] == 0:
                    needed_pool.extend(role_pools_all["mini_tank"][:6])
                else:
                    needed_pool.extend(top_general_pool[:14])
                if not needed_pool:
                    needed_pool.extend(top_general_pool[:14])
                # Always blend a couple top general owned staples for flexibility.
                merged_pool = list(dict.fromkeys([*needed_pool, *top_general_pool[:8]]))

                state_set = set(state)
                cur_champs = sum(1 for c in state if get_card_metadata(c).is_champion)
                for cid in merged_pool:
                    if cid in state_set:
                        continue
                    meta = get_card_metadata(cid)
                    if meta.is_champion and cur_champs >= max_hc:
                        continue
                    # Avoid stacking >= 3 win conditions or >= 4 spells while constructing.
                    if meta.is_win_condition and flags["wc"] >= 2:
                        continue
                    if meta.is_spell and (flags["small_spell"] + flags["big_spell"]) >= 3:
                        continue
                    new_state = (*state, cid)
                    skey = frozenset(new_state)
                    if skey in seen_states:
                        continue
                    seen_states.add(skey)
                    avg_e = deck_average_elixir(new_state)
                    elix_pen = 0.0
                    if avg_e > 4.2:
                        elix_pen = 0.35 * (avg_e - 4.2)
                    elif avg_e < 2.5 and len(new_state) >= 6:
                        elix_pen = 0.25 * (2.5 - avg_e)
                    role_bonus = 0.0
                    if flags["small_spell"] == 0 and cid in _DAMAGING_SMALL_SPELLS:
                        role_bonus += 0.25
                    if flags["air_def"] < 2 and meta.is_air_defense:
                        role_bonus += 0.20
                    if flags["big_spell"] == 0 and CardRole.BIG_SPELL in meta.roles:
                        role_bonus += 0.16
                    if (
                        flags["tank_killer"] == 0
                        and flags["building"] == 0
                        and (CardRole.TANK_KILLER in meta.roles or CardRole.BUILDING in meta.roles)
                    ):
                        role_bonus += 0.18
                    if flags["splash"] == 0 and CardRole.SPLASH in meta.roles and not meta.is_spell:
                        role_bonus += 0.10
                    if flags["cycle"] == 0 and CardRole.CYCLE in meta.roles:
                        role_bonus += 0.12
                    step_sc = (
                        sum(card_priority.get(c, 0.0) for c in new_state) / len(new_state)
                        + 0.35 * _pair_pmi_bonus(cid, state, cooccur_stats)
                        + role_bonus
                        - elix_pen
                    )
                    next_beam.append((step_sc, new_state))
            if not next_beam:
                beam = []
                break
            next_beam.sort(key=lambda item: (-item[0], item[1]))
            beam = next_beam[:beam_width]
        for _, final_cards in beam:
            if len(final_cards) == 8:
                _record(final_cards, base_tower_id, 0)

    if not candidate_sets:
        return []

    # Build validated MetaDeck candidates, filtering hard defects & brick risk.
    raw_decks: list[tuple[float, float, MetaDeck]] = []
    for card_set, (tower_id, swaps) in candidate_sets.items():
        ordered = tuple(sorted(card_set))
        arch = classify_deck_archetype(ordered)
        if arch in excluded_archetypes:
            continue
        avg_e = deck_average_elixir(ordered)
        if not (2.5 <= avg_e <= 4.4):
            continue
        if compute_brick_probability(ordered) >= 0.15:
            continue
        syn_rep = analyze_deck_synergy(ordered, arch, is_substituted=True)
        if any(msg.startswith(_SYNTH_FATAL_MARKERS) for msg in syn_rep.anti_synergies):
            continue
        did = _synth_deck_id(ordered, tower_id)
        evos, heroes = _pick_owned_forms_for_deck(ordered, profile)
        deck = MetaDeck(
            deck_id=did,
            name=_custom_deck_name(ordered, did),
            card_ids=ordered,
            tower_troop_id=tower_id,
            wins=0,
            matches=0,
            archetype=None,
            is_substituted=False,
            is_synthesized=True,
            substitutions_count=swaps,
            required_evo_card_ids=evos,
            required_hero_card_ids=heroes,
        )
        if not check_deck_feasibility(deck, profile).feasible:
            continue
        avg_prio = sum(card_priority.get(c, 0.0) for c in ordered) / 8.0
        raw_decks.append((avg_prio, syn_rep.domain_synergy_score, deck))

    if not raw_decks:
        return []

    only_decks = [item[2] for item in raw_decks]
    valid_probs: list[float]
    ml_scores: list[float]
    if validity_gate is not None and hasattr(validity_gate, "predict_proba_decks"):
        valid_probs = [float(p) for p in validity_gate.predict_proba_decks(only_decks)]
    else:
        valid_probs = [1.0] * len(only_decks)

    matchup_model = getattr(synergy_scorer, "matchup_model", None)
    if matchup_model is not None and hasattr(matchup_model, "score_batch"):
        ml_scores = [float(s) for s in matchup_model.score_batch(only_decks)]
    else:
        ml_scores = [0.50] * len(only_decks)

    scored_candidates: list[tuple[float, MetaDeck]] = []
    for (avg_prio, dom_syn, deck), v_prob, m_sc in zip(
        raw_decks, valid_probs, ml_scores, strict=True
    ):
        if validity_gate is not None and v_prob < min_validity_prob:
            continue
        rank_score = 0.45 * avg_prio + 0.30 * m_sc + 0.25 * dom_syn
        scored_candidates.append((rank_score, deck))

    # Graceful fallback if strict validity filter rejected all candidates on tiny collections.
    if not scored_candidates:
        for avg_prio, dom_syn, deck in raw_decks:
            scored_candidates.append((0.60 * avg_prio + 0.40 * dom_syn, deck))

    scored_candidates.sort(key=lambda item: (-item[0], item[1].deck_id))

    # Keep diverse custom decks (no 7/8 near-clones).
    selected: list[MetaDeck] = []
    selected_sets: list[frozenset[int]] = []
    for _, deck in scored_candidates:
        dset = frozenset(deck.card_ids)
        if any(len(dset & prev) >= 7 for prev in selected_sets):
            continue
        selected.append(deck)
        selected_sets.append(dset)
        if len(selected) >= max_custom_decks:
            break
    return selected


__all__ = [
    "expand_corpus_with_safe_variants",
    "generate_safe_one_card_variants",
    "synthesize_custom_decks",
]

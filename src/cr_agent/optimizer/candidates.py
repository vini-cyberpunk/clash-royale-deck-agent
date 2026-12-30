"""Controlled role-equivalent 1-card safe substitution candidate generator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

from cr_agent.domain.cards import CardRole, DeckArchetype, get_card_metadata, get_safe_substitutes
from cr_agent.domain.interactions import analyze_deck_breakpoints
from cr_agent.domain.synergy import analyze_deck_synergy, get_locked_card_ids
from cr_agent.models.clash import PlayerProfile
from cr_agent.profiler.playstyle import compute_target_level
from cr_agent.scoring.evaluator import MetaDeck, check_deck_feasibility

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


__all__ = [
    "expand_corpus_with_safe_variants",
    "generate_safe_one_card_variants",
]

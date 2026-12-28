"""Domain synergy graph, anti-synergy checks, and 7-check competitive deck audit."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from cr_agent.domain.cards import (
    CardRole,
    DeckArchetype,
    deck_average_elixir,
    get_card_metadata,
)

ESSENTIAL_DECK_CHECKS: Final[tuple[str, ...]] = (
    "win_condition",
    "air_defense",
    "tank_killer",
    "splash_clear",
    "small_spell",
    "big_spell",
    "reset_or_building",
)

# Mandatory two-card synergy cores where swapping either owned half breaks the deck.
PROTECTED_CORE_PAIRS: Final[tuple[tuple[int, int], ...]] = (
    (26000029, 26000006),  # Lava Hound + Balloon
    (26000024, 26000061),  # Royal Giant + Fisherman
    (26000021, 28000014),  # Hog Rider + Earthquake
    (26000059, 28000014),  # Royal Hogs + Earthquake
    (26000032, 28000009),  # Miner + Poison
    (27000013, 28000009),  # Goblin Drill + Poison
    (28000010, 28000009),  # Graveyard + Poison
    (28000010, 28000005),  # Graveyard + Freeze
    (28000012, 26000045),  # Tornado + Executioner
    (28000012, 26000023),  # Tornado + Ice Wizard
    (28000012, 26000062),  # Tornado + Magic Archer
    (28000012, 26000063),  # Tornado + Electro Dragon
    (28000012, 26000034),  # Tornado + Bowler
    (28000012, 26000033),  # Tornado + Sparky
    (28000012, 26000085),  # Tornado + Electro Giant
    (27000008, 27000006),  # X-Bow + Tesla
    (26000009, 26000048),  # Golem + Night Witch
    (28000004, 26000026),  # Goblin Barrel + Princess
)

# Card groups used for motif detection and anti-synergy checks.
_TORNADO_ID: Final[int] = 28000012
_GRAVEYARD_ID: Final[int] = 28000010
_LAVA_HOUND_ID: Final[int] = 26000029

_TOWER_PRINCESS_ID: Final[int] = 159000000
_CANNONEER_ID: Final[int] = 159000001
_DAGGER_DUCHESS_ID: Final[int] = 159000002
_ROYAL_CHEF_ID: Final[int] = 159000004

_BAIT_CARDS: Final[frozenset[int]] = frozenset({
    26000012,  # Skeleton Army
    26000022,  # Minion Horde
    26000026,  # Princess
    26000040,  # Dart Goblin
    26000041,  # Goblin Gang
    26000053,  # Rascals
    26000056,  # Skeleton Barrel
    26000058,  # Wall Breakers
    26000097,  # Suspicious Bush
    28000004,  # Goblin Barrel
})

_RESET_TOOLS: Final[frozenset[int]] = frozenset({
    28000008,  # Zap
    26000042,  # Electro Wizard
    26000084,  # Electro Spirit
    26000063,  # Electro Dragon
    26000052,  # Zappies
    28000007,  # Lightning
    28000005,  # Freeze
})

_BEATDOWN_TANKS: Final[frozenset[int]] = frozenset({
    26000003,  # Giant
    26000009,  # Golem
    26000029,  # Lava Hound
    26000060,  # Goblin Giant
    26000067,  # Elixir Golem
    26000085,  # Electro Giant
    26000101,  # Rune Giant
})

_HEAVY_TANKS: Final[frozenset[int]] = _BEATDOWN_TANKS | frozenset({
    26000004,  # P.E.K.K.A
    26000024,  # Royal Giant
    26000055,  # Mega Knight
    26000108,  # Barbarian King
})

# Cards whose primary defensive role melts heavy tanks even if legacy ML role tags omit _TK.
_EFFECTIVE_TANK_KILLER_IDS: Final[frozenset[int]] = frozenset({
    26000106,  # Ronin (melee parry tank-killer)
})

# Pure utility spells that deal zero damage and cannot substitute for a damaging small spell.
_NON_DAMAGING_UTILITY_SPELLS: Final[frozenset[int]] = frozenset({
    28000013,  # Clone
})

# Cheap swarm/bait-defense tools (<= 3 elixir splash units, small spells, or stall buildings).
_CHEAP_BAIT_DEFENSE_IDS: Final[frozenset[int]] = frozenset({
    26000002,  # Goblins
    26000010,  # Skeletons
    26000012,  # Skeleton Army
    26000013,  # Bomber
    26000019,  # Spear Goblins
    26000023,  # Ice Wizard
    26000025,  # Guards
    26000026,  # Princess
    26000030,  # Ice Spirit
    26000031,  # Fire Spirit
    26000040,  # Dart Goblin
    26000041,  # Goblin Gang
    26000049,  # Bats
    26000050,  # Royal Ghost
    26000064,  # Firecracker
    26000084,  # Electro Spirit
    26000102,  # Berserker
    27000000,  # Cannon
    27000001,  # Goblin Hut
    27000009,  # Tombstone
    28000001,  # Arrows
    28000002,  # Rage
    28000008,  # Zap
    28000011,  # The Log
    28000012,  # Tornado
    28000015,  # Barbarian Barrel
    28000017,  # Giant Snowball
    28000018,  # Royal Delivery
})

_GRAVEYARD_TANKS: Final[frozenset[int]] = frozenset({
    26000000,  # Knight
    26000003,  # Giant
    26000009,  # Golem
    26000011,  # Valkyrie
    26000015,  # Baby Dragon
    26000020,  # Giant Skeleton
    26000027,  # Dark Prince
    26000034,  # Bowler
    26000038,  # Ice Golem
    26000069,  # Skeleton King
})

_BUILDING_CLEAR_WIN_CONS: Final[frozenset[int]] = frozenset({
    26000003,  # Giant
    26000021,  # Hog Rider
    26000024,  # Royal Giant
    26000036,  # Battle Ram
    26000051,  # Ram Rider
    26000059,  # Royal Hogs
})

_BUILDING_CLEAR_SPELLS: Final[frozenset[int]] = frozenset({
    28000000,  # Fireball
    28000007,  # Lightning
    28000014,  # Earthquake
})

_CHIP_WIN_CONS: Final[frozenset[int]] = frozenset({
    26000032,  # Miner
    27000013,  # Goblin Drill
})

_CHIP_PAIRINGS: Final[frozenset[int]] = frozenset({
    28000009,  # Poison
    28000017,  # Giant Snowball
    26000058,  # Wall Breakers
})

_AIR_BEATDOWN_PARTNERS: Final[frozenset[int]] = frozenset({
    26000006,  # Balloon
    26000037,  # Inferno Dragon
    26000057,  # Flying Machine
    26000080,  # Skeleton Dragons
})

# Pairs of mutually conflicting heavy win conditions.
_CONFLICTING_WIN_CON_GROUPS: Final[tuple[tuple[frozenset[int], frozenset[int]], ...]] = (
    (frozenset({26000009, 26000029, 26000085}), frozenset({27000008, 27000002})),
    (frozenset({26000029}), frozenset({26000021, 26000059, 27000013})),
    (frozenset({27000008}), frozenset({26000003, 26000024, 26000021})),
)


class SynergyReport(BaseModel):
    """Structured domain synergy, anti-synergy, and 7-check audit report."""

    model_config = ConfigDict(frozen=True)

    motifs: tuple[str, ...] = ()
    anti_synergies: tuple[str, ...] = ()
    checks_passed: tuple[str, ...] = ()
    checks_missing: tuple[str, ...] = ()
    four_card_cycle_cost: float = Field(ge=0.0)
    brick_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    domain_synergy_score: float = Field(ge=0.0, le=1.0)


def get_locked_card_ids(card_ids: Sequence[int]) -> frozenset[int]:
    """Return card IDs that must not be swapped out of ``card_ids`` if owned.

    Locks both halves of every matching pair in ``PROTECTED_CORE_PAIRS``, plus
    the deck's sole win condition when the deck contains exactly one.
    """
    ids = frozenset(int(c) for c in card_ids)
    locked: set[int] = set()
    for card_a, card_b in PROTECTED_CORE_PAIRS:
        if card_a in ids and card_b in ids:
            locked.add(card_a)
            locked.add(card_b)

    win_conditions = [cid for cid in ids if get_card_metadata(cid).is_win_condition]
    if len(win_conditions) == 1:
        locked.add(win_conditions[0])

    return frozenset(locked)


def compute_brick_probability(
    card_ids: Sequence[int],
    elixir_overrides: Mapping[int, int] | None = None,
) -> float:
    """Return exact fraction of ``C(8, 4) = 70`` starting hands where all 4 cards cost >= 4."""
    if len(card_ids) < 4:
        return 0.0
    hands = list(itertools.combinations(card_ids, 4))
    bricked = 0
    for hand in hands:
        costs = [
            elixir_overrides[int(cid)]
            if elixir_overrides is not None and int(cid) in elixir_overrides
            else get_card_metadata(int(cid)).elixir_cost
            for cid in hand
        ]
        if all(cost is not None and cost >= 4 for cost in costs):
            bricked += 1
    return bricked / float(len(hands))


def four_card_cycle_cost(
    card_ids: Sequence[int],
    elixir_overrides: Mapping[int, int] | None = None,
) -> float:
    """Return the minimum elixir cost of the cheapest 4 cards in ``card_ids``."""
    costs = sorted(
        float(cost)
        for cid in card_ids
        if (
            cost := (
                elixir_overrides[int(cid)]
                if elixir_overrides is not None and int(cid) in elixir_overrides
                else get_card_metadata(int(cid)).elixir_cost
            )
        )
        is not None
    )
    if not costs:
        return 14.0
    cheapest = costs[:4]
    if len(cheapest) < 4:
        mean_cost = sum(cheapest) / len(cheapest)
        return sum(cheapest) + mean_cost * (4 - len(cheapest))
    return sum(cheapest)


def compute_tower_troop_synergy(
    tower_troop_id: int,
    card_ids: Sequence[int],
    archetype: DeckArchetype,
    *,
    elixir_overrides: Mapping[int, int] | None = None,
) -> float:
    """Return a ``[0.70, 1.00]`` fit score between a Tower Troop and a deck."""
    ids = frozenset(int(cid) for cid in card_ids)
    metas = [get_card_metadata(cid) for cid in ids]
    avg_elixir = deck_average_elixir(card_ids, elixir_overrides=elixir_overrides)

    if tower_troop_id == _TOWER_PRINCESS_ID:
        if archetype in (
            DeckArchetype.CYCLE,
            DeckArchetype.BAIT,
            DeckArchetype.CONTROL,
            DeckArchetype.SIEGE,
            DeckArchetype.GRAVEYARD,
        ):
            return 1.00
        return 0.95

    if tower_troop_id == _CANNONEER_ID:
        swarm_clear_count = sum(
            1
            for m in metas
            if CardRole.SPLASH in m.roles
            or (CardRole.SMALL_SPELL in m.roles and m.id not in _NON_DAMAGING_UTILITY_SPELLS)
        )
        return 1.00 if swarm_clear_count >= 2 else 0.75

    if tower_troop_id == _DAGGER_DUCHESS_ID:
        has_building_or_tk = any(
            CardRole.BUILDING in m.roles or CardRole.TANK_KILLER in m.roles
            for m in metas
        ) or bool(ids & _EFFECTIVE_TANK_KILLER_IDS)
        is_fast_or_pressure = archetype in (
            DeckArchetype.CYCLE,
            DeckArchetype.BAIT,
            DeckArchetype.BRIDGE_SPAM,
            DeckArchetype.SIEGE,
        ) or avg_elixir <= 3.3
        if is_fast_or_pressure or has_building_or_tk:
            return 0.98
        return 0.78

    if tower_troop_id == _ROYAL_CHEF_ID:
        if (
            archetype in (DeckArchetype.BEATDOWN, DeckArchetype.BRIDGE_SPAM)
            or avg_elixir >= 3.6
        ):
            return 1.00
        if archetype in (DeckArchetype.CYCLE, DeckArchetype.BAIT):
            return 0.75
        return 0.88

    return 0.90


def analyze_deck_synergy(
    card_ids: Sequence[int],
    archetype: DeckArchetype,
    *,
    is_substituted: bool = False,
    elixir_overrides: Mapping[int, int] | None = None,
) -> SynergyReport:
    """Run positive motif detection, anti-synergy checks, and the 7-check audit."""
    ids = frozenset(int(c) for c in card_ids)
    metas = [get_card_metadata(cid) for cid in ids]
    cycle_cost = round(four_card_cycle_cost(card_ids, elixir_overrides=elixir_overrides), 2)
    brick_prob = compute_brick_probability(card_ids, elixir_overrides=elixir_overrides)

    # --- Positive Synergy Motifs ---
    motifs: list[str] = []
    has_splash_unit = any(
        CardRole.SPLASH in m.roles and not m.is_spell
        for m in metas
    )
    if _TORNADO_ID in ids and has_splash_unit:
        motifs.append("Tornado + Splash")
    if len(ids & _BAIT_CARDS) >= 3:
        motifs.append("Spell-Bait Density")
    if (ids & _HEAVY_TANKS) and (ids & _RESET_TOOLS):
        motifs.append("Tank + Reset/Anti-Inferno")
    if (ids & _BUILDING_CLEAR_WIN_CONS) and (ids & _BUILDING_CLEAR_SPELLS):
        motifs.append("Win-Con + Building-Clear")
    if (ids & _CHIP_WIN_CONS) and (ids & _CHIP_PAIRINGS):
        motifs.append("Miner/Drill + Chip Spell")
    if _LAVA_HOUND_ID in ids and (ids & _AIR_BEATDOWN_PARTNERS):
        motifs.append("Air Beatdown Core")
    if _GRAVEYARD_ID in ids and (ids & _GRAVEYARD_TANKS) and any(m.is_spell for m in metas):
        motifs.append("Graveyard + Tank + Spell")

    # --- Anti-Synergy Checks ---
    anti_synergies: list[str] = []
    seen_conflict_pairs: set[tuple[int, int]] = set()
    for group_a, group_b in _CONFLICTING_WIN_CON_GROUPS:
        for cid_a in sorted(ids & group_a):
            for cid_b in sorted(ids & group_b):
                pair = (min(cid_a, cid_b), max(cid_a, cid_b))
                if pair in seen_conflict_pairs:
                    continue
                seen_conflict_pairs.add(pair)
                name_a = get_card_metadata(pair[0]).name
                name_b = get_card_metadata(pair[1]).name
                anti_synergies.append(f"Conflicting win conditions: {name_a} + {name_b}")

    if (ids & _BEATDOWN_TANKS) and not (ids & _RESET_TOOLS):
        anti_synergies.append("Beatdown tank lacks reset / anti-Inferno tool")

    if (
        is_substituted
        and archetype in (DeckArchetype.CYCLE, DeckArchetype.SIEGE)
        and cycle_cost > 9.0
    ):
        anti_synergies.append(
            f"4-card cycle bloat ({cycle_cost:.1f} elixir > 9.0) on substituted "
            f"{archetype.value} deck"
        )

    has_brick_risk = brick_prob >= 0.15
    if has_brick_risk:
        anti_synergies.append(
            f"High starting-hand brick risk ({round(brick_prob * 100)}% all 4+ elixir hands)"
        )

    # --- 7 Essential Deck Checks ---
    air_unit_count = sum(1 for m in metas if m.is_air_defense)
    has_air_spell_support = any(
        m.id
        in (
            28000001,  # Arrows
            28000007,  # Lightning
            28000009,  # Poison
            28000012,  # Tornado
            28000017,  # Giant Snowball
            28000018,  # Royal Delivery
            28000023,  # Void
            28000026,  # Vines
        )
        for m in metas
    )
    has_exe_nado = 26000045 in ids and _TORNADO_ID in ids
    has_aq_air_shell = 26000072 in ids and (
        any(CardRole.BUILDING in m.roles for m in metas) or has_air_spell_support
    )
    # 2+ air-targeting units, or elite single-anchor combos (Exe+Nado / AQ+air spell or building).
    has_solid_air_defense = (
        air_unit_count >= 2
        or has_exe_nado
        or (air_unit_count >= 1 and has_aq_air_shell)
    )
    check_results: dict[str, bool] = {
        "win_condition": any(m.is_win_condition for m in metas),
        "air_defense": has_solid_air_defense,
        "tank_killer": any(CardRole.TANK_KILLER in m.roles for m in metas)
        or bool(ids & _EFFECTIVE_TANK_KILLER_IDS),
        "splash_clear": any(CardRole.SPLASH in m.roles for m in metas),
        "small_spell": any(
            CardRole.SMALL_SPELL in m.roles and m.id not in _NON_DAMAGING_UTILITY_SPELLS
            for m in metas
        ),
        "big_spell": any(CardRole.BIG_SPELL in m.roles for m in metas),
        "reset_or_building": bool(ids & _RESET_TOOLS)
        or any(CardRole.BUILDING in m.roles for m in metas),
    }
    checks_passed = tuple(name for name in ESSENTIAL_DECK_CHECKS if check_results[name])
    checks_missing = tuple(name for name in ESSENTIAL_DECK_CHECKS if not check_results[name])

    # Structural sanity penalties applied to ALL decks (including unsubstituted corpus decks).
    standard_anti_count = len(anti_synergies) - (1 if has_brick_risk else 0)
    structural_penalty = 0.0
    if not check_results["win_condition"]:
        anti_synergies.append("Deck lacks a win condition")
        structural_penalty += 0.25
    has_any_spell = any(
        m.is_spell and m.id not in _NON_DAMAGING_UTILITY_SPELLS for m in metas
    )
    if not has_any_spell:
        anti_synergies.append("Deck has no spells")
        structural_penalty += 0.25
    elif not check_results["small_spell"]:
        anti_synergies.append("Deck lacks a small spell")
        structural_penalty += 0.08
    if not check_results["air_defense"]:
        anti_synergies.append("Deck has weak air defense (<= 1 air-targeting card)")
        structural_penalty += 0.15
    if not check_results["tank_killer"] and not check_results["reset_or_building"]:
        anti_synergies.append("Deck lacks a tank killer, reset, or defensive building")
        structural_penalty += 0.15

    avg_elixir = deck_average_elixir(card_ids, elixir_overrides=elixir_overrides)
    cheap_bait_answers = len(ids & _CHEAP_BAIT_DEFENSE_IDS)
    if avg_elixir >= 3.85 and (not check_results["small_spell"] or cheap_bait_answers <= 1):
        anti_synergies.append(
            f"Heavy elixir curve ({avg_elixir:.2f}) with weak cheap bait/cycle defense"
        )
        structural_penalty += 0.12
    if avg_elixir >= 4.00 and not check_results["reset_or_building"]:
        anti_synergies.append("Heavy deck lacks reset or defensive building")
        structural_penalty += 0.10

    check_ratio = len(checks_passed) / float(len(ESSENTIAL_DECK_CHECKS))
    motif_bonus = min(0.25, 0.10 * len(motifs))
    anti_penalty = (
        0.20 * standard_anti_count
        + (0.12 if has_brick_risk else 0.0)
        + structural_penalty
    )
    domain_score = max(0.0, min(1.0, 0.75 * check_ratio + motif_bonus - anti_penalty))

    return SynergyReport(
        motifs=tuple(motifs),
        anti_synergies=tuple(anti_synergies),
        checks_passed=checks_passed,
        checks_missing=checks_missing,
        four_card_cycle_cost=cycle_cost,
        brick_probability=round(brick_prob, 4),
        domain_synergy_score=round(domain_score, 4),
    )


__all__ = [
    "ESSENTIAL_DECK_CHECKS",
    "PROTECTED_CORE_PAIRS",
    "SynergyReport",
    "analyze_deck_synergy",
    "compute_brick_probability",
    "compute_tower_troop_synergy",
    "four_card_cycle_cost",
    "get_locked_card_ids",
]

"""Card role registry, interaction-sensitivity weights, and archetype classifier."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Final

from pydantic import BaseModel, ConfigDict

LEVEL_SENSITIVITY_SPELL: Final[float] = 1.6
LEVEL_SENSITIVITY_BREAKPOINT: Final[float] = 1.5
LEVEL_SENSITIVITY_WIN_CON: Final[float] = 1.3
LEVEL_SENSITIVITY_HIGH: Final[float] = LEVEL_SENSITIVITY_BREAKPOINT
LEVEL_SENSITIVITY_CORE: Final[float] = 0.85
LEVEL_SENSITIVITY_CYCLE: Final[float] = 0.4


class CardRole(StrEnum):
    """Canonical tactical roles used for feasibility gating and level weighting."""

    WIN_CONDITION = "win_condition"
    SMALL_SPELL = "small_spell"
    BIG_SPELL = "big_spell"
    AIR_DEFENSE = "air_defense"
    BUILDING = "building"
    TANK_KILLER = "tank_killer"
    SPLASH = "splash"
    CYCLE = "cycle"
    CHAMPION = "champion"


class DeckArchetype(StrEnum):
    """Canonical Clash Royale deck archetypes."""

    CYCLE = "cycle"
    BEATDOWN = "beatdown"
    BAIT = "bait"
    BRIDGE_SPAM = "bridge_spam"
    SIEGE = "siege"
    CONTROL = "control"
    GRAVEYARD = "graveyard"
    HYBRID = "hybrid"


class CardMetadata(BaseModel):
    """Immutable domain metadata entry for a single Clash Royale card."""

    model_config = ConfigDict(frozen=True)

    id: int
    name: str
    elixir_cost: int | None = None
    roles: frozenset[CardRole] = frozenset()
    level_sensitivity: float = LEVEL_SENSITIVITY_CORE
    substitution_group: str | None = None

    @property
    def is_spell(self) -> bool:
        """True if this card serves as a small or big spell."""
        return CardRole.SMALL_SPELL in self.roles or CardRole.BIG_SPELL in self.roles

    @property
    def is_win_condition(self) -> bool:
        """True if this card is a primary tower-targeting win condition."""
        return CardRole.WIN_CONDITION in self.roles

    @property
    def is_air_defense(self) -> bool:
        """True if this card meaningfully defends against air units."""
        return CardRole.AIR_DEFENSE in self.roles

    @property
    def is_champion(self) -> bool:
        """True if this card is a Champion (at most 1 per deck)."""
        return CardRole.CHAMPION in self.roles


# Role aliases for concise table definition below.
_WC = CardRole.WIN_CONDITION
_SS = CardRole.SMALL_SPELL
_BS = CardRole.BIG_SPELL
_AD = CardRole.AIR_DEFENSE
_BL = CardRole.BUILDING
_TK = CardRole.TANK_KILLER
_SP = CardRole.SPLASH
_CY = CardRole.CYCLE
_CH = CardRole.CHAMPION

_SP_CRIT = LEVEL_SENSITIVITY_SPELL
_BP = LEVEL_SENSITIVITY_BREAKPOINT
_WC_S = LEVEL_SENSITIVITY_WIN_CON
_M = LEVEL_SENSITIVITY_CORE
_L = LEVEL_SENSITIVITY_CYCLE

TOWER_TROOP_NAMES: Final[dict[int, str]] = {
    159000000: "Tower Princess",
    159000001: "Cannoneer",
    159000002: "Dagger Duchess",
    159000004: "Royal Chef",
}

SUBSTITUTION_GROUPS: Final[dict[str, frozenset[int]]] = {
    "small_spell": frozenset({
        28000001,  # Arrows
        28000008,  # Zap
        28000011,  # The Log
        28000015,  # Barbarian Barrel
        28000017,  # Giant Snowball
    }),
    "big_spell": frozenset({
        28000000,  # Fireball
        28000003,  # Rocket
        28000007,  # Lightning
        28000009,  # Poison
        28000014,  # Earthquake
        28000023,  # Void
    }),
    "cycle_spirit": frozenset({
        26000030,  # Ice Spirit
        26000031,  # Fire Spirit
        26000084,  # Electro Spirit
        28000016,  # Heal Spirit
    }),
    "cheap_cycle": frozenset({
        26000002,  # Goblins
        26000010,  # Skeletons
        26000019,  # Spear Goblins
        26000049,  # Bats
        26000102,  # Berserker
    }),
    "defensive_building": frozenset({
        27000000,  # Cannon
        27000001,  # Goblin Hut
        27000003,  # Inferno Tower
        27000004,  # Bomb Tower
        27000006,  # Tesla
        27000009,  # Tombstone
        27000010,  # Furnace
        27000012,  # Goblin Cage
    }),
    "mini_tank": frozenset({
        26000000,  # Knight
        26000011,  # Valkyrie
        26000027,  # Dark Prince
        26000035,  # Lumberjack
        26000038,  # Ice Golem
        26000046,  # Bandit
        26000050,  # Royal Ghost
    }),
    "reset_ranged": frozenset({
        26000042,  # Electro Wizard
        26000052,  # Zappies
        26000063,  # Electro Dragon
    }),
    "ranged_air_defense": frozenset({
        26000001,  # Archers
        26000014,  # Musketeer
        26000017,  # Wizard
        26000023,  # Ice Wizard
        26000040,  # Dart Goblin
        26000042,  # Electro Wizard
        26000044,  # Hunter
        26000045,  # Executioner
        26000057,  # Flying Machine
        26000062,  # Magic Archer
        26000064,  # Firecracker
    }),
    "swarm_ground": frozenset({
        26000012,  # Skeleton Army
        26000025,  # Guards
        26000041,  # Goblin Gang
    }),
    "tank_killer": frozenset({
        26000016,  # Prince
        26000018,  # Mini P.E.K.K.A
        26000037,  # Inferno Dragon
        26000043,  # Elite Barbarians
        26000044,  # Hunter
    }),
    "heavy_tank_killer": frozenset({
        26000004,  # P.E.K.K.A
        26000008,  # Barbarians
        26000016,  # Prince
        26000018,  # Mini P.E.K.K.A
        26000020,  # Giant Skeleton
        26000043,  # Elite Barbarians
        26000055,  # Mega Knight
    }),
    "flying_air_support": frozenset({
        26000005,  # Minions
        26000015,  # Baby Dragon
        26000039,  # Mega Minion
        26000080,  # Skeleton Dragons
        26000087,  # Phoenix
    }),
    "bait_support": frozenset({
        26000019,  # Spear Goblins
        26000026,  # Princess
        26000040,  # Dart Goblin
        26000041,  # Goblin Gang
        26000064,  # Firecracker
    }),
    "win_con_ground_fast": frozenset({
        26000021,  # Hog Rider
        26000036,  # Battle Ram
        26000051,  # Ram Rider
        26000059,  # Royal Hogs
    }),
    "win_con_beatdown": frozenset({
        26000003,  # Giant
        26000009,  # Golem
        26000060,  # Goblin Giant
        26000085,  # Electro Giant
    }),
    "win_con_chip_bait": frozenset({
        26000032,  # Miner
        26000056,  # Skeleton Barrel
        26000058,  # Wall Breakers
        27000013,  # Goblin Drill
    }),
}

_CARD_TO_GROUP: Final[dict[int, str]] = {
    card_id: group_name
    for group_name, card_ids in SUBSTITUTION_GROUPS.items()
    for card_id in card_ids
}


def _meta(
    card_id: int,
    name: str,
    elixir_cost: int | None,
    roles: frozenset[CardRole],
    level_sensitivity: float,
) -> CardMetadata:
    return CardMetadata(
        id=card_id,
        name=name,
        elixir_cost=elixir_cost,
        roles=roles,
        level_sensitivity=level_sensitivity,
        substitution_group=_CARD_TO_GROUP.get(card_id),
    )


_ALL_CARDS: Final[tuple[CardMetadata, ...]] = (
    # Troops (26000xxx)
    _meta(26000000, "Knight", 3, frozenset(), _M),
    _meta(26000001, "Archers", 3, frozenset({_AD}), _M),
    _meta(26000002, "Goblins", 2, frozenset({_CY}), _M),
    _meta(26000003, "Giant", 5, frozenset({_WC}), _M),
    _meta(26000004, "P.E.K.K.A", 7, frozenset({_TK}), _M),
    _meta(26000005, "Minions", 3, frozenset({_AD}), _M),
    _meta(26000006, "Balloon", 5, frozenset({_WC}), _WC_S),
    _meta(26000007, "Witch", 5, frozenset({_AD, _SP}), _BP),
    _meta(26000008, "Barbarians", 5, frozenset({_TK}), _M),
    _meta(26000009, "Golem", 8, frozenset({_WC}), _WC_S),
    _meta(26000010, "Skeletons", 1, frozenset({_CY}), _L),
    _meta(26000011, "Valkyrie", 4, frozenset({_SP}), _M),
    _meta(26000012, "Skeleton Army", 3, frozenset({_TK}), _M),
    _meta(26000013, "Bomber", 2, frozenset({_SP, _CY}), _M),
    _meta(26000014, "Musketeer", 4, frozenset({_AD}), _BP),
    _meta(26000015, "Baby Dragon", 4, frozenset({_AD, _SP}), _M),
    _meta(26000016, "Prince", 5, frozenset({_TK}), _M),
    _meta(26000017, "Wizard", 5, frozenset({_AD, _SP}), _BP),
    _meta(26000018, "Mini P.E.K.K.A", 4, frozenset({_TK}), _M),
    _meta(26000019, "Spear Goblins", 2, frozenset({_AD, _CY}), _M),
    _meta(26000020, "Giant Skeleton", 6, frozenset({_SP}), _M),
    _meta(26000021, "Hog Rider", 4, frozenset({_WC}), _WC_S),
    _meta(26000022, "Minion Horde", 5, frozenset({_AD, _TK}), _M),
    _meta(26000023, "Ice Wizard", 3, frozenset({_AD, _SP}), _BP),
    _meta(26000024, "Royal Giant", 6, frozenset({_WC}), _WC_S),
    _meta(26000025, "Guards", 3, frozenset({_TK}), _M),
    _meta(26000026, "Princess", 3, frozenset({_AD, _SP}), _BP),
    _meta(26000027, "Dark Prince", 4, frozenset({_SP}), _M),
    _meta(26000028, "Three Musketeers", 9, frozenset({_WC, _AD, _TK}), _BP),
    _meta(26000029, "Lava Hound", 7, frozenset({_WC}), _WC_S),
    _meta(26000030, "Ice Spirit", 1, frozenset({_CY}), _L),
    _meta(26000031, "Fire Spirit", 1, frozenset({_SP, _CY}), _L),
    _meta(26000032, "Miner", 3, frozenset({_WC}), _WC_S),
    _meta(26000033, "Sparky", 6, frozenset({_TK, _SP}), _M),
    _meta(26000034, "Bowler", 5, frozenset({_SP}), _M),
    _meta(26000035, "Lumberjack", 4, frozenset({_TK}), _M),
    _meta(26000036, "Battle Ram", 4, frozenset({_WC}), _WC_S),
    _meta(26000037, "Inferno Dragon", 4, frozenset({_AD, _TK}), _M),
    _meta(26000038, "Ice Golem", 2, frozenset({_CY}), _M),
    _meta(26000039, "Mega Minion", 3, frozenset({_AD}), _M),
    _meta(26000040, "Dart Goblin", 3, frozenset({_AD}), _BP),
    _meta(26000041, "Goblin Gang", 3, frozenset({_AD, _TK}), _M),
    _meta(26000042, "Electro Wizard", 4, frozenset({_AD}), _BP),
    _meta(26000043, "Elite Barbarians", 6, frozenset({_TK}), _M),
    _meta(26000044, "Hunter", 4, frozenset({_AD, _TK, _SP}), _M),
    _meta(26000045, "Executioner", 5, frozenset({_AD, _SP}), _M),
    _meta(26000046, "Bandit", 3, frozenset(), _M),
    _meta(26000047, "Royal Recruits", 7, frozenset({_WC}), _WC_S),
    _meta(26000048, "Night Witch", 4, frozenset({_TK}), _BP),
    _meta(26000049, "Bats", 2, frozenset({_AD, _CY}), _M),
    _meta(26000050, "Royal Ghost", 3, frozenset({_SP}), _M),
    _meta(26000051, "Ram Rider", 5, frozenset({_WC, _AD}), _WC_S),
    _meta(26000052, "Zappies", 4, frozenset({_AD}), _BP),
    _meta(26000053, "Rascals", 5, frozenset({_AD}), _M),
    _meta(26000054, "Cannon Cart", 5, frozenset(), _M),
    _meta(26000055, "Mega Knight", 7, frozenset({_SP}), _M),
    _meta(26000056, "Skeleton Barrel", 3, frozenset({_WC}), _WC_S),
    _meta(26000057, "Flying Machine", 4, frozenset({_AD}), _BP),
    _meta(26000058, "Wall Breakers", 2, frozenset({_WC, _CY}), _WC_S),
    _meta(26000059, "Royal Hogs", 5, frozenset({_WC}), _WC_S),
    _meta(26000060, "Goblin Giant", 6, frozenset({_WC}), _WC_S),
    _meta(26000061, "Fisherman", 3, frozenset(), _M),
    _meta(26000062, "Magic Archer", 4, frozenset({_AD, _SP}), _BP),
    _meta(26000063, "Electro Dragon", 5, frozenset({_AD, _SP}), _M),
    _meta(26000064, "Firecracker", 3, frozenset({_AD, _SP}), _M),
    _meta(26000065, "Mighty Miner", 4, frozenset({_TK, _CH}), _M),
    _meta(26000067, "Elixir Golem", 3, frozenset({_WC}), _WC_S),
    _meta(26000068, "Battle Healer", 4, frozenset(), _M),
    _meta(26000069, "Skeleton King", 4, frozenset({_SP, _CH}), _M),
    _meta(26000072, "Archer Queen", 5, frozenset({_AD, _TK, _CH}), _M),
    _meta(26000074, "Golden Knight", 4, frozenset({_CH}), _M),
    _meta(26000077, "Monk", 5, frozenset({_CH}), _M),
    _meta(26000080, "Skeleton Dragons", 4, frozenset({_AD, _SP}), _M),
    _meta(26000083, "Mother Witch", 4, frozenset({_AD}), _BP),
    _meta(26000084, "Electro Spirit", 1, frozenset({_AD, _SP, _CY}), _L),
    _meta(26000085, "Electro Giant", 7, frozenset({_WC, _SP}), _WC_S),
    _meta(26000087, "Phoenix", 4, frozenset({_AD}), _M),
    _meta(26000093, "Little Prince", 3, frozenset({_AD, _CH}), _M),
    _meta(26000095, "Goblin Demolisher", 4, frozenset({_SP}), _M),
    _meta(26000096, "Goblin Machine", 5, frozenset({_AD}), _M),
    _meta(26000097, "Suspicious Bush", 2, frozenset({_WC, _CY}), _WC_S),
    _meta(26000099, "Goblinstein", 5, frozenset({_AD, _CH}), _M),
    _meta(26000101, "Rune Giant", 4, frozenset({_WC}), _WC_S),
    _meta(26000102, "Berserker", 2, frozenset({_CY}), _M),
    _meta(26000103, "Boss Bandit", 6, frozenset({_CH}), _M),
    _meta(26000106, "Ronin", 5, frozenset({_SP}), _M),
    _meta(26000107, "Minion Giant", 4, frozenset({_WC}), _WC_S),
    _meta(26000108, "Barbarian King", 7, frozenset({_CH}), _M),
    # Buildings (27000xxx)
    _meta(27000000, "Cannon", 3, frozenset({_BL}), _M),
    _meta(27000001, "Goblin Hut", 4, frozenset({_BL, _AD}), _M),
    _meta(27000002, "Mortar", 4, frozenset({_WC, _BL, _SP}), _WC_S),
    _meta(27000003, "Inferno Tower", 5, frozenset({_BL, _AD, _TK}), _M),
    _meta(27000004, "Bomb Tower", 4, frozenset({_BL, _SP}), _M),
    _meta(27000005, "Barbarian Hut", 6, frozenset({_BL}), _M),
    _meta(27000006, "Tesla", 4, frozenset({_BL, _AD}), _M),
    _meta(27000007, "Elixir Collector", 6, frozenset({_BL}), _L),
    _meta(27000008, "X-Bow", 6, frozenset({_WC, _BL}), _WC_S),
    _meta(27000009, "Tombstone", 3, frozenset({_BL}), _M),
    _meta(27000010, "Furnace", 4, frozenset({_BL, _AD, _SP}), _M),
    _meta(27000012, "Goblin Cage", 4, frozenset({_BL, _TK}), _M),
    _meta(27000013, "Goblin Drill", 4, frozenset({_WC, _BL}), _WC_S),
    # Spells & special cards (28000xxx)
    _meta(28000000, "Fireball", 4, frozenset({_BS, _SP}), _SP_CRIT),
    _meta(28000001, "Arrows", 3, frozenset({_SS, _SP}), _SP_CRIT),
    _meta(28000002, "Rage", 2, frozenset({_SS, _CY}), _L),
    _meta(28000003, "Rocket", 6, frozenset({_BS, _SP}), _SP_CRIT),
    _meta(28000004, "Goblin Barrel", 3, frozenset({_WC}), _BP),
    _meta(28000005, "Freeze", 4, frozenset({_BS}), _L),
    # Mirror spawns +1 level copies of any card, so under-leveled Mirror ruins deck breakpoints.
    _meta(28000006, "Mirror", None, frozenset({_CY}), _WC_S),
    _meta(28000007, "Lightning", 6, frozenset({_BS}), _SP_CRIT),
    _meta(28000008, "Zap", 2, frozenset({_SS, _CY}), _SP_CRIT),
    _meta(28000009, "Poison", 4, frozenset({_BS, _SP}), _SP_CRIT),
    _meta(28000010, "Graveyard", 5, frozenset({_WC}), _WC_S),
    _meta(28000011, "The Log", 2, frozenset({_SS, _CY}), _SP_CRIT),
    _meta(28000012, "Tornado", 3, frozenset({_SS}), _L),
    _meta(28000013, "Clone", 3, frozenset({_SS}), _L),
    _meta(28000014, "Earthquake", 3, frozenset({_BS, _SP}), _SP_CRIT),
    _meta(28000015, "Barbarian Barrel", 2, frozenset({_SS, _CY}), _SP_CRIT),
    _meta(28000016, "Heal Spirit", 1, frozenset({_CY}), _L),
    _meta(28000017, "Giant Snowball", 2, frozenset({_SS, _CY}), _SP_CRIT),
    _meta(28000018, "Royal Delivery", 3, frozenset({_SS, _SP}), _SP_CRIT),
    _meta(28000023, "Void", 5, frozenset({_BS}), _SP_CRIT),
    _meta(28000024, "Goblin Curse", 2, frozenset({_SS, _CY}), _L),
    _meta(28000025, "Spirit Empress", 6, frozenset({_AD}), _M),
    _meta(28000026, "Vines", 3, frozenset({_SS}), _SP_CRIT),
)

CARD_REGISTRY: Final[dict[int, CardMetadata]] = {card.id: card for card in _ALL_CARDS}

# Archetype signature card ID sets.
_SIEGE_CARDS: Final[frozenset[int]] = frozenset({27000002, 27000008})  # Mortar, X-Bow
_GRAVEYARD_CARDS: Final[frozenset[int]] = frozenset({28000010})  # Graveyard
_BEATDOWN_TANKS: Final[frozenset[int]] = frozenset({
    26000003,  # Giant
    26000009,  # Golem
    26000029,  # Lava Hound
    26000060,  # Goblin Giant
    26000067,  # Elixir Golem
    26000085,  # Electro Giant
    26000101,  # Rune Giant
})
_BAIT_CORES: Final[frozenset[int]] = frozenset({
    28000004,  # Goblin Barrel
    26000056,  # Skeleton Barrel
    26000097,  # Suspicious Bush
})
_BAIT_SUPPORT: Final[frozenset[int]] = frozenset({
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
_BRIDGE_SPAM_WIN_CONS: Final[frozenset[int]] = frozenset({
    26000036,  # Battle Ram
    26000051,  # Ram Rider
})
_BRIDGE_SPAM_PUNISH: Final[frozenset[int]] = frozenset({
    26000027,  # Dark Prince
    26000036,  # Battle Ram
    26000043,  # Elite Barbarians
    26000046,  # Bandit
    26000050,  # Royal Ghost
    26000051,  # Ram Rider
    26000062,  # Magic Archer
    26000103,  # Boss Bandit
})
_CYCLE_WIN_CONS: Final[frozenset[int]] = frozenset({
    26000006,  # Balloon
    26000021,  # Hog Rider
    26000024,  # Royal Giant
    26000032,  # Miner
    26000058,  # Wall Breakers
    26000059,  # Royal Hogs
    27000013,  # Goblin Drill
})
_CONTROL_CORES: Final[frozenset[int]] = frozenset({
    26000006,  # Balloon
    26000021,  # Hog Rider
    26000024,  # Royal Giant
    26000032,  # Miner
    26000059,  # Royal Hogs
    26000061,  # Fisherman
    27000013,  # Goblin Drill
})


def get_card_metadata(card_id: int) -> CardMetadata:
    """Return registry metadata for ``card_id``, or a safe neutral fallback."""
    entry = CARD_REGISTRY.get(card_id)
    if entry is not None:
        return entry
    return CardMetadata(
        id=card_id,
        name=f"Unknown ({card_id})",
        elixir_cost=None,
        roles=frozenset(),
        level_sensitivity=LEVEL_SENSITIVITY_CORE,
        substitution_group=None,
    )


def get_safe_substitutes(card_id: int) -> frozenset[int]:
    """Return other card IDs sharing a curated role-equivalent substitution group."""
    matches: set[int] = set()
    for group_ids in SUBSTITUTION_GROUPS.values():
        if card_id in group_ids:
            matches.update(group_ids)
    matches.discard(card_id)
    return frozenset(matches)


def deck_average_elixir(
    card_ids: Sequence[int],
    elixir_overrides: Mapping[int, int] | None = None,
) -> float:
    """Compute average elixir cost across cards with known elixir cost."""
    costs: list[int] = []
    for card_id in card_ids:
        cost = (
            elixir_overrides[card_id]
            if elixir_overrides is not None and card_id in elixir_overrides
            else get_card_metadata(card_id).elixir_cost
        )
        if cost is not None:
            costs.append(cost)
    if not costs:
        return 3.5
    return sum(costs) / len(costs)


def classify_deck_archetype(
    card_ids: Sequence[int],
    elixir_overrides: Mapping[int, int] | None = None,
) -> DeckArchetype:
    """Classify an 8-card deck into a canonical Clash Royale archetype."""
    ids = frozenset(card_ids)
    avg_elixir = deck_average_elixir(card_ids, elixir_overrides=elixir_overrides)
    cycle_count = sum(1 for cid in ids if CardRole.CYCLE in get_card_metadata(cid).roles)

    if ids & _SIEGE_CARDS:
        return DeckArchetype.SIEGE

    if ids & _GRAVEYARD_CARDS:
        return DeckArchetype.GRAVEYARD

    if ids & _BEATDOWN_TANKS:
        return DeckArchetype.BEATDOWN

    if ((ids & _BAIT_CORES) and (avg_elixir <= 3.85 or len(ids & _BAIT_SUPPORT) >= 2)) or len(
        ids & _BAIT_SUPPORT
    ) >= 3:
        return DeckArchetype.BAIT

    has_pekka = 26000004 in ids
    bs_punish_count = len(ids & _BRIDGE_SPAM_PUNISH)
    if (ids & _BRIDGE_SPAM_WIN_CONS) or (has_pekka and bs_punish_count >= 1) or (
        bs_punish_count >= 2 and avg_elixir >= 3.3
    ):
        return DeckArchetype.BRIDGE_SPAM

    if avg_elixir <= 3.15 and (cycle_count >= 2 or bool(ids & _CYCLE_WIN_CONS)):
        return DeckArchetype.CYCLE

    has_building = any(CardRole.BUILDING in get_card_metadata(cid).roles for cid in ids)
    has_heavy_spell = any(CardRole.BIG_SPELL in get_card_metadata(cid).roles for cid in ids)
    if (ids & _CONTROL_CORES) and (has_building or has_heavy_spell or 26000061 in ids):
        return DeckArchetype.CONTROL

    if has_building and has_heavy_spell and avg_elixir <= 3.7:
        return DeckArchetype.CONTROL

    return DeckArchetype.HYBRID


__all__ = [
    "CARD_REGISTRY",
    "LEVEL_SENSITIVITY_BREAKPOINT",
    "LEVEL_SENSITIVITY_CORE",
    "LEVEL_SENSITIVITY_CYCLE",
    "LEVEL_SENSITIVITY_HIGH",
    "LEVEL_SENSITIVITY_SPELL",
    "LEVEL_SENSITIVITY_WIN_CON",
    "SUBSTITUTION_GROUPS",
    "TOWER_TROOP_NAMES",
    "CardMetadata",
    "CardRole",
    "DeckArchetype",
    "classify_deck_archetype",
    "deck_average_elixir",
    "get_card_metadata",
    "get_safe_substitutes",
]

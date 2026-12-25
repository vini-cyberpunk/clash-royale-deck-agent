"""Clash Royale Level 1-16 card upgrade economy (December 2026)."""

from __future__ import annotations

from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from cr_agent.models.clash import UNIFIED_MAX_LEVEL, CardRarity

# Base unlock level on the unified 1-16 scale for each rarity.
BASE_LEVEL_BY_RARITY: Final[dict[CardRarity, int]] = {
    CardRarity.COMMON: 1,
    CardRarity.RARE: 3,
    CardRarity.EPIC: 6,
    CardRarity.LEGENDARY: 9,
    CardRarity.CHAMPION: 11,
}

# Verified December 2026 per-step upgrade costs keyed by rarity -> target_level: (copies, gold).
# Gold costs for targets 12..16 are identical across all rarities: 25k, 40k, 60k, 90k, 120k.
UPGRADE_COSTS: Final[dict[CardRarity, dict[int, tuple[int, int]]]] = {
    CardRarity.COMMON: {
        2: (2, 5),
        3: (4, 20),
        4: (10, 50),
        5: (20, 150),
        6: (50, 400),
        7: (100, 1_000),
        8: (200, 2_000),
        9: (400, 4_000),
        10: (800, 8_000),
        11: (1_000, 15_000),
        12: (1_500, 25_000),
        13: (2_500, 40_000),
        14: (3_500, 60_000),
        15: (5_500, 90_000),
        16: (7_500, 120_000),
    },
    CardRarity.RARE: {
        4: (2, 50),
        5: (4, 150),
        6: (10, 400),
        7: (20, 1_000),
        8: (50, 2_000),
        9: (100, 4_000),
        10: (200, 8_000),
        11: (300, 15_000),
        12: (400, 25_000),
        13: (550, 40_000),
        14: (750, 60_000),
        15: (1_000, 90_000),
        16: (1_400, 120_000),
    },
    CardRarity.EPIC: {
        7: (2, 400),
        8: (4, 2_000),
        9: (10, 4_000),
        10: (20, 8_000),
        11: (30, 15_000),
        12: (50, 25_000),
        13: (70, 40_000),
        14: (100, 60_000),
        15: (130, 90_000),
        16: (180, 120_000),
    },
    CardRarity.LEGENDARY: {
        10: (2, 5_000),
        11: (4, 15_000),
        12: (6, 25_000),
        13: (9, 40_000),
        14: (12, 60_000),
        15: (14, 90_000),
        16: (20, 120_000),
    },
    CardRarity.CHAMPION: {
        12: (2, 25_000),
        13: (5, 40_000),
        14: (8, 60_000),
        15: (11, 90_000),
        16: (15, 120_000),
    },
}


class UpgradeCost(BaseModel):
    """Copy and Gold requirements for the next upgrade step and through ``target_level``."""

    model_config = ConfigDict(frozen=True)

    next_level: int = Field(ge=1, le=UNIFIED_MAX_LEVEL)
    copies_needed_next: int = Field(ge=0)
    owned_copies: int = Field(ge=0)
    copies_short_next: int = Field(ge=0)
    gold_next: int = Field(ge=0)
    copies_short_target: int = Field(ge=0)
    gold_target: int = Field(ge=0)


def _coerce_rarity(rarity: CardRarity | str) -> CardRarity:
    if isinstance(rarity, CardRarity):
        return rarity
    try:
        return CardRarity(rarity.strip().lower())
    except ValueError as exc:
        supported = ", ".join(r.value for r in CardRarity)
        raise ValueError(
            f"Unsupported card rarity {rarity!r}; expected one of: {supported}"
        ) from exc


def compute_upgrade_cost(
    rarity: CardRarity | str,
    current_level: int,
    target_level: int,
    owned_copies: int = 0,
) -> UpgradeCost:
    """Compute exact next-step and cumulative upgrade costs using ``owned_copies``."""
    resolved_rarity = _coerce_rarity(rarity)
    if (
        isinstance(current_level, bool)
        or isinstance(target_level, bool)
        or isinstance(owned_copies, bool)
    ):
        raise ValueError("Levels and owned_copies must be integers, not booleans")
    if owned_copies < 0:
        raise ValueError(f"owned_copies must be >= 0, got {owned_copies}")
    if not (1 <= current_level <= UNIFIED_MAX_LEVEL):
        raise ValueError(
            f"current_level must be in 1..{UNIFIED_MAX_LEVEL}, got {current_level}"
        )
    if not (1 <= target_level <= UNIFIED_MAX_LEVEL):
        raise ValueError(
            f"target_level must be in 1..{UNIFIED_MAX_LEVEL}, got {target_level}"
        )

    base_level = BASE_LEVEL_BY_RARITY[resolved_rarity]
    if current_level < base_level:
        raise ValueError(
            f"current_level {current_level} is below base unlock level {base_level} "
            f"for rarity {resolved_rarity.value!r}"
        )

    if current_level >= target_level:
        return UpgradeCost(
            next_level=current_level,
            copies_needed_next=0,
            owned_copies=owned_copies,
            copies_short_next=0,
            gold_next=0,
            copies_short_target=0,
            gold_target=0,
        )

    table = UPGRADE_COSTS[resolved_rarity]
    next_level = current_level + 1
    copies_needed_next, gold_next = table[next_level]
    copies_short_next = max(0, copies_needed_next - owned_copies)

    total_copies_target = sum(
        table[lvl][0] for lvl in range(next_level, target_level + 1)
    )
    gold_target = sum(
        table[lvl][1] for lvl in range(next_level, target_level + 1)
    )
    copies_short_target = max(0, total_copies_target - owned_copies)

    return UpgradeCost(
        next_level=next_level,
        copies_needed_next=copies_needed_next,
        owned_copies=owned_copies,
        copies_short_next=copies_short_next,
        gold_next=gold_next,
        copies_short_target=copies_short_target,
        gold_target=gold_target,
    )


__all__ = [
    "BASE_LEVEL_BY_RARITY",
    "UPGRADE_COSTS",
    "UpgradeCost",
    "compute_upgrade_cost",
]

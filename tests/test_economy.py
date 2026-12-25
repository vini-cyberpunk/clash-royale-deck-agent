"""Unit tests for the December 2026 Level 1-16 card upgrade economy helper."""

from __future__ import annotations

import pytest

from cr_agent.domain import (
    BASE_LEVEL_BY_RARITY,
    UPGRADE_COSTS,
    compute_upgrade_cost,
)
from cr_agent.models import CardRarity


@pytest.mark.parametrize(
    ("rarity", "expected_copies_12_to_16"),
    [
        (CardRarity.COMMON, (1_500, 2_500, 3_500, 5_500, 7_500)),
        (CardRarity.RARE, (400, 550, 750, 1_000, 1_400)),
        (CardRarity.EPIC, (50, 70, 100, 130, 180)),
        (CardRarity.LEGENDARY, (6, 9, 12, 14, 20)),
        (CardRarity.CHAMPION, (2, 5, 8, 11, 15)),
    ],
)
def test_dec_2026_level_12_to_16_step_costs_all_rarities(
    rarity: CardRarity,
    expected_copies_12_to_16: tuple[int, int, int, int, int],
) -> None:
    expected_gold = (25_000, 40_000, 60_000, 90_000, 120_000)
    for target_level, exp_copies, exp_gold in zip(
        range(12, 17), expected_copies_12_to_16, expected_gold, strict=True
    ):
        cost = compute_upgrade_cost(rarity, target_level - 1, target_level)
        assert cost.next_level == target_level
        assert cost.copies_needed_next == exp_copies
        assert cost.copies_short_next == exp_copies
        assert cost.gold_next == exp_gold
        assert cost.copies_short_target == exp_copies
        assert cost.gold_target == exp_gold


@pytest.mark.parametrize(
    ("rarity", "expected_total_copies", "expected_total_gold"),
    [
        (CardRarity.COMMON, 23_086, 365_625),
        (CardRarity.RARE, 4_786, 365_600),
        (CardRarity.EPIC, 596, 364_400),
        (CardRarity.LEGENDARY, 67, 355_000),
        (CardRarity.CHAMPION, 41, 335_000),
    ],
)
def test_full_unlock_to_level_16_totals(
    rarity: CardRarity,
    expected_total_copies: int,
    expected_total_gold: int,
) -> None:
    base_lvl = BASE_LEVEL_BY_RARITY[rarity]
    assert set(UPGRADE_COSTS[rarity].keys()) == set(range(base_lvl + 1, 17))
    cost = compute_upgrade_cost(rarity, base_lvl, 16, owned_copies=0)
    assert cost.copies_short_target == expected_total_copies
    assert cost.gold_target == expected_total_gold


def test_owned_copies_subtraction_single_and_multi_step() -> None:
    # Partial copies toward next step and target.
    partial = compute_upgrade_cost("rare", 14, 16, owned_copies=600)
    assert partial.next_level == 15
    assert partial.copies_needed_next == 1_000
    assert partial.owned_copies == 600
    assert partial.copies_short_next == 400
    assert partial.gold_next == 90_000
    assert partial.copies_short_target == 1_800  # 1000 + 1400 - 600
    assert partial.gold_target == 210_000  # 90k + 120k

    # Excess copies covering both 14->15 and 15->16.
    surplus = compute_upgrade_cost(CardRarity.LEGENDARY, 14, 16, owned_copies=50)
    assert surplus.copies_short_next == 0
    assert surplus.copies_short_target == 0
    assert surplus.gold_next == 90_000
    assert surplus.gold_target == 210_000

    # Exact copies for next step only (not target).
    exact_next = compute_upgrade_cost(CardRarity.COMMON, 14, 16, owned_copies=5_500)
    assert exact_next.copies_short_next == 0
    assert exact_next.copies_short_target == 7_500


def test_edge_cases_and_validation() -> None:
    at_target = compute_upgrade_cost(CardRarity.EPIC, 16, 16, owned_copies=12)
    assert at_target.next_level == 16
    assert at_target.copies_needed_next == 0
    assert at_target.copies_short_next == 0
    assert at_target.gold_next == 0
    assert at_target.copies_short_target == 0
    assert at_target.gold_target == 0

    assert compute_upgrade_cost(" Champion ", 15, 16, owned_copies=15).copies_short_next == 0

    with pytest.raises(ValueError, match="Unsupported card rarity"):
        compute_upgrade_cost("mythic", 15, 16)
    with pytest.raises(ValueError, match="below base unlock level"):
        compute_upgrade_cost(CardRarity.CHAMPION, 10, 16)
    with pytest.raises(ValueError, match="owned_copies must be >= 0"):
        compute_upgrade_cost(CardRarity.COMMON, 14, 16, owned_copies=-1)
    with pytest.raises(ValueError, match=r"target_level must be in 1\.\.16"):
        compute_upgrade_cost(CardRarity.COMMON, 14, 17)
    with pytest.raises(ValueError, match="not booleans"):
        compute_upgrade_cost(CardRarity.COMMON, True, 16)

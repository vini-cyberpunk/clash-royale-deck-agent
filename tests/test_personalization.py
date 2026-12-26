"""Offline unit tests for Mastery badge parsing, debiasing, and 6D skill transfer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cr_agent.domain import DeckArchetype
from cr_agent.models import PlayerProfile
from cr_agent.optimizer import OptimizerConfig, load_seed_meta_decks, optimize_deck_sets
from cr_agent.profiler import (
    NEUTRAL_MASTERY_PRIOR,
    SKILL_DIMENSIONS,
    compute_debiased_mastery,
    compute_skill_transfer,
    extract_card_mastery_scores,
    profile_playstyle,
    top_skill_labels,
)
from cr_agent.scoring import DEFAULT_TOWER_TROOP_ID, MetaDeck, ScoringMode, evaluate_deck

_FIXTURES_DIR = Path(__file__).parent / "fixtures"

# Cycle / Bait specialist card IDs.
_DRILL_CYCLE = (
    27000013,  # Goblin Drill
    26000010,  # Skeletons
    26000031,  # Fire Spirit
    27000006,  # Tesla
    28000009,  # Poison
    28000017,  # Giant Snowball
    26000000,  # Knight
    26000023,  # Ice Wizard (2nd air defense for realistic Drill Cycle)
)
_GOLEM_BEATDOWN = (
    26000009,  # Golem
    26000048,  # Night Witch
    26000015,  # Baby Dragon
    26000035,  # Lumberjack
    26000039,  # Mega Minion
    28000012,  # Tornado
    28000007,  # Lightning
    28000015,  # Barbarian Barrel
)


def _rarity_and_offset(cid: int) -> tuple[str, int, int]:
    if cid in {26000026, 28000011, 26000048, 26000035}:
        return "legendary", 8, 8
    if cid in {28000004, 27000013, 26000009, 26000015, 28000009, 28000012, 28000007, 28000015}:
        return "epic", 11, 5
    if cid in {26000040, 26000039, 26000095}:
        return "rare", 14, 2
    return "common", 16, 0


def _make_profile_with_badges(
    norm_levels: dict[int, int],
    badges: list[dict[str, Any]],
) -> PlayerProfile:
    cards: list[dict[str, Any]] = []
    for cid, lvl in norm_levels.items():
        rarity, max_lvl, offset = _rarity_and_offset(cid)
        cards.append(
            {
                "id": cid,
                "name": f"Card{cid}",
                "level": max(1, lvl - offset),
                "maxLevel": max_lvl,
                "rarity": rarity,
            }
        )
    return PlayerProfile.model_validate(
        {
            "tag": "#2PP",
            "name": "SkillTester",
            "expLevel": 60,
            "kingTowerLevel": 16,
            "trophies": 9500,
            "bestTrophies": 9500,
            "wins": 500,
            "losses": 500,
            "battleCount": 1000,
            "cards": cards,
            "supportCards": [
                {
                    "id": DEFAULT_TOWER_TROOP_ID,
                    "name": "Tower Princess",
                    "level": 16,
                    "maxLevel": 16,
                    "rarity": "common",
                }
            ],
            "badges": badges,
        }
    )


def test_real_fixture_mastery_badges_parse_cleanly() -> None:
    player = PlayerProfile.model_validate(
        json.loads((_FIXTURES_DIR / "player.json").read_text(encoding="utf-8"))
    )
    assert len(player.badges) >= 120
    mastery = extract_card_mastery_scores(player)
    # All 121 Mastery* badges in the real fixture map cleanly via registry + aliases.
    assert len(mastery) == 121
    assert all(0.0 <= val <= 1.0 for val in mastery.values())
    assert mastery[28000011] > 0.0  # The Log (MasteryLog)
    assert mastery[26000017] == pytest.approx(1.0)  # Wizard (MasteryWizard 10/10)

    ps = profile_playstyle(player, [])
    assert set(ps.skill_vector.keys()) == set(SKILL_DIMENSIONS)
    assert sum(ps.skill_vector.values()) == pytest.approx(1.0)
    labels = top_skill_labels(ps, top_n=3)
    assert len(labels) == 3

    # Empty badges fallback stays neutral 0.50 everywhere.
    no_badges = player.model_copy(update={"badges": []})
    ps_empty = profile_playstyle(no_badges, [])
    assert ps_empty.card_mastery_scores == {}
    assert compute_debiased_mastery(list(_DRILL_CYCLE), ps_empty) == pytest.approx(
        NEUTRAL_MASTERY_PRIOR
    )


def test_zero_propensity_mastery_debiasing() -> None:
    levels = {
        26000000: 16,  # Knight (playable, Mastery 10/10 -> 1.0)
        26000009: 12,  # Golem (under-leveled, Mastery 1/10 -> must get neutral 0.50!)
        27000013: 16,  # Goblin Drill (playable, no badge -> neutral 0.50!)
    }
    badges = [
        {"name": "MasteryKnight", "level": 10, "maxLevel": 10, "progress": 10},
        {"name": "MasteryGolem", "level": 1, "maxLevel": 10, "progress": 1, "target": 2},
    ]
    profile = _make_profile_with_badges(levels, badges)
    ps = profile_playstyle(profile, [])

    assert compute_debiased_mastery([26000000], ps) == pytest.approx(1.0)
    assert compute_debiased_mastery([26000009], ps) == pytest.approx(NEUTRAL_MASTERY_PRIOR)
    assert compute_debiased_mastery([27000013], ps) == pytest.approx(NEUTRAL_MASTERY_PRIOR)
    assert compute_debiased_mastery([26000009], ps) > 0.0


def test_skill_transfer_favors_unseen_drill_cycle_over_golem_beatdown() -> None:
    all_ids = set(_DRILL_CYCLE) | set(_GOLEM_BEATDOWN) | {
        28000004,  # Goblin Barrel
        26000026,  # Princess
        26000041,  # Goblin Gang
        26000040,  # Dart Goblin
        26000030,  # Ice Spirit
        28000011,  # The Log
        27000000,  # Cannon
    }
    levels = {cid: 16 for cid in all_ids}
    # High mastery on Bait/Cycle cards (NONE of the Drill Cycle win-con cards directly!).
    badges = [
        {"name": "MasteryGoblinBarrel", "level": 10, "maxLevel": 10, "progress": 10},
        {"name": "MasteryPrincess", "level": 10, "maxLevel": 10, "progress": 10},
        {"name": "MasteryGoblinGang", "level": 10, "maxLevel": 10, "progress": 10},
        {"name": "MasteryBlowdartGoblin", "level": 10, "maxLevel": 10, "progress": 10},
        {"name": "MasteryIceSpirits", "level": 10, "maxLevel": 10, "progress": 10},
        {"name": "MasteryLog", "level": 10, "maxLevel": 10, "progress": 10},
        {"name": "MasteryCannon", "level": 10, "maxLevel": 10, "progress": 10},
    ]
    profile = _make_profile_with_badges(levels, badges)
    ps = profile_playstyle(profile, [])

    sim_drill = compute_skill_transfer(_DRILL_CYCLE, ps)
    sim_golem = compute_skill_transfer(_GOLEM_BEATDOWN, ps)
    assert sim_drill > sim_golem

    drill_deck = MetaDeck(
        deck_id="drill_cycle",
        name="Drill Cycle",
        card_ids=_DRILL_CYCLE,
        wins=250,
        matches=500,
        archetype=DeckArchetype.CYCLE,
    )
    golem_deck = MetaDeck(
        deck_id="golem_bd",
        name="Golem Beatdown",
        card_ids=_GOLEM_BEATDOWN,
        wins=250,
        matches=500,
        archetype=DeckArchetype.BEATDOWN,
    )

    # personalization_strength == 0.0 -> exact match to omitting the argument.
    b_default = evaluate_deck(
        drill_deck, profile, ps, meta_percentile=0.5, mode=ScoringMode.HIGH_LADDER
    )
    b_zero = evaluate_deck(
        drill_deck,
        profile,
        ps,
        meta_percentile=0.5,
        mode=ScoringMode.HIGH_LADDER,
        personalization_strength=0.0,
    )
    assert b_zero.total_score == b_default.total_score

    # At 0.5 (Skill Transfer) and 1.0 (Comfort), Drill Cycle pulls ahead of Golem Beatdown.
    drill_05 = evaluate_deck(
        drill_deck,
        profile,
        ps,
        meta_percentile=0.5,
        mode=ScoringMode.HIGH_LADDER,
        personalization_strength=0.5,
    )
    golem_05 = evaluate_deck(
        golem_deck,
        profile,
        ps,
        meta_percentile=0.5,
        mode=ScoringMode.HIGH_LADDER,
        personalization_strength=0.5,
    )
    assert drill_05.affinity_score > golem_05.affinity_score
    assert drill_05.total_score > golem_05.total_score

    # Verify OptimizerConfig wires personalization_strength cleanly end-to-end.
    seed_decks = load_seed_meta_decks()
    real_player = PlayerProfile.model_validate(
        json.loads((_FIXTURES_DIR / "player.json").read_text(encoding="utf-8"))
    )
    real_ps = profile_playstyle(real_player, [])
    res_meta = optimize_deck_sets(
        seed_decks,
        real_player,
        real_ps,
        config=OptimizerConfig(mode=ScoringMode.HIGH_LADDER, personalization_strength=0.0),
    )
    res_comfort = optimize_deck_sets(
        seed_decks,
        real_player,
        real_ps,
        config=OptimizerConfig(mode=ScoringMode.HIGH_LADDER, personalization_strength=1.0),
    )
    assert res_meta.status == "OPTIMAL"
    assert res_comfort.status == "OPTIMAL"
    assert (
        res_meta.solutions[0].set_score.total_score
        != pytest.approx(res_comfort.solutions[0].set_score.total_score, abs=1e-4)
    )


def test_mastery_fractional_progress_and_l1_skill_normalization() -> None:
    # Raw task-point progress (500/1000 -> +0.5 level, NOT (500-4)/(1000-4)).
    profile = _make_profile_with_badges(
        {26000010: 16, 26000009: 16},  # Skeletons (cycle=1.5 raw) vs Golem (beatdown=1.25 raw)
        [
            {
                "name": "MasterySkeletons",
                "level": 4,
                "maxLevel": 10,
                "progress": 500,
                "target": 1000,
            },
            {"name": "MasteryGolem", "level": 4, "maxLevel": 10, "progress": 1200, "target": 1000},
        ],
    )
    mastery = extract_card_mastery_scores(profile)
    assert mastery[26000010] == pytest.approx(0.45)  # (4 + 0.5) / 10
    assert mastery[26000009] == pytest.approx(0.50)  # (4 + min(1.0, 1.2)) / 10

    # With equal mastery scores, L1-normalized card vectors must give equal skill weights.
    equal_profile = _make_profile_with_badges(
        {26000010: 16, 26000009: 16},
        [
            {"name": "MasterySkeletons", "level": 8, "maxLevel": 10, "progress": 8},
            {"name": "MasteryGolem", "level": 8, "maxLevel": 10, "progress": 8},
        ],
    )
    ps_eq = profile_playstyle(equal_profile, [])
    assert ps_eq.skill_vector["cycle_micro"] == pytest.approx(ps_eq.skill_vector["heavy_beatdown"])

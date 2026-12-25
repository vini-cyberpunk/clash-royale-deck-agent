"""Offline unit tests for fatal Clash Royale level-breakpoint detection."""

from __future__ import annotations

import math
from typing import Any

import pytest

from cr_agent.domain import (
    BREAKPOINT_DECAY_RATE,
    DeckArchetype,
    analyze_deck_breakpoints,
)
from cr_agent.models import PlayerProfile
from cr_agent.profiler import PlayerPlaystyle
from cr_agent.scoring import (
    DEFAULT_LEVEL_DECAY_LAMBDA,
    DEFAULT_TOWER_TROOP_ID,
    MetaDeck,
    ScoringMode,
    evaluate_deck,
)


def _neutral_playstyle(target_level: float = 16.0) -> PlayerPlaystyle:
    uniform = 1.0 / len(DeckArchetype)
    return PlayerPlaystyle(
        target_level=target_level,
        archetype_affinity={arch: uniform for arch in DeckArchetype},
        mean_elixir=3.2,
        std_elixir=0.6,
        comfort_card_ids=frozenset(),
        is_neutral_fallback=True,
    )


def _make_profile(card_ids: tuple[int, ...], norm_levels: dict[int, int]) -> PlayerProfile:
    def _meta(cid: int) -> tuple[str, int, int]:
        if cid in {28000011, 26000042}:
            return "legendary", 8, 8
        if cid in {26000014, 28000000}:
            return "rare", 14, 2
        if cid in {28000004}:
            return "epic", 11, 5
        return "common", 16, 0

    cards: list[dict[str, Any]] = []
    for cid in card_ids:
        rarity, max_lvl, offset = _meta(cid)
        lvl = norm_levels.get(cid, 16)
        cards.append(
            {
                "id": cid,
                "name": f"Card{cid}",
                "level": lvl - offset,
                "maxLevel": max_lvl,
                "rarity": rarity,
            }
        )
    return PlayerProfile.model_validate(
        {
            "tag": "#2PP",
            "name": "BreakpointTester",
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
        }
    )


def test_fireball_zap_and_spell_threshold_alerts() -> None:
    cards = (
        26000014,  # Musketeer (Fireball victim)
        26000042,  # Electro Wizard (Fireball victim)
        28000004,  # Goblin Barrel (Zap/Snowball victim)
        28000011,  # The Log (offensive spell)
        28000000,  # Fireball (offensive spell)
        28000001,  # Arrows (offensive spell)
        28000008,  # Zap (no -1 alert)
        28000017,  # Giant Snowball (no -1 alert)
    )
    levels = {cid: 15 for cid in cards}
    report = analyze_deck_breakpoints(cards, levels, target_level=16.0)
    assert report.critical_count == 5
    assert report.total_penalty == pytest.approx(5.0)

    by_id = {alert.card_id: alert.summary for alert in report.alerts}
    assert by_id[26000014] == "Musketeer Lv15 dies to Lv16 Fireball"
    assert by_id[26000042] == "Electro Wizard Lv15 dies to Lv16 Fireball"
    assert "Goblin Barrel Lv15 gets one-shot by Lv16 Zap" in by_id[28000004]
    assert "Princess / Dart Goblin / Rascal Girls" in by_id[28000011]
    assert "Ice Wizard / Barbarians" in by_id[28000000]
    assert 28000001 not in by_id  # Lv15 Arrows still kills Lv16 targets cleanly.
    assert 28000008 not in by_id  # -1 Zap still one-shots Bats/Skeletons/Spear Goblins.
    assert 28000017 not in by_id  # -1 Snowball still one-shots Bats/Skeletons/Spear Goblins.

    # Arrows DOES trigger at deficit >= 2 (Lv14 Arrows vs Lv16 target).
    arrows_m2 = analyze_deck_breakpoints((28000001,), {28000001: 14}, target_level=16.0)
    assert arrows_m2.critical_count == 1
    assert "Firecracker / Archers" in arrows_m2.alerts[0].summary

    # Excluded cards must not trigger +1 Zap or +1 Fireball victim alerts.
    excluded = (
        26000019,  # Spear Goblins
        26000023,  # Ice Wizard
        26000007,  # Witch
        26000048,  # Night Witch
        26000083,  # Mother Witch
        26000062,  # Magic Archer
        26000057,  # Flying Machine
        26000052,  # Zappies
    )
    excluded_report = analyze_deck_breakpoints(
        excluded,
        {cid: 15 for cid in excluded},
        target_level=16.0,
    )
    assert excluded_report.alerts == ()
    assert excluded_report.critical_count == 0
    assert excluded_report.total_penalty == 0.0

    # Max-level cards produce zero alerts and zero penalty.
    max_report = analyze_deck_breakpoints(cards, {cid: 16 for cid in cards}, target_level=16.0)
    assert max_report.alerts == ()
    assert max_report.critical_count == 0
    assert max_report.total_penalty == 0.0


def test_breakpoint_decay_and_level_capped_exemption() -> None:
    cards = (
        26000014,  # Musketeer (Fireball victim, r=1.5)
        26000000,  # Knight (r=0.85)
        27000000,  # Cannon (r=0.85)
        26000010,  # Skeletons (r=0.4)
        26000030,  # Ice Spirit (r=0.4)
        28000000,  # Fireball (r=1.6)
        28000011,  # The Log (r=1.6)
        26000001,  # Archers (r=0.85)
    )
    deck = MetaDeck(
        deck_id="bp_test",
        name="BP Test",
        card_ids=cards,
        wins=250,
        matches=500,
    )
    ps = _neutral_playstyle(target_level=16.0)
    max_profile = _make_profile(cards, {})
    under_profile = _make_profile(cards, {26000014: 15, 28000011: 15})

    b_gen = evaluate_deck(
        deck,
        under_profile,
        ps,
        meta_percentile=0.5,
        mode=ScoringMode.GENERAL,
    )
    assert b_gen.breakpoint_report is not None
    assert b_gen.breakpoint_report.critical_count == 2
    assert b_gen.breakpoint_report.total_penalty == pytest.approx(2.0)

    expected_base_l = math.exp(-DEFAULT_LEVEL_DECAY_LAMBDA * b_gen.weighted_deficit)
    expected_decayed_l = expected_base_l * math.exp(-BREAKPOINT_DECAY_RATE * 2.0)
    assert b_gen.level_score == pytest.approx(expected_decayed_l, abs=1e-9)
    assert b_gen.level_score < expected_base_l

    # LEVEL_CAPPED exempts both total_score AND level_score from breakpoint decay.
    b_max = evaluate_deck(
        deck,
        max_profile,
        ps,
        meta_percentile=0.5,
        mode=ScoringMode.LEVEL_CAPPED,
    )
    b_capped = evaluate_deck(
        deck,
        under_profile,
        ps,
        meta_percentile=0.5,
        mode=ScoringMode.LEVEL_CAPPED,
    )
    assert b_capped.total_score == pytest.approx(b_max.total_score)
    assert b_capped.level_score == pytest.approx(expected_base_l, abs=1e-9)

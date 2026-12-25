"""Offline unit tests for data-driven Level-11 Clash Royale breakpoint simulation."""

from __future__ import annotations

import math
from typing import Any

import pytest

from cr_agent.domain import (
    BREAKPOINT_DECAY_RATE,
    DeckArchetype,
    analyze_deck_breakpoints,
    load_card_stats,
    scale_stat,
    spell_kills_troop,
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

# Canonical Clash Royale card IDs used across assertions.
FIREBALL = 28000000
ARROWS = 28000001
GOBLIN_BARREL = 28000004
ZAP = 28000008
THE_LOG = 28000011
SNOWBALL = 28000017

SPEAR_GOBLINS = 26000019
GUARDS = 26000025
MUSKETEER = 26000014
WIZARD = 26000017
ELECTRO_WIZARD = 26000042
ICE_WIZARD = 26000023
THREE_MUSKETEERS = 26000028
FIRECRACKER = 26000064
MINIONS = 26000005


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
        if cid in {THE_LOG, ELECTRO_WIZARD}:
            return "legendary", 8, 8
        if cid in {MUSKETEER, FIREBALL}:
            return "rare", 14, 2
        if cid in {GOBLIN_BARREL}:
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


def test_stats_table_metadata_and_scaling() -> None:
    stats = load_card_stats()
    assert stats.patch_version
    assert stats.base_level == 11
    assert scale_stat(720, 11) == 720
    assert scale_stat(720, 15) == 1054
    assert scale_stat(689, 16) == 1110
    assert scale_stat(266, 15) == 389
    assert scale_stat(261, 16) == 420
    # Ground-only spells never kill flying troops.
    assert not spell_kills_troop(THE_LOG, 16, MINIONS, 11)


def test_spear_goblins_lv13_produce_no_zap_or_snowball_alerts() -> None:
    assert spell_kills_troop(ZAP, 16, SPEAR_GOBLINS, 16)
    assert spell_kills_troop(SNOWBALL, 16, SPEAR_GOBLINS, 16)
    report = analyze_deck_breakpoints((SPEAR_GOBLINS,), {SPEAR_GOBLINS: 13}, target_level=16.0)
    assert report.alerts == ()
    assert report.critical_count == 0
    assert report.total_penalty == 0.0


def test_arrows_lv15_vs_lv13_against_goblin_barrel_and_firecracker() -> None:
    # Lv15 Arrows (179x3) still kills Lv16 Goblin Barrel and Firecracker.
    assert spell_kills_troop(ARROWS, 15, GOBLIN_BARREL, 16)
    assert spell_kills_troop(ARROWS, 15, FIRECRACKER, 16)
    arrows_15 = analyze_deck_breakpoints((ARROWS,), {ARROWS: 15}, target_level=16.0)
    for alert in arrows_15.alerts:
        assert "Goblin Barrel" not in alert.summary
        assert "Firecracker" not in alert.summary

    # Lv15 Firecracker has no defensive alert against Lv16 Arrows either.
    fc_15 = analyze_deck_breakpoints((FIRECRACKER,), {FIRECRACKER: 15}, target_level=16.0)
    assert fc_15.alerts == ()

    # Lv13 Arrows (148x3) fails to kill Lv16 Firecracker (490 HP) and detects the flip.
    assert not spell_kills_troop(ARROWS, 13, FIRECRACKER, 16)
    arrows_13 = analyze_deck_breakpoints((ARROWS,), {ARROWS: 13}, target_level=16.0)
    assert arrows_13.critical_count == 1
    assert "Firecracker" in arrows_13.alerts[0].summary
    assert "490 HP" in arrows_13.alerts[0].summary


def test_fireball_lv15_defensive_flips_and_exclusions() -> None:
    flips = (MUSKETEER, ELECTRO_WIZARD, WIZARD)
    report = analyze_deck_breakpoints(flips, {cid: 15 for cid in flips}, target_level=16.0)
    assert report.critical_count == 3
    by_id = {alert.card_id: alert.summary for alert in report.alerts}
    assert by_id[MUSKETEER] == "Musketeer Lv15 (1054 HP) dies to Lv16 Fireball (1110 dmg)"
    assert by_id[WIZARD] == "Wizard Lv15 (1054 HP) dies to Lv16 Fireball (1110 dmg)"
    assert by_id[ELECTRO_WIZARD] == (
        "Electro Wizard Lv15 (1044 HP) dies to Lv16 Fireball (1110 dmg)"
    )

    # Three Musketeers (906 base) survives Lv16 Fireball; Ice Wizard (688 base) already dies equal.
    no_flip = (THREE_MUSKETEERS, ICE_WIZARD)
    assert not spell_kills_troop(FIREBALL, 16, THREE_MUSKETEERS, 15)
    assert spell_kills_troop(FIREBALL, 16, ICE_WIZARD, 16)
    no_flip_report = analyze_deck_breakpoints(
        no_flip,
        {cid: 15 for cid in no_flip},
        target_level=16.0,
    )
    assert no_flip_report.alerts == ()
    assert no_flip_report.critical_count == 0
    assert no_flip_report.total_penalty == 0.0


def test_goblin_barrel_and_the_log_lv15_flips() -> None:
    report = analyze_deck_breakpoints(
        (GOBLIN_BARREL, THE_LOG),
        {GOBLIN_BARREL: 15, THE_LOG: 15},
        target_level=16.0,
    )
    assert report.critical_count == 2
    by_id = {alert.card_id: alert.summary for alert in report.alerts}
    assert by_id[GOBLIN_BARREL] == "Goblin Barrel Lv15 (296 HP) dies to Lv16 Zap (309 dmg)"
    assert by_id[THE_LOG] == (
        "The Log Lv15 (389 dmg) fails to kill Lv16 Princess / Dart Goblin (420 HP)"
    )


def test_guards_shield_absorption() -> None:
    # Single-wave Fireball breaks the shield without overflowing into base HP.
    assert not spell_kills_troop(FIREBALL, 16, GUARDS, 16)
    # 3-wave Arrows breaks the shield in waves 1-2 and finishes base HP in wave 3.
    assert spell_kills_troop(ARROWS, 16, GUARDS, 16)
    # Lv15 Arrows (179x3) fails to finish Lv16 Guards (387 shield + 130 HP) in 3 waves.
    assert not spell_kills_troop(ARROWS, 15, GUARDS, 16)


def test_breakpoint_decay_and_level_capped_exemption() -> None:
    cards = (
        MUSKETEER,  # r=1.5 (dies to Lv16 Fireball at Lv15)
        26000000,  # Knight (r=0.85)
        27000000,  # Cannon (r=0.85)
        26000010,  # Skeletons (r=0.4)
        26000030,  # Ice Spirit (r=0.4)
        FIREBALL,  # r=1.6
        THE_LOG,  # r=1.6 (fails to kill Lv16 Princess/Dart Goblin at Lv15)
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
    under_profile = _make_profile(cards, {MUSKETEER: 15, THE_LOG: 15})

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

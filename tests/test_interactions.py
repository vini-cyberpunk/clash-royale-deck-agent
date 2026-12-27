"""Offline unit tests for data-driven Level-11 Clash Royale breakpoint simulation."""

from __future__ import annotations

import math
from typing import Any

import pytest

from cr_agent.domain import (
    BREAKPOINT_DECAY_RATE,
    CardStatsTable,
    DeckArchetype,
    SpellBaseStats,
    TowerTroopBaseStats,
    TroopBaseStats,
    analyze_deck_breakpoints,
    load_card_stats,
    resolve_stat,
    scale_stat,
    spell_kills_troop,
    tower_hits_to_kill,
    troop_one_shots_target,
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
TORNADO = 28000012
EARTHQUAKE = 28000014
SNOWBALL = 28000017

TOWER_PRINCESS = 159000000
CANNONEER = 159000001
DAGGER_DUCHESS = 159000002
ROYAL_CHEF = 159000004

SPEAR_GOBLINS = 26000019
GUARDS = 26000025
PRINCESS = 26000026
DART_GOBLIN = 26000040
ICE_SPIRIT = 26000030
FIRE_SPIRIT = 26000031
ELECTRO_SPIRIT = 26000084
ICE_GOLEM = 26000038
BABY_DRAGON = 26000015
VALKYRIE = 26000011
DARK_PRINCE = 26000027
BOMBER = 26000013
WITCH = 26000007
EXECUTIONER = 26000045
BOWLER = 26000034
MAGIC_ARCHER = 26000062
SKELETON_DRAGONS = 26000080
ELECTRO_DRAGON = 26000063
GOBLINS = 26000002
GOBLIN_GANG = 26000041
WALL_BREAKERS = 26000058
SKELETONS = 26000010
BATS = 26000049
MUSKETEER = 26000014
WIZARD = 26000017
ELECTRO_WIZARD = 26000042
ICE_WIZARD = 26000023
THREE_MUSKETEERS = 26000028
FIRECRACKER = 26000064
MINIONS = 26000005


@pytest.fixture
def synthetic_stats() -> CardStatsTable:
    """Fixed Level-11 stats fixture decoupling exact math tests from live patches."""
    return CardStatsTable(
        patch_version="synthetic-test-fixture",
        base_level=11,
        spells={
            FIREBALL: SpellBaseStats(name="Fireball", damage_per_wave=689, waves=1),
            ARROWS: SpellBaseStats(name="Arrows", damage_per_wave=122, waves=3),
            ZAP: SpellBaseStats(name="Zap", damage_per_wave=192, waves=1),
            SNOWBALL: SpellBaseStats(name="Giant Snowball", damage_per_wave=179, waves=1),
            THE_LOG: SpellBaseStats(
                name="The Log", damage_per_wave=266, waves=1, ground_only=True
            ),
            TORNADO: SpellBaseStats(name="Tornado", damage_per_wave=70, waves=2),
            EARTHQUAKE: SpellBaseStats(
                name="Earthquake", damage_per_wave=81, waves=3, ground_only=True
            ),
        },
        tower_troops={
            TOWER_PRINCESS: TowerTroopBaseStats(name="Tower Princess", damage=109),
            CANNONEER: TowerTroopBaseStats(name="Cannoneer", damage=399),
            DAGGER_DUCHESS: TowerTroopBaseStats(name="Dagger Duchess", damage=112),
            ROYAL_CHEF: TowerTroopBaseStats(name="Royal Chef", damage=91),
        },
        troops={
            SKELETONS: TroopBaseStats(
                name="Skeletons", hp=81, shield_hp=0, tower_sensitive=True
            ),
            BATS: TroopBaseStats(
                name="Bats", hp=81, shield_hp=0, flying=True, tower_sensitive=True
            ),
            SPEAR_GOBLINS: TroopBaseStats(name="Spear Goblins", hp=133, shield_hp=0),
            GOBLINS: TroopBaseStats(
                name="Goblins", hp=202, shield_hp=0, tower_sensitive=True
            ),
            GOBLIN_BARREL: TroopBaseStats(
                name="Goblin Barrel", hp=202, shield_hp=0, tower_sensitive=True
            ),
            GOBLIN_GANG: TroopBaseStats(
                name="Goblin Gang", hp=202, shield_hp=0, tower_sensitive=True
            ),
            MINIONS: TroopBaseStats(name="Minions", hp=230, shield_hp=0, flying=True),
            ICE_SPIRIT: TroopBaseStats(
                name="Ice Spirit",
                hp=230,
                shield_hp=0,
                tower_sensitive=True,
                attack_damage=110,
                targets_air=True,
                swarm_clear_attacker=True,
            ),
            FIRE_SPIRIT: TroopBaseStats(
                name="Fire Spirit",
                hp=215,
                shield_hp=0,
                tower_sensitive=True,
                attack_damage=207,
                targets_air=True,
                swarm_clear_attacker=True,
            ),
            ELECTRO_SPIRIT: TroopBaseStats(
                name="Electro Spirit",
                hp=215,
                shield_hp=0,
                tower_sensitive=True,
                attack_damage=99,
                targets_air=True,
                swarm_clear_attacker=True,
            ),
            ICE_GOLEM: TroopBaseStats(
                name="Ice Golem",
                hp=1315,
                shield_hp=0,
                attack_damage=0,
                area_or_nova_damage=92,
                targets_air=True,
                swarm_clear_attacker=True,
            ),
            VALKYRIE: TroopBaseStats(
                name="Valkyrie",
                hp=1907,
                shield_hp=0,
                attack_damage=266,
                targets_air=False,
                swarm_clear_attacker=True,
            ),
            DARK_PRINCE: TroopBaseStats(
                name="Dark Prince",
                hp=1200,
                shield_hp=256,
                attack_damage=266,
                targets_air=False,
                swarm_clear_attacker=True,
            ),
            BOMBER: TroopBaseStats(
                name="Bomber",
                hp=304,
                shield_hp=0,
                attack_damage=212,
                targets_air=False,
                swarm_clear_attacker=True,
            ),
            BOWLER: TroopBaseStats(
                name="Bowler",
                hp=2081,
                shield_hp=0,
                attack_damage=289,
                targets_air=False,
                swarm_clear_attacker=True,
            ),
            PRINCESS: TroopBaseStats(
                name="Princess",
                hp=261,
                shield_hp=0,
                attack_damage=168,
                targets_air=True,
                swarm_clear_attacker=True,
            ),
            DART_GOBLIN: TroopBaseStats(
                name="Dart Goblin",
                hp=261,
                shield_hp=0,
                attack_damage=156,
                targets_air=True,
                swarm_clear_attacker=True,
            ),
            FIRECRACKER: TroopBaseStats(
                name="Firecracker",
                hp=304,
                shield_hp=0,
                attack_damage=64,
                targets_air=True,
                swarm_clear_attacker=True,
            ),
            WALL_BREAKERS: TroopBaseStats(
                name="Wall Breakers", hp=330, shield_hp=0, tower_sensitive=True
            ),
            GUARDS: TroopBaseStats(name="Guards", hp=81, shield_hp=240),
            ICE_WIZARD: TroopBaseStats(name="Ice Wizard", hp=688, shield_hp=0),
            ELECTRO_WIZARD: TroopBaseStats(
                name="Electro Wizard",
                hp=713,
                shield_hp=0,
                attack_damage=115,
                area_or_nova_damage=192,
                targets_air=True,
                swarm_clear_attacker=True,
            ),
            MUSKETEER: TroopBaseStats(name="Musketeer", hp=720, shield_hp=0),
            WIZARD: TroopBaseStats(
                name="Wizard",
                hp=720,
                shield_hp=0,
                attack_damage=281,
                targets_air=True,
                swarm_clear_attacker=True,
            ),
            THREE_MUSKETEERS: TroopBaseStats(name="Three Musketeers", hp=906, shield_hp=0),
        },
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


def test_scale_stat_and_ground_only_rules(synthetic_stats: CardStatsTable) -> None:
    assert scale_stat(720, 11) == 720
    assert scale_stat(720, 15) == 1054
    assert scale_stat(689, 16) == 1110
    assert scale_stat(266, 15) == 389
    assert scale_stat(261, 16) == 420
    # Ground-only spells never kill flying troops.
    assert not spell_kills_troop(THE_LOG, 16, MINIONS, 11, stats=synthetic_stats)
    assert not spell_kills_troop(EARTHQUAKE, 16, BATS, 16, stats=synthetic_stats)
    assert spell_kills_troop(EARTHQUAKE, 16, GOBLINS, 16, stats=synthetic_stats)
    assert spell_kills_troop(TORNADO, 16, MINIONS, 16, stats=synthetic_stats) is False
    assert spell_kills_troop(TORNADO, 16, SKELETONS, 16, stats=synthetic_stats) is True


def test_spear_goblins_lv13_produce_no_zap_or_snowball_alerts(
    synthetic_stats: CardStatsTable,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "cr_agent.domain.interactions.load_card_stats",
        lambda path=None: synthetic_stats,
    )
    assert spell_kills_troop(ZAP, 16, SPEAR_GOBLINS, 16, stats=synthetic_stats)
    assert spell_kills_troop(SNOWBALL, 16, SPEAR_GOBLINS, 16, stats=synthetic_stats)
    report = analyze_deck_breakpoints((SPEAR_GOBLINS,), {SPEAR_GOBLINS: 13}, target_level=16.0)
    assert report.alerts == ()
    assert report.critical_count == 0
    assert report.total_penalty == 0.0


def test_arrows_lv15_vs_lv13_against_goblin_barrel_and_firecracker(
    synthetic_stats: CardStatsTable,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "cr_agent.domain.interactions.load_card_stats",
        lambda path=None: synthetic_stats,
    )
    # Lv15 Arrows (179x3) still kills Lv16 Goblin Barrel and Firecracker.
    assert spell_kills_troop(ARROWS, 15, GOBLIN_BARREL, 16, stats=synthetic_stats)
    assert spell_kills_troop(ARROWS, 15, FIRECRACKER, 16, stats=synthetic_stats)
    arrows_15 = analyze_deck_breakpoints((ARROWS,), {ARROWS: 15}, target_level=16.0)
    for alert in arrows_15.alerts:
        assert "Goblin Barrel" not in alert.summary
        assert "Firecracker" not in alert.summary

    # Lv15 Firecracker has no defensive alert against Lv16 Arrows either.
    fc_15 = analyze_deck_breakpoints((FIRECRACKER,), {FIRECRACKER: 15}, target_level=16.0)
    assert fc_15.alerts == ()

    # Lv13 Arrows (148x3) fails to kill Lv16 Firecracker (490 HP) and detects the flip.
    assert not spell_kills_troop(ARROWS, 13, FIRECRACKER, 16, stats=synthetic_stats)
    arrows_13 = analyze_deck_breakpoints((ARROWS,), {ARROWS: 13}, target_level=16.0)
    assert arrows_13.critical_count == 1
    assert "Firecracker" in arrows_13.alerts[0].summary
    assert "490 HP" in arrows_13.alerts[0].summary


def test_fireball_lv15_defensive_flips_and_exclusions(
    synthetic_stats: CardStatsTable,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "cr_agent.domain.interactions.load_card_stats",
        lambda path=None: synthetic_stats,
    )
    flips = (MUSKETEER, ELECTRO_WIZARD, WIZARD)
    report = analyze_deck_breakpoints(flips, {cid: 15 for cid in flips}, target_level=16.0)
    assert report.critical_count == 4
    summaries = {alert.summary for alert in report.alerts}
    assert summaries == {
        "Musketeer Lv15 (1054 HP) dies to Lv16 Fireball (1110 dmg)",
        "Electro Wizard Lv15 (1044 HP) dies to Lv16 Fireball (1110 dmg)",
        "Wizard Lv15 (1054 HP) dies to Lv16 Fireball (1110 dmg)",
        "Wizard Lv15 (411 dmg) fails to one-shot Lv16 Princess / Dart Goblin (420 HP)",
    }

    no_flip = (THREE_MUSKETEERS, ICE_WIZARD)
    assert not spell_kills_troop(FIREBALL, 16, THREE_MUSKETEERS, 15, stats=synthetic_stats)
    assert spell_kills_troop(FIREBALL, 16, ICE_WIZARD, 16, stats=synthetic_stats)
    no_flip_report = analyze_deck_breakpoints(
        no_flip,
        {cid: 15 for cid in no_flip},
        target_level=16.0,
    )
    assert no_flip_report.alerts == ()
    assert no_flip_report.critical_count == 0
    assert no_flip_report.total_penalty == 0.0


def test_goblin_barrel_and_the_log_lv15_flips(
    synthetic_stats: CardStatsTable,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "cr_agent.domain.interactions.load_card_stats",
        lambda path=None: synthetic_stats,
    )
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


def test_guards_shield_absorption(synthetic_stats: CardStatsTable) -> None:
    # Single-wave Fireball breaks the shield without overflowing into base HP.
    assert not spell_kills_troop(FIREBALL, 16, GUARDS, 16, stats=synthetic_stats)
    # 3-wave Arrows breaks the shield in waves 1-2 and finishes base HP in wave 3.
    assert spell_kills_troop(ARROWS, 16, GUARDS, 16, stats=synthetic_stats)
    # Lv15 Arrows (179x3) fails to finish Lv16 Guards (387 shield + 130 HP) in 3 waves.
    assert not spell_kills_troop(ARROWS, 15, GUARDS, 16, stats=synthetic_stats)


def test_tower_troop_hit_counts_and_flips(
    synthetic_stats: CardStatsTable,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "cr_agent.domain.interactions.load_card_stats",
        lambda path=None: synthetic_stats,
    )
    assert tower_hits_to_kill(999999999, 16, ICE_SPIRIT, 16, stats=synthetic_stats) == 0

    assert tower_hits_to_kill(TOWER_PRINCESS, 16, ICE_SPIRIT, 16, stats=synthetic_stats) == 3
    assert tower_hits_to_kill(TOWER_PRINCESS, 16, ICE_SPIRIT, 15, stats=synthetic_stats) == 2

    spirit_report = analyze_deck_breakpoints((ICE_SPIRIT,), {ICE_SPIRIT: 15}, target_level=16.0)
    assert spirit_report.critical_count == 1
    assert "dies in 2 shots to Lv16 Tower Princess (176 dmg)" in spirit_report.alerts[0].summary
    assert "instead of 3" in spirit_report.alerts[0].summary
    assert "fails to connect!" in spirit_report.alerts[0].summary

    assert tower_hits_to_kill(ROYAL_CHEF, 16, GOBLINS, 16, stats=synthetic_stats) == 3
    assert tower_hits_to_kill(ROYAL_CHEF, 16, GOBLINS, 14, stats=synthetic_stats) == 2
    goblins_14 = analyze_deck_breakpoints((GOBLINS,), {GOBLINS: 14}, target_level=16.0)
    assert any(
        "dies in 2 shots to Lv16 Royal Chef" in a.summary and "instead of 3" in a.summary
        for a in goblins_14.alerts
    )

    assert tower_hits_to_kill(TOWER_PRINCESS, 15, GOBLINS, 16, stats=synthetic_stats) == 3
    assert tower_hits_to_kill(TOWER_PRINCESS, 16, GOBLINS, 16, stats=synthetic_stats) == 2
    tp_report = analyze_deck_breakpoints(
        (TOWER_PRINCESS,),
        {TOWER_PRINCESS: 15},
        target_level=16.0,
    )
    assert tp_report.critical_count == 1
    assert "Tower Princess Lv15 (160 dmg)" in tp_report.alerts[0].summary
    assert "takes 3 shots instead of 2" in tp_report.alerts[0].summary
    assert "Goblin Barrel" in tp_report.alerts[0].summary

    assert tower_hits_to_kill(CANNONEER, 16, WALL_BREAKERS, 16, stats=synthetic_stats) == 1
    cannoneer_report = analyze_deck_breakpoints((CANNONEER,), {CANNONEER: 15}, target_level=16.0)
    assert cannoneer_report.alerts == ()

    # Shield-aware tower hits on Guards: Tower Princess pops shield then kills base HP.
    assert tower_hits_to_kill(TOWER_PRINCESS, 16, GUARDS, 16, stats=synthetic_stats) == 4


def test_live_card_stats_schema_and_core_invariants() -> None:
    stats = load_card_stats()
    assert stats.patch_version
    assert stats.base_level == 11

    expected_spells = {FIREBALL, ARROWS, ZAP, SNOWBALL, THE_LOG, TORNADO, EARTHQUAKE}
    expected_towers = {TOWER_PRINCESS, CANNONEER, DAGGER_DUCHESS, ROYAL_CHEF}
    expected_troops = {
        SKELETONS,
        BATS,
        SPEAR_GOBLINS,
        GOBLINS,
        GOBLIN_BARREL,
        PRINCESS,
        DART_GOBLIN,
        GUARDS,
        MUSKETEER,
        ELECTRO_WIZARD,
        ICE_SPIRIT,
    }
    assert expected_spells <= stats.spells.keys()
    assert expected_towers <= stats.tower_troops.keys()
    assert stats.tower_troops[TOWER_PRINCESS].hit_speed == pytest.approx(0.8)
    assert stats.tower_troops[CANNONEER].hit_speed == pytest.approx(2.4)
    assert stats.tower_troops[DAGGER_DUCHESS].hit_speed == pytest.approx(0.35)
    assert stats.tower_troops[ROYAL_CHEF].hit_speed == pytest.approx(1.0)
    assert all(len(s.damage_by_level) == 6 for s in stats.spells.values())
    assert all(
        11 in tw.damage_by_level and 15 in tw.damage_by_level and len(tw.damage_by_level) >= 5
        for tw in stats.tower_troops.values()
    )
    assert all(len(tr.hp_by_level) == 6 for tr in stats.troops.values())
    assert expected_troops <= stats.troops.keys()
    assert all(s.damage_per_wave > 0 and s.waves >= 1 for s in stats.spells.values())
    assert all(t.damage > 0 for t in stats.tower_troops.values())
    assert all(tr.hp > 0 and tr.shield_hp >= 0 for tr in stats.troops.values())

    # Core live invariants that should hold across balance patches.
    sg_report = analyze_deck_breakpoints((SPEAR_GOBLINS,), {SPEAR_GOBLINS: 13}, target_level=16.0)
    assert not any("Zap" in a.summary or "Snowball" in a.summary for a in sg_report.alerts)

    fb_report = analyze_deck_breakpoints(
        (MUSKETEER, ELECTRO_WIZARD),
        {MUSKETEER: 15, ELECTRO_WIZARD: 15},
        target_level=16.0,
    )
    fb_by_id = {a.card_id: a.summary for a in fb_report.alerts}
    assert "Fireball" in fb_by_id[MUSKETEER]
    assert "Fireball" in fb_by_id[ELECTRO_WIZARD]

    log_report = analyze_deck_breakpoints((THE_LOG,), {THE_LOG: 15}, target_level=16.0)
    assert log_report.critical_count == 1
    assert "Princess" in log_report.alerts[0].summary
    assert "Dart Goblin" in log_report.alerts[0].summary


def test_troop_one_shots_target_and_swarm_flips_synthetic(
    synthetic_stats: CardStatsTable,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "cr_agent.domain.interactions.load_card_stats",
        lambda path=None: synthetic_stats,
    )
    # Missing IDs and shielded targets always return False.
    assert troop_one_shots_target(999999999, 16, SKELETONS, 16, stats=synthetic_stats) is False
    assert troop_one_shots_target(WIZARD, 16, GUARDS, 11, stats=synthetic_stats) is False
    assert troop_one_shots_target(WIZARD, 16, DARK_PRINCE, 11, stats=synthetic_stats) is False

    # Electro Spirit (99 dmg Lv11): Lv13 (120 dmg) fails vs Lv16 Skeletons/Bats (130 HP);
    # Lv14 (132 dmg) one-shots both.
    assert troop_one_shots_target(ELECTRO_SPIRIT, 14, SKELETONS, 16, stats=synthetic_stats)
    assert troop_one_shots_target(ELECTRO_SPIRIT, 14, BATS, 16, stats=synthetic_stats)
    assert not troop_one_shots_target(ELECTRO_SPIRIT, 13, SKELETONS, 16, stats=synthetic_stats)
    assert not troop_one_shots_target(ELECTRO_SPIRIT, 13, BATS, 16, stats=synthetic_stats)

    es_13 = analyze_deck_breakpoints((ELECTRO_SPIRIT,), {ELECTRO_SPIRIT: 13}, target_level=16.0)
    assert any(
        a.summary
        == "Electro Spirit Lv13 (120 dmg) fails to one-shot Lv16 Skeletons / Bats (130 HP)"
        for a in es_13.alerts
    )
    es_14 = analyze_deck_breakpoints((ELECTRO_SPIRIT,), {ELECTRO_SPIRIT: 14}, target_level=16.0)
    assert not any("fails to one-shot" in a.summary for a in es_14.alerts)

    # Ice Golem death nova (92 dmg Lv11): Lv14 (122 dmg) fails vs Lv16 Skeletons/Bats (130 HP);
    # Lv15 (135 dmg) one-shots both.
    assert troop_one_shots_target(ICE_GOLEM, 15, SKELETONS, 16, stats=synthetic_stats)
    assert troop_one_shots_target(ICE_GOLEM, 15, BATS, 16, stats=synthetic_stats)
    assert not troop_one_shots_target(ICE_GOLEM, 14, SKELETONS, 16, stats=synthetic_stats)
    assert not troop_one_shots_target(ICE_GOLEM, 14, BATS, 16, stats=synthetic_stats)

    ig_14 = analyze_deck_breakpoints((ICE_GOLEM,), {ICE_GOLEM: 14}, target_level=16.0)
    assert ig_14.critical_count == 1
    assert ig_14.alerts[0].summary == (
        "Ice Golem Lv14 (122 dmg) fails to one-shot Lv16 Skeletons / Bats (130 HP)"
    )
    ig_15 = analyze_deck_breakpoints((ICE_GOLEM,), {ICE_GOLEM: 15}, target_level=16.0)
    assert ig_15.alerts == ()

    # Electro Wizard spawn zap (192 dmg Lv11): Lv12 (211 dmg) fails vs Lv16 Spear Goblins (214 HP).
    assert troop_one_shots_target(ELECTRO_WIZARD, 13, SPEAR_GOBLINS, 16, stats=synthetic_stats)
    assert not troop_one_shots_target(ELECTRO_WIZARD, 12, SPEAR_GOBLINS, 16, stats=synthetic_stats)
    ewiz_12 = analyze_deck_breakpoints((ELECTRO_WIZARD,), {ELECTRO_WIZARD: 12}, target_level=16.0)
    assert any(
        a.summary == "Electro Wizard Lv12 (211 dmg) fails to one-shot Lv16 Spear Goblins (214 HP)"
        for a in ewiz_12.alerts
    )

    # Ground-only attackers never hit flying Bats/Minions or fire false air alerts.
    for ground_id in (VALKYRIE, BOMBER, DARK_PRINCE, BOWLER):
        assert not troop_one_shots_target(ground_id, 16, BATS, 11, stats=synthetic_stats)
        assert not troop_one_shots_target(ground_id, 16, MINIONS, 11, stats=synthetic_stats)
        report = analyze_deck_breakpoints((ground_id,), {ground_id: 11}, target_level=16.0)
        for alert in report.alerts:
            assert "Bats" not in alert.summary
            assert "Minions" not in alert.summary

    # Ground-only Bomber Lv15 (310 dmg) still catches Lv16 Goblins / Barrel / Gang (325 HP).
    bomber_15 = analyze_deck_breakpoints((BOMBER,), {BOMBER: 15}, target_level=16.0)
    assert bomber_15.critical_count == 1
    assert bomber_15.alerts[0].summary == (
        "Bomber Lv15 (310 dmg) fails to one-shot Lv16 Goblins / Goblin Barrel / Goblin Gang "
        "(325 HP)"
    )


def test_live_swarm_clear_stats_schema_and_invariants() -> None:
    stats = load_card_stats()
    expected_attackers = {
        ELECTRO_SPIRIT,
        ICE_SPIRIT,
        FIRE_SPIRIT,
        ICE_GOLEM,
        ELECTRO_WIZARD,
        BABY_DRAGON,
        VALKYRIE,
        DARK_PRINCE,
        BOMBER,
        PRINCESS,
        DART_GOBLIN,
        FIRECRACKER,
        WIZARD,
        WITCH,
        EXECUTIONER,
        BOWLER,
        MAGIC_ARCHER,
        SKELETON_DRAGONS,
        ELECTRO_DRAGON,
    }
    ground_only_attackers = {VALKYRIE, BOMBER, DARK_PRINCE, BOWLER}
    flying_attackers = {BABY_DRAGON, SKELETON_DRAGONS, ELECTRO_DRAGON}

    assert expected_attackers <= stats.troops.keys()
    for cid in expected_attackers:
        tr = stats.troops[cid]
        assert tr.swarm_clear_attacker is True
        assert max(tr.attack_damage, tr.area_or_nova_damage) > 0
        assert tr.targets_air is (cid not in ground_only_attackers)
        assert tr.flying is (cid in flying_attackers)

    assert stats.troops[ICE_GOLEM].area_or_nova_damage > 0
    assert stats.troops[ELECTRO_WIZARD].area_or_nova_damage > 0
    assert stats.troops[DARK_PRINCE].shield_hp > 0

    # Live breakpoint checks for Electro Spirit, Ice Golem death nova, and ground-only filtering.
    es_report = analyze_deck_breakpoints((ELECTRO_SPIRIT,), {ELECTRO_SPIRIT: 13}, target_level=16.0)
    assert any(
        "fails to one-shot" in a.summary and "Skeletons" in a.summary and "Bats" in a.summary
        for a in es_report.alerts
    )

    ig_report = analyze_deck_breakpoints((ICE_GOLEM,), {ICE_GOLEM: 14}, target_level=16.0)
    assert any(
        "fails to one-shot" in a.summary and "Skeletons" in a.summary and "Bats" in a.summary
        for a in ig_report.alerts
    )

    for ground_id in ground_only_attackers:
        assert not troop_one_shots_target(ground_id, 16, BATS, 11, stats=stats)
        assert not troop_one_shots_target(ground_id, 16, MINIONS, 11, stats=stats)
        g_report = analyze_deck_breakpoints((ground_id,), {ground_id: 11}, target_level=16.0)
        assert all(
            "Bats" not in a.summary and "Minions" not in a.summary for a in g_report.alerts
        )


def test_breakpoint_decay_and_level_capped_exemption() -> None:
    cards = (
        MUSKETEER,  # r=1.5 (dies to Lv16 Fireball at Lv15)
        26000000,  # Knight (r=0.85)
        27000000,  # Cannon (r=0.85)
        SKELETONS,  # r=0.4
        ICE_SPIRIT,  # r=0.4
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
    # Musketeer defensive Fireball flip (1.0) + The Log small-spell miss (1.6) = 2.6.
    assert b_gen.breakpoint_report.total_penalty == pytest.approx(2.6)

    expected_base_l = math.exp(-DEFAULT_LEVEL_DECAY_LAMBDA * b_gen.weighted_deficit)
    # The Log Lv15 missing Lv16 Princess/Dart Goblin triggers extra exp(-0.16) fatal-miss decay.
    expected_decayed_l = expected_base_l * math.exp(-BREAKPOINT_DECAY_RATE * 2.6) * math.exp(-0.16)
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


def test_resolve_stat_exact_override_and_fallback() -> None:
    exact_map = {11: 268, 12: 294, 13: 322, 14: 354, 15: 390, 16: 428}
    # Level 16 uses exact 428 instead of 1.1^5 rounded 432.
    assert scale_stat(268, 16) == 432
    assert resolve_stat(268, 16, exact_map) == 428
    assert resolve_stat(268, 12, exact_map) == 294
    # Fallback to scale_stat for levels outside 11..16 or missing entries.
    assert resolve_stat(268, 10, exact_map) == scale_stat(268, 10)
    assert resolve_stat(268, 15, {11: 268}) == scale_stat(268, 15)
    assert resolve_stat(268, 16, None) == scale_stat(268, 16)

    # Exact values flip interactions where 1.1^n rounding would disagree.
    exact_stats = CardStatsTable(
        patch_version="exact-override-fixture",
        base_level=11,
        spells={
            ZAP: SpellBaseStats(
                name="Zap",
                damage_per_wave=192,
                damage_by_level={11: 192, 16: 300},  # below scaled 309
            ),
        },
        tower_troops={
            TOWER_PRINCESS: TowerTroopBaseStats(
                name="Tower Princess",
                damage=109,
                hit_speed=0.8,
                damage_by_level={11: 109, 16: 170},
            ),
        },
        troops={
            GOBLINS: TroopBaseStats(
                name="Goblins",
                hp=202,
                hp_by_level={11: 202, 16: 301},  # Zap 300 fails vs exact 301
                tower_sensitive=True,
            ),
        },
    )
    assert not spell_kills_troop(ZAP, 16, GOBLINS, 16, stats=exact_stats)
    # Tower Princess exact 170 vs exact 301 Goblins -> 2 shots.
    assert tower_hits_to_kill(TOWER_PRINCESS, 16, GOBLINS, 16, stats=exact_stats) == 2


def test_burst_tower_hit_speed_suppresses_spirit_alerts_without_hardcoded_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom_burst_id = 159009999
    physics_stats = CardStatsTable(
        patch_version="physics-burst-fixture",
        base_level=11,
        spells={},
        tower_troops={
            # Non-Duchess ID with burst hit_speed <= 0.5s MUST suppress Spirit alerts.
            custom_burst_id: TowerTroopBaseStats(
                name="Burst Tower",
                damage=109,
                hit_speed=0.35,
            ),
            # Even Dagger Duchess's old ID with slow hit_speed > 0.5 is NOT suppressed.
            DAGGER_DUCHESS: TowerTroopBaseStats(
                name="Slow Duchess",
                damage=109,
                hit_speed=0.8,
            ),
        },
        troops={
            # hp=220 -> Lv16=354 (>2*176 -> 3 shots), Lv15=322 (<=2*176 -> 2 shots): Spirit flip.
            ICE_SPIRIT: TroopBaseStats(
                name="Ice Spirit",
                hp=220,
                tower_sensitive=True,
            ),
            # hp=215 -> Lv16=346 (<=2*176 -> 2 shots, >2*160 -> 3 shots): Tower flip.
            FIRE_SPIRIT: TroopBaseStats(
                name="Fire Spirit",
                hp=215,
                tower_sensitive=True,
            ),
        },
    )
    monkeypatch.setattr(
        "cr_agent.domain.interactions.load_card_stats",
        lambda path=None: physics_stats,
    )

    spirit_report = analyze_deck_breakpoints((ICE_SPIRIT,), {ICE_SPIRIT: 15}, target_level=16.0)
    assert all("Burst Tower" not in a.summary for a in spirit_report.alerts)
    assert any("Slow Duchess" in a.summary for a in spirit_report.alerts)

    # Burst tower perspective also skips Spirits; slow tower perspective reports them.
    burst_report = analyze_deck_breakpoints(
        (custom_burst_id,), {custom_burst_id: 15}, target_level=16.0
    )
    assert burst_report.alerts == ()
    slow_report = analyze_deck_breakpoints(
        (DAGGER_DUCHESS,), {DAGGER_DUCHESS: 15}, target_level=16.0
    )
    assert any("Fire Spirit" in a.summary for a in slow_report.alerts)


def test_new_meta_card_stats_and_severity_ordering() -> None:
    stats = load_card_stats()
    # Newly added high-frequency meta cards are present with exact Lv11-16 maps.
    for spell_id in (28000002, 28000023):  # Rage, Void
        assert spell_id in stats.spells
        assert len(stats.spells[spell_id].damage_by_level) == 6
    for troop_id in (26000012, 26000050, 26000055, 26000072, 26000106):
        assert troop_id in stats.troops
        assert len(stats.troops[troop_id].hp_by_level) == 6
    assert stats.troops[26000050].targets_air is False  # Royal Ghost ground-only
    assert stats.troops[26000055].area_or_nova_damage == 430  # Mega Knight spawn dmg

    # Severity ordering: small-spell miss (1.6) > tower flip (1.5) > connect (1.4)
    # > defensive die (1.0) > swarm 1-shot miss (0.7).
    log_rep = analyze_deck_breakpoints((THE_LOG,), {THE_LOG: 15}, target_level=16.0)
    tp_rep = analyze_deck_breakpoints((TOWER_PRINCESS,), {TOWER_PRINCESS: 15}, target_level=16.0)
    wb_rep = analyze_deck_breakpoints((WALL_BREAKERS,), {WALL_BREAKERS: 14}, target_level=16.0)
    musk_rep = analyze_deck_breakpoints((MUSKETEER,), {MUSKETEER: 15}, target_level=16.0)
    ig_rep = analyze_deck_breakpoints((ICE_GOLEM,), {ICE_GOLEM: 14}, target_level=16.0)
    assert log_rep.alerts[0].penalty == pytest.approx(1.6)
    assert tp_rep.alerts[0].penalty == pytest.approx(1.5)
    assert wb_rep.alerts[0].penalty == pytest.approx(1.5 * 1.4)  # deficit=2 -> base 1.5
    assert musk_rep.alerts[0].penalty == pytest.approx(1.0)
    assert ig_rep.alerts[0].penalty == pytest.approx(1.5 * 0.7)  # deficit=2 -> base 1.5


def test_dagger_duchess_spirit_suppression_heal_spirit_and_wall_breakers() -> None:
    stats = load_card_stats()
    fire_spirit = 26000031
    electro_spirit = 26000084
    heal_spirit = 28000016

    # Heal Spirit must not carry tower_sensitive in live stats.
    assert stats.troops[heal_spirit].tower_sensitive is False

    # Zero Dagger Duchess alerts on Fire Spirit / Ice Spirit / Electro Spirit Lv14.
    for spirit_id in (ICE_SPIRIT, fire_spirit, electro_spirit):
        report = analyze_deck_breakpoints((spirit_id,), {spirit_id: 14}, target_level=16.0)
        assert not any("Dagger Duchess" in a.summary for a in report.alerts)
    fire_spirit_report = analyze_deck_breakpoints(
        (fire_spirit,),
        {fire_spirit: 14},
        target_level=16.0,
    )
    assert not any(
        "Dagger Duchess" in a.summary or "fails to connect" in a.summary
        for a in fire_spirit_report.alerts
    )
    assert all(
        "Zap" in a.summary or "Giant Snowball" in a.summary or "fails to one-shot" in a.summary
        for a in fire_spirit_report.alerts
    )

    # Zero tower alerts on Heal Spirit.
    heal_report = analyze_deck_breakpoints((heal_spirit,), {heal_spirit: 14}, target_level=16.0)
    assert not any(
        "Tower" in a.summary or "Dagger Duchess" in a.summary
        for a in heal_report.alerts
    )
    assert not any("fails to connect" in a.summary for a in heal_report.alerts)

    # Under-leveled Dagger Duchess must not emit Spirit alerts either.
    dd_report = analyze_deck_breakpoints((DAGGER_DUCHESS,), {DAGGER_DUCHESS: 15}, target_level=16.0)
    assert not any("Spirit" in a.summary for a in dd_report.alerts)

    # Wall Breakers Lv15 triggers verified 4 -> 3 connection flip vs Tower Princess / Royal Chef.
    wb_report = analyze_deck_breakpoints((WALL_BREAKERS,), {WALL_BREAKERS: 15}, target_level=16.0)
    assert wb_report.critical_count == 1
    wb_summary = wb_report.alerts[0].summary
    assert "dies in 3 shots to Lv16" in wb_summary
    assert "Tower Princess" in wb_summary
    assert "Royal Chef" in wb_summary
    assert "instead of 4" in wb_summary
    assert wb_summary.endswith(" — fails to connect!")


def test_evaluate_deck_includes_underleveled_tower_troop_breakpoints() -> None:
    cards = (
        MUSKETEER,
        26000000,  # Knight
        27000000,  # Cannon
        SKELETONS,
        ICE_SPIRIT,
        FIREBALL,
        THE_LOG,
        26000001,  # Archers
    )
    deck = MetaDeck(
        deck_id="tt_bp_test",
        name="Tower BP Test",
        card_ids=cards,
        tower_troop_id=TOWER_PRINCESS,
        wins=250,
        matches=500,
    )
    profile = _make_profile(cards, {})
    low_tower_profile = profile.model_copy(
        update={
            "support_cards": [
                profile.support_cards[0].model_copy(update={"level": 15}),
            ]
        }
    )
    breakdown = evaluate_deck(
        deck,
        low_tower_profile,
        _neutral_playstyle(target_level=16.0),
        meta_percentile=0.5,
        mode=ScoringMode.GENERAL,
    )
    assert breakdown.breakpoint_report is not None
    assert any(a.card_id == TOWER_PRINCESS for a in breakdown.breakpoint_report.alerts)
    assert any(
        "Tower Princess Lv15" in a.summary and "Goblin Barrel" in a.summary
        for a in breakdown.breakpoint_report.alerts
    )


def test_royal_delivery_exact_stats_and_breakpoints() -> None:
    royal_delivery = 28000018
    stats = load_card_stats()
    rd = stats.spells[royal_delivery]
    assert rd.damage_per_wave == 437
    assert rd.damage_by_level == {
        11: 437,
        12: 481,
        13: 529,
        14: 582,
        15: 640,
        16: 704,
    }
    assert rd.ground_only is False
    assert not spell_kills_troop(royal_delivery, 11, 26000001, 16, stats=stats)  # vs Lv16 Archers
    report = analyze_deck_breakpoints((royal_delivery,), {royal_delivery: 11}, target_level=16.0)
    assert report.critical_count >= 1
    assert any("Royal Delivery Lv11" in a.summary for a in report.alerts)


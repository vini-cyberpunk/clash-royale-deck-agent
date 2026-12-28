"""Offline unit tests for domain synergy motifs, anti-synergies, and 7-check audit."""

from __future__ import annotations

import pytest

from cr_agent.domain import (
    ESSENTIAL_DECK_CHECKS,
    DeckArchetype,
    analyze_deck_synergy,
    compute_brick_probability,
    compute_tower_troop_synergy,
)
from cr_agent.models import PlayerProfile
from cr_agent.profiler import PlayerPlaystyle
from cr_agent.scoring import DEFAULT_TOWER_TROOP_ID, MetaDeck, ScoringMode, evaluate_deck


def test_tornado_splash_and_graveyard_motifs_and_7_check_audit() -> None:
    # Splashyard-style: Graveyard, Baby Dragon, Ice Wizard, Knight, Tombstone,
    # Barbarian Barrel, Poison, Tornado
    cards = (
        28000010,  # Graveyard (WC)
        26000015,  # Baby Dragon (AD, Splash)
        26000023,  # Ice Wizard (AD, Splash)
        26000000,  # Knight (Tank)
        27000009,  # Tombstone (Building)
        28000015,  # Barbarian Barrel (Small Spell)
        28000009,  # Poison (Big Spell)
        28000012,  # Tornado (Small Spell)
    )
    report = analyze_deck_synergy(cards, DeckArchetype.GRAVEYARD)
    assert "Tornado + Splash" in report.motifs
    assert "Graveyard + Tank + Spell" in report.motifs
    assert report.anti_synergies == ()
    assert "tank_killer" in report.checks_missing
    assert len(report.checks_passed) == 6
    assert set(report.checks_passed) | set(report.checks_missing) == set(ESSENTIAL_DECK_CHECKS)
    assert 0.0 <= report.domain_synergy_score <= 1.0


def test_spell_bait_density_air_beatdown_and_chip_motifs() -> None:
    # Classic Log Bait: Goblin Barrel, Princess, Goblin Gang, Ice Spirit,
    # Knight, Inferno Tower, The Log, Rocket -> 7/7 checks + Spell-Bait Density.
    bait_cards = (
        28000004,  # Goblin Barrel
        26000026,  # Princess
        26000041,  # Goblin Gang
        26000030,  # Ice Spirit
        26000000,  # Knight
        27000003,  # Inferno Tower
        28000011,  # The Log
        28000003,  # Rocket
    )
    bait = analyze_deck_synergy(bait_cards, DeckArchetype.BAIT)
    assert "Spell-Bait Density" in bait.motifs
    assert len(bait.checks_passed) == 7
    assert bait.checks_missing == ()
    assert bait.domain_synergy_score == pytest.approx(0.85)

    # Lavaloon + Zap: Air Beatdown Core + Tank + Reset/Anti-Inferno.
    lava_cards = (
        26000029,  # Lava Hound
        26000006,  # Balloon
        26000080,  # Skeleton Dragons
        26000039,  # Mega Minion
        26000008,  # Barbarians
        27000009,  # Tombstone
        28000008,  # Zap
        28000000,  # Fireball
    )
    lava = analyze_deck_synergy(lava_cards, DeckArchetype.BEATDOWN)
    assert "Air Beatdown Core" in lava.motifs
    assert "Tank + Reset/Anti-Inferno" in lava.motifs
    assert lava.anti_synergies == ()

    # Miner + Poison + Wall Breakers.
    chip_cards = (
        26000032,  # Miner
        26000058,  # Wall Breakers
        28000009,  # Poison
        28000011,  # The Log
        26000000,  # Knight
        26000014,  # Musketeer
        27000004,  # Bomb Tower
        26000010,  # Skeletons
    )
    chip = analyze_deck_synergy(chip_cards, DeckArchetype.CYCLE)
    assert "Miner/Drill + Chip Spell" in chip.motifs


def test_anti_synergy_conflicts_missing_reset_and_cycle_bloat() -> None:
    # Conflicting win-cons (Golem + X-Bow) + beatdown tank with no reset + cycle bloat.
    bad_cards = (
        26000009,  # Golem (8)
        27000008,  # X-Bow (6)
        26000029,  # Lava Hound (7)
        26000021,  # Hog Rider (4)
        26000004,  # P.E.K.K.A (7)
        26000055,  # Mega Knight (7)
        28000003,  # Rocket (6)
        28000000,  # Fireball (4)
    )
    report = analyze_deck_synergy(bad_cards, DeckArchetype.SIEGE, is_substituted=True)
    assert any("Conflicting win conditions" in s for s in report.anti_synergies)
    assert any("lacks reset" in s for s in report.anti_synergies)
    assert any("4-card cycle bloat" in s for s in report.anti_synergies)
    assert report.four_card_cycle_cost > 9.0
    assert report.domain_synergy_score < 0.25


def test_evaluator_blending_and_anti_bullshit_zero_gate() -> None:
    cards = (
        28000004,  # Goblin Barrel
        26000026,  # Princess
        26000041,  # Goblin Gang
        26000030,  # Ice Spirit
        26000000,  # Knight
        27000003,  # Inferno Tower
        28000011,  # The Log
        28000003,  # Rocket
    )
    rarities = {
        28000004: ("epic", 11, 5),
        26000026: ("legendary", 8, 8),
        28000011: ("legendary", 8, 8),
        28000003: ("rare", 14, 2),
        27000003: ("rare", 14, 2),
    }
    profile = PlayerProfile.model_validate(
        {
            "tag": "#2PP",
            "name": "SynTester",
            "expLevel": 60,
            "kingTowerLevel": 16,
            "trophies": 9500,
            "bestTrophies": 9500,
            "wins": 500,
            "losses": 500,
            "battleCount": 1000,
            "cards": [
                {
                    "id": cid,
                    "name": f"Card{cid}",
                    "level": 16 - rarities.get(cid, ("common", 16, 0))[2],
                    "maxLevel": rarities.get(cid, ("common", 16, 0))[1],
                    "rarity": rarities.get(cid, ("common", 16, 0))[0],
                }
                for cid in cards
            ],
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
    ps = PlayerPlaystyle(
        target_level=16.0,
        archetype_affinity={arch: 1.0 / len(DeckArchetype) for arch in DeckArchetype},
        mean_elixir=3.3,
        std_elixir=0.6,
        comfort_card_ids=frozenset(),
        is_neutral_fallback=True,
    )
    deck = MetaDeck(deck_id="log_bait", name="Log Bait", card_ids=cards, wins=300, matches=500)
    domain_score = analyze_deck_synergy(cards, deck.resolved_archetype).domain_synergy_score

    # Default scorer: 50% base + 50% domain synergy.
    b_default = evaluate_deck(deck, profile, ps, meta_percentile=0.5, mode=ScoringMode.GENERAL)
    assert b_default.synergy_score == pytest.approx(0.50 * 1.0 + 0.50 * domain_score, abs=1e-4)

    class _MlScorer:
        def __init__(self, val: float) -> None:
            self._val = val

        def score(self, _deck: MetaDeck) -> float:
            return self._val

    # ML scorer >= 0.05: 75% ML + 25% domain synergy.
    b_ml = evaluate_deck(
        deck,
        profile,
        ps,
        meta_percentile=0.5,
        mode=ScoringMode.GENERAL,
        synergy_scorer=_MlScorer(0.60),
    )
    assert b_ml.synergy_score == pytest.approx(0.75 * 0.60 + 0.25 * domain_score, abs=1e-4)

    # Anti-Bullshit zero-gate: ML score < 0.05 stays gated near 0.0!
    b_zero = evaluate_deck(
        deck,
        profile,
        ps,
        meta_percentile=0.5,
        mode=ScoringMode.GENERAL,
        synergy_scorer=_MlScorer(0.01),
    )
    assert b_zero.synergy_score == pytest.approx(0.01)


def test_compute_tower_troop_synergy_archetype_profiles() -> None:
    tower_princess = 159000000
    cannoneer = 159000001
    dagger_duchess = 159000002
    royal_chef = 159000004

    heavy_beatdown = (
        26000009,  # Golem (8)
        26000048,  # Night Witch (4)
        26000015,  # Baby Dragon (4, Splash)
        26000063,  # Electro Dragon (5, Splash)
        26000035,  # Lumberjack (4, TK)
        28000012,  # Tornado (3, Small Spell)
        28000007,  # Lightning (6)
        28000015,  # Barbarian Barrel (2, Small Spell)
    )
    low_splash_slow = (
        26000003,  # Giant (5)
        26000014,  # Musketeer (4)
        26000001,  # Archers (3)
        26000000,  # Knight (3)
        26000046,  # Bandit (3)
        26000057,  # Flying Machine (4)
        26000039,  # Mega Minion (3)
        28000007,  # Lightning (6)
    )
    fragile_cycle = (
        26000021,  # Hog Rider
        26000014,  # Musketeer
        27000000,  # Cannon
        26000038,  # Ice Golem
        26000030,  # Ice Spirit
        26000010,  # Skeletons
        28000000,  # Fireball
        28000011,  # The Log
    )

    # Tower Princess universal baseline.
    assert compute_tower_troop_synergy(tower_princess, fragile_cycle, DeckArchetype.CYCLE) == 1.00
    assert (
        compute_tower_troop_synergy(tower_princess, heavy_beatdown, DeckArchetype.BEATDOWN)
        == 0.95
    )

    # Cannoneer prefers >= 2 splash / small-spell cards.
    c_high = compute_tower_troop_synergy(cannoneer, heavy_beatdown, DeckArchetype.BEATDOWN)
    c_low = compute_tower_troop_synergy(cannoneer, low_splash_slow, DeckArchetype.HYBRID)
    assert c_high == 1.00
    assert c_low == 0.75
    assert c_high > c_low

    # Dagger Duchess prefers fast/pressure decks or decks with a building/tank killer.
    d_fast = compute_tower_troop_synergy(dagger_duchess, fragile_cycle, DeckArchetype.CYCLE)
    d_slow_no_def = compute_tower_troop_synergy(
        dagger_duchess, low_splash_slow, DeckArchetype.HYBRID
    )
    assert d_fast == 0.98
    assert d_slow_no_def == 0.78
    assert d_fast > d_slow_no_def

    # Royal Chef peaks on heavy beatdown/bridge spam and drops on fragile cycle/bait decks.
    r_heavy = compute_tower_troop_synergy(royal_chef, heavy_beatdown, DeckArchetype.BEATDOWN)
    r_cycle = compute_tower_troop_synergy(royal_chef, fragile_cycle, DeckArchetype.CYCLE)
    r_bait = compute_tower_troop_synergy(royal_chef, fragile_cycle, DeckArchetype.BAIT)
    assert r_heavy == 1.00
    assert r_cycle == 0.75
    assert r_bait == 0.75
    assert r_heavy > r_cycle


def test_starting_hand_brick_probability_anti_synergy_and_penalty() -> None:
    # 6 cards >= 4 elixir (15/70 = 21.4% >= 15%): triggers brick warning & -0.12 penalty.
    six_heavy = (
        26000009,  # Golem (8)
        26000048,  # Night Witch (4)
        26000015,  # Baby Dragon (4)
        26000063,  # Electro Dragon (5)
        26000035,  # Lumberjack (4)
        28000007,  # Lightning (6)
        28000008,  # Zap (2)
        28000015,  # Barbarian Barrel (2)
    )
    assert compute_brick_probability(six_heavy) == pytest.approx(15.0 / 70.0)
    heavy_report = analyze_deck_synergy(six_heavy, DeckArchetype.BEATDOWN)
    assert heavy_report.brick_probability == pytest.approx(15.0 / 70.0, abs=1e-4)
    assert "High starting-hand brick risk (21% all 4+ elixir hands)" in (
        heavy_report.anti_synergies
    )
    # 7/7 checks passed, 1 motif (+0.10), -0.12 brick penalty.
    expected_heavy = max(0.0, min(1.0, 0.75 * 1.0 + 0.10 - 0.12))
    assert heavy_report.domain_synergy_score == pytest.approx(expected_heavy, abs=1e-4)

    # 5 cards >= 4 elixir (5/70 = 7.1% < 15%): no brick warning.
    five_heavy = (
        26000029,  # Lava Hound (7)
        26000006,  # Balloon (5)
        26000080,  # Skeleton Dragons (4)
        26000039,  # Mega Minion (3)
        26000008,  # Barbarians (5)
        27000009,  # Tombstone (3)
        28000008,  # Zap (2)
        28000000,  # Fireball (4)
    )
    assert compute_brick_probability(five_heavy) == pytest.approx(5.0 / 70.0)
    safe_report = analyze_deck_synergy(five_heavy, DeckArchetype.BEATDOWN)
    assert all("brick risk" not in s for s in safe_report.anti_synergies)


def test_structural_sanity_penalties_apply_to_unsubstituted_decks() -> None:
    # 0 spells, 0 win conditions, <=1 air defense (unsubstituted!).
    broken_no_spell_no_wc = (
        26000000,  # Knight
        26000011,  # Valkyrie
        26000010,  # Skeletons
        26000030,  # Ice Spirit
        26000038,  # Ice Golem
        27000000,  # Cannon
        26000014,  # Musketeer (only 1 AD!)
        26000046,  # Bandit
    )
    rep = analyze_deck_synergy(broken_no_spell_no_wc, DeckArchetype.HYBRID, is_substituted=False)
    assert "Deck lacks a win condition" in rep.anti_synergies
    assert "Deck has no spells" in rep.anti_synergies
    assert "Deck has weak air defense (<= 1 air-targeting card)" in rep.anti_synergies
    assert rep.domain_synergy_score == 0.0

    # Big spell only (Rocket) with no small spell -> -0.08 penalty & warning (NOT -0.25!).
    no_small_spell_bait = (
        26000011,  # Valkyrie
        26000026,  # Princess (AD)
        26000030,  # Ice Spirit
        26000040,  # Dart Goblin (AD)
        26000041,  # Goblin Gang (AD, TK)
        27000000,  # Cannon (Building)
        28000003,  # Rocket (Big Spell)
        28000004,  # Goblin Barrel (WC)
    )
    bait_rep = analyze_deck_synergy(no_small_spell_bait, DeckArchetype.BAIT, is_substituted=False)
    assert "Deck lacks a small spell" in bait_rep.anti_synergies
    assert "Deck has no spells" not in bait_rep.anti_synergies
    # 6/7 checks passed, 1 motif (+0.10), -0.08 missing small spell.
    expected = 0.75 * (6.0 / 7.0) + 0.10 - 0.08
    assert bait_rep.domain_synergy_score == pytest.approx(expected, abs=1e-4)


def test_heavy_weak_bait_defense_and_missing_core_defense_penalties() -> None:
    # Heavy 4.00 elixir deck with NO tank killer, NO reset/building, and only 1 cheap bait answer.
    fragile_heavy_bs = (
        26000051,  # Ram Rider (5)
        26000055,  # Mega Knight (7)
        26000093,  # Little Prince (3, AD)
        26000095,  # Goblin Demolisher (4, Splash)
        26000017,  # Wizard (5, AD, Splash)
        28000016,  # Heal Spirit (1)
        28000017,  # Giant Snowball (2, Small Spell - only cheap bait answer)
        28000023,  # Void (5, Big Spell)
    )
    rep = analyze_deck_synergy(fragile_heavy_bs, DeckArchetype.BRIDGE_SPAM)
    assert any("tank killer, reset, or defensive building" in s for s in rep.anti_synergies)
    assert any("Heavy elixir curve" in s for s in rep.anti_synergies)
    assert rep.domain_synergy_score < 0.40

    # Ronin counts as an effective tank killer in the synergy audit (not falsely flagged).
    ronin_deck = (
        26000051,  # Ram Rider (5)
        26000055,  # Mega Knight (7)
        26000093,  # Little Prince (3, AD)
        26000095,  # Goblin Demolisher (4, Splash)
        26000106,  # Ronin (5, parry tank-killer)
        28000016,  # Heal Spirit (1)
        28000017,  # Giant Snowball (2)
        28000023,  # Void (5)
    )
    ronin_rep = analyze_deck_synergy(ronin_deck, DeckArchetype.BRIDGE_SPAM)
    assert "tank_killer" in ronin_rep.checks_passed
    assert all(
        "tank killer, reset, or defensive building" not in s for s in ronin_rep.anti_synergies
    )
    assert any(
        "Heavy deck lacks reset or defensive building" in s for s in ronin_rep.anti_synergies
    )


def test_clone_only_does_not_satisfy_spell_checks_and_ronin_duchess_synergy() -> None:
    from cr_agent.domain.synergy import compute_tower_troop_synergy

    clone_only = (
        26000003,  # Giant (5)
        26000014,  # Musketeer (4)
        26000015,  # Baby Dragon (4)
        26000018,  # Mini P.E.K.K.A (4)
        26000011,  # Valkyrie (4)
        26000010,  # Skeletons (1)
        26000001,  # Archers (3)
        28000013,  # Clone (3) - zero-damage utility spell
    )
    rep = analyze_deck_synergy(clone_only, DeckArchetype.BEATDOWN)
    assert "small_spell" in rep.checks_missing
    assert "Deck has no spells" in rep.anti_synergies

    # Ronin grants tank-killer synergy for Dagger Duchess on a heavy non-TK deck.
    ronin_heavy = (
        26000051,  # Ram Rider (5)
        26000055,  # Mega Knight (7)
        26000093,  # Little Prince (3)
        26000095,  # Goblin Demolisher (4)
        26000106,  # Ronin (5)
        28000016,  # Heal Spirit (1)
        28000017,  # Giant Snowball (2)
        28000023,  # Void (5)
    )
    assert compute_tower_troop_synergy(159000002, ronin_heavy, DeckArchetype.BRIDGE_SPAM) == 0.98

    # Elixir overrides propagate into 4-card cycle cost and brick probability.
    override_rep = analyze_deck_synergy(
        ronin_heavy,
        DeckArchetype.BRIDGE_SPAM,
        elixir_overrides={28000016: 5, 28000017: 5, 26000093: 5},
    )
    assert override_rep.brick_probability == pytest.approx(1.0)
    assert override_rep.four_card_cycle_cost == pytest.approx(19.0)


def test_exe_nado_and_aq_shell_satisfy_air_defense_check() -> None:
    exe_nado = (
        26000011,  # Valkyrie
        26000021,  # Hog Rider
        26000025,  # Guards
        26000030,  # Ice Spirit
        26000045,  # Executioner
        28000007,  # Lightning
        28000011,  # The Log
        28000012,  # Tornado
    )
    assert "air_defense" in analyze_deck_synergy(exe_nado, DeckArchetype.CONTROL).checks_passed

    aq_xbow = (
        26000000,  # Knight
        26000010,  # Skeletons
        26000031,  # Fire Spirit
        26000072,  # Archer Queen
        27000000,  # Cannon
        27000008,  # X-Bow
        28000000,  # Fireball
        28000011,  # The Log
    )
    assert "air_defense" in analyze_deck_synergy(aq_xbow, DeckArchetype.SIEGE).checks_passed

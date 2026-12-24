"""Offline unit tests for domain synergy motifs, anti-synergies, and 7-check audit."""

from __future__ import annotations

import pytest

from cr_agent.domain import ESSENTIAL_DECK_CHECKS, DeckArchetype, analyze_deck_synergy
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

"""Offline unit tests for controlled role-equivalent 1-card variant generation."""

from __future__ import annotations

from typing import Any

import pytest

from cr_agent.domain import PROTECTED_CORE_PAIRS, DeckArchetype, get_locked_card_ids
from cr_agent.models import PlayerProfile
from cr_agent.optimizer import expand_corpus_with_safe_variants, generate_safe_one_card_variants
from cr_agent.scoring import DEFAULT_TOWER_TROOP_ID, MetaDeck, check_deck_feasibility

# Canonical Clash Royale card IDs for readability in regression tests.
KNIGHT = 26000000
ARCHERS = 26000001
PEKKA = 26000004
MINIONS = 26000005
BALLOON = 26000006
SKELETONS = 26000010
MUSKETEER = 26000014
BABY_DRAGON = 26000015
HOG_RIDER = 26000021
ICE_WIZARD = 26000023
ICE_SPIRIT = 26000030
FIRE_SPIRIT = 26000031
BATTLE_RAM = 26000036
ICE_GOLEM = 26000038
DART_GOBLIN = 26000040
ELECTRO_WIZARD = 26000042
BANDIT = 26000046
ROYAL_GHOST = 26000050
ELECTRO_SPIRIT = 26000084
FIRECRACKER = 26000064

CANNON = 27000000
TESLA = 27000006
X_BOW = 27000008
TOMBSTONE = 27000009
FURNACE = 27000010

FIREBALL = 28000000
ARROWS = 28000001
ZAP = 28000008
POISON = 28000009
GRAVEYARD = 28000010
THE_LOG = 28000011
TORNADO = 28000012
EARTHQUAKE = 28000014
BARB_BARREL = 28000015


def _make_profile(card_levels: dict[int, int]) -> PlayerProfile:
    # Map norm level -> API level assuming all test cards have known rarities.
    rarity_info: dict[int, tuple[str, int, int]] = {
        KNIGHT: ("common", 16, 0),
        ARCHERS: ("common", 16, 0),
        PEKKA: ("epic", 11, 5),
        MINIONS: ("common", 16, 0),
        BALLOON: ("epic", 11, 5),
        SKELETONS: ("common", 16, 0),
        MUSKETEER: ("rare", 14, 2),
        BABY_DRAGON: ("epic", 11, 5),
        HOG_RIDER: ("rare", 14, 2),
        ICE_WIZARD: ("legendary", 8, 8),
        ICE_SPIRIT: ("common", 16, 0),
        FIRE_SPIRIT: ("common", 16, 0),
        BATTLE_RAM: ("rare", 14, 2),
        ICE_GOLEM: ("rare", 14, 2),
        DART_GOBLIN: ("rare", 14, 2),
        ELECTRO_WIZARD: ("legendary", 8, 8),
        BANDIT: ("legendary", 8, 8),
        ROYAL_GHOST: ("legendary", 8, 8),
        26000017: ("rare", 14, 2),  # Wizard
        26000007: ("epic", 11, 5),  # Witch
        26000045: ("epic", 11, 5),  # Executioner
        26000044: ("epic", 11, 5),  # Hunter
        26000016: ("epic", 11, 5),  # Prince
        26000051: ("legendary", 8, 8),  # Ram Rider
        28000003: ("rare", 14, 2),  # Rocket
        26000049: ("common", 16, 0),  # Bats
        26000025: ("epic", 11, 5),  # Guards
        26000027: ("epic", 11, 5),  # Dark Prince
        26000063: ("epic", 11, 5),  # Electro Dragon
        26000052: ("rare", 14, 2),  # Zappies
        ELECTRO_SPIRIT: ("common", 16, 0),
        FIRECRACKER: ("common", 16, 0),
        CANNON: ("common", 16, 0),
        TESLA: ("common", 16, 0),
        X_BOW: ("epic", 11, 5),
        TOMBSTONE: ("rare", 14, 2),
        FURNACE: ("rare", 14, 2),
        FIREBALL: ("rare", 14, 2),
        ARROWS: ("common", 16, 0),
        ZAP: ("common", 16, 0),
        POISON: ("epic", 11, 5),
        GRAVEYARD: ("legendary", 8, 8),
        THE_LOG: ("legendary", 8, 8),
        TORNADO: ("epic", 11, 5),
        EARTHQUAKE: ("rare", 14, 2),
        BARB_BARREL: ("epic", 11, 5),
        28000017: ("common", 16, 0),  # Giant Snowball
    }
    cards: list[dict[str, Any]] = []
    for cid, norm_level in card_levels.items():
        rarity, max_lvl, offset = rarity_info[cid]
        cards.append(
            {
                "id": cid,
                "name": f"C{cid}",
                "level": norm_level - offset,
                "maxLevel": max_lvl,
                "rarity": rarity,
            }
        )
    return PlayerProfile.model_validate(
        {
            "tag": "#2PP",
            "name": "SwapTester",
            "expLevel": 60,
            "kingTowerLevel": 16,
            "trophies": 9000,
            "bestTrophies": 9000,
            "wins": 100,
            "losses": 100,
            "battleCount": 200,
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


def test_generate_safe_one_card_variants_respects_deficit_and_feasibility() -> None:
    # Base deck has 2 air defenses (Musketeer + Archers) so swapping Fireball->Poison or
    # Ice Spirit->Electro Spirit passes structural sanity gates.
    base_deck = MetaDeck(
        deck_id="hog_archers",
        name="Hog Archers",
        card_ids=(26000021, 26000014, 26000001, 27000000, 26000030, 26000010, 28000000, 28000011),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=260,
        matches=500,
        required_evo_card_ids=(28000000,),  # Dropped if Fireball swapped out
    )
    profile = _make_profile(
        {
            26000021: 16,
            26000014: 16,
            26000001: 16,
            27000000: 16,
            26000030: 16,
            26000010: 16,
            28000000: 12,  # Fireball severely under-leveled (-4)
            28000009: 16,  # Poison maxed -> legal big_spell swap!
            28000011: 16,
            28000015: 16,  # Barb Barrel maxed, but Log is already 16 -> should NOT swap Log!
        }
    )

    variants = generate_safe_one_card_variants(base_deck, profile, max_deficit=2.0)
    assert len(variants) == 1
    swap = variants[0]
    assert swap.is_substituted is True
    assert swap.substitutions_count == 1
    assert 28000000 not in swap.card_ids
    assert 28000009 in swap.card_ids
    assert swap.required_evo_card_ids == ()
    assert check_deck_feasibility(swap, profile).feasible is True

    expanded = expand_corpus_with_safe_variants([base_deck], profile, max_deficit=2.0)
    assert len(expanded) == 2
    assert expanded[0].deck_id == base_deck.deck_id
    assert expanded[1].deck_id == swap.deck_id


def test_protected_core_pairs_lock_splashyard_hog_eq_and_xbow_tesla(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert len(PROTECTED_CORE_PAIRS) == 18

    # Splashyard: under-leveled Tornado + maxed Arrows -> Tornado MUST stay locked.
    splashyard = MetaDeck(
        deck_id="splashyard",
        name="Splashyard",
        card_ids=(
            GRAVEYARD,
            BABY_DRAGON,
            ICE_WIZARD,
            KNIGHT,
            TOMBSTONE,
            BARB_BARREL,
            POISON,
            TORNADO,
        ),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=260,
        matches=500,
    )
    assert {GRAVEYARD, POISON, TORNADO, ICE_WIZARD} <= get_locked_card_ids(splashyard.card_ids)
    splash_profile = _make_profile(
        {
            GRAVEYARD: 16,
            BABY_DRAGON: 16,
            ICE_WIZARD: 16,
            KNIGHT: 16,
            TOMBSTONE: 16,
            BARB_BARREL: 16,
            POISON: 16,
            TORNADO: 12,  # under-leveled (-4), but core partner of Ice Wizard
            ARROWS: 16,  # maxed substitute candidate
        }
    )
    # Even if get_safe_substitutes offers Arrows for Tornado, core lock blocks the swap.
    monkeypatch.setattr(
        "cr_agent.optimizer.candidates.get_safe_substitutes",
        lambda cid: frozenset({ARROWS}) if cid == TORNADO else frozenset(),
    )
    assert generate_safe_one_card_variants(splashyard, splash_profile, max_deficit=1.0) == []

    # Restore real get_safe_substitutes for end-to-end checks on Hog EQ and X-Bow Tesla.
    monkeypatch.undo()

    # Hog EQ: under-leveled Earthquake + maxed Fireball -> Earthquake NEVER swapped out.
    hog_eq = MetaDeck(
        deck_id="hog_eq",
        name="Hog EQ",
        card_ids=(
            HOG_RIDER,
            FIRECRACKER,
            TESLA,
            KNIGHT,
            ICE_SPIRIT,
            SKELETONS,
            THE_LOG,
            EARTHQUAKE,
        ),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=260,
        matches=500,
    )
    assert {HOG_RIDER, EARTHQUAKE} <= get_locked_card_ids(hog_eq.card_ids)
    hog_eq_profile = _make_profile(
        {
            HOG_RIDER: 16,
            FIRECRACKER: 16,
            TESLA: 16,
            KNIGHT: 16,
            ICE_SPIRIT: 16,
            SKELETONS: 16,
            THE_LOG: 16,
            EARTHQUAKE: 12,  # under-leveled (-4), core partner of Hog Rider
            FIREBALL: 16,  # maxed big_spell substitute
        }
    )
    assert generate_safe_one_card_variants(hog_eq, hog_eq_profile, max_deficit=1.0) == []

    # X-Bow Tesla: under-leveled Tesla + maxed Cannon -> Tesla NEVER swapped out.
    xbow_tesla = MetaDeck(
        deck_id="xbow_tesla",
        name="X-Bow 3.0",
        card_ids=(
            X_BOW,
            TESLA,
            ARCHERS,
            KNIGHT,
            ICE_SPIRIT,
            SKELETONS,
            THE_LOG,
            FIREBALL,
        ),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=260,
        matches=500,
    )
    assert {X_BOW, TESLA} <= get_locked_card_ids(xbow_tesla.card_ids)
    xbow_profile = _make_profile(
        {
            X_BOW: 16,
            TESLA: 12,  # under-leveled (-4), core partner of X-Bow
            ARCHERS: 16,
            KNIGHT: 16,
            ICE_SPIRIT: 16,
            SKELETONS: 16,
            THE_LOG: 16,
            FIREBALL: 16,
            CANNON: 16,  # maxed defensive_building substitute
        }
    )
    assert generate_safe_one_card_variants(xbow_tesla, xbow_profile, max_deficit=1.0) == []


def test_sole_win_condition_locked_only_when_owned(monkeypatch: pytest.MonkeyPatch) -> None:
    hog_deck = MetaDeck(
        deck_id="hog_sole_wc",
        name="Hog Cycle",
        card_ids=(
            HOG_RIDER,
            MUSKETEER,
            ARCHERS,
            CANNON,
            ICE_SPIRIT,
            SKELETONS,
            FIREBALL,
            THE_LOG,
        ),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=260,
        matches=500,
    )
    assert get_locked_card_ids(hog_deck.card_ids) == frozenset({HOG_RIDER})

    monkeypatch.setattr(
        "cr_agent.optimizer.candidates.get_safe_substitutes",
        lambda cid: frozenset({BALLOON}) if cid == HOG_RIDER else frozenset(),
    )

    # Owned but under-leveled sole win condition must NOT be swapped out.
    owned_under = _make_profile(
        {
            HOG_RIDER: 11,
            MUSKETEER: 16,
            ARCHERS: 16,
            CANNON: 16,
            ICE_SPIRIT: 16,
            SKELETONS: 16,
            FIREBALL: 16,
            THE_LOG: 16,
            BALLOON: 16,
        }
    )
    assert generate_safe_one_card_variants(hog_deck, owned_under, max_deficit=1.0) == []

    # Unowned sole win condition may still be replaced so the deck remains playable.
    unowned_wc = _make_profile(
        {
            MUSKETEER: 16,
            ARCHERS: 16,
            CANNON: 16,
            ICE_SPIRIT: 16,
            SKELETONS: 16,
            FIREBALL: 16,
            THE_LOG: 16,
            BALLOON: 16,
        }
    )
    variants = generate_safe_one_card_variants(hog_deck, unowned_wc, max_deficit=1.0)
    assert len(variants) == 1
    assert BALLOON in variants[0].card_ids
    assert HOG_RIDER not in variants[0].card_ids


def test_anti_synergy_gate_rejects_cycle_bloat_on_cycle_deck() -> None:
    # 4-card cycle = 1 + 2 + 3 + 3 = 9.0 (legal). Swapping Cannon (3) -> Furnace (4)
    # pushes 4-card cycle to 1 + 2 + 3 + 4 = 10.0 > 9.0, triggering cycle bloat.
    cycle_deck = MetaDeck(
        deck_id="cycle_edge",
        name="Hog Cycle Edge",
        card_ids=(
            HOG_RIDER,  # 4
            MUSKETEER,  # 4
            ARCHERS,  # 3
            CANNON,  # 3
            ICE_SPIRIT,  # 1
            THE_LOG,  # 2
            FIREBALL,  # 4
            ELECTRO_WIZARD,  # 4
        ),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=250,
        matches=500,
        archetype=DeckArchetype.CYCLE,
    )
    profile = _make_profile(
        {
            HOG_RIDER: 16,
            MUSKETEER: 16,
            ARCHERS: 16,
            CANNON: 12,  # under-leveled
            FURNACE: 16,  # 4 elixir -> causes cycle bloat (10.0 > 9.0)
            ICE_SPIRIT: 16,
            THE_LOG: 16,
            FIREBALL: 16,
            ELECTRO_WIZARD: 16,
        }
    )
    assert generate_safe_one_card_variants(cycle_deck, profile, max_deficit=1.0) == []


def test_safe_non_core_swaps_still_generate_cleanly() -> None:
    # Ice Spirit -> Electro Spirit in Hog 2.6-style cycle deck.
    hog_cycle = MetaDeck(
        deck_id="hog_cycle",
        name="Hog Cycle",
        card_ids=(
            HOG_RIDER,
            MUSKETEER,
            ARCHERS,
            CANNON,
            ICE_SPIRIT,
            SKELETONS,
            FIREBALL,
            THE_LOG,
        ),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=260,
        matches=500,
    )
    spirit_profile = _make_profile(
        {
            HOG_RIDER: 16,
            MUSKETEER: 16,
            ARCHERS: 16,
            CANNON: 16,
            ICE_SPIRIT: 13,
            ELECTRO_SPIRIT: 16,
            SKELETONS: 16,
            FIREBALL: 16,
            THE_LOG: 16,
        }
    )
    spirit_variants = generate_safe_one_card_variants(hog_cycle, spirit_profile, max_deficit=1.0)
    assert len(spirit_variants) == 1
    assert ELECTRO_SPIRIT in spirit_variants[0].card_ids
    assert ICE_SPIRIT not in spirit_variants[0].card_ids

    # Fireball -> Poison in non-locked PEKKA Bridge Spam deck.
    pekka_bs = MetaDeck(
        deck_id="pekka_bs",
        name="PEKKA Bridge Spam",
        card_ids=(
            PEKKA,
            BATTLE_RAM,
            BANDIT,
            ROYAL_GHOST,
            ELECTRO_WIZARD,
            MINIONS,
            ZAP,
            FIREBALL,
        ),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=270,
        matches=500,
    )
    assert get_locked_card_ids(pekka_bs.card_ids) == frozenset({BATTLE_RAM})
    bs_profile = _make_profile(
        {
            PEKKA: 16,
            BATTLE_RAM: 16,
            BANDIT: 16,
            ROYAL_GHOST: 16,
            ELECTRO_WIZARD: 16,
            MINIONS: 16,
            ZAP: 16,
            FIREBALL: 13,
            POISON: 16,
        }
    )
    bs_variants = generate_safe_one_card_variants(pekka_bs, bs_profile, max_deficit=1.0)
    assert len(bs_variants) == 1
    assert POISON in bs_variants[0].card_ids
    assert FIREBALL not in bs_variants[0].card_ids


def test_reset_ranged_subrole_and_elixir_delta_guards() -> None:
    wizard = 26000017
    witch = 26000007
    executioner = 26000045
    ram_rider = 26000051
    rocket = 28000003

    # P.E.K.K.A Ram Bridge Spam: under-leveled E-Wiz must NEVER swap for Wizard/Witch/Executioner.
    pekka_ram = MetaDeck(
        deck_id="pekka_ram",
        name="PEKKA Ram",
        card_ids=(PEKKA, ram_rider, ELECTRO_WIZARD, BANDIT, ROYAL_GHOST, MINIONS, ZAP, FIREBALL),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=270,
        matches=500,
    )
    ewiz_profile = _make_profile(
        {
            PEKKA: 16,
            ram_rider: 16,
            ELECTRO_WIZARD: 13,  # under-leveled (-3)
            BANDIT: 16,
            ROYAL_GHOST: 16,
            MINIONS: 16,
            ZAP: 16,
            FIREBALL: 16,
            wizard: 16,
            witch: 16,
            executioner: 16,
            rocket: 16,
        }
    )
    variants = generate_safe_one_card_variants(pekka_ram, ewiz_profile, max_deficit=1.0)
    for var in variants:
        assert wizard not in var.card_ids
        assert witch not in var.card_ids
        assert executioner not in var.card_ids

    # Elixir delta > 1 guard: Fireball (4) -> Rocket (6) is blocked.
    hog_deck = MetaDeck(
        deck_id="hog_rocket_block",
        name="Hog Cycle",
        card_ids=(HOG_RIDER, MUSKETEER, ARCHERS, CANNON, ICE_SPIRIT, SKELETONS, FIREBALL, THE_LOG),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=260,
        matches=500,
    )
    rocket_profile = _make_profile(
        {
            HOG_RIDER: 16,
            MUSKETEER: 16,
            ARCHERS: 16,
            CANNON: 16,
            ICE_SPIRIT: 16,
            SKELETONS: 16,
            FIREBALL: 12,
            THE_LOG: 16,
            rocket: 16,
        }
    )
    assert generate_safe_one_card_variants(hog_deck, rocket_profile, max_deficit=1.0) == []


def test_subrole_guards_bait_reset_bridge_spam_and_ground_cycle() -> None:
    ram_rider = 26000051
    bats = 26000049
    guards = 26000025
    dark_prince = 26000027
    zappies = 26000052
    edrag = 26000063

    # 1. E-Wiz (with Zap present) still blocks fragile bait ranged (Dart Goblin, Firecracker)
    #    while allowing Musketeer.
    pekka_bs_zap = MetaDeck(
        deck_id="pekka_bs_ewiz_zap",
        name="PEKKA BS",
        card_ids=(PEKKA, ram_rider, ELECTRO_WIZARD, BANDIT, ROYAL_GHOST, MINIONS, ZAP, FIREBALL),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=270,
        matches=500,
    )
    ewiz_zap_profile = _make_profile(
        {
            PEKKA: 16,
            ram_rider: 16,
            ELECTRO_WIZARD: 13,
            BANDIT: 16,
            ROYAL_GHOST: 16,
            MINIONS: 16,
            ZAP: 16,
            FIREBALL: 16,
            DART_GOBLIN: 16,
            FIRECRACKER: 16,
            MUSKETEER: 16,
        }
    )
    ewiz_zap_vars = generate_safe_one_card_variants(
        pekka_bs_zap, ewiz_zap_profile, max_deficit=1.0
    )
    assert any(MUSKETEER in v.card_ids for v in ewiz_zap_vars)
    assert all(
        DART_GOBLIN not in v.card_ids and FIRECRACKER not in v.card_ids
        for v in ewiz_zap_vars
    )

    # 2. E-Wiz as the deck's SOLE reset tool blocks Musketeer too, allowing only reset ranged.
    pekka_bs_no_zap = MetaDeck(
        deck_id="pekka_bs_ewiz_only_reset",
        name="PEKKA BS Log",
        card_ids=(
            PEKKA,
            ram_rider,
            ELECTRO_WIZARD,
            BANDIT,
            ROYAL_GHOST,
            MINIONS,
            THE_LOG,
            FIREBALL,
        ),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=270,
        matches=500,
    )
    sole_reset_profile = _make_profile(
        {
            PEKKA: 16,
            ram_rider: 16,
            ELECTRO_WIZARD: 13,
            BANDIT: 16,
            ROYAL_GHOST: 16,
            MINIONS: 16,
            THE_LOG: 16,
            FIREBALL: 16,
            MUSKETEER: 16,
            zappies: 16,
            edrag: 16,
        }
    )
    sole_reset_vars = generate_safe_one_card_variants(
        pekka_bs_no_zap, sole_reset_profile, max_deficit=1.0
    )
    assert all(MUSKETEER not in v.card_ids for v in sole_reset_vars)
    assert any(zappies in v.card_ids for v in sole_reset_vars)
    assert any(edrag in v.card_ids for v in sole_reset_vars)

    # 3. Bridge Spam: Bandit & Royal Ghost NEVER downgrade to passive Knight/Ice Golem,
    #    while active punish swaps (Dark Prince, Royal Ghost <-> Bandit) stay allowed.
    bs_punish_profile = _make_profile(
        {
            PEKKA: 16,
            ram_rider: 16,
            ELECTRO_WIZARD: 16,
            BANDIT: 13,
            ROYAL_GHOST: 13,
            MINIONS: 16,
            ZAP: 16,
            FIREBALL: 16,
            KNIGHT: 16,
            ICE_GOLEM: 16,
            dark_prince: 16,
        }
    )
    bs_punish_vars = generate_safe_one_card_variants(
        pekka_bs_zap, bs_punish_profile, max_deficit=1.0
    )
    assert all(KNIGHT not in v.card_ids and ICE_GOLEM not in v.card_ids for v in bs_punish_vars)
    assert any(dark_prince in v.card_ids for v in bs_punish_vars)

    # 4. Cycle/Siege: Skeletons -> Bats blocked when no other ground cheap cycle/swarm exists,
    #    allowed when Guards is already in the remaining 7 cards.
    hog_cycle = MetaDeck(
        deck_id="hog_cycle_no_swarm",
        name="Hog Cycle",
        card_ids=(HOG_RIDER, MUSKETEER, ARCHERS, CANNON, ICE_SPIRIT, SKELETONS, FIREBALL, THE_LOG),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=260,
        matches=500,
    )
    skel_bats_profile = _make_profile(
        {
            HOG_RIDER: 16,
            MUSKETEER: 16,
            ARCHERS: 16,
            CANNON: 16,
            ICE_SPIRIT: 16,
            SKELETONS: 13,
            FIREBALL: 16,
            THE_LOG: 16,
            bats: 16,
            guards: 16,
        }
    )
    assert generate_safe_one_card_variants(hog_cycle, skel_bats_profile, max_deficit=1.0) == []

    hog_cycle_guards = MetaDeck(
        deck_id="hog_cycle_guards",
        name="Hog Cycle Guards",
        card_ids=(HOG_RIDER, MUSKETEER, ARCHERS, guards, ICE_SPIRIT, SKELETONS, FIREBALL, THE_LOG),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=260,
        matches=500,
    )
    guards_vars = generate_safe_one_card_variants(
        hog_cycle_guards, skel_bats_profile, max_deficit=1.0
    )
    assert any(bats in v.card_ids for v in guards_vars)


def test_min_card_level_prevents_swapping_boosted_card() -> None:
    hog_deck = MetaDeck(
        deck_id="hog_boost_swap",
        name="Hog Cycle",
        card_ids=(HOG_RIDER, MUSKETEER, ARCHERS, CANNON, ICE_SPIRIT, SKELETONS, FIREBALL, THE_LOG),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=260,
        matches=500,
    )
    profile = _make_profile(
        {
            HOG_RIDER: 16,
            MUSKETEER: 16,
            ARCHERS: 16,
            CANNON: 16,
            ICE_SPIRIT: 16,
            SKELETONS: 16,
            FIREBALL: 11,  # Real Lv11 -> swapped without boost, boosted to Lv15 with floor=15
            POISON: 16,
            THE_LOG: 16,
        }
    )
    unboosted = generate_safe_one_card_variants(
        hog_deck, profile, max_deficit=2.0, target_level=16.0
    )
    assert any(POISON in v.card_ids for v in unboosted)

    boosted = generate_safe_one_card_variants(
        hog_deck, profile, max_deficit=2.0, target_level=16.0, min_card_level=15
    )
    assert boosted == []


def test_sole_zap_reset_protected_and_breakpoint_clean_ranking() -> None:
    pekka_zap_only = MetaDeck(
        deck_id="pekka_zap_only",
        name="PEKKA Zap Only",
        card_ids=(
            PEKKA,
            26000051,  # Ram Rider
            MUSKETEER,
            BANDIT,
            ROYAL_GHOST,
            MINIONS,
            ZAP,
            FIREBALL,
        ),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=270,
        matches=500,
    )
    profile = _make_profile(
        {
            PEKKA: 16,
            26000051: 16,
            MUSKETEER: 16,
            BANDIT: 16,
            ROYAL_GHOST: 16,
            MINIONS: 16,
            ZAP: 13,  # Sole reset tool
            THE_LOG: 16,
            ARROWS: 16,
            FIREBALL: 16,
        }
    )
    assert (
        generate_safe_one_card_variants(
            pekka_zap_only, profile, max_deficit=1.0, target_level=16.0
        )
        == []
    )

    # Same +1 level gain (14 -> 15): Arrows (0 fatal BP) ranks ahead of Barb Barrel Lv15 (fatal BP).
    hog_snowball = MetaDeck(
        deck_id="hog_sb",
        name="Hog Snowball",
        card_ids=(
            HOG_RIDER,
            MUSKETEER,
            ARCHERS,
            CANNON,
            ICE_SPIRIT,
            SKELETONS,
            FIREBALL,
            28000017,  # Giant Snowball
        ),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=260,
        matches=500,
    )
    bp_rank_profile = _make_profile(
        {
            HOG_RIDER: 16,
            MUSKETEER: 16,
            ARCHERS: 16,
            CANNON: 16,
            ICE_SPIRIT: 16,
            SKELETONS: 16,
            FIREBALL: 16,
            28000017: 14,
            ARROWS: 15,
            28000015: 15,  # Barbarian Barrel Lv15 misses Lv16 Goblin Barrel/Goblins/Spirits
        }
    )
    ranked = generate_safe_one_card_variants(
        hog_snowball, bp_rank_profile, max_deficit=1.0, target_level=16.0
    )
    assert len(ranked) == 2
    assert ARROWS in ranked[0].card_ids
    assert 28000015 in ranked[1].card_ids


def test_sole_electro_spirit_reset_and_hunter_tank_killer_protected() -> None:
    hunter = 26000044
    prince = 26000016

    # Electro Spirit as sole reset tool must not swap to non-reset Ice Spirit.
    es_deck = MetaDeck(
        deck_id="es_only_reset",
        name="ES Only Reset",
        card_ids=(
            HOG_RIDER,
            MUSKETEER,
            ARCHERS,
            CANNON,
            ELECTRO_SPIRIT,
            SKELETONS,
            FIREBALL,
            THE_LOG,
        ),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=260,
        matches=500,
    )
    es_profile = _make_profile(
        {
            HOG_RIDER: 16,
            MUSKETEER: 16,
            ARCHERS: 16,
            CANNON: 16,
            ELECTRO_SPIRIT: 13,
            ICE_SPIRIT: 16,
            FIRE_SPIRIT: 16,
            SKELETONS: 16,
            FIREBALL: 16,
            THE_LOG: 16,
        }
    )
    assert (
        generate_safe_one_card_variants(es_deck, es_profile, max_deficit=1.0, target_level=16.0)
        == []
    )

    # Hunter as sole tank killer must not swap to Dart Goblin / Musketeer (non-TK),
    # while tank killer Prince remains allowed when air defense stays >= 2.
    hunter_deck = MetaDeck(
        deck_id="hunter_only_tk",
        name="Hunter Only TK",
        card_ids=(
            HOG_RIDER,
            hunter,
            ARCHERS,
            MUSKETEER,
            ICE_SPIRIT,
            SKELETONS,
            FIREBALL,
            THE_LOG,
        ),
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=260,
        matches=500,
    )
    hunter_profile = _make_profile(
        {
            HOG_RIDER: 16,
            hunter: 13,
            ARCHERS: 16,
            MUSKETEER: 16,
            DART_GOBLIN: 16,
            ICE_SPIRIT: 16,
            SKELETONS: 16,
            FIREBALL: 16,
            THE_LOG: 16,
            prince: 16,
        }
    )
    variants = generate_safe_one_card_variants(
        hunter_deck, hunter_profile, max_deficit=1.0, target_level=16.0
    )
    assert all(DART_GOBLIN not in v.card_ids for v in variants)
    assert any(prince in v.card_ids for v in variants)

"""Offline unit tests for feasibility gates and the 5-pillar deck evaluator."""

from __future__ import annotations

import math
from typing import Any

import pytest

from cr_agent.domain import DeckArchetype
from cr_agent.models import PlayerProfile
from cr_agent.profiler import PlayerPlaystyle
from cr_agent.scoring import (
    DEFAULT_TOWER_TROOP_ID,
    DefaultSynergyScorer,
    MetaDeck,
    ScoringMode,
    check_deck_feasibility,
    compute_corpus_percentiles,
    empirical_bayes_win_rate,
    evaluate_deck,
    score_deck_set,
)

# 2.6 Hog Cycle: Hog Rider, Musketeer, Cannon, Ice Golem, Ice Spirit, Skeletons, Fireball, Log
_HOG_26 = (26000021, 26000014, 27000000, 26000038, 26000030, 26000010, 28000000, 28000011)


def _rarity_and_max(card_id: int) -> tuple[str, int]:
    if card_id in {28000011, 26000032, 26000042}:
        return "legendary", 8
    if card_id in {26000065, 26000093}:
        return "champion", 6
    if card_id in {26000021, 26000014, 26000038, 28000000}:
        return "rare", 14
    if card_id in {28000004, 26000006, 26000027}:
        return "epic", 11
    return "common", 16


def _offset(rarity: str) -> int:
    return {"common": 0, "rare": 2, "epic": 5, "legendary": 8, "champion": 10}[rarity]


def _make_profile(
    card_ids: tuple[int, ...] = _HOG_26,
    *,
    norm_levels: dict[int, int] | None = None,
    evo_levels: dict[int, int] | None = None,
    tt_id: int = DEFAULT_TOWER_TROOP_ID,
    tt_norm_level: int = 16,
    include_tt: bool = True,
) -> PlayerProfile:
    cards: list[dict[str, Any]] = []
    for cid in card_ids:
        rarity, max_lvl = _rarity_and_max(cid)
        target_norm = (norm_levels or {}).get(cid, 16)
        api_level = target_norm - _offset(rarity)
        entry: dict[str, Any] = {
            "id": cid,
            "name": f"Card{cid}",
            "level": api_level,
            "maxLevel": max_lvl,
            "rarity": rarity,
        }
        if evo_levels and cid in evo_levels:
            entry["evolutionLevel"] = evo_levels[cid]
        cards.append(entry)

    support_cards = (
        [
            {
                "id": tt_id,
                "name": "Tower Princess",
                "level": tt_norm_level,
                "maxLevel": 16,
                "rarity": "common",
            }
        ]
        if include_tt
        else []
    )
    return PlayerProfile.model_validate(
        {
            "tag": "#2PP",
            "name": "EvalTester",
            "expLevel": 60,
            "kingTowerLevel": 16,
            "trophies": 9000,
            "bestTrophies": 9000,
            "wins": 500,
            "losses": 500,
            "battleCount": 1000,
            "cards": cards,
            "supportCards": support_cards,
        }
    )


def _neutral_playstyle(target_level: float = 16.0) -> PlayerPlaystyle:
    uniform = 1.0 / len(DeckArchetype)
    return PlayerPlaystyle(
        target_level=target_level,
        archetype_affinity={arch: uniform for arch in DeckArchetype},
        mean_elixir=3.0,
        std_elixir=0.6,
        comfort_card_ids=frozenset(),
        is_neutral_fallback=True,
    )


def _base_hog_deck(**overrides: Any) -> MetaDeck:
    data: dict[str, Any] = {
        "deck_id": "hog_26",
        "name": "2.6 Hog Cycle",
        "card_ids": _HOG_26,
        "tower_troop_id": DEFAULT_TOWER_TROOP_ID,
        "wins": 260,
        "matches": 500,
    }
    data.update(overrides)
    return MetaDeck.model_validate(data)


def test_feasibility_gates_fail_closed() -> None:
    profile = _make_profile()

    assert check_deck_feasibility(_base_hog_deck(), profile).feasible is True

    # Wrong size
    bad_size = _base_hog_deck(card_ids=_HOG_26[:7])
    assert check_deck_feasibility(bad_size, profile).feasible is False

    # Duplicates
    dupes = _base_hog_deck(card_ids=(*_HOG_26[:7], _HOG_26[0]))
    assert check_deck_feasibility(dupes, profile).feasible is False

    # Missing card
    missing_card = _base_hog_deck(card_ids=(*_HOG_26[:7], 26000032))
    res = check_deck_feasibility(missing_card, profile)
    assert res.feasible is False
    assert any("not unlocked" in r for r in res.reasons)

    # Missing tower troop
    no_tt_profile = _make_profile(include_tt=False)
    assert check_deck_feasibility(_base_hog_deck(), no_tt_profile).feasible is False

    # Arena 10+ allows up to 2 Champions (using Hero/Champion + Wild slots).
    two_champ_cards = (*_HOG_26[:6], 26000065, 26000093)
    champ_profile = _make_profile(card_ids=two_champ_cards)
    champ_res = check_deck_feasibility(_base_hog_deck(card_ids=two_champ_cards), champ_profile)
    assert champ_res.feasible is True

    # Arena 5-9 (1300-2999 trophies) caps Hero/Champion slots at 1.
    mid_arena_profile = champ_profile.model_copy(update={"trophies": 2000})
    mid_res = check_deck_feasibility(_base_hog_deck(card_ids=two_champ_cards), mid_arena_profile)
    assert mid_res.feasible is False
    assert any("Champions" in r for r in mid_res.reasons)

    # Arena 3-4 (600-1299 trophies) allows 0 Champions.
    one_champ_cards = (*_HOG_26[:7], 26000065)
    low_arena_profile = _make_profile(card_ids=one_champ_cards).model_copy(
        update={"trophies": 900}
    )
    low_res = check_deck_feasibility(_base_hog_deck(card_ids=one_champ_cards), low_arena_profile)
    assert low_res.feasible is False
    assert any("max 0 allowed" in r for r in low_res.reasons)

    # 2 Evos + 1 Hero + 1 Champion caps active forms to 3 total slots (Champion + 2 Evos).
    over_cap_cards = (*_HOG_26[:7], 26000065)  # 26000065 = Mighty Miner (Champion)
    over_cap_profile = _make_profile(
        card_ids=over_cap_cards,
        evo_levels={27000000: 1, 26000010: 1, 26000014: 2},
    )
    over_cap_deck = _base_hog_deck(
        card_ids=over_cap_cards,
        required_evo_card_ids=(27000000, 26000010),
        required_hero_card_ids=(26000014,),
    )
    over_b = evaluate_deck(
        over_cap_deck,
        over_cap_profile,
        _neutral_playstyle(target_level=16.0),
        meta_percentile=0.5,
    )
    assert len(over_b.active_evolutions) == 2
    assert len(over_b.active_heroes) == 0  # Champion reserved Hero/Champ slot, Wild used by Evo2.


def test_feasibility_structural_sanity_for_substituted_decks() -> None:
    # Missing win condition
    no_wc = (26000000, 26000014, 27000000, 26000038, 26000030, 26000010, 28000000, 28000011)
    assert (
        check_deck_feasibility(
            _base_hog_deck(card_ids=no_wc, is_substituted=True, substitutions_count=1),
            _make_profile(card_ids=no_wc),
        ).feasible
        is False
    )

    # Missing spell
    no_spell = (26000021, 26000014, 27000000, 26000038, 26000030, 26000010, 26000001, 26000000)
    assert (
        check_deck_feasibility(
            _base_hog_deck(card_ids=no_spell, is_substituted=True, substitutions_count=1),
            _make_profile(card_ids=no_spell),
        ).feasible
        is False
    )

    # Only 1 air defense (Musketeer only)
    one_ad = _HOG_26
    assert (
        check_deck_feasibility(
            _base_hog_deck(card_ids=one_ad, is_substituted=True, substitutions_count=1),
            _make_profile(card_ids=one_ad),
        ).feasible
        is False
    )

    # Valid substituted deck (>=1 WC, >=1 spell, >=2 air defenses: Musketeer + Archers)
    valid_sub = (26000021, 26000014, 27000000, 26000001, 26000030, 26000010, 28000000, 28000011)
    assert (
        check_deck_feasibility(
            _base_hog_deck(card_ids=valid_sub, is_substituted=True, substitutions_count=1),
            _make_profile(card_ids=valid_sub),
        ).feasible
        is True
    )

    # Too cheap average elixir (< 2.4)
    too_cheap = (26000058, 26000049, 26000019, 26000030, 26000031, 26000084, 26000010, 28000008)
    cheap_res = check_deck_feasibility(
        _base_hog_deck(card_ids=too_cheap, is_substituted=True, substitutions_count=1),
        _make_profile(card_ids=too_cheap),
    )
    assert cheap_res.feasible is False
    assert any("average elixir" in r for r in cheap_res.reasons)


def test_level_capped_has_zero_level_and_zero_default_affinity_bias() -> None:
    from cr_agent.scoring import WEIGHT_PRESETS

    preset = WEIGHT_PRESETS[ScoringMode.LEVEL_CAPPED]
    assert preset.level == 0.0
    assert preset.affinity == 0.0


def test_level_sensitivity_monotonicity() -> None:
    """5-tier breakpoint weights: spells > Fireball-check troops > win-cons > bruisers > cycle."""
    deck = _base_hog_deck()
    ps = _neutral_playstyle(target_level=16.0)

    def _level_score(deficit_card_id: int) -> float:
        profile = _make_profile(norm_levels={deficit_card_id: 14})
        return evaluate_deck(deck, profile, ps, meta_percentile=0.5).level_score

    score_fireball = _level_score(28000000)  # Fireball (r=1.6)
    score_musk = _level_score(26000014)  # Musketeer (r=1.5)
    score_hog = _level_score(26000021)  # Hog Rider (r=1.3)
    score_cannon = _level_score(27000000)  # Cannon (r=0.85)
    score_skeletons = _level_score(26000010)  # Skeletons (r=0.4)
    score_ice_spirit = _level_score(26000030)  # Ice Spirit (r=0.4)

    # Both have cycle base weight r=0.4, but Lv14 Ice Spirit hits the fatal 3->2 Tower
    # Princess / Dagger Duchess shot-count flip (fails to connect), unlike Skeletons.
    assert score_ice_spirit < score_skeletons
    assert score_fireball < score_musk < score_hog < score_cannon < score_skeletons

    # Explicit -1 level breakpoint check: Fireball / Musketeer / Electro Wizard
    # must penalize L(d, P) strictly more than Knight / Dark Prince / Skeletons.
    bp_cards = (
        28000000,  # Fireball (1.6)
        26000014,  # Musketeer (1.5)
        26000042,  # Electro Wizard (1.5)
        26000000,  # Knight (0.85)
        26000027,  # Dark Prince (0.85)
        26000010,  # Skeletons (0.4)
        26000021,  # Hog Rider (1.3)
        28000011,  # The Log (1.6)
    )
    bp_deck = _base_hog_deck(deck_id="breakpoint_check", card_ids=bp_cards)

    def _minus_one_score(deficit_card_id: int) -> float:
        profile = _make_profile(card_ids=bp_cards, norm_levels={deficit_card_id: 15})
        return evaluate_deck(bp_deck, profile, ps, meta_percentile=0.5).level_score

    s_fireball = _minus_one_score(28000000)
    s_musk = _minus_one_score(26000014)
    s_ewiz = _minus_one_score(26000042)
    s_knight = _minus_one_score(26000000)
    s_dark_prince = _minus_one_score(26000027)
    s_skeletons = _minus_one_score(26000010)

    assert s_musk == pytest.approx(s_ewiz)
    # Dark Prince Lv15 now loses its 1-shot vs Lv16 Princess / Dart Goblin via swarm breakpoints.
    assert s_dark_prince < s_knight
    assert s_fireball < s_musk < s_knight < s_skeletons
    assert s_ewiz < s_dark_prince < s_skeletons


def test_evolution_and_hero_bitmask_monotonicity() -> None:
    deck = _base_hog_deck(
        required_evo_card_ids=(27000000, 26000010),  # Cannon, Skeletons (bit 0)
        required_hero_card_ids=(26000014,),  # Musketeer (bit 1)
    )
    ps = _neutral_playstyle(target_level=16.0)

    none_owned = evaluate_deck(deck, _make_profile(evo_levels={}), ps, meta_percentile=0.5)
    # Musketeer evoLevel=1 is Evo ONLY, NOT Hero (bit 1).
    wrong_bit = evaluate_deck(
        deck,
        _make_profile(evo_levels={26000014: 1}),
        ps,
        meta_percentile=0.5,
    )
    partial_owned = evaluate_deck(
        deck,
        _make_profile(evo_levels={27000000: 1}),
        ps,
        meta_percentile=0.5,
    )
    all_owned = evaluate_deck(
        deck,
        _make_profile(evo_levels={27000000: 1, 26000010: 1, 26000014: 3}),
        ps,
        meta_percentile=0.5,
    )

    assert none_owned.active_evolutions == ()
    assert none_owned.active_heroes == ()
    assert wrong_bit.active_heroes == ()
    # Musketeer Evo is NOT a Hero match, so it auto-slots as an alternative Evo (0.75 credit).
    assert wrong_bit.active_evolutions == (26000014,)
    assert (
        none_owned.evo_tower_score
        < wrong_bit.evo_tower_score
        < partial_owned.evo_tower_score
        < all_owned.evo_tower_score
    )
    assert all_owned.evo_tower_score == pytest.approx(1.0)
    assert all_owned.active_evolutions == (27000000, 26000010)
    assert all_owned.active_heroes == (26000014,)


def test_empirical_bayes_percentiles_and_level_capped_mode() -> None:
    assert empirical_bayes_win_rate(0, 0) == pytest.approx(0.5)
    assert empirical_bayes_win_rate(30, 30) == pytest.approx((30.0 + 75.0) / 180.0)

    d_low = _base_hog_deck(deck_id="low", wins=200, matches=500)
    d_mid = _base_hog_deck(deck_id="mid", wins=250, matches=500)
    d_high = _base_hog_deck(deck_id="high", wins=300, matches=500)
    pct = compute_corpus_percentiles([d_low, d_mid, d_high])
    # Equal match counts -> pop_pct = 0.5 for all three; rate_pct = 0.0 / 0.5 / 1.0.
    assert pct["low"] == pytest.approx(0.65 * 0.0 + 0.35 * 0.5)
    assert pct["mid"] == pytest.approx(0.5)
    assert pct["high"] == pytest.approx(0.65 * 1.0 + 0.35 * 0.5)

    ties = compute_corpus_percentiles(
        [d_mid, _base_hog_deck(deck_id="mid2", wins=250, matches=500)]
    )
    assert ties["mid"] == pytest.approx(0.5)
    assert ties["mid2"] == pytest.approx(0.5)

    # High-volume proven deck (N=1,494, 55.5% WR) strictly outranks fluke (N=30, 83.3% WR).
    proven = _base_hog_deck(deck_id="proven", wins=829, matches=1494)
    fluke = _base_hog_deck(deck_id="fluke", wins=25, matches=30)
    filler = [
        _base_hog_deck(deck_id=f"mid_{i}", wins=20 + i, matches=40 + i * 5)
        for i in range(6)
    ]
    pop_pct = compute_corpus_percentiles([proven, fluke, *filler])
    assert pop_pct["proven"] > pop_pct["fluke"]

    ps = _neutral_playstyle(target_level=16.0)
    maxed = _make_profile()
    under = _make_profile(norm_levels={cid: 11 for cid in _HOG_26})

    b_max = evaluate_deck(
        d_mid, maxed, ps, meta_percentile=0.5, mode=ScoringMode.LEVEL_CAPPED
    )
    b_under = evaluate_deck(
        d_mid, under, ps, meta_percentile=0.5, mode=ScoringMode.LEVEL_CAPPED
    )
    assert b_max.total_score == pytest.approx(b_under.total_score)

    ladder_max = evaluate_deck(
        d_mid, maxed, ps, meta_percentile=0.5, mode=ScoringMode.LADDER_PUSH
    )
    ladder_under = evaluate_deck(
        d_mid, under, ps, meta_percentile=0.5, mode=ScoringMode.LADDER_PUSH
    )
    assert ladder_max.total_score > ladder_under.total_score

    # GENERAL mode must be completely invariant to playstyle affinity (A = 0.0).
    biased_ps = ps.model_copy(
        update={
            "archetype_affinity": {
                arch: (1.0 if arch is DeckArchetype.CYCLE else 0.0) for arch in DeckArchetype
            },
            "mean_elixir": 4.8,
        }
    )
    gen_neutral = evaluate_deck(
        d_mid, maxed, ps, meta_percentile=0.5, mode=ScoringMode.GENERAL
    )
    gen_biased = evaluate_deck(
        d_mid, maxed, biased_ps, meta_percentile=0.5, mode=ScoringMode.GENERAL
    )
    assert gen_neutral.total_score == pytest.approx(gen_biased.total_score)

    # HIGH_LADDER mode: M=0.40, L=0.20, E=0.20, A=0.00, S=0.20 (also playstyle-invariant).
    hl_neutral = evaluate_deck(
        d_mid, maxed, ps, meta_percentile=0.5, mode=ScoringMode.HIGH_LADDER
    )
    hl_biased = evaluate_deck(
        d_mid, maxed, biased_ps, meta_percentile=0.5, mode=ScoringMode.HIGH_LADDER
    )
    assert hl_neutral.total_score == pytest.approx(hl_biased.total_score)
    # Compare unmodified vs. 1-swap substituted deck (2 air defenses: Musketeer + Archers).
    valid_sub_cards = (
        26000021, 26000014, 27000000, 26000001, 26000030, 26000010, 28000000, 28000011
    )
    sub_profile = _make_profile(card_ids=valid_sub_cards)
    hl_base_sub = evaluate_deck(
        _base_hog_deck(deck_id="mid_sub_base", card_ids=valid_sub_cards, wins=250, matches=500),
        sub_profile,
        ps,
        meta_percentile=0.5,
        mode=ScoringMode.HIGH_LADDER,
    )
    hl_sub = evaluate_deck(
        _base_hog_deck(
            deck_id="mid_sub",
            card_ids=valid_sub_cards,
            wins=250,
            matches=500,
            is_substituted=True,
            substitutions_count=1,
        ),
        sub_profile,
        ps,
        meta_percentile=0.5,
        mode=ScoringMode.HIGH_LADDER,
    )
    gen_base_sub = evaluate_deck(
        _base_hog_deck(deck_id="mid_sub_base", card_ids=valid_sub_cards, wins=250, matches=500),
        sub_profile,
        ps,
        meta_percentile=0.5,
        mode=ScoringMode.GENERAL,
    )
    gen_sub = evaluate_deck(
        _base_hog_deck(
            deck_id="mid_sub",
            card_ids=valid_sub_cards,
            wins=250,
            matches=500,
            is_substituted=True,
            substitutions_count=1,
        ),
        sub_profile,
        ps,
        meta_percentile=0.5,
        mode=ScoringMode.GENERAL,
    )
    # Unconditional 1-swap penalty: DefaultSynergyScorer no longer double-counts,
    # so evaluate_deck applies -0.10 directly to synergy_score (meta=0.50 -> no shrink).
    # HIGH_LADDER weights S at 0.20 (2.0 pts) vs. GENERAL at 0.10 (1.0 pt).
    assert (hl_base_sub.total_score - hl_sub.total_score) == pytest.approx(2.0, abs=1e-2)
    assert (gen_base_sub.total_score - gen_sub.total_score) == pytest.approx(1.0, abs=1e-2)

    # Custom/ML scorer also receives BOTH M shrinkage (0.80^swaps) AND -0.10 synergy penalty.
    class _ConstantMlScorer:
        def score(self, _deck: MetaDeck) -> float:
            return 0.70

    ml_base = evaluate_deck(
        _base_hog_deck(deck_id="ml_base", card_ids=valid_sub_cards, wins=250, matches=500),
        sub_profile,
        ps,
        meta_percentile=0.95,
        mode=ScoringMode.GENERAL,
        synergy_scorer=_ConstantMlScorer(),
    )
    ml_sub = evaluate_deck(
        _base_hog_deck(
            deck_id="ml_sub",
            card_ids=valid_sub_cards,
            wins=250,
            matches=500,
            is_substituted=True,
            substitutions_count=1,
        ),
        sub_profile,
        ps,
        meta_percentile=0.95,
        mode=ScoringMode.GENERAL,
        synergy_scorer=_ConstantMlScorer(),
    )
    assert ml_sub.meta_score == pytest.approx(0.50 + (0.95 - 0.50) * 0.80, abs=1e-6)
    assert ml_sub.synergy_score == pytest.approx(ml_base.synergy_score - 0.10, abs=1e-6)


def test_synergy_scorer_and_deck_set_score_formula() -> None:
    scorer = DefaultSynergyScorer(penalty_per_swap=0.20)
    assert scorer.score(_base_hog_deck()) == 1.0
    assert scorer.score(
        _base_hog_deck(is_substituted=True, substitutions_count=1)
    ) == pytest.approx(0.80)

    class CustomSynergy:
        def score(self, deck: MetaDeck) -> float:
            return 0.42

    ps = _neutral_playstyle(target_level=16.0)
    b = evaluate_deck(
        _base_hog_deck(),
        _make_profile(),
        ps,
        meta_percentile=0.5,
        synergy_scorer=CustomSynergy(),
    )
    assert b.synergy_report is not None
    expected_blended = 0.75 * 0.42 + 0.25 * b.synergy_report.domain_synergy_score
    assert b.synergy_score == pytest.approx(expected_blended, abs=1e-4)

    # 4 breakdowns with 4 distinct archetypes
    archs = [
        DeckArchetype.CYCLE,
        DeckArchetype.BEATDOWN,
        DeckArchetype.BAIT,
        DeckArchetype.SIEGE,
    ]
    b_list = [b.model_copy(update={"archetype": arch, "total_score": score})
              for arch, score in zip(archs, [80.0, 80.0, 80.0, 40.0], strict=True)]
    set_score = score_deck_set(b_list)
    expected = 0.70 * 70.0 + 0.20 * 40.0 + 0.10 * 100.0
    assert math.isclose(set_score.total_score, expected, abs_tol=1e-9)
    assert set_score.archetype_diversity == pytest.approx(1.0)


def test_form_slot_dedup_champion_exclusion_and_arena_capped_denominator() -> None:
    ps = _neutral_playstyle(target_level=16.0)

    # Duplicate hero IDs and a base Champion listed in required_hero_card_ids.
    cards_with_champ = (*_HOG_26[:7], 26000065)  # 26000065 = Mighty Miner (Champion)
    profile_10plus = _make_profile(
        card_ids=cards_with_champ,
        evo_levels={27000000: 1, 26000010: 1, 26000014: 2},
    )
    dup_hero_deck = _base_hog_deck(
        card_ids=cards_with_champ,
        required_evo_card_ids=(27000000, 27000000),
        required_hero_card_ids=(26000014, 26000014, 26000065),
    )
    b_dup = evaluate_deck(dup_hero_deck, profile_10plus, ps, meta_percentile=0.5)
    assert b_dup.active_evolutions == (27000000,)
    assert b_dup.active_heroes == (26000014,)
    assert 26000065 not in b_dup.missing_heroes
    assert b_dup.evo_tower_score == pytest.approx(1.0)

    # Arena 3-4 (1 Evo slot only): owning 1 Evo achieves E = 1.0 even if meta deck lists 2E+1H.
    full_meta_deck = _base_hog_deck(
        required_evo_card_ids=(27000000, 26000010),
        required_hero_card_ids=(26000014,),
    )
    arena3_profile = _make_profile(evo_levels={27000000: 1}).model_copy(
        update={"trophies": 900}
    )
    b_a3 = evaluate_deck(full_meta_deck, arena3_profile, ps, meta_percentile=0.5)
    assert b_a3.active_evolutions == (27000000,)
    assert b_a3.evo_tower_score == pytest.approx(1.0)

    # Arena 5-9 (1 Evo + 1 Hero slot): filling both achieves E = 1.0 even if meta deck lists 2E+1H.
    arena6_profile = _make_profile(evo_levels={27000000: 1, 26000014: 2}).model_copy(
        update={"trophies": 2000}
    )
    b_a6 = evaluate_deck(full_meta_deck, arena6_profile, ps, meta_percentile=0.5)
    assert b_a6.active_evolutions == (27000000,)
    assert b_a6.active_heroes == (26000014,)
    assert b_a6.evo_tower_score == pytest.approx(1.0)

    # Champion Evolution (Archer Queen 26000072) uses 1 Evo + 1 Hero/Champ = 2 of 3 slots
    # in Arena 10+, leaving the Wild slot open for 1 unrelated valid Hero.
    from cr_agent.scoring.evaluator import _cap_active_forms

    evos_aq, heroes_aq = _cap_active_forms(
        (26000072,),
        (26000014, 26000014, 26000072),
        {26000072},
        (2, 2, 3),
    )
    assert evos_aq == (26000072,)
    assert heroes_aq == (26000014,)


def test_alternative_owned_evos_and_heroes_partial_credit_and_slot_ordering() -> None:
    from cr_agent.optimizer import build_deck_copy_url

    ps = _neutral_playstyle(target_level=16.0)
    deck = _base_hog_deck(
        required_evo_card_ids=(27000000, 26000010),  # Cannon, Skeletons
        required_hero_card_ids=(),
    )

    # 2 exact meta Evos -> 1.0 match ratio (evo_tower_score = 1.0)
    b_two_exact = evaluate_deck(
        deck,
        _make_profile(evo_levels={27000000: 1, 26000010: 1}),
        ps,
        meta_percentile=0.5,
    )
    # 1 exact (Cannon) + 1 alt owned Evo (Ice Spirit) in same 8 cards -> 1.75 / 2 = 0.875
    b_one_exact_one_alt = evaluate_deck(
        deck,
        _make_profile(evo_levels={27000000: 1, 26000030: 1}),
        ps,
        meta_percentile=0.5,
    )
    # 1 exact (Cannon) + 0 alt Evos -> 1.0 / 2 = 0.50
    b_one_exact_only = evaluate_deck(
        deck,
        _make_profile(evo_levels={27000000: 1}),
        ps,
        meta_percentile=0.5,
    )

    # Strict ordering blending 0.55 * meta_form_match + 0.45 * slot_fill (Arena 10+: 3 slots).
    assert b_two_exact.evo_tower_score == pytest.approx(0.70 * (0.55 * 1.0 + 0.45 * (2 / 3)) + 0.30)
    assert b_one_exact_one_alt.evo_tower_score == pytest.approx(
        0.70 * (0.55 * 0.875 + 0.45 * (2 / 3)) + 0.30
    )
    assert b_one_exact_only.evo_tower_score == pytest.approx(
        0.70 * (0.55 * 0.50 + 0.45 * (1 / 3)) + 0.30
    )
    assert (
        b_two_exact.evo_tower_score
        > b_one_exact_one_alt.evo_tower_score
        > b_one_exact_only.evo_tower_score
    )

    assert b_one_exact_one_alt.active_evolutions == (27000000, 26000030)
    assert b_one_exact_one_alt.active_heroes == ()
    assert b_one_exact_one_alt.missing_evolutions == (26000010,)

    # Copy URL places exact Cannon Evo in Slot 1 and alternative Ice Spirit Evo in Wild Slot 3.
    copy_url = build_deck_copy_url(
        deck.card_ids,
        deck.tower_troop_id,
        active_evolutions=b_one_exact_one_alt.active_evolutions,
        active_heroes=b_one_exact_one_alt.active_heroes,
    )
    deck_param = copy_url.split("deck=", maxsplit=1)[1].split("&", maxsplit=1)[0]
    deck_cards = [int(cid) for cid in deck_param.split(";")]
    assert deck_cards[0] == 27000000  # Slot 1: Evo Cannon
    assert deck_cards[2] == 26000030  # Slot 3 (Wild): Alt Evo Ice Spirit

    # Prefer Evolutions over Heroes and higher normalized card level among alternatives.
    pref_deck = _base_hog_deck(
        required_evo_card_ids=(27000000, 26000010),
        required_hero_card_ids=(26000014,),
    )
    pref_profile = _make_profile(
        norm_levels={26000030: 14, 26000038: 16},  # Ice Golem Lv16 > Ice Spirit Lv14
        evo_levels={
            27000000: 1,  # exact Evo
            26000030: 1,  # alt Evo (Lv14)
            26000038: 1,  # alt Evo (Lv16) -> should beat Ice Spirit for 2nd Evo slot
            26000021: 2,  # alt Hero Hog Rider -> fills open Hero/Champ slot
            28000000: 2,  # alt Hero Fireball -> capped out (total 3 slots full)
        },
    )
    b_pref = evaluate_deck(pref_deck, pref_profile, ps, meta_percentile=0.5)
    assert b_pref.active_evolutions == (27000000, 26000038)
    assert b_pref.active_heroes == (26000021,)
    assert len(b_pref.active_evolutions) + len(b_pref.active_heroes) == 3

    # Arena 5-9 (1 Evo + 1 Hero/Champ, max 2 total) caps alternative forms too.
    mid_profile = pref_profile.model_copy(update={"trophies": 2000})
    b_mid = evaluate_deck(pref_deck, mid_profile, ps, meta_percentile=0.5)
    assert b_mid.active_evolutions == (27000000,)
    assert b_mid.active_heroes == (26000021,)
    assert len(b_mid.active_evolutions) + len(b_mid.active_heroes) == 2

    # Arena 3-4 (1 Evo only, 0 Heroes) never slots alternative Heroes.
    low_profile = _make_profile(evo_levels={26000030: 1, 26000021: 2}).model_copy(
        update={"trophies": 900}
    )
    b_low = evaluate_deck(pref_deck, low_profile, ps, meta_percentile=0.5)
    assert b_low.active_evolutions == (26000030,)
    assert b_low.active_heroes == ()
    assert b_low.evo_tower_score == pytest.approx(0.70 * (0.55 * 0.75 + 0.45 * 1.0) + 0.30)

    # 2026 3-slot cap with Champion reserves Hero/Champ slot; alt Evo beats alt Hero for Wild.
    champ_cards = (*_HOG_26[:7], 26000065)  # 26000065 = Mighty Miner (Champion)
    champ_deck = _base_hog_deck(
        card_ids=champ_cards,
        required_evo_card_ids=(27000000, 26000010),
        required_hero_card_ids=(26000014,),
    )
    champ_profile = _make_profile(
        card_ids=champ_cards,
        evo_levels={27000000: 1, 26000030: 1, 26000021: 2},
    )
    b_champ = evaluate_deck(champ_deck, champ_profile, ps, meta_percentile=0.5)
    assert b_champ.active_evolutions == (27000000, 26000030)
    assert b_champ.active_heroes == ()
    assert b_champ.evo_tower_score == pytest.approx(0.70 * (0.55 * 0.875 + 0.45 * 1.0) + 0.30)


def test_smart_owned_tower_troop_selection_and_copy_url() -> None:
    from cr_agent.optimizer import build_deck_copy_url

    ps = _neutral_playstyle(target_level=16.0)
    cannoneer_id = 159000001
    royal_chef_id = 159000004
    cannoneer_deck = _base_hog_deck(
        deck_id="cannoneer_hog",
        tower_troop_id=cannoneer_id,
    )

    # Player owns only Tower Princess Lv16 (NO Cannoneer) -> still feasible, auto-selects Princess.
    tp_only_profile = _make_profile(tt_id=DEFAULT_TOWER_TROOP_ID, tt_norm_level=16)
    assert check_deck_feasibility(cannoneer_deck, tp_only_profile).feasible is True
    b_tp = evaluate_deck(cannoneer_deck, tp_only_profile, ps, meta_percentile=0.5)
    assert b_tp.tower_troop_id == DEFAULT_TOWER_TROOP_ID
    # 0 active Evos/Heroes leaves 3/3 Arena 10+ slots empty -> 0.70 * (0.55*1.0 + 0.45*0) + 0.30
    assert b_tp.evo_tower_score == pytest.approx(0.685)
    copy_url = build_deck_copy_url(
        b_tp.card_ids,
        b_tp.tower_troop_id,
        active_evolutions=b_tp.active_evolutions,
        active_heroes=b_tp.active_heroes,
    )
    assert copy_url.endswith(f"&tt={DEFAULT_TOWER_TROOP_ID}")

    # Player owns under-leveled Cannoneer Lv12 + maxed Tower Princess Lv16 -> picks Princess.
    mixed_support = [
        {
            "id": cannoneer_id,
            "name": "Cannoneer",
            "level": 12 - 5,  # epic offset 5 -> normalized Lv12
            "maxLevel": 11,
            "rarity": "epic",
        },
        {
            "id": DEFAULT_TOWER_TROOP_ID,
            "name": "Tower Princess",
            "level": 16,
            "maxLevel": 16,
            "rarity": "common",
        },
    ]
    from cr_agent.models import TowerTroop

    mixed_profile = tp_only_profile.model_copy(
        update={"support_cards": [TowerTroop.model_validate(s) for s in mixed_support]}
    )
    b_mixed = evaluate_deck(cannoneer_deck, mixed_profile, ps, meta_percentile=0.5)
    assert b_mixed.tower_troop_id == DEFAULT_TOWER_TROOP_ID

    # LEVEL_CAPPED ignores tower level deficit so listed Cannoneer Lv12 wins via synergy + bonus.
    b_capped = evaluate_deck(
        cannoneer_deck,
        mixed_profile,
        ps,
        meta_percentile=0.5,
        mode=ScoringMode.LEVEL_CAPPED,
    )
    assert b_capped.tower_troop_id == cannoneer_id

    # Under-leveled resolved Tower Princess Lv15 triggers Tower Troop breakpoint check.
    tp_15_profile = _make_profile(tt_id=DEFAULT_TOWER_TROOP_ID, tt_norm_level=15)
    b_tp15 = evaluate_deck(_base_hog_deck(), tp_15_profile, ps, meta_percentile=0.5)
    assert b_tp15.tower_troop_id == DEFAULT_TOWER_TROOP_ID
    assert b_tp15.breakpoint_report is not None
    assert any("Tower Princess Lv15" in a.summary for a in b_tp15.breakpoint_report.alerts)

    # Heavy beatdown deck with maxed Royal Chef selects Royal Chef over Tower Princess.
    beatdown_cards = (
        26000009,  # Golem (epic)
        26000048,  # Night Witch (legendary)
        26000015,  # Baby Dragon (epic)
        26000063,  # Electro Dragon (epic)
        26000035,  # Lumberjack (legendary)
        28000012,  # Tornado (epic)
        28000007,  # Lightning (epic)
        28000015,  # Barbarian Barrel (epic)
    )
    bd_profile = PlayerProfile.model_validate(
        {
            "tag": "#2PP",
            "name": "ChefTester",
            "expLevel": 60,
            "kingTowerLevel": 16,
            "trophies": 9000,
            "bestTrophies": 9000,
            "wins": 500,
            "losses": 500,
            "battleCount": 1000,
            "cards": [
                {
                    "id": cid,
                    "name": f"C{cid}",
                    "level": 16 - (8 if cid in {26000048, 26000035} else 5),
                    "maxLevel": 8 if cid in {26000048, 26000035} else 11,
                    "rarity": "legendary" if cid in {26000048, 26000035} else "epic",
                }
                for cid in beatdown_cards
            ],
            "supportCards": [
                {
                    "id": DEFAULT_TOWER_TROOP_ID,
                    "name": "Tower Princess",
                    "level": 16,
                    "maxLevel": 16,
                    "rarity": "common",
                },
                {
                    "id": royal_chef_id,
                    "name": "Royal Chef",
                    "level": 16 - 8,
                    "maxLevel": 8,
                    "rarity": "legendary",
                },
            ],
        }
    )
    golem_deck = MetaDeck(
        deck_id="golem_chef",
        name="Golem Beatdown",
        card_ids=beatdown_cards,
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        wins=270,
        matches=500,
    )
    b_bd = evaluate_deck(golem_deck, bd_profile, ps, meta_percentile=0.5)
    # Royal Chef (1.00) now beats Tower Princess (0.95 + 0.02 meta bonus = 0.97) on beatdown!
    golem_chef_deck = golem_deck.model_copy(update={"tower_troop_id": royal_chef_id})
    b_bd_chef = evaluate_deck(golem_chef_deck, bd_profile, ps, meta_percentile=0.5)
    assert b_bd.tower_troop_id == royal_chef_id
    assert b_bd_chef.tower_troop_id == royal_chef_id
    assert b_bd_chef.evo_tower_score == pytest.approx(0.685)


def test_win_condition_floor_penalty_crushes_severe_deficit() -> None:
    from cr_agent.scoring import DEFAULT_LEVEL_DECAY_LAMBDA

    deck = _base_hog_deck()
    ps = _neutral_playstyle(target_level=16.0)
    b_minus_1 = evaluate_deck(
        deck,
        _make_profile(norm_levels={26000021: 15}),  # Hog Rider -1
        ps,
        meta_percentile=0.5,
    )
    b_minus_2 = evaluate_deck(
        deck,
        _make_profile(norm_levels={26000021: 14}),  # Hog Rider -2 (no extra floor penalty)
        ps,
        meta_percentile=0.5,
    )
    b_minus_5 = evaluate_deck(
        deck,
        _make_profile(norm_levels={26000021: 11}),  # Hog Rider -5 (steep floor penalty!)
        ps,
        meta_percentile=0.5,
    )

    base_minus_5 = math.exp(-DEFAULT_LEVEL_DECAY_LAMBDA * b_minus_5.weighted_deficit)
    expected_floor = math.exp(-0.28 * ((5.0 - 2.0) ** 1.5))
    assert b_minus_5.level_score == pytest.approx(base_minus_5 * expected_floor, abs=1e-9)
    assert b_minus_2.level_score == pytest.approx(
        math.exp(-DEFAULT_LEVEL_DECAY_LAMBDA * b_minus_2.weighted_deficit),
        abs=1e-9,
    )
    assert b_minus_5.level_score < 0.25 * b_minus_1.level_score
    assert b_minus_5.total_score < b_minus_1.total_score - 20.0

    # LEVEL_CAPPED remains exempt from win-condition floor penalty.
    b_capped_max = evaluate_deck(
        deck,
        _make_profile(),
        ps,
        meta_percentile=0.5,
        mode=ScoringMode.LEVEL_CAPPED,
    )
    b_capped_minus_5 = evaluate_deck(
        deck,
        _make_profile(norm_levels={26000021: 11}),
        ps,
        meta_percentile=0.5,
        mode=ScoringMode.LEVEL_CAPPED,
    )
    assert b_capped_minus_5.total_score == pytest.approx(b_capped_max.total_score)


def test_minion_giant_triggers_win_condition_floor_penalty() -> None:
    minion_giant = 26000107
    mg_cards = (
        26000000,  # Knight
        26000010,  # Skeletons
        26000023,  # Ice Wizard
        26000049,  # Bats
        minion_giant,
        27000000,  # Cannon
        28000007,  # Lightning
        28000015,  # Barbarian Barrel
    )
    mg_deck = _base_hog_deck(deck_id="mg_cycle", card_ids=mg_cards)
    ps = _neutral_playstyle(target_level=16.0)
    b_mg_16 = evaluate_deck(mg_deck, _make_profile(card_ids=mg_cards), ps, meta_percentile=0.5)
    b_mg_11 = evaluate_deck(
        mg_deck,
        _make_profile(card_ids=mg_cards, norm_levels={minion_giant: 11}),
        ps,
        meta_percentile=0.5,
    )
    base_11 = math.exp(-0.35 * b_mg_11.weighted_deficit)
    expected_floor = math.exp(-0.28 * ((5.0 - 2.0) ** 1.5))
    assert b_mg_11.level_score == pytest.approx(base_11 * expected_floor, abs=1e-9)
    assert b_mg_11.level_score < 0.25 * b_mg_16.level_score


def test_level_capped_returns_empty_breakpoint_report() -> None:
    deck = _base_hog_deck()
    ps = _neutral_playstyle(target_level=16.0)
    profile = _make_profile(norm_levels={26000021: 11, 28000011: 12}, tt_norm_level=14)
    capped = evaluate_deck(
        deck,
        profile,
        ps,
        meta_percentile=0.5,
        mode=ScoringMode.LEVEL_CAPPED,
    )
    assert capped.breakpoint_report is not None
    assert capped.breakpoint_report.alerts == ()
    assert capped.breakpoint_report.critical_count == 0
    assert capped.breakpoint_report.total_penalty == 0.0


def test_min_card_level_seasonal_boost_without_mutating_profile() -> None:
    deck = _base_hog_deck()
    ps = _neutral_playstyle(target_level=16.0)
    # Hog Rider Lv11 (-5), The Log Lv12 (-4), rest Lv16.
    profile = _make_profile(norm_levels={26000021: 11, 28000011: 12})
    unboosted = evaluate_deck(deck, profile, ps, meta_percentile=0.5)
    boosted = evaluate_deck(deck, profile, ps, meta_percentile=0.5, min_card_level=15)

    # Boosted cards act as Lv15 (deficit 1.0 each), eliminating the -5 WC floor penalty.
    assert boosted.level_deficits[26000021] == pytest.approx(1.0)
    assert boosted.level_deficits[28000011] == pytest.approx(1.0)
    assert boosted.level_score > unboosted.level_score
    # Boosted Lv15 The Log still triggers the Lv15 vs Lv16 Princess/Dart Goblin fatal miss decay.
    assert boosted.total_score > unboosted.total_score + 18.0
    # Boosted Lv15 The Log still triggers the Lv15 vs Lv16 Princess/Dart Goblin breakpoint!
    assert boosted.breakpoint_report is not None
    assert any("The Log Lv15" in a.summary for a in boosted.breakpoint_report.alerts)
    # Original profile levels remain completely untouched.
    by_id = {c.id: c.normalized_level for c in profile.cards}
    assert by_id[26000021] == 11
    assert by_id[28000011] == 12

    with pytest.raises(ValueError, match="min_card_level"):
        evaluate_deck(deck, profile, ps, meta_percentile=0.5, min_card_level=0)


def test_severe_support_deficit_penalty_and_war_balanced_preset() -> None:
    from cr_agent.scoring import WAR_BALANCED_PRESET, WEIGHT_PRESETS

    assert WAR_BALANCED_PRESET.level > WEIGHT_PRESETS[ScoringMode.HIGH_LADDER].level

    deck = _base_hog_deck()
    ps = _neutral_playstyle(target_level=16.0)
    # Even 1 severely under-leveled non-WC support card (-3) triggers the -3+ floor penalty.
    one_low = evaluate_deck(
        deck,
        _make_profile(norm_levels={26000014: 13}),
        ps,
        meta_percentile=0.5,
    )
    # 2 under-leveled non-WC support cards (-3 each) stack the penalty cleanly.
    two_low = evaluate_deck(
        deck,
        _make_profile(norm_levels={26000014: 13, 27000000: 13}),
        ps,
        meta_percentile=0.5,
    )
    from cr_agent.domain.interactions import BREAKPOINT_DECAY_RATE

    base_one_low = math.exp(-0.35 * one_low.weighted_deficit) * math.exp(
        -BREAKPOINT_DECAY_RATE
        * (one_low.breakpoint_report.total_penalty if one_low.breakpoint_report else 0.0)
    )
    base_two_low = math.exp(-0.35 * two_low.weighted_deficit) * math.exp(
        -BREAKPOINT_DECAY_RATE
        * (two_low.breakpoint_report.total_penalty if two_low.breakpoint_report else 0.0)
    )
    assert one_low.level_score == pytest.approx(base_one_low * math.exp(-0.18 * 1.0), abs=1e-9)
    assert two_low.level_score == pytest.approx(base_two_low * math.exp(-0.18 * 2.0), abs=1e-9)
    assert two_low.level_score < one_low.level_score


def test_fatal_small_spell_miss_extra_decay() -> None:
    from cr_agent.domain.interactions import BREAKPOINT_DECAY_RATE

    deck = _base_hog_deck()
    ps = _neutral_playstyle(target_level=16.0)
    # The Log Lv15 fails to kill Lv16 Princess / Dart Goblin -> triggers extra exp(-0.16) decay.
    log_15 = evaluate_deck(
        deck,
        _make_profile(norm_levels={28000011: 15}),
        ps,
        meta_percentile=0.5,
    )
    assert log_15.breakpoint_report is not None
    base_log_15 = math.exp(-0.35 * log_15.weighted_deficit) * math.exp(
        -BREAKPOINT_DECAY_RATE * log_15.breakpoint_report.total_penalty
    )
    assert log_15.level_score == pytest.approx(base_log_15 * math.exp(-0.16), abs=1e-9)


def test_severe_anti_synergy_penalizes_ml_blended_synergy() -> None:
    bad_no_spell = (
        26000000,
        26000001,
        26000002,
        26000003,
        26000004,
        26000005,
        26000006,
        26000007,
    )
    bad_deck = _base_hog_deck(deck_id="bad_no_spell", card_ids=bad_no_spell)
    profile = _make_profile(card_ids=bad_no_spell)
    ps = _neutral_playstyle(target_level=16.0)

    class _ConstantMlScorer:
        def score(self, _deck: MetaDeck) -> float:
            return 0.60

    b_bad = evaluate_deck(
        bad_deck,
        profile,
        ps,
        meta_percentile=0.5,
        synergy_scorer=_ConstantMlScorer(),
    )
    assert b_bad.synergy_report is not None
    raw_blend = 0.75 * 0.60 + 0.25 * b_bad.synergy_report.domain_synergy_score
    assert b_bad.synergy_score < raw_blend - 0.07


def test_mirror_uses_high_level_sensitivity() -> None:
    from cr_agent.domain.cards import LEVEL_SENSITIVITY_WIN_CON, get_card_metadata

    assert get_card_metadata(28000006).level_sensitivity == pytest.approx(LEVEL_SENSITIVITY_WIN_CON)


def test_corpus_percentiles_invariant_under_substituted_variants() -> None:
    d1 = _base_hog_deck(deck_id="d1", wins=300, matches=500)
    d2 = _base_hog_deck(deck_id="d2", wins=260, matches=500)
    d3 = _base_hog_deck(deck_id="d3", wins=220, matches=500)
    base_pct = compute_corpus_percentiles([d1, d2, d3])

    swaps = [
        MetaDeck(
            deck_id=f"d1__swap_{i}",
            name=f"Swap {i}",
            card_ids=d1.card_ids,
            wins=d1.wins,
            matches=d1.matches,
            is_substituted=True,
            substitutions_count=1,
        )
        for i in range(6)
    ]
    expanded_pct = compute_corpus_percentiles([d1, d2, d3, *swaps])
    for did in ("d1", "d2", "d3"):
        assert expanded_pct[did] == pytest.approx(base_pct[did], abs=1e-12)
    for sw in swaps:
        assert expanded_pct[sw.deck_id] == pytest.approx(base_pct["d1"], abs=1e-12)


def test_fatal_small_spell_miss_ignores_spear_goblins_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cr_agent.scoring.evaluator as evaluator_mod
    from cr_agent.domain.interactions import BreakpointAlert, BreakpointReport

    deck = _base_hog_deck()
    profile = _make_profile(norm_levels={28000011: 15})
    ps = _neutral_playstyle(target_level=16.0)

    def _fake_spear_only(_cards: object, _levels: object, _target: float) -> BreakpointReport:
        alert = BreakpointAlert(
            card_id=28000011,
            card_name="The Log",
            player_level=15,
            target_level=16,
            severity="critical",
            summary="The Log Lv15 fails to kill Lv16 Spear Goblins (214 HP)",
            penalty=1.6,
        )
        return BreakpointReport(alerts=(alert,), total_penalty=1.6, critical_count=1)

    monkeypatch.setattr(evaluator_mod, "analyze_deck_breakpoints", _fake_spear_only)
    res = evaluate_deck(deck, profile, ps, meta_percentile=0.5, mode=ScoringMode.GENERAL)
    expected_no_extra = math.exp(
        -evaluator_mod.DEFAULT_LEVEL_DECAY_LAMBDA * res.weighted_deficit
    ) * math.exp(-evaluator_mod.BREAKPOINT_DECAY_RATE * 1.6)
    assert res.level_score == pytest.approx(expected_no_extra, abs=1e-9)

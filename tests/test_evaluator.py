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
    if card_id in {28000011, 26000032}:
        return "legendary", 8
    if card_id in {26000065, 26000093}:
        return "champion", 6
    if card_id in {26000021, 26000014, 26000038, 28000000}:
        return "rare", 14
    if card_id in {28000004, 26000006}:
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


def test_level_sensitivity_monotonicity() -> None:
    """A -2 deficit on win-con/Fireball must penalize L(d, P) strictly more than cycle cards."""
    deck = _base_hog_deck()
    ps = _neutral_playstyle(target_level=16.0)

    def _level_score(deficit_card_id: int) -> float:
        profile = _make_profile(norm_levels={deficit_card_id: 14})
        return evaluate_deck(deck, profile, ps, meta_percentile=0.5).level_score

    score_hog = _level_score(26000021)  # Hog Rider (r=1.5)
    score_fireball = _level_score(28000000)  # Fireball (r=1.5)
    score_musk = _level_score(26000014)  # Musketeer (r=1.0)
    score_skeletons = _level_score(26000010)  # Skeletons (r=0.5)
    score_ice_spirit = _level_score(26000030)  # Ice Spirit (r=0.5)

    assert score_hog == pytest.approx(score_fireball)
    assert score_skeletons == pytest.approx(score_ice_spirit)
    assert score_hog < score_musk < score_skeletons
    assert score_fireball < score_musk < score_ice_spirit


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
    assert wrong_bit.evo_tower_score == pytest.approx(none_owned.evo_tower_score)
    assert none_owned.evo_tower_score < partial_owned.evo_tower_score < all_owned.evo_tower_score
    assert all_owned.evo_tower_score == pytest.approx(1.0)
    assert all_owned.active_evolutions == (27000000, 26000010)
    assert all_owned.active_heroes == (26000014,)


def test_empirical_bayes_percentiles_and_level_capped_mode() -> None:
    assert empirical_bayes_win_rate(0, 0) == pytest.approx(0.5)
    assert empirical_bayes_win_rate(30, 30) == pytest.approx(0.75)

    d_low = _base_hog_deck(deck_id="low", wins=200, matches=500)
    d_mid = _base_hog_deck(deck_id="mid", wins=250, matches=500)
    d_high = _base_hog_deck(deck_id="high", wins=300, matches=500)
    pct = compute_corpus_percentiles([d_low, d_mid, d_high])
    assert pct["low"] == pytest.approx(0.0)
    assert pct["mid"] == pytest.approx(0.5)
    assert pct["high"] == pytest.approx(1.0)

    ties = compute_corpus_percentiles(
        [d_mid, _base_hog_deck(deck_id="mid2", wins=250, matches=500)]
    )
    assert ties["mid"] == pytest.approx(0.5)
    assert ties["mid2"] == pytest.approx(0.5)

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
    assert b.synergy_score == pytest.approx(0.42)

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

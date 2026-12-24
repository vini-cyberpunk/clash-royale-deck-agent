"""Offline unit tests for battlelog playstyle profiling."""

from __future__ import annotations

import math
from typing import Any

import pytest

from cr_agent.domain import DeckArchetype
from cr_agent.models import BattleLogEntry, PlayerProfile
from cr_agent.profiler import (
    DEFAULT_MEAN_ELIXIR,
    DEFAULT_TARGET_LEVEL,
    compute_target_level,
    profile_playstyle,
)

_HOG_26 = [26000021, 26000014, 27000000, 26000038, 26000030, 26000010, 28000000, 28000011]
_GOLEM_NW = [26000009, 26000048, 26000015, 26000035, 28000012, 28000007, 28000015, 26000039]


def _make_profile(
    *,
    king_tower_level: int | None = 15,
    card_levels: list[int] | None = None,
) -> PlayerProfile:
    cards: list[dict[str, Any]] = []
    if card_levels is not None:
        for idx, level in enumerate(card_levels):
            cards.append(
                {
                    "id": 26000000 + idx,
                    "name": f"Card{idx}",
                    "level": level,
                    "maxLevel": 16,
                    "rarity": "common",
                }
            )
    return PlayerProfile.model_validate(
        {
            "tag": "#2PP",
            "name": "Tester",
            "expLevel": 55,
            "kingTowerLevel": king_tower_level,
            "trophies": 9000,
            "bestTrophies": 9000,
            "wins": 100,
            "losses": 100,
            "battleCount": 200,
            "cards": cards,
            "supportCards": [],
        }
    )


def _make_battle(
    *,
    battle_time: str,
    battle_type: str = "pathOfLegend",
    team_tag: str = "#2PP",
    opp_tag: str = "#8XYZ",
    team_cards: list[int] = _HOG_26,
    opp_cards: list[int] = _GOLEM_NW,
    team_crowns: int = 2,
    opp_crowns: int = 1,
    is_2v2: bool = False,
) -> BattleLogEntry:
    def _part(tag: str, crowns: int, cids: list[int]) -> dict[str, Any]:
        return {
            "tag": tag,
            "name": tag,
            "crowns": crowns,
            "cards": [
                {
                    "id": cid,
                    "name": f"C{cid}",
                    "level": 15,
                    "maxLevel": 16,
                    "rarity": "common",
                }
                for cid in cids
            ],
            "supportCards": [
                {
                    "id": 159000000,
                    "name": "Tower Princess",
                    "level": 15,
                    "maxLevel": 16,
                    "rarity": "common",
                }
            ],
        }

    team = [_part(team_tag, team_crowns, team_cards)]
    opp = [_part(opp_tag, opp_crowns, opp_cards)]
    if is_2v2:
        team.append(_part("#MATE", team_crowns, team_cards))
        opp.append(_part("#FOE2", opp_crowns, opp_cards))
    return BattleLogEntry.model_validate(
        {
            "type": battle_type,
            "battleTime": battle_time,
            "deckSelection": "collection",
            "gameMode": {"id": 72000006, "name": "Ladder"},
            "team": team,
            "opponent": opp,
        }
    )


def test_compute_target_level_prefers_king_tower_then_p75_then_default() -> None:
    profile_with_kt = _make_profile(king_tower_level=14, card_levels=[16] * 32)
    assert compute_target_level(profile_with_kt) == 14.0

    # Top 32 levels: 24 cards at 12, 8 cards at 16 => 75th percentile is 12..16 interpolated.
    levels = [16] * 8 + [12] * 24 + [8] * 10
    profile_no_kt = _make_profile(king_tower_level=None, card_levels=levels)
    expected_p75 = 12.0 + 0.25 * (16.0 - 12.0)  # sorted asc index 23.25 -> 23 is 12, 24 is 16
    assert compute_target_level(profile_no_kt) == pytest.approx(expected_p75)

    empty_profile = _make_profile(king_tower_level=None, card_levels=[])
    assert compute_target_level(empty_profile) == DEFAULT_TARGET_LEVEL


def test_profile_playstyle_neutral_fallback_for_empty_and_sparse_logs() -> None:
    profile = _make_profile(king_tower_level=13)
    empty_ps = profile_playstyle(profile, [])
    assert empty_ps.is_neutral_fallback is True
    assert empty_ps.matches_analyzed == 0
    assert empty_ps.wins_analyzed == 0
    assert empty_ps.mean_elixir == DEFAULT_MEAN_ELIXIR
    assert empty_ps.comfort_card_ids == frozenset()
    assert math.isclose(sum(empty_ps.archetype_affinity.values()), 1.0, abs_tol=1e-9)

    single_match = [_make_battle(battle_time="20261224T050000.000Z")]
    sparse_ps = profile_playstyle(profile, single_match, min_battles_for_signal=3)
    assert sparse_ps.is_neutral_fallback is True
    assert sparse_ps.matches_analyzed == 1
    assert sparse_ps.wins_analyzed == 1


def test_profile_playstyle_win_weighted_and_filters_non_1v1_and_boat_battles() -> None:
    profile = _make_profile(king_tower_level=15)
    battles = [
        # Won Hog 2.6 (cycle)
        _make_battle(
            battle_time="20261224T051000.000Z",
            team_cards=_HOG_26,
            team_crowns=2,
            opp_crowns=1,
        ),
        # Won Hog 2.6 (player appears in opponent slot with 'O' tag typo check)
        _make_battle(
            battle_time="20261224T050500.000Z",
            team_tag="#8XYZ",
            opp_tag="#2PP",
            team_cards=_GOLEM_NW,
            opp_cards=_HOG_26,
            team_crowns=0,
            opp_crowns=1,
        ),
        # Lost Golem (beatdown)
        _make_battle(
            battle_time="20261224T050000.000Z",
            team_cards=_GOLEM_NW,
            team_crowns=0,
            opp_crowns=3,
        ),
        # Ignored: boatBattle
        _make_battle(
            battle_time="20261224T052000.000Z",
            battle_type="boatBattle",
            team_cards=_GOLEM_NW,
            team_crowns=3,
            opp_crowns=0,
        ),
        # Ignored: 2v2
        _make_battle(
            battle_time="20261224T052500.000Z",
            team_cards=_GOLEM_NW,
            team_crowns=3,
            opp_crowns=0,
            is_2v2=True,
        ),
    ]

    ps = profile_playstyle(profile, battles)
    assert ps.is_neutral_fallback is False
    assert ps.matches_analyzed == 3
    assert ps.wins_analyzed == 2
    assert math.isclose(sum(ps.archetype_affinity.values()), 1.0, abs_tol=1e-9)
    assert (
        ps.archetype_affinity[DeckArchetype.CYCLE]
        > ps.archetype_affinity[DeckArchetype.BEATDOWN]
    )
    assert ps.comfort_card_ids == frozenset(_HOG_26)
    # 2.6 Hog (2.625) dominated wins over Golem (4.125)
    assert ps.mean_elixir < 3.2

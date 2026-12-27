"""Offline unit tests for strict competitive mode filtering and match-pool routing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cr_agent.domain import classify_match_pool, is_standard_competitive_match
from cr_agent.models import BattleLogEntry

_FIXTURES_DIR = Path(__file__).parent / "fixtures"
_DECK_A = [26000021, 26000014, 27000000, 26000038, 26000030, 26000010, 28000000, 28000011]
_DECK_B = [26000009, 26000048, 26000015, 26000035, 28000012, 28000007, 28000015, 26000039]


def _make_entry(
    *,
    battle_type: str = "pathOfLegend",
    game_mode_name: str = "Ranked1v1",
    deck_selection: str | None = "collection",
    team_level: int = 16,
    opp_level: int = 16,
    team_tt_level: int | None = 16,
    opp_tt_level: int | None = 16,
    modifiers: list[Any] | None = None,
    is_2v2: bool = False,
    duplicate_card: bool = False,
) -> BattleLogEntry:
    def _part(tag: str, deck: list[int], lvl: int, tt_lvl: int | None) -> dict[str, Any]:
        cards = [
            {
                "id": deck[0] if (duplicate_card and idx == 1) else cid,
                "name": f"C{cid}",
                "level": lvl,
                "maxLevel": 16,
                "rarity": "common",
            }
            for idx, cid in enumerate(deck)
        ]
        support = (
            [
                {
                    "id": 159000000,
                    "name": "Tower Princess",
                    "level": tt_lvl,
                    "maxLevel": 16,
                    "rarity": "common",
                }
            ]
            if tt_lvl is not None
            else []
        )
        return {"tag": tag, "name": tag, "crowns": 2, "cards": cards, "supportCards": support}

    team = [_part("#AAA", _DECK_A, team_level, team_tt_level)]
    opp = [_part("#BBB", _DECK_B, opp_level, opp_tt_level)]
    if is_2v2:
        team.append(_part("#CCC", _DECK_A, team_level, team_tt_level))
        opp.append(_part("#DDD", _DECK_B, opp_level, opp_tt_level))

    return BattleLogEntry.model_validate(
        {
            "type": battle_type,
            "battleTime": "20261224T053012.000Z",
            "deckSelection": deck_selection,
            "gameMode": {"id": 72000323, "name": game_mode_name},
            "team": team,
            "opponent": opp,
            "modifiers": modifiers,
        }
    )


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"game_mode_name": "ChaosMode_1v1"}, "Chaos Mode"),
        ({"game_mode_name": "7xElixir_Ladder"}, "7x Elixir"),
        ({"game_mode_name": "TripleDraft_1v1"}, "Draft"),
        ({"game_mode_name": "MegaDraft_Challenge"}, "Mega Draft"),
        ({"game_mode_name": "RageBattle"}, "Rage"),
        ({"game_mode_name": "SuddenDeath_1v1"}, "Sudden Death"),
        ({"game_mode_name": "Touchdown_Event"}, "Touchdown"),
        ({"game_mode_name": "MirrorBattle"}, "Mirror"),
        ({"game_mode_name": "RampUp_1v1"}, "Ramp Up"),
        ({"game_mode_name": "Heist_1v1"}, "Heist"),
        ({"game_mode_name": "MergeTactics"}, "Merge"),
        ({"game_mode_name": "Party_1v1"}, "Party"),
        ({"is_2v2": True}, "2v2"),
        ({"modifiers": [{"tag": "#AAA", "modifiers": ["RoyalHogs3"]}]}, "modifiers-tagged"),
        ({"deck_selection": "eventDeck"}, "eventDeck selection"),
        ({"deck_selection": "draft"}, "draft deck selection"),
        ({"deck_selection": None}, "missing deck selection"),
        ({"battle_type": "tutorial"}, "non-allowlisted tutorial type"),
        ({"battle_type": "boatBattle"}, "boatBattle type"),
        ({"battle_type": "friendly"}, "friendly type"),
        ({"battle_type": "trail", "game_mode_name": "ChaosMode_1v1"}, "trail with gimmick mode"),
        (
            {"battle_type": "trail", "game_mode_name": "Showdown_Friendly"},
            "trail Showdown_Friendly",
        ),
        ({"team_tt_level": None}, "missing tower troop on pathOfLegend"),
        ({"duplicate_card": True}, "duplicate card ID"),
    ],
)
def test_non_standard_modes_strictly_excluded(kwargs: dict[str, Any], reason: str) -> None:
    entry = _make_entry(**kwargs)
    assert is_standard_competitive_match(entry) is False, f"Should exclude {reason}"
    assert classify_match_pool(entry) == "excluded", f"Should exclude {reason}"


@pytest.mark.parametrize(
    ("battle_type", "game_mode_name", "team_lvl", "opp_lvl", "expected_pool"),
    [
        ("pathOfLegend", "Ranked1v1", 16, 16, "equal_level"),
        ("pathOfLegend", "Ranked1v1", 14, 14, "equal_level"),
        ("challenge", "ClassicChallenge", 11, 11, "equal_level"),
        ("challenge", "GrandChallenge", 11, 10, "equal_level"),
        ("PvP", "Ladder", 16, 16, "equal_level"),
        ("PvP", "Ladder", 15, 13, "unequal_level"),
        ("trail", "Ladder", 16, 15, "unequal_level"),
        ("riverRacePvP", "CW_Battle_1v1", 16, 14, "unequal_level"),
        ("riverRaceDuel", "CW_Duel_1v1", 15, 16, "unequal_level"),
        ("riverRaceDuelColosseum", "CW_Duel_1v1", 14, 15, "unequal_level"),
    ],
)
def test_standard_modes_classified_into_correct_pool(
    battle_type: str,
    game_mode_name: str,
    team_lvl: int,
    opp_lvl: int,
    expected_pool: str,
) -> None:
    entry = _make_entry(
        battle_type=battle_type,
        game_mode_name=game_mode_name,
        team_level=team_lvl,
        opp_level=opp_lvl,
        team_tt_level=team_lvl,
        opp_tt_level=opp_lvl,
    )
    assert is_standard_competitive_match(entry) is True
    assert classify_match_pool(entry) == expected_pool


def test_real_battlelog_fixture_event_matches_are_excluded() -> None:
    entries = [
        BattleLogEntry.model_validate(item)
        for item in json.loads((_FIXTURES_DIR / "battlelog.json").read_text(encoding="utf-8"))
    ]
    assert entries
    assert all(not is_standard_competitive_match(entry) for entry in entries)
    assert all(classify_match_pool(entry) == "excluded" for entry in entries)


def test_riverracepvp_empty_support_cards_allowed_for_profiling_not_ml() -> None:
    entry = _make_entry(
        battle_type="riverRacePvP",
        game_mode_name="CW_Battle_1v1",
        team_tt_level=None,
        opp_tt_level=None,
    )
    assert is_standard_competitive_match(entry) is True
    assert classify_match_pool(entry) == "excluded"

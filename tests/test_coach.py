"""Offline unit tests for DeckCoachAgent constraint parsing, offline mode, and LLM mocks."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

import httpx
import pytest
import respx

from cr_agent.agent import CoachTools, DeckCoachAgent, parse_constraints_from_message
from cr_agent.domain import DeckArchetype
from cr_agent.models import BattleLogEntry, PlayerProfile
from cr_agent.optimizer import GameFormat, load_seed_meta_decks
from cr_agent.profiler import profile_playstyle
from cr_agent.scoring import ScoringMode

_FIXTURES_DIR = Path(__file__).parent / "fixtures"
_APP_PATH = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def _make_tools() -> CoachTools:
    player = PlayerProfile.model_validate(
        json.loads((_FIXTURES_DIR / "player.json").read_text(encoding="utf-8"))
    )
    battlelog = [
        BattleLogEntry.model_validate(entry)
        for entry in json.loads((_FIXTURES_DIR / "battlelog.json").read_text(encoding="utf-8"))
    ]
    return CoachTools(player, profile_playstyle(player, battlelog), load_seed_meta_decks())


def test_parse_constraints_longest_card_match_and_intents() -> None:
    intent = parse_constraints_from_message(
        "ladder push, no Royal Giant, ban siege, must include Hog Rider, show upgrades top 2"
    )
    assert intent.mode is ScoringMode.LADDER_PUSH
    assert 26000024 in intent.excluded_cards  # Royal Giant
    assert 26000003 not in intent.excluded_cards  # Giant must NOT match substring!
    assert DeckArchetype.SIEGE in intent.excluded_archetypes
    assert 26000021 in intent.must_include_cards  # Hog Rider
    assert intent.wants_roadmap is True
    assert intent.top_k == 2

    # Multi-card ban ("ban giant and hog") bans BOTH Giant and Hog Rider.
    multi = parse_constraints_from_message("ban giant and hog, show decks with evo knight")
    assert 26000003 in multi.excluded_cards  # Giant
    assert 26000021 in multi.excluded_cards  # Hog Rider
    assert 26000000 in multi.must_include_cards or multi.wants_roadmap is False
    # Bare "evo" must NOT trigger full upgrade roadmap computation.
    assert multi.wants_roadmap is False

    # Multi-archetype ban ("ban siege and graveyard") bans BOTH archetypes.
    multi_arch = parse_constraints_from_message("ban siege and graveyard, which evo next?")
    assert DeckArchetype.SIEGE in multi_arch.excluded_archetypes
    assert DeckArchetype.GRAVEYARD in multi_arch.excluded_archetypes
    assert multi_arch.wants_roadmap is True

    # Multi-format detection keywords.
    ladder = parse_constraints_from_message("best ranked deck right now")
    assert ladder.game_format is GameFormat.LADDER
    assert ladder.top_k == 3

    seasonal = parse_constraints_from_message("build my seasonal arena 2 lineup")
    assert seasonal.game_format is GameFormat.SEASONAL_ARENA
    assert seasonal.top_k == 3

    two_decks = parse_constraints_from_message("give me 2 decks", default_format=GameFormat.LADDER)
    assert two_decks.game_format is GameFormat.SEASONAL_ARENA

    war = parse_constraints_from_message(
        "crown series duel lineup", default_format=GameFormat.LADDER
    )
    assert war.game_format is GameFormat.CLAN_WAR


def test_coach_tools_multi_format_ladder_and_seasonal() -> None:
    tools = _make_tools()
    ladder_res = tools.recommend_four_decks(game_format="ladder", mode="general")
    assert ladder_res.status == "OPTIMAL"
    assert len(ladder_res.solutions[0].decks) == 1
    assert ladder_res.solutions[0].unique_card_count == 8

    seasonal_res = tools.recommend_four_decks(game_format="seasonal_arena", mode="general")
    assert seasonal_res.status == "OPTIMAL"
    assert len(seasonal_res.solutions[0].decks) == 2
    assert seasonal_res.solutions[0].unique_card_count == 16

    agent = DeckCoachAgent(tools, force_offline=True)
    resp = agent.chat("best ranked ladder deck, show upgrades")
    assert resp.constraints_applied["game_format"] == "ladder"
    assert resp.recommendation is not None
    assert len(resp.recommendation.solutions) == 3
    assert resp.recommendation.solutions[0].unique_card_count == 8
    assert resp.roadmap is not None


def test_coach_agent_offline_deterministic_mode() -> None:
    agent = DeckCoachAgent(_make_tools(), force_offline=True)
    resp = agent.chat("general mode, ban siege, must include Hog Rider, show upgrade roadmap")
    assert resp.provider_used == "offline_deterministic"
    assert "recommend_four_decks" in resp.tool_calls
    assert "compute_upgrade_roadmap" in resp.tool_calls
    assert resp.recommendation is not None
    assert resp.recommendation.solutions
    chosen = resp.recommendation.solutions[0].decks
    assert len({cid for d in chosen for cid in d.card_ids}) == 32
    assert 26000021 in {cid for d in chosen for cid in d.card_ids}
    assert DeckArchetype.SIEGE not in {d.archetype for d in chosen}
    assert resp.roadmap is not None
    assert "Q_set" in resp.reply
    assert "Overall Upgrade Priorities" in resp.reply
    assert "archs" in resp.reply


def test_coach_agent_mocked_gemini_and_openai_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = _make_tools()
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    gemini_payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "name": "recommend_four_decks",
                                "args": {"mode": "general", "top_k": 1},
                            }
                        },
                        {"text": "Recommended 4 disjoint decks from tool output."},
                    ]
                }
            }
        ]
    }
    with (
        respx.mock(assert_all_called=True) as mock_router,
        httpx.Client() as http_client,
    ):
        route = mock_router.post(
            "https://generativelanguage.googleapis.com/v1beta/models/"
            "gemini-2.5-flash:generateContent"
        ).mock(return_value=httpx.Response(200, json=gemini_payload))
        resp = DeckCoachAgent(tools, http_client=http_client).chat("Build 4 decks")

    assert route.calls.last.request.headers.get("x-goog-api-key") == "fake-gemini-key"
    assert "key=" not in str(route.calls.last.request.url)

    assert resp.provider_used == "gemini"
    assert resp.tool_calls == ("recommend_four_decks",)
    assert resp.recommendation is not None
    assert len(resp.recommendation.solutions) == 1

    # Verify OpenAI-compatible path and graceful offline fallback on 500 error.
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")
    openai_payload = {
        "choices": [
            {
                "message": {
                    "content": "Here is your optimal 4-deck lineup.",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "recommend_four_decks",
                                "arguments": json.dumps({"mode": "level_capped", "top_k": 1}),
                            }
                        }
                    ],
                }
            }
        ]
    }
    with (
        respx.mock(assert_all_called=True) as mock_router,
        httpx.Client() as http_client,
    ):
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=openai_payload)
        )
        oai_resp = DeckCoachAgent(tools, http_client=http_client).chat("Tournament decks")

    assert oai_resp.provider_used == "openai_compatible"
    assert oai_resp.tool_calls == ("recommend_four_decks",)

    with (
        respx.mock(assert_all_called=True) as mock_router,
        httpx.Client() as http_client,
    ):
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(500, text="boom")
        )
        fallback = DeckCoachAgent(tools, http_client=http_client).chat("general decks")

    assert fallback.provider_used == "offline_deterministic"


def test_streamlit_app_compiles() -> None:
    compiled = py_compile.compile(str(_APP_PATH), doraise=True)
    assert compiled is not None


def test_parse_ampersand_bans_and_high_ladder_preservation() -> None:
    amp = parse_constraints_from_message(
        "Ban Mega Knight & Elixir Golem",
        default_mode=ScoringMode.HIGH_LADDER,
        default_format=GameFormat.CLAN_WAR,
    )
    assert 26000055 in amp.excluded_cards  # Mega Knight
    assert 26000067 in amp.excluded_cards  # Elixir Golem

    keep_hl = parse_constraints_from_message(
        "Build my best Ladder deck",
        default_mode=ScoringMode.HIGH_LADDER,
        default_format=GameFormat.CLAN_WAR,
    )
    assert keep_hl.mode is ScoringMode.HIGH_LADDER
    assert keep_hl.game_format is GameFormat.LADDER

    explicit_hl = parse_constraints_from_message(
        "high ladder deck with miner",
        default_mode=ScoringMode.GENERAL,
        default_format=GameFormat.CLAN_WAR,
    )
    assert explicit_hl.mode is ScoringMode.HIGH_LADDER
    assert 26000032 in explicit_hl.must_include_cards


def test_coach_tools_respects_ui_scoring_override_and_base_bans() -> None:
    from cr_agent.scoring.evaluator import WAR_BALANCED_PRESET

    player = PlayerProfile.model_validate(
        json.loads((_FIXTURES_DIR / "player.json").read_text(encoding="utf-8"))
    )
    battlelog = [
        BattleLogEntry.model_validate(entry)
        for entry in json.loads((_FIXTURES_DIR / "battlelog.json").read_text(encoding="utf-8"))
    ]
    tools = CoachTools(
        player,
        profile_playstyle(player, battlelog),
        load_seed_meta_decks(),
        scoring_mode_override=WAR_BALANCED_PRESET,
        base_excluded_cards=frozenset({26000021}),
    )
    res = tools.recommend_four_decks(game_format=GameFormat.CLAN_WAR, mode=ScoringMode.HIGH_LADDER)
    assert res.solutions
    assert 26000021 not in {cid for d in res.solutions[0].decks for cid in d.card_ids}


def test_parse_log_bait_ban_does_not_ban_the_log_or_override_general_mode() -> None:
    intent = parse_constraints_from_message(
        "Build a deck for ladder without log bait",
        default_mode=ScoringMode.GENERAL,
        default_format=GameFormat.CLAN_WAR,
    )
    assert intent.game_format is GameFormat.LADDER
    assert intent.mode is ScoringMode.GENERAL
    assert DeckArchetype.BAIT in intent.excluded_archetypes
    assert 28000011 not in intent.excluded_cards  # The Log must NOT be banned!

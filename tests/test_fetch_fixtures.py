"""Offline unit tests for scripts/fetch_fixtures.py sanitization and persistence."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import respx

from cr_agent.api.client import ClashRoyaleClient, ClashRoyaleSettings


def _load_fetch_fixtures_module() -> ModuleType:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "fetch_fixtures.py"
    spec = importlib.util.spec_from_file_location("fetch_fixtures", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sanitize_preserves_gameplay_data_and_scrubs_identities(
    sample_player_payload: dict[str, Any],
    sample_battlelog_payload: list[dict[str, Any]],
) -> None:
    mod = _load_fetch_fixtures_module()
    clan_map: dict[str, tuple[str, str]] = {}

    player = mod.sanitize_player_payload(sample_player_payload, clan_map=clan_map)
    battles = mod.sanitize_battlelog_payload(
        sample_battlelog_payload,
        target_player_tag="#2pp",
        clan_map=clan_map,
    )

    assert player["tag"] == "#PLAYER001"
    assert player["name"] == "Player One"
    assert player["clan"]["tag"] == "#CLAN001"
    assert player["clan"]["name"] == "Clan 1"
    assert battles[0]["team"][0]["tag"] == "#PLAYER001"
    assert battles[0]["team"][0]["clan"]["tag"] == "#CLAN001"
    assert battles[0]["opponent"][0]["tag"] == "#OPP001"
    assert battles[0]["opponent"][0]["name"] == "Opponent 1"
    assert battles[0]["opponent"][0]["clan"]["tag"] == "#CLAN002"

    # Original dicts must not be mutated and card metadata must stay untouched.
    assert sample_player_payload["tag"] == "#2PP"
    assert player["cards"][0]["evolutionLevel"] == 1
    assert player["cards"][0]["level"] == 16


def test_sanitize_battlelog_scrubs_modifiers_and_event_tags(
    sample_battlelog_payload: list[dict[str, Any]],
) -> None:
    mod = _load_fetch_fixtures_module()
    payload = [dict(sample_battlelog_payload[0])]
    payload[0]["eventTag"] = "#80PQ290U"
    payload[0]["modifiers"] = [
        {"tag": "#2PP", "modifiers": []},
        {"tag": "#8XYZ", "modifiers": []},
        {"tag": "#9UNK", "modifiers": []},
    ]

    battles = mod.sanitize_battlelog_payload(payload, target_player_tag="#2PP")
    assert battles[0]["eventTag"] == "#EVENT001"
    assert [m["tag"] for m in battles[0]["modifiers"]] == [
        "#PLAYER001",
        "#OPP001",
        "#MOD001",
    ]


async def test_capture_fixtures_writes_sanitized_files(
    tmp_path: Path,
    api_settings: ClashRoyaleSettings,
    sample_player_payload: dict[str, Any],
    sample_battlelog_payload: list[dict[str, Any]],
    sample_cards_payload: dict[str, Any],
) -> None:
    mod = _load_fetch_fixtures_module()
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get("https://proxy.royaleapi.dev/v1/players/%232PP").mock(
            return_value=httpx.Response(200, json=sample_player_payload)
        )
        mock_router.get("https://proxy.royaleapi.dev/v1/players/%232PP/battlelog").mock(
            return_value=httpx.Response(200, json=sample_battlelog_payload)
        )
        mock_router.get("https://proxy.royaleapi.dev/v1/cards").mock(
            return_value=httpx.Response(200, json=sample_cards_payload)
        )
        async with ClashRoyaleClient(api_settings) as client:
            profile, battles, catalog = await mod.capture_fixtures(
                player_tag="#2pp",
                output_dir=tmp_path,
                sanitize=True,
                client=client,
            )

    assert profile.tag == "#PLAYER001"
    assert len(battles) == 1
    assert len(catalog.items) == 2

    saved_player = json.loads((tmp_path / "player.json").read_text(encoding="utf-8"))
    saved_battlelog = json.loads((tmp_path / "battlelog.json").read_text(encoding="utf-8"))
    saved_cards = json.loads((tmp_path / "cards.json").read_text(encoding="utf-8"))

    assert "RealPlayerName" not in json.dumps(saved_player)
    assert "SecretOpponent" not in json.dumps(saved_battlelog)
    assert "RealClanName" not in json.dumps(saved_battlelog)
    assert saved_cards["supportItems"][1]["name"] == "Dagger Duchess"

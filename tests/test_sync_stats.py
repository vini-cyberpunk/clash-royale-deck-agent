"""Offline respx-mocked tests for scripts/sync_card_stats.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import sync_card_stats as sync  # noqa: E402


def _make_sample_stats(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = {
        "patch_version": "2026-10-balance-lv16",
        "base_level": 11,
        "spells": {
            "28000011": {
                "name": "The Log",
                "damage_per_wave": 266,
                "waves": 1,
                "ground_only": True,
            }
        },
        "tower_troops": {
            "159000000": {
                "name": "Tower Princess",
                "damage": 109,
            }
        },
        "troops": {
            "26000014": {
                "name": "Musketeer",
                "hp": 720,
                "shield_hp": 0,
            },
            "26000025": {
                "name": "Guards",
                "hp": 81,
                "shield_hp": 240,
            },
        },
    }
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def _wiki_response(pages: list[dict[str, Any]]) -> dict[str, Any]:
    return {"query": {"pages": pages}}


def _page(title: str, content: str) -> dict[str, Any]:
    return {
        "title": title,
        "revisions": [{"slots": {"main": {"content": content}}}],
    }


def test_is_within_guardrail_bounds() -> None:
    assert sync.is_within_guardrail(100, 140) is True
    assert sync.is_within_guardrail(100, 60) is True
    assert sync.is_within_guardrail(100, 141) is False
    assert sync.is_within_guardrail(100, 59) is False
    assert sync.is_within_guardrail(100, 0) is False
    assert sync.is_within_guardrail(100, -50) is False


@respx.mock
def test_sync_updates_valid_stats_and_respects_dry_run(tmp_path: Path) -> None:
    stats_file = tmp_path / "card_stats_lv11.json"
    original = _make_sample_stats(stats_file)

    respx.get(sync.MEDIAWIKI_API_URL).mock(
        return_value=httpx.Response(
            200,
            json=_wiki_response([
                _page("The Log", "{{SpellStats|damage_lv11 = 272}}"),
                _page("Tower Princess", "|-\n| 11 || 114\n"),
                _page("Musketeer", "|-\n| 11\n| 735\n"),
                _page("Guards", "| 11 || 84 || 245"),
            ]),
        )
    )

    # Dry-run reports diffs without modifying the file.
    dry_changes = sync.sync_card_stats(stats_file, dry_run=True)
    assert len(dry_changes) == 5
    assert json.loads(stats_file.read_text(encoding="utf-8")) == original

    # Live run applies all validated diffs and updates patch_version.
    changes = sync.sync_card_stats(stats_file, dry_run=False)
    assert len(changes) == 5
    updated = json.loads(stats_file.read_text(encoding="utf-8"))
    assert updated["spells"]["28000011"]["damage_per_wave"] == 272
    assert updated["tower_troops"]["159000000"]["damage"] == 114
    assert updated["troops"]["26000014"]["hp"] == 735
    assert updated["troops"]["26000025"]["hp"] == 84
    assert updated["troops"]["26000025"]["shield_hp"] == 245
    assert updated["patch_version"].endswith("-auto-sync")


@respx.mock
def test_sync_anti_vandalism_rejects_spikes_and_non_positive(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stats_file = tmp_path / "card_stats_lv11.json"
    original = _make_sample_stats(stats_file)

    respx.get(sync.MEDIAWIKI_API_URL).mock(
        return_value=httpx.Response(
            200,
            json=_wiki_response([
                _page("The Log", "{{SpellStats|damage_lv11 = 9999}}"),  # +3659% vandal spike
                _page("Tower Princess", "| 11 || 0"),  # zero
                _page("Musketeer", "| 11 || -500"),  # negative
                _page("Guards", "| 11 || 81 || 50"),  # -79% shield drop
            ]),
        )
    )

    with caplog.at_level("WARNING", logger="sync_card_stats"):
        changes = sync.sync_card_stats(stats_file, dry_run=False)

    assert changes == []
    assert json.loads(stats_file.read_text(encoding="utf-8")) == original
    assert len(caplog.records) == 4
    assert all("REJECTED" in rec.message for rec in caplog.records)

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
            "28000000": {
                "name": "Fireball",
                "damage_per_wave": 689,
                "waves": 1,
            },
            "28000001": {
                "name": "Arrows",
                "damage_per_wave": 122,
                "waves": 3,
            },
        },
        "tower_troops": {
            "159000000": {
                "name": "Tower Princess",
                "damage": 109,
            },
            "159000001": {
                "name": "Cannoneer",
                "damage": 399,
            },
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


def _html_table(headers: list[str], rows: list[list[str]]) -> str:
    th_html = "".join(f'<th scope="col">{h}<br /><span>icon</span></th>' for h in headers)
    tr_html = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return (
        '<div class="mw-parser-output">'
        '<table class="wikitable" id="unit-attributes-table">'
        "<tr><th>Cost</th><th>Rarity</th></tr><tr><td>4</td><td>Rare</td></tr>"
        "</table>"
        '<table class="wikitable" id="unit-statistics-table">'
        f"<tr>{th_html}</tr>{tr_html}"
        "</table></div>"
    )


def _mock_parse_route(pages_html: dict[str, str]) -> respx.Route:
    def _handler(request: httpx.Request) -> httpx.Response:
        page = request.url.params.get("page", "")
        html = pages_html.get(page)
        if html is None:
            return httpx.Response(200, json={"error": {"code": "missingtitle"}})
        return httpx.Response(200, json={"parse": {"title": page, "text": html}})

    return respx.get(sync.MEDIAWIKI_API_URL).mock(side_effect=_handler)


def test_is_within_guardrail_bounds() -> None:
    assert sync.is_within_guardrail(100, 140) is True
    assert sync.is_within_guardrail(100, 60) is True
    assert sync.is_within_guardrail(100, 141) is False
    assert sync.is_within_guardrail(100, 59) is False
    assert sync.is_within_guardrail(100, 0) is False
    assert sync.is_within_guardrail(100, -50) is False


def test_parsers_use_column_headers_and_never_return_level_or_tower_hp() -> None:
    fireball_html = _html_table(
        ["Level", "Area Damage", "Crown Tower Damage"],
        [["10", "625", "145"], ["11", "688", "159"], ["12", "757", "175"]],
    )
    arrows_html = _html_table(
        ["Level", "Area Damage", "Crown Tower Damage"],
        [["10", "111 x3 (333)", "28 x3 (84)"], ["11", "124 x3 (372)", "31 x3 (93)"]],
    )
    barb_barrel_html = _html_table(
        ["Level", "Barbarian Barrel Area Damage", "Hitpoints", "Damage", "Damage Per Second"],
        [["11", "215", "670", "191", "146"]],
    )
    guards_html = _html_table(
        ["Level", "Hitpoints", "Shield Hitpoints", "Damage", "Damage per second"],
        [["10", "74", "233", "106", "106"], ["11", "81", "256", "117", "117"]],
    )
    goblin_gang_html = _html_table(
        [
            "Level",
            "Goblin Hitpoints",
            "Goblin Damage",
            "Goblin Damage per second",
            "Spear Goblin Hitpoints",
            "Spear Goblin Damage",
            "Spear Goblin Damage per second",
        ],
        [["11", "202", "120", "109", "133", "81", "47"]],
    )
    tower_princess_html = _html_table(
        ["Level", "Hitpoints", "Damage", "Damage Per Second"],
        [["10", "2,786", "99", "124"], ["11", "3,052", "109", "136"]],
    )

    assert sync.parse_spell_damage_from_html(fireball_html) == 688
    assert sync.parse_spell_damage_from_html(arrows_html) == 124
    assert sync.parse_spell_damage_from_html(barb_barrel_html) == 215
    assert sync.parse_troop_stats_from_html(guards_html, expects_shield=True) == (81, 256)
    assert sync.parse_troop_stats_from_html(goblin_gang_html, expects_shield=False) == (202, None)
    assert sync.parse_tower_damage_from_html(tower_princess_html) == 109


@respx.mock
def test_sync_updates_valid_stats_and_respects_dry_run(tmp_path: Path) -> None:
    stats_file = tmp_path / "card_stats_lv11.json"
    original = _make_sample_stats(stats_file)

    _mock_parse_route({
        "Fireball": _html_table(
            ["Level", "Area Damage", "Crown Tower Damage"],
            [["11", "688", "159"]],
        ),
        "Arrows": _html_table(
            ["Level", "Area Damage", "Crown Tower Damage"],
            [["11", "122 x3 (366)", "31 x3 (93)"]],
        ),
        "Tower Princess": _html_table(
            ["Level", "Hitpoints", "Damage", "Damage Per Second"],
            [["11", "3,052", "114", "143"]],
        ),
        "Cannoneer": _html_table(
            ["Level", "Hitpoints", "Damage", "Damage per second"],
            [["11", "2,616", "320", "145"]],
        ),
        "Musketeer": _html_table(
            ["Level", "Hitpoints", "Damage", "Damage Per Second"],
            [["11", "721", "217", "217"]],
        ),
        "Guards": _html_table(
            ["Level", "Hitpoints", "Shield Hitpoints", "Damage", "Damage per second"],
            [["11", "81", "256", "117", "117"]],
        ),
    })

    # Dry-run reports diffs without modifying the file.
    dry_changes = sync.sync_card_stats(stats_file, dry_run=True)
    assert len(dry_changes) == 5
    assert json.loads(stats_file.read_text(encoding="utf-8")) == original

    # Live run applies all validated diffs and updates patch_version.
    changes = sync.sync_card_stats(stats_file, dry_run=False)
    assert len(changes) == 5
    updated = json.loads(stats_file.read_text(encoding="utf-8"))
    assert updated["spells"]["28000000"]["damage_per_wave"] == 688
    assert updated["spells"]["28000001"]["damage_per_wave"] == 122  # unchanged
    assert updated["tower_troops"]["159000000"]["damage"] == 114
    assert updated["tower_troops"]["159000001"]["damage"] == 320
    assert updated["troops"]["26000014"]["hp"] == 721
    assert updated["troops"]["26000025"]["hp"] == 81
    assert updated["troops"]["26000025"]["shield_hp"] == 256
    assert updated["patch_version"].endswith("-auto-sync")


@respx.mock
def test_sync_anti_vandalism_rejects_spikes_and_non_positive(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stats_file = tmp_path / "card_stats_lv11.json"
    original = _make_sample_stats(stats_file)

    _mock_parse_route({
        "Fireball": _html_table(
            ["Level", "Area Damage", "Crown Tower Damage"],
            [["11", "9999", "159"]],  # vandal spike
        ),
        "Arrows": _html_table(
            ["Level", "Area Damage", "Crown Tower Damage"],
            [["11", "122 x3 (366)", "31 x3 (93)"]],  # unchanged
        ),
        "Tower Princess": _html_table(
            ["Level", "Hitpoints", "Damage", "Damage Per Second"],
            [["11", "3,052", "0", "0"]],  # zero damage
        ),
        "Cannoneer": _html_table(
            ["Level", "Hitpoints", "Damage", "Damage per second"],
            [["11", "2,616", "399", "181"]],  # unchanged
        ),
        "Musketeer": _html_table(
            ["Level", "Hitpoints", "Damage", "Damage Per Second"],
            [["11", "-500", "217", "217"]],  # negative HP
        ),
        "Guards": _html_table(
            ["Level", "Hitpoints", "Shield Hitpoints", "Damage", "Damage per second"],
            [["11", "81", "50", "117", "117"]],  # -79% shield drop
        ),
    })

    with caplog.at_level("WARNING", logger="sync_card_stats"):
        changes = sync.sync_card_stats(stats_file, dry_run=False)

    assert changes == []
    updated = json.loads(stats_file.read_text(encoding="utf-8"))
    assert updated["patch_version"] == original["patch_version"]
    assert updated["spells"]["28000000"] == original["spells"]["28000000"]
    assert updated["tower_troops"]["159000000"] == original["tower_troops"]["159000000"]
    assert updated["troops"]["26000014"] == original["troops"]["26000014"]
    assert updated["troops"]["26000025"]["shield_hp"] == original["troops"]["26000025"]["shield_hp"]
    assert "shield_by_level" not in updated["troops"]["26000025"]
    assert len(caplog.records) == 4
    assert all("REJECTED" in rec.message for rec in caplog.records)


def test_troop_attack_and_nova_damage_parsers() -> None:
    witch_html = _html_table(
        [
            "Level",
            "Hitpoints",
            "Area Damage",
            "Damage per second",
            "Skeleton Hitpoints",
            "Skeleton Damage",
            "Skeleton Damage per second",
        ],
        [["11", "839", "135", "122", "81", "81", "73"]],
    )
    dark_prince_html = _html_table(
        [
            "Level",
            "Hitpoints",
            "Shield Hitpoints",
            "Area Damage",
            "Charge Damage",
            "Damage per second",
        ],
        [["11", "1200", "256", "266", "532", "204"]],
    )
    ice_golem_html = _html_table(
        ["Level", "Hitpoints", "Damage", "Damage per second", "Death Damage"],
        [["11", "1315", "92", "36", "92"]],
    )
    ewiz_html = _html_table(
        ["Level", "Hitpoints", "Damage", "Damage per second", "Zap Damage"],
        [["11", "714", "115 x2 (230)", "126", "192"]],
    )
    executioner_html = _html_table(
        ["Level", "Hitpoints", "Area Damage", "Damage per second"],
        [["11", "1280", "168 x2 (336)", "140"]],
    )
    spawn_html = _html_table(
        ["Level", "Hitpoints", "Area Damage", "Spawn Damage", "Damage per second"],
        [["11", "3993", "268", "537", "157"]],
    )

    assert sync.parse_troop_attack_damage_from_html(witch_html) == 135
    assert sync.parse_troop_nova_damage_from_html(witch_html) is None
    assert sync.parse_troop_attack_damage_from_html(dark_prince_html) == 266
    assert sync.parse_troop_nova_damage_from_html(dark_prince_html) is None
    assert sync.parse_troop_nova_damage_from_html(ice_golem_html) == 92
    assert sync.parse_troop_attack_damage_from_html(ewiz_html) == 115
    assert sync.parse_troop_nova_damage_from_html(ewiz_html) == 192
    assert sync.parse_troop_attack_damage_from_html(executioner_html) == 168
    assert sync.parse_troop_nova_damage_from_html(spawn_html) == 537


@respx.mock
def test_sync_swarm_clear_attack_and_nova_with_guardrail(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stats_file = tmp_path / "card_stats_lv11.json"
    data: dict[str, Any] = {
        "patch_version": "2026-12-25-auto-sync",
        "base_level": 11,
        "spells": {},
        "tower_troops": {},
        "troops": {
            "26000038": {
                "name": "Ice Golem",
                "hp": 1315,
                "shield_hp": 0,
                "attack_damage": 0,
                "area_or_nova_damage": 92,
                "targets_air": True,
                "swarm_clear_attacker": True,
            },
            "26000042": {
                "name": "Electro Wizard",
                "hp": 714,
                "shield_hp": 0,
                "attack_damage": 115,
                "area_or_nova_damage": 192,
                "targets_air": True,
                "swarm_clear_attacker": True,
            },
            "26000084": {
                "name": "Electro Spirit",
                "hp": 215,
                "shield_hp": 0,
                "attack_damage": 99,
                "targets_air": True,
                "swarm_clear_attacker": True,
            },
        },
    }
    stats_file.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    _mock_parse_route({
        "Ice Golem": _html_table(
            ["Level", "Hitpoints", "Damage", "Damage per second", "Death Damage"],
            [["11", "1315", "200", "36", "84"]],  # attack_damage=0 skipped; death dmg updated
        ),
        "Electro Wizard": _html_table(
            ["Level", "Hitpoints", "Damage", "Damage per second", "Zap Damage"],
            [["11", "714", "117 x2 (234)", "128", "999"]],  # valid atk, vandal zap spike
        ),
        "Electro Spirit": _html_table(
            ["Level", "Hitpoints", "Damage"],
            [["11", "215", "0"]],  # rejected zero damage
        ),
    })

    with caplog.at_level("WARNING", logger="sync_card_stats"):
        changes = sync.sync_card_stats(stats_file, dry_run=False)

    updated = json.loads(stats_file.read_text(encoding="utf-8"))
    assert updated["troops"]["26000038"]["attack_damage"] == 0
    assert updated["troops"]["26000038"]["area_or_nova_damage"] == 84
    assert updated["troops"]["26000042"]["attack_damage"] == 117
    assert updated["troops"]["26000042"]["area_or_nova_damage"] == 192  # kept
    assert updated["troops"]["26000084"]["attack_damage"] == 99  # kept
    assert len(changes) == 2
    assert len(caplog.records) == 2
    assert all("REJECTED" in rec.message for rec in caplog.records)


def test_multi_level_parser_and_verify_stats_table(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from cr_agent.domain.interactions import (
        CardStatsTable,
        SpellBaseStats,
        TowerTroopBaseStats,
        TroopBaseStats,
    )

    fireball_html = _html_table(
        ["Level", "Area Damage", "Crown Tower Damage"],
        [
            ["10", "625", "145"],
            ["11", "688", "159"],
            ["12", "757", "175"],
            ["13", "832", "193"],
            ["14", "915", "212"],
            ["15", "1,007", "233"],
            ["16", "1,108", "256"],
        ],
    )
    assert sync.parse_spell_damage_by_level_from_html(fireball_html) == {
        11: 688,
        12: 757,
        13: 832,
        14: 915,
        15: 1007,
        16: 1108,
    }

    valid_table = CardStatsTable(
        patch_version="verify-ok",
        base_level=11,
        spells={
            28000000: SpellBaseStats(
                name="Fireball",
                damage_per_wave=688,
                damage_by_level={11: 688, 12: 757, 13: 832, 14: 915, 15: 1007, 16: 1108},
            ),
        },
        tower_troops={
            159000000: TowerTroopBaseStats(
                name="Tower Princess",
                damage=109,
                hit_speed=0.8,
                damage_by_level={11: 109, 12: 119, 13: 131, 14: 144, 15: 158, 16: 173},
            ),
        },
        troops={
            26000010: TroopBaseStats(
                name="Skeletons",
                hp=81,
                hp_by_level={11: 81, 12: 89, 13: 98, 14: 108, 15: 118, 16: 130},
            ),
        },
    )
    assert sync.verify_stats_table(valid_table) == []

    # Non-monotonic drop and > 3% drift from scale_stat(stat[11], lv) are both caught.
    bad_table = CardStatsTable(
        patch_version="verify-bad",
        base_level=11,
        spells={
            28000000: SpellBaseStats(
                name="Fireball",
                damage_per_wave=688,
                damage_by_level={11: 688, 12: 757, 13: 700, 14: 915, 15: 1007, 16: 1200},
            ),
        },
        tower_troops={},
        troops={
            26000013: TroopBaseStats(
                name="Bomber",
                hp=304,
                attack_damage=212,
                attack_by_level={11: 212, 12: 248, 13: 272, 14: 299, 15: 329, 16: 362},
            ),
        },
    )
    errors = sync.verify_stats_table(bad_table)
    assert any("non-monotonic" in e for e in errors)
    assert any("drifts" in e and "Fireball" in e for e in errors)
    assert any("drifts" in e and "Bomber" in e for e in errors)

    # --verify-only CLI exits 0 on valid table and 1 on invalid table.
    runner = CliRunner()
    valid_path = tmp_path / "valid.json"
    valid_path.write_text(valid_table.model_dump_json(indent=2), encoding="utf-8")
    ok_res = runner.invoke(sync.app, ["--stats-path", str(valid_path), "--verify-only"])
    assert ok_res.exit_code == 0
    assert "passed" in ok_res.stdout

    bad_path = tmp_path / "bad.json"
    bad_path.write_text(bad_table.model_dump_json(indent=2), encoding="utf-8")
    bad_res = runner.invoke(sync.app, ["--stats-path", str(bad_path), "--verify-only"])
    assert bad_res.exit_code == 1
    assert "FAILED" in bad_res.output


@respx.mock
def test_sync_skips_single_failing_card_and_updates_valid_cards(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stats_file = tmp_path / "card_stats_lv11.json"
    original = _make_sample_stats(stats_file)

    # Fireball has a non-monotonic wiki row (Lv12=757, Lv13=700) inside ±40% guardrail;
    # Musketeer has a valid update (720 -> 721) and MUST still be synced!
    _mock_parse_route({
        "Fireball": _html_table(
            ["Level", "Area Damage", "Crown Tower Damage"],
            [
                ["11", "689", "159"],
                ["12", "757", "175"],
                ["13", "700", "193"],
                ["14", "915", "212"],
            ],
        ),
        "Musketeer": _html_table(
            ["Level", "Hitpoints", "Damage", "Damage Per Second"],
            [
                ["11", "721", "217", "217"],
                ["12", "793", "238", "238"],
            ],
        ),
    })

    with caplog.at_level("WARNING", logger="sync_card_stats"):
        changes = sync.sync_card_stats(stats_file, dry_run=False)

    updated = json.loads(stats_file.read_text(encoding="utf-8"))
    assert updated["spells"]["28000000"] == original["spells"]["28000000"]
    assert updated["troops"]["26000014"]["hp"] == 721
    assert len(changes) == 1
    assert changes[0].card_name == "Musketeer"
    assert any("SKIPPED" in rec.message and "Fireball" in rec.message for rec in caplog.records)


@respx.mock
def test_sync_card_stats_refuses_to_write_unverified_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stats_file = tmp_path / "card_stats_lv11.json"
    original = _make_sample_stats(stats_file)

    _mock_parse_route({
        "Musketeer": _html_table(
            ["Level", "Hitpoints", "Damage", "Damage Per Second"],
            [["11", "721", "217", "217"]],
        ),
    })
    monkeypatch.setattr(sync, "verify_stats_table", lambda _table: ["synthetic global error"])

    with pytest.raises(ValueError, match="verification failed"):
        sync.sync_card_stats(stats_file, dry_run=False)
    assert json.loads(stats_file.read_text(encoding="utf-8")) == original

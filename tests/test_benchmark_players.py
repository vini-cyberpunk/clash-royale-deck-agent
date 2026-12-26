"""Offline unit tests for scripts/benchmark_players.py and get_clan_members_raw."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import httpx
import pytest
import respx
from pydantic import SecretStr
from typer.testing import CliRunner

from cr_agent.api.client import DEFAULT_BASE_URL, ClashRoyaleClient, ClashRoyaleSettings
from cr_agent.domain import DeckArchetype
from cr_agent.optimizer import GameFormat
from cr_agent.scoring import DEFAULT_TOWER_TROOP_ID, DeckScoreBreakdown

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import benchmark_players as bench  # noqa: E402


def _make_breakdown(
    deck_id: str,
    card_ids: tuple[int, ...],
    *,
    total_score: float,
    meta_score: float,
) -> DeckScoreBreakdown:
    return DeckScoreBreakdown(
        deck_id=deck_id,
        name=deck_id,
        archetype=DeckArchetype.HYBRID,
        card_ids=card_ids,
        tower_troop_id=DEFAULT_TOWER_TROOP_ID,
        avg_elixir=3.5,
        meta_score=meta_score,
        level_score=0.8,
        evo_tower_score=0.8,
        affinity_score=0.5,
        synergy_score=0.8,
        total_score=total_score,
        smoothed_win_rate=0.5,
        weighted_deficit=0.5,
    )


def test_compute_brick_probability_exact_70_hands() -> None:
    # 8 cards all >= 4 elixir: Golem(8), Pekka(7), MK(7), Balloon(5), Hog(4), FB(4), Musk(4), NW(4)
    all_heavy = (
        26000009,
        26000004,
        26000055,
        26000006,
        26000021,
        28000000,
        26000014,
        26000048,
    )
    assert bench.compute_brick_probability(all_heavy) == pytest.approx(1.0)

    # Exactly 4 cards >= 4 elixir and 4 cards < 4 elixir -> 1 / C(8,4) = 1 / 70.
    half_heavy = (
        26000021,  # Hog (4)
        26000014,  # Musk (4)
        28000000,  # Fireball (4)
        26000038,  # Ice Golem (2)
        27000000,  # Cannon (3)
        26000030,  # Ice Spirit (1)
        26000010,  # Skeletons (1)
        26000006,  # Balloon (5)
    )
    assert bench.compute_brick_probability(half_heavy) == pytest.approx(1.0 / 70.0)

    # Only 3 cards >= 4 elixir -> 0 bricked hands.
    light_deck = (
        26000021,  # Hog (4)
        26000014,  # Musk (4)
        28000000,  # Fireball (4)
        26000038,  # Ice Golem (2)
        27000000,  # Cannon (3)
        26000030,  # Ice Spirit (1)
        26000010,  # Skeletons (1)
        28000011,  # Log (2)
    )
    assert bench.compute_brick_probability(light_deck) == pytest.approx(0.0)
    assert bench.compute_brick_probability((26000021, 26000014, 28000000)) == pytest.approx(0.0)


def test_stratify_members_and_trophy_bands() -> None:
    members = [{"tag": f"#P{i}", "trophies": i * 1000} for i in range(1, 11)]
    picked = bench.stratify_members_by_trophies(members, 3)
    assert [m["trophies"] for m in picked] == [1000, 5000, 10000]
    assert len(bench.stratify_members_by_trophies(members, 20)) == 10
    assert bench.stratify_members_by_trophies(members, 1)[0]["trophies"] == 6000
    assert bench.stratify_members_by_trophies([], 5) == []

    assert bench.trophy_band(6999) == "< 7k"
    assert bench.trophy_band(7000) == "7k-11k"
    assert bench.trophy_band(10999) == "7k-11k"
    assert bench.trophy_band(11000) == "11k+"


def test_greedy_and_top_meta_disjoint_baselines() -> None:
    # d_best_q and d_best_meta overlap on card 1; the other 3 decks are disjoint.
    d_best_q = _make_breakdown(
        "best_q", (1, 2, 3, 4, 5, 6, 7, 8), total_score=90.0, meta_score=0.50
    )
    d_best_meta = _make_breakdown(
        "best_meta", (1, 9, 10, 11, 12, 13, 14, 15), total_score=60.0, meta_score=0.99
    )
    d2 = _make_breakdown("d2", (21, 22, 23, 24, 25, 26, 27, 28), total_score=80.0, meta_score=0.80)
    d3 = _make_breakdown("d3", (31, 32, 33, 34, 35, 36, 37, 38), total_score=70.0, meta_score=0.70)
    d4 = _make_breakdown("d4", (41, 42, 43, 44, 45, 46, 47, 48), total_score=65.0, meta_score=0.60)
    pool = [d_best_q, d_best_meta, d2, d3, d4]

    greedy = bench.select_greedy_disjoint(pool, 4)
    assert [d.deck_id for d in greedy] == ["best_q", "d2", "d3", "d4"]
    assert len({cid for d in greedy for cid in d.card_ids}) == 32

    top_meta = bench.select_top_meta_disjoint(pool, 4)
    assert [d.deck_id for d in top_meta] == ["best_meta", "d2", "d3", "d4"]
    assert len({cid for d in top_meta for cid in d.card_ids}) == 32


def test_find_worst_edge_cases_and_report_formatting() -> None:
    fm_ok = bench.FormatMetrics(
        game_format=GameFormat.LADDER,
        feasible=True,
        status="OPTIMAL",
        latency_ms=12.5,
        q_set=85.0,
        min_deck_score=85.0,
        brick_prob=0.20,
        cycle_cost=8.0,
        win_con_deficit=3,
        critical_breakpoints=2,
    )
    fm_infeas = bench.FormatMetrics(
        game_format=GameFormat.CLAN_WAR,
        feasible=False,
        status="INFEASIBLE",
        latency_ms=4.0,
        q_set=None,
        min_deck_score=None,
        brick_prob=None,
        cycle_cost=None,
        win_con_deficit=None,
        critical_breakpoints=None,
    )
    rec = bench.PlayerBenchmarkRecord(
        tag="#ABC",
        name="EdgeTester",
        trophies=6500,
        target_level=14.0,
        formats={
            GameFormat.LADDER: fm_ok,
            GameFormat.SEASONAL_ARENA: bench.FormatMetrics(
                game_format=GameFormat.SEASONAL_ARENA,
                feasible=True,
                status="OPTIMAL",
                latency_ms=15.0,
                q_set=78.0,
                min_deck_score=74.0,
                brick_prob=0.05,
                cycle_cost=7.5,
                win_con_deficit=1,
                critical_breakpoints=0,
            ),
            GameFormat.CLAN_WAR: fm_infeas,
        },
        war_baselines=None,
    )
    cases = bench.find_worst_edge_cases([rec], limit=3)
    assert len(cases) == 2
    assert cases[0].game_format is GameFormat.CLAN_WAR
    assert "INFEASIBLE" in cases[0].reason
    assert "win_con_deficit=3" in cases[1].reason

    report = bench.format_benchmark_report([rec])
    assert "< 7k" in report
    assert "ALL" in report
    assert "War 4-Deck Baseline Lift" in report
    assert "Top 3 Worst Edge Cases" in report


@pytest.mark.asyncio
@respx.mock
async def test_get_clan_members_raw() -> None:
    respx.get(f"{DEFAULT_BASE_URL}/clans/%23CLAN1/members").mock(
        return_value=httpx.Response(
            200,
            json={"items": [{"tag": "#P1", "name": "Alice", "trophies": 9000}]},
        )
    )
    settings = ClashRoyaleSettings(api_token=SecretStr("test-token"))
    async with ClashRoyaleClient(settings=settings) as client:
        members = await client.get_clan_members_raw("#clan1")
    assert len(members) == 1
    assert members[0]["tag"] == "#P1"


def test_benchmark_cli_help() -> None:
    runner = CliRunner()
    result = runner.invoke(bench.app, ["--help"], env={"NO_COLOR": "1", "TERM": "dumb"})
    assert result.exit_code == 0
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "--seed-tag" in plain
    assert "--max-players" in plain
    assert "--mode" in plain
    assert "--expand-variants" in plain

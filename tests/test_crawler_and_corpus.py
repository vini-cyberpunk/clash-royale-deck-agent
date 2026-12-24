"""Offline tests for the async 1-hop BFS crawler and meta-deck corpus builder."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
import respx
from pydantic import SecretStr

from cr_agent.api import ClashRoyaleClient, ClashRoyaleSettings

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
_DECK_A = [26000021, 26000014, 27000000, 26000038, 26000030, 26000010, 28000000, 28000011]
_DECK_B = [26000009, 26000048, 26000015, 26000035, 28000012, 28000007, 28000015, 26000039]


def _load_script(module_name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, _SCRIPTS_DIR / filename)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _battle_payload(
    *,
    battle_time: str,
    tag_team: str,
    tag_opp: str,
    crowns_team: int = 2,
    crowns_opp: int = 1,
    battle_type: str = "pathOfLegend",
    game_mode: str = "Ranked1v1",
    level_team: int = 16,
    level_opp: int = 16,
    deck_selection: str = "collection",
    modifiers: list[Any] | None = None,
) -> dict[str, Any]:
    def _part(tag: str, deck: list[int], crowns: int, lvl: int) -> dict[str, Any]:
        return {
            "tag": tag,
            "name": tag,
            "crowns": crowns,
            "cards": [
                {
                    "id": cid,
                    "name": f"C{cid}",
                    "level": lvl,
                    "maxLevel": 16,
                    "rarity": "common",
                    "evolutionLevel": 1 if idx == 0 else 0,
                }
                for idx, cid in enumerate(deck)
            ],
            "supportCards": [
                {
                    "id": 159000000,
                    "name": "Tower Princess",
                    "level": lvl,
                    "maxLevel": 16,
                    "rarity": "common",
                }
            ],
        }

    return {
        "type": battle_type,
        "battleTime": battle_time,
        "deckSelection": deck_selection,
        "gameMode": {"id": 72000323, "name": game_mode},
        "team": [_part(tag_team, _DECK_A, crowns_team, level_team)],
        "opponent": [_part(tag_opp, _DECK_B, crowns_opp, level_opp)],
        "modifiers": modifiers,
    }


async def test_crawler_1hop_bfs_dedup_filtering_and_resume(tmp_path: Path) -> None:
    collect_mod = _load_script("collect_matches_test_mod", "collect_matches.py")
    output_parquet = tmp_path / "matches.parquet"
    state_file = tmp_path / "matches.state.json"

    settings = ClashRoyaleSettings(
        _env_file=None,
        api_token=SecretStr("synthetic-token"),
        base_url="https://proxy.royaleapi.dev/v1",
        max_retries=0,
    )

    shared_match_from_seed = _battle_payload(
        battle_time="20261224T050000.000Z",
        tag_team="#SEED1",
        tag_opp="#P1",
        crowns_team=2,
        crowns_opp=1,
    )
    # Same match seen from #P1's perspective (flipped order) -> must dedup!
    shared_match_from_opp = _battle_payload(
        battle_time="20261224T050000.000Z",
        tag_team="#P1",
        tag_opp="#SEED1",
        crowns_team=1,
        crowns_opp=2,
    )
    unequal_match = _battle_payload(
        battle_time="20261224T050500.000Z",
        tag_team="#P1",
        tag_opp="#P2",
        battle_type="PvP",
        game_mode="Ladder",
        level_team=16,
        level_opp=14,
    )
    draw_match = _battle_payload(
        battle_time="20261224T051000.000Z",
        tag_team="#SEED1",
        tag_opp="#P1",
        crowns_team=1,
        crowns_opp=1,
    )
    chaos_match = _battle_payload(
        battle_time="20261224T051500.000Z",
        tag_team="#SEED1",
        tag_opp="#C1",
        game_mode="ChaosMode_1v1",
        modifiers=[{"tag": "#SEED1", "modifiers": ["Rage"]}],
    )

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get(
            "https://proxy.royaleapi.dev/v1/locations/global/pathoflegend/players",
            params={"limit": "1"},
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "items": [
                        {"tag": "#SEED1", "name": "S1", "rank": 1, "eloRating": 3100}
                    ]
                },
            )
        )
        seed_route = mock_router.get(
            "https://proxy.royaleapi.dev/v1/players/%23SEED1/battlelog"
        ).mock(
            return_value=httpx.Response(
                200,
                json=[shared_match_from_seed, draw_match, chaos_match],
            )
        )
        opp_route = mock_router.get(
            "https://proxy.royaleapi.dev/v1/players/%23P1/battlelog"
        ).mock(
            return_value=httpx.Response(
                200,
                json=[shared_match_from_opp, unequal_match],
            )
        )

        async with ClashRoyaleClient(settings) as client:
            df = await collect_mod.crawl_matches(
                output_path=output_parquet,
                state_path=state_file,
                seed_limit=1,
                max_players=5,
                concurrency=4,
                checkpoint_every=1,
                client=client,
            )

    assert seed_route.call_count == 1
    assert opp_route.call_count == 1
    assert output_parquet.exists()
    assert state_file.exists()
    assert len(df) == 2
    assert set(df["pool"].tolist()) == {"equal_level", "unequal_level"}

    reloaded = pd.read_parquet(output_parquet)
    assert len(reloaded) == 2

    # Resume run must not re-fetch already visited #SEED1.
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get(
            "https://proxy.royaleapi.dev/v1/locations/global/pathoflegend/players",
            params={"limit": "1"},
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "items": [
                        {"tag": "#SEED1", "name": "S1", "rank": 1, "eloRating": 3100}
                    ]
                },
            )
        )
        async with ClashRoyaleClient(settings) as client:
            resumed_df = await collect_mod.crawl_matches(
                output_path=output_parquet,
                state_path=state_file,
                seed_limit=1,
                max_players=5,
                client=client,
            )
    assert len(resumed_df) == 2


async def test_crawler_raises_when_no_seed_tags_returned(tmp_path: Path) -> None:
    collect_mod = _load_script("collect_matches_empty_seeds_mod", "collect_matches.py")
    settings = ClashRoyaleSettings(
        _env_file=None,
        api_token=SecretStr("synthetic-token"),
        base_url="https://proxy.royaleapi.dev/v1",
        max_retries=0,
    )
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get(
            "https://proxy.royaleapi.dev/v1/locations/global/pathoflegend/players",
            params={"limit": "5"},
        ).mock(return_value=httpx.Response(200, json={"items": []}))
        async with ClashRoyaleClient(settings) as client:
            with pytest.raises(ValueError, match="No seed player tags returned"):
                await collect_mod.crawl_matches(
                    output_path=tmp_path / "matches.parquet",
                    state_path=tmp_path / "matches.state.json",
                    seed_limit=5,
                    client=client,
                )


def test_build_meta_corpus_aggregation_and_loader(tmp_path: Path) -> None:
    corpus_mod = _load_script("build_meta_corpus_test_mod", "build_meta_corpus.py")
    rows = []
    for idx in range(12):
        rows.append(
            {
                "match_id": f"{idx}|#A|#B",
                "battle_time_sec": 1700000000 + idx,
                "pool": "equal_level",
                "deck_a": _DECK_A,
                "deck_b": _DECK_B,
                "evo_a": [_DECK_A[0]],
                "evo_b": [],
                "hero_a": [],
                "hero_b": [],
                "tower_a": 159000000,
                "tower_b": 159000000,
                "winner": 1 if idx < 9 else 0,
            }
        )
    df = pd.DataFrame(rows)
    corpus = corpus_mod.build_meta_corpus(df, pool_filter="equal_level", min_games=10, top_n=10)
    assert len(corpus) == 2
    top_row = corpus.iloc[0]
    assert top_row["wins"] == 9
    assert top_row["matches"] == 12
    assert top_row["raw_win_rate"] == pytest.approx(0.75)
    assert top_row["smoothed_win_rate"] == pytest.approx((9 + 15) / (12 + 30))

    parquet_path = tmp_path / "meta_decks.parquet"
    corpus.to_parquet(parquet_path, index=False)
    loaded = corpus_mod.load_meta_decks_parquet(parquet_path)
    assert len(loaded) == 2
    assert loaded[0].wins == 9
    assert loaded[0].matches == 12

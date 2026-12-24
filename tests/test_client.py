"""Offline unit tests for the async Clash Royale API client using respx."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
import respx

from cr_agent.api import (
    AuthIPError,
    ClashRoyaleAPIError,
    ClashRoyaleClient,
    ClashRoyaleSettings,
    InvalidTagError,
    RateLimitError,
    encode_player_tag,
    normalize_player_tag,
)


@pytest.mark.parametrize(
    ("raw_tag", "expected_normalized", "expected_encoded"),
    [
        ("#2pp", "#2PP", "%232PP"),
        ("  2pp  ", "#2PP", "%232PP"),
        ("#9q8r2y", "#9Q8R2Y", "%239Q8R2Y"),
        ("  #ylq99280 ", "#YLQ99280", "%23YLQ99280"),
        ("#2PPoO", "#2PP00", "%232PP00"),
        (" o9q8o2y ", "#09Q802Y", "%2309Q802Y"),
    ],
)
def test_tag_normalization_and_encoding(
    raw_tag: str,
    expected_normalized: str,
    expected_encoded: str,
) -> None:
    assert normalize_player_tag(raw_tag) == expected_normalized
    assert encode_player_tag(raw_tag) == expected_encoded


@pytest.mark.parametrize("bad_tag", ["", "   ", "#", "##2PP", "#2P P", "#2PP!", "#2PP/x"])
def test_invalid_tag_rejected(bad_tag: str) -> None:
    with pytest.raises(InvalidTagError):
        encode_player_tag(bad_tag)


async def test_get_player_encodes_tag_and_sends_bearer_token(
    api_settings: ClashRoyaleSettings,
    sample_player_payload: dict[str, Any],
) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.get("https://proxy.royaleapi.dev/v1/players/%232PP").mock(
            return_value=httpx.Response(200, json=sample_player_payload)
        )
        async with ClashRoyaleClient(api_settings) as client:
            profile = await client.get_player(" 2pp ")

    assert profile.tag == "#2PP"
    assert route.call_count == 1
    sent_request = route.calls[0].request
    assert sent_request.headers["authorization"] == "Bearer synthetic-test-token"
    assert sent_request.url.raw_path == b"/v1/players/%232PP"


async def test_get_battlelog_and_cards_and_leaderboards(
    api_settings: ClashRoyaleSettings,
    sample_battlelog_payload: list[dict[str, Any]],
    sample_cards_payload: dict[str, Any],
) -> None:
    leaderboards_payload = {"items": [{"id": 170000008, "name": "Merge Tactics"}]}
    lb_players_payload = {
        "items": [
            {
                "tag": "#2PP",
                "name": "TopPlayer",
                "rank": 1,
                "score": 3500,
                "expLevel": 60,
            }
        ]
    }
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get("https://proxy.royaleapi.dev/v1/players/%232PP/battlelog").mock(
            return_value=httpx.Response(200, json=sample_battlelog_payload)
        )
        mock_router.get("https://proxy.royaleapi.dev/v1/cards").mock(
            return_value=httpx.Response(200, json=sample_cards_payload)
        )
        mock_router.get("https://proxy.royaleapi.dev/v1/leaderboards").mock(
            return_value=httpx.Response(200, json=leaderboards_payload)
        )
        lb_route = mock_router.get(
            "https://proxy.royaleapi.dev/v1/leaderboard/170000008",
            params={"limit": "50"},
        ).mock(return_value=httpx.Response(200, json=lb_players_payload))

        async with ClashRoyaleClient(api_settings) as client:
            battles = await client.get_battlelog("#2pp")
            catalog = await client.get_cards()
            leaderboards = await client.get_leaderboards()
            players = await client.get_leaderboard_players(170000008, limit=50)

    assert len(battles) == 1
    assert len(catalog.items) == 2
    assert leaderboards.items[0].id == 170000008
    assert players.items[0].rank == 1
    assert lb_route.call_count == 1


async def test_leaderboard_limit_must_be_positive(api_settings: ClashRoyaleSettings) -> None:
    async with ClashRoyaleClient(api_settings) as client:
        with pytest.raises(ValueError, match="limit must be >= 1"):
            await client.get_leaderboard_players(170000008, limit=0)
        with pytest.raises(ValueError, match="limit must be >= 1"):
            await client.get_location_player_rankings("global", limit=0)
        with pytest.raises(ValueError, match="location_id must not be empty"):
            await client.get_location_player_rankings("   ", limit=10)


async def test_get_location_player_rankings(api_settings: ClashRoyaleSettings) -> None:
    payload = {
        "items": [
            {"tag": "#2PP", "name": "GlobalOne", "rank": 1, "trophies": 9000, "expLevel": 65}
        ]
    }
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.get(
            "https://proxy.royaleapi.dev/v1/locations/global/rankings/players",
            params={"limit": "25"},
        ).mock(return_value=httpx.Response(200, json=payload))
        async with ClashRoyaleClient(api_settings) as client:
            rankings = await client.get_location_player_rankings("global", limit=25)

    assert route.call_count == 1
    assert len(rankings.items) == 1
    assert rankings.items[0].tag == "#2PP"


async def test_get_path_of_legend_rankings(api_settings: ClashRoyaleSettings) -> None:
    payload = {
        "items": [
            {
                "tag": "#2PP",
                "name": "RankedOne",
                "rank": 1,
                "eloRating": 3150,
                "expLevel": 65,
            }
        ]
    }
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.get(
            "https://proxy.royaleapi.dev/v1/locations/global/pathoflegend/players",
            params={"limit": "25"},
        ).mock(return_value=httpx.Response(200, json=payload))
        async with ClashRoyaleClient(api_settings) as client:
            rankings = await client.get_path_of_legend_rankings("global", limit=25)

    assert route.call_count == 1
    assert len(rankings.items) == 1
    assert rankings.items[0].tag == "#2PP"
    assert rankings.items[0].elo_rating == 3150

    async with ClashRoyaleClient(api_settings) as client:
        with pytest.raises(ValueError, match="limit must be >= 1"):
            await client.get_path_of_legend_rankings("global", limit=0)
        with pytest.raises(ValueError, match="location_id must not be empty"):
            await client.get_path_of_legend_rankings("   ", limit=10)


async def test_retry_backoff_on_429_and_5xx_then_success(
    api_settings: ClashRoyaleSettings,
    sample_cards_payload: dict[str, Any],
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.get("https://proxy.royaleapi.dev/v1/cards").mock(
            side_effect=[
                httpx.Response(429, json={"reason": "requestThrottled", "message": "Slow down"}),
                httpx.Response(503, json={"reason": "inMaintenance", "message": "Unavailable"}),
                httpx.Response(200, json=sample_cards_payload),
            ]
        )
        async with ClashRoyaleClient(api_settings, sleep_fn=fake_sleep) as client:
            catalog = await client.get_cards()

    assert len(catalog.items) == 2
    assert route.call_count == 3
    assert sleeps == [0.5, 1.0]


async def test_retry_respects_numeric_retry_after_header(
    api_settings: ClashRoyaleSettings,
    sample_cards_payload: dict[str, Any],
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get("https://proxy.royaleapi.dev/v1/cards").mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "1.25"}, json={"reason": "throttled"}),
                httpx.Response(200, json=sample_cards_payload),
            ]
        )
        async with ClashRoyaleClient(api_settings, sleep_fn=fake_sleep) as client:
            await client.get_cards()

    assert sleeps == [1.25]


async def test_rate_limit_error_after_retries_exhausted(
    api_settings: ClashRoyaleSettings,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.get("https://proxy.royaleapi.dev/v1/cards").mock(
            return_value=httpx.Response(
                429,
                json={"reason": "requestThrottled", "message": "Too many requests"},
            )
        )
        async with ClashRoyaleClient(api_settings, sleep_fn=fake_sleep) as client:
            with pytest.raises(RateLimitError) as exc_info:
                await client.get_cards()

    assert route.call_count == 3  # initial attempt + 2 retries
    assert sleeps == [0.5, 1.0]
    assert exc_info.value.status_code == 429
    assert exc_info.value.reason == "requestThrottled"


async def test_server_error_after_retries_exhausted(api_settings: ClashRoyaleSettings) -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.get("https://proxy.royaleapi.dev/v1/cards").mock(
            return_value=httpx.Response(502, text="Bad Gateway")
        )
        async with ClashRoyaleClient(api_settings, sleep_fn=fake_sleep) as client:
            with pytest.raises(ClashRoyaleAPIError) as exc_info:
                await client.get_cards()

    assert route.call_count == 3
    assert sleeps == [0.5, 1.0]
    assert exc_info.value.status_code == 502


@pytest.mark.parametrize("status_code", [401, 403])
async def test_auth_ip_error_not_retried(
    api_settings: ClashRoyaleSettings,
    status_code: int,
) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.get("https://proxy.royaleapi.dev/v1/players/%232PP").mock(
            return_value=httpx.Response(
                status_code,
                json={"reason": "accessDenied.invalidIp", "message": "Invalid IP"},
            )
        )
        async with ClashRoyaleClient(api_settings) as client:
            with pytest.raises(AuthIPError) as exc_info:
                await client.get_player("#2PP")

    assert route.call_count == 1
    assert exc_info.value.status_code == status_code
    assert exc_info.value.reason == "accessDenied.invalidIp"


async def test_404_player_raises_invalid_tag_error(api_settings: ClashRoyaleSettings) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get("https://proxy.royaleapi.dev/v1/players/%230000").mock(
            return_value=httpx.Response(404, json={"reason": "notFound", "message": "Not found"})
        )
        async with ClashRoyaleClient(api_settings) as client:
            with pytest.raises(InvalidTagError) as exc_info:
                await client.get_player("#0000")

    assert exc_info.value.status_code == 404
    assert exc_info.value.reason == "notFound"


def test_settings_reject_empty_token_and_bad_url() -> None:
    with pytest.raises(ValueError, match="CR_API_TOKEN must not be empty"):
        ClashRoyaleSettings(_env_file=None, api_token="   ")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="CR_API_BASE_URL must start with"):
        ClashRoyaleSettings(
            _env_file=None,
            api_token="valid-token",  # type: ignore[arg-type]
            base_url="ftp://invalid.example",
        )

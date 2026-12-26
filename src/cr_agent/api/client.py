"""Async typed HTTP client for the Clash Royale API."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from typing import Any, Final, Self
from urllib.parse import quote

import httpx
from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from cr_agent.models.clash import (
    BattleLogEntry,
    CardCatalogResponse,
    LeaderboardListResponse,
    LeaderboardPlayersResponse,
    PlayerProfile,
)

DEFAULT_BASE_URL: Final[str] = "https://proxy.royaleapi.dev/v1"
_TAG_BODY_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9A-Z]+$")
_HTTP_TOO_MANY_REQUESTS: Final[int] = 429
_HTTP_UNAUTHORIZED: Final[int] = 401
_HTTP_FORBIDDEN: Final[int] = 403
_HTTP_NOT_FOUND: Final[int] = 404
_HTTP_SERVER_ERROR_MIN: Final[int] = 500
_HTTP_SERVER_ERROR_MAX: Final[int] = 599


class ClashRoyaleAPIError(Exception):
    """Base exception raised for Clash Royale API errors."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        reason: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.reason = reason


class InvalidTagError(ClashRoyaleAPIError, ValueError):
    """Raised when a player tag is malformed or rejected as not found (404)."""


class AuthIPError(ClashRoyaleAPIError):
    """Raised on authentication failures or non-whitelisted IP addresses (401/403)."""


class RateLimitError(ClashRoyaleAPIError):
    """Raised when HTTP 429 persists after all retry attempts are exhausted."""


class ClashRoyaleSettings(BaseSettings):
    """Runtime settings loaded from environment variables or ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    api_token: SecretStr = Field(
        validation_alias=AliasChoices("CR_API_TOKEN", "api_token"),
    )
    base_url: str = Field(
        default=DEFAULT_BASE_URL,
        validation_alias=AliasChoices("CR_API_BASE_URL", "base_url"),
    )
    timeout_seconds: float = Field(
        default=15.0,
        gt=0,
        validation_alias=AliasChoices("CR_API_TIMEOUT_SECONDS", "timeout_seconds"),
    )
    max_retries: int = Field(
        default=3,
        ge=0,
        validation_alias=AliasChoices("CR_API_MAX_RETRIES", "max_retries"),
    )
    backoff_base_seconds: float = Field(
        default=0.5,
        gt=0,
        validation_alias=AliasChoices("CR_API_BACKOFF_BASE_SECONDS", "backoff_base_seconds"),
    )

    @field_validator("api_token")
    @classmethod
    def _validate_token_non_empty(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("CR_API_TOKEN must not be empty")
        return value

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped.startswith(("https://", "http://")):
            raise ValueError(f"CR_API_BASE_URL must start with http:// or https://, got {value!r}")
        return stripped.rstrip("/")


def normalize_player_tag(tag: str) -> str:
    """Normalize a player tag to canonical uppercase ``#TAG`` form (mapping ``O`` to ``0``)."""
    cleaned = tag.strip().upper().replace("O", "0")
    if not cleaned:
        raise InvalidTagError("Player tag must not be empty")
    body = cleaned[1:] if cleaned.startswith("#") else cleaned
    if not body:
        raise InvalidTagError(f"Invalid player tag {tag!r}: missing tag body after '#'")
    if not _TAG_BODY_RE.fullmatch(body):
        raise InvalidTagError(
            f"Invalid player tag {tag!r}: expected alphanumeric characters "
            "with optional leading '#'"
        )
    return f"#{body}"


def encode_player_tag(tag: str) -> str:
    """Normalize a player tag and URL-encode its leading ``#`` as ``%23``."""
    return quote(normalize_player_tag(tag), safe="")


def _extract_error_details(response: httpx.Response) -> tuple[str | None, str]:
    try:
        payload = response.json()
    except ValueError:
        text = response.text.strip()
        return None, (text[:200] if text else response.reason_phrase)

    if isinstance(payload, dict):
        raw_reason = payload.get("reason")
        raw_message = payload.get("message")
        reason = raw_reason if isinstance(raw_reason, str) else None
        if isinstance(raw_message, str) and raw_message.strip():
            return reason, raw_message.strip()
        if reason:
            return reason, reason
    return None, response.reason_phrase


def _compute_backoff_delay(
    response: httpx.Response | None,
    attempt: int,
    base_seconds: float,
) -> float:
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after is not None:
            try:
                parsed = float(retry_after.strip())
            except ValueError:
                parsed = -1.0
            if parsed >= 0:
                return parsed
    return float(base_seconds * (2**attempt))


SleepFn = Callable[[float], Awaitable[None]]


class ClashRoyaleClient:
    """Async wrapper over the Clash Royale REST API."""

    def __init__(
        self,
        settings: ClashRoyaleSettings | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        sleep_fn: SleepFn = asyncio.sleep,
    ) -> None:
        self._settings = settings if settings is not None else ClashRoyaleSettings()
        self._sleep = sleep_fn
        self._owns_client = http_client is None
        token = self._settings.api_token.get_secret_value().strip()
        # Ensure base_url ends with '/' so relative paths preserve '/v1/' under RFC 3986 joining.
        normalized_base_url = f"{self._settings.base_url.rstrip('/')}/"
        self._base_url = normalized_base_url
        self._client = (
            http_client
            if http_client is not None
            else httpx.AsyncClient(
                base_url=normalized_base_url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                },
                timeout=self._settings.timeout_seconds,
            )
        )

    @property
    def settings(self) -> ClashRoyaleSettings:
        """Resolved client settings."""
        return self._settings

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying ``httpx.AsyncClient`` if owned by this instance."""
        if self._owns_client:
            await self._client.aclose()

    async def request_json(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        not_found_as_invalid_tag: bool = False,
        tag_context: str | None = None,
    ) -> Any:
        """Perform a GET request with exponential backoff on 429 and 5xx responses."""
        relative_path = path.lstrip("/")
        url = relative_path if self._owns_client else f"{self._base_url}{relative_path}"
        headers = (
            None
            if self._owns_client
            else {
                "Authorization": f"Bearer {self._settings.api_token.get_secret_value().strip()}",
                "Accept": "application/json",
            }
        )
        max_retries = self._settings.max_retries

        for attempt in range(max_retries + 1):
            try:
                response = await self._client.get(url, params=params, headers=headers)
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                if attempt < max_retries:
                    delay = _compute_backoff_delay(
                        None,
                        attempt,
                        self._settings.backoff_base_seconds,
                    )
                    await self._sleep(delay)
                    continue
                raise ClashRoyaleAPIError(
                    f"Network error calling Clash Royale API endpoint '{relative_path}': {exc}"
                ) from exc

            status = response.status_code
            if status == _HTTP_TOO_MANY_REQUESTS:
                reason, detail = _extract_error_details(response)
                if attempt < max_retries:
                    delay = _compute_backoff_delay(
                        response,
                        attempt,
                        self._settings.backoff_base_seconds,
                    )
                    await self._sleep(delay)
                    continue
                raise RateLimitError(
                    f"Clash Royale API rate limit exceeded after {max_retries + 1} attempts: "
                    f"{detail}",
                    status_code=status,
                    reason=reason,
                )

            if _HTTP_SERVER_ERROR_MIN <= status <= _HTTP_SERVER_ERROR_MAX:
                reason, detail = _extract_error_details(response)
                if attempt < max_retries:
                    delay = _compute_backoff_delay(
                        response,
                        attempt,
                        self._settings.backoff_base_seconds,
                    )
                    await self._sleep(delay)
                    continue
                raise ClashRoyaleAPIError(
                    f"Clash Royale API server error ({status}) after {max_retries + 1} attempts: "
                    f"{detail}",
                    status_code=status,
                    reason=reason,
                )

            if status in {_HTTP_UNAUTHORIZED, _HTTP_FORBIDDEN}:
                reason, detail = _extract_error_details(response)
                raise AuthIPError(
                    f"Clash Royale API authentication/IP error ({status}): {detail}. "
                    "Verify CR_API_TOKEN and that your egress IP (or RoyaleAPI proxy IP) "
                    "is whitelisted on the key.",
                    status_code=status,
                    reason=reason,
                )

            if status == _HTTP_NOT_FOUND:
                reason, detail = _extract_error_details(response)
                if not_found_as_invalid_tag:
                    label = f" {tag_context!r}" if tag_context is not None else ""
                    raise InvalidTagError(
                        f"Player tag{label} was not found (404): {detail}",
                        status_code=status,
                        reason=reason,
                    )
                raise ClashRoyaleAPIError(
                    f"Clash Royale API resource not found (404): {detail}",
                    status_code=status,
                    reason=reason,
                )

            if status >= 400:
                reason, detail = _extract_error_details(response)
                raise ClashRoyaleAPIError(
                    f"Clash Royale API request failed ({status}): {detail}",
                    status_code=status,
                    reason=reason,
                )

            return response.json()

        raise AssertionError("Retry loop exited unexpectedly")

    async def get_player_raw(self, tag: str) -> dict[str, Any]:
        """Fetch raw JSON payload for ``GET /players/{tag}``."""
        normalized = normalize_player_tag(tag)
        encoded = quote(normalized, safe="")
        payload = await self.request_json(
            f"players/{encoded}",
            not_found_as_invalid_tag=True,
            tag_context=normalized,
        )
        if not isinstance(payload, dict):
            raise ClashRoyaleAPIError("Unexpected non-object payload for player profile")
        return payload

    async def get_player(self, tag: str) -> PlayerProfile:
        """Fetch and validate a player's profile."""
        payload = await self.get_player_raw(tag)
        return PlayerProfile.model_validate(payload)

    async def get_battlelog_raw(self, tag: str) -> list[dict[str, Any]]:
        """Fetch raw JSON payload for ``GET /players/{tag}/battlelog``."""
        normalized = normalize_player_tag(tag)
        encoded = quote(normalized, safe="")
        payload = await self.request_json(
            f"players/{encoded}/battlelog",
            not_found_as_invalid_tag=True,
            tag_context=normalized,
        )
        if not isinstance(payload, list):
            raise ClashRoyaleAPIError("Unexpected non-list payload for player battlelog")
        return payload

    async def get_battlelog(self, tag: str) -> list[BattleLogEntry]:
        """Fetch and validate a player's recent battle log."""
        payload = await self.get_battlelog_raw(tag)
        return [BattleLogEntry.model_validate(entry) for entry in payload]

    async def get_cards_raw(self) -> dict[str, Any]:
        """Fetch raw JSON payload for ``GET /cards``."""
        payload = await self.request_json("cards")
        if not isinstance(payload, dict):
            raise ClashRoyaleAPIError("Unexpected non-object payload for card catalog")
        return payload

    async def get_cards(self) -> CardCatalogResponse:
        """Fetch and validate the global card and tower troop catalog."""
        payload = await self.get_cards_raw()
        return CardCatalogResponse.model_validate(payload)

    async def get_clan_members_raw(self, clan_tag: str) -> list[dict[str, Any]]:
        """Fetch raw member entries for ``GET /clans/{clan_tag}/members``."""
        normalized = normalize_player_tag(clan_tag)
        encoded = quote(normalized, safe="")
        payload = await self.request_json(
            f"clans/{encoded}/members",
            not_found_as_invalid_tag=True,
            tag_context=normalized,
        )
        if isinstance(payload, dict) and isinstance(payload.get("items"), list):
            return [item for item in payload["items"] if isinstance(item, dict)]
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        raise ClashRoyaleAPIError("Unexpected payload shape for clan members")

    async def get_leaderboards(self) -> LeaderboardListResponse:
        """Fetch and validate available leaderboards."""
        payload = await self.request_json("leaderboards")
        return LeaderboardListResponse.model_validate(payload)

    async def get_leaderboard_players(
        self,
        leaderboard_id: int,
        limit: int = 200,
    ) -> LeaderboardPlayersResponse:
        """Fetch and validate players for a specific leaderboard."""
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        payload = await self.request_json(
            f"leaderboard/{leaderboard_id}",
            params={"limit": limit},
        )
        return LeaderboardPlayersResponse.model_validate(payload)

    async def get_location_player_rankings(
        self,
        location_id: str | int = "global",
        limit: int = 200,
    ) -> LeaderboardPlayersResponse:
        """Fetch and validate player rankings for a location (default ``global``)."""
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        loc = str(location_id).strip()
        if not loc:
            raise ValueError("location_id must not be empty")
        payload = await self.request_json(
            f"locations/{quote(loc, safe='')}/rankings/players",
            params={"limit": limit},
        )
        return LeaderboardPlayersResponse.model_validate(payload)

    async def get_path_of_legend_rankings(
        self,
        location_id: str = "global",
        limit: int = 200,
    ) -> LeaderboardPlayersResponse:
        """Fetch and validate Path of Legends player rankings for a location."""
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        loc = location_id.strip()
        if not loc:
            raise ValueError("location_id must not be empty")
        payload = await self.request_json(
            f"locations/{quote(loc, safe='')}/pathoflegend/players",
            params={"limit": limit},
        )
        return LeaderboardPlayersResponse.model_validate(payload)


__all__ = [
    "DEFAULT_BASE_URL",
    "AuthIPError",
    "ClashRoyaleAPIError",
    "ClashRoyaleClient",
    "ClashRoyaleSettings",
    "InvalidTagError",
    "RateLimitError",
    "encode_player_tag",
    "normalize_player_tag",
]

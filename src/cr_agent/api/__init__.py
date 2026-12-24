"""Clash Royale API client exports."""

from cr_agent.api.client import (
    DEFAULT_BASE_URL,
    AuthIPError,
    ClashRoyaleAPIError,
    ClashRoyaleClient,
    ClashRoyaleSettings,
    InvalidTagError,
    RateLimitError,
    encode_player_tag,
    normalize_player_tag,
)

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

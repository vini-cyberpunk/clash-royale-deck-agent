"""Privacy-preserving feedback model and webhook/JSONL persistence."""

from __future__ import annotations

import hashlib
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

FeedbackRating = Literal["solid", "decent", "weak"]

DEFAULT_FEEDBACK_PATH: Final[Path] = Path("data/feedback/feedback.jsonl")
FEEDBACK_REASON_TAGS: Final[tuple[str, ...]] = (
    "great_levels",
    "love_archetypes",
    "already_play_these",
    "underleveled_cards",
    "missing_evos",
    "bad_matchups",
    "awkward_deck",
)


def hash_player_tag(tag: str, *, length: int = 12) -> str:
    """Return a short SHA-256 hex digest prefix of a normalized Clash Royale tag."""
    cleaned = tag.strip().upper().replace("O", "0")
    canonical = cleaned if cleaned.startswith("#") else f"#{cleaned}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:length]


class DeckFeedback(BaseModel):
    """Structured 5-second feedback record for a recommended 4-deck set."""

    model_config = ConfigDict(frozen=True)

    timestamp_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    player_tag_hash: str
    mode: str
    game_format: str = "clan_war"
    personalization_strength: float = 0.0
    q_set: float
    deck_ids: tuple[str, ...]
    pillar_summary: dict[str, float] = Field(default_factory=dict)
    rating: FeedbackRating
    reason_tags: list[str] = Field(default_factory=list)
    comment: str | None = None


class FeedbackSubmitResult(BaseModel):
    """Outcome of persisting feedback to webhook and/or local JSONL."""

    model_config = ConfigDict(frozen=True)

    saved_local: bool
    posted_webhook: bool
    local_path: str | None = None
    webhook_error: str | None = None


def submit_feedback(
    feedback: DeckFeedback,
    *,
    webhook_url: str | None = None,
    local_path: Path | None = None,
    timeout_seconds: float = 5.0,
    http_client: httpx.Client | None = None,
) -> FeedbackSubmitResult:
    """Persist ``feedback`` to optional webhook (5s timeout) and local JSONL file."""
    resolved_local = local_path if local_path is not None else DEFAULT_FEEDBACK_PATH
    resolved_webhook = (
        webhook_url.strip()
        if webhook_url is not None
        else os.environ.get("FEEDBACK_WEBHOOK_URL", "").strip()
    )
    payload = feedback.model_dump(mode="json")

    posted_webhook = False
    webhook_error: str | None = None
    if resolved_webhook:
        try:
            if http_client is not None:
                resp = http_client.post(
                    resolved_webhook,
                    json=payload,
                    timeout=timeout_seconds,
                )
            else:
                with httpx.Client(timeout=timeout_seconds, follow_redirects=True) as client:
                    resp = client.post(resolved_webhook, json=payload)
            resp.raise_for_status()
            posted_webhook = True
        except (httpx.HTTPError, ValueError) as exc:
            webhook_error = str(exc)

    saved_local = False
    saved_path_str: str | None = None
    try:
        resolved_local.parent.mkdir(parents=True, exist_ok=True)
        with resolved_local.open("a", encoding="utf-8") as handle:
            handle.write(feedback.model_dump_json() + "\n")
        saved_local = True
        saved_path_str = str(resolved_local)
    except OSError:
        saved_local = False

    return FeedbackSubmitResult(
        saved_local=saved_local,
        posted_webhook=posted_webhook,
        local_path=saved_path_str,
        webhook_error=webhook_error,
    )


__all__ = [
    "DEFAULT_FEEDBACK_PATH",
    "FEEDBACK_REASON_TAGS",
    "DeckFeedback",
    "FeedbackRating",
    "FeedbackSubmitResult",
    "hash_player_tag",
    "submit_feedback",
]

"""Offline unit tests for privacy-preserving feedback storage and webhook fallback."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import respx

from cr_agent.feedback import DeckFeedback, hash_player_tag, submit_feedback


def _sample_feedback(tag: str = "#2PP") -> DeckFeedback:
    return DeckFeedback(
        player_tag_hash=hash_player_tag(tag),
        mode="general",
        q_set=72.5,
        deck_ids=("d1", "d2", "d3", "d4"),
        pillar_summary={"M": 0.7, "L": 0.8, "E": 0.9, "A": 0.0, "S": 0.6},
        rating="solid",
        reason_tags=["great_levels", "love_archetypes"],
        comment="Really clean lineup!",
    )


def test_hash_player_tag_normalizes_and_is_deterministic() -> None:
    assert hash_player_tag("#2ppo") == hash_player_tag(" 2PP0 ")
    assert len(hash_player_tag("#2PP")) == 12
    assert hash_player_tag("#2PP") != hash_player_tag("#8XYZ")


def test_submit_feedback_writes_local_jsonl(tmp_path: Path) -> None:
    fb_path = tmp_path / "feedback" / "feedback.jsonl"
    fb = _sample_feedback()
    result = submit_feedback(fb, webhook_url="", local_path=fb_path)

    assert result.saved_local is True
    assert result.posted_webhook is False
    assert result.webhook_error is None
    assert fb_path.exists()

    lines = fb_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["rating"] == "solid"
    assert parsed["player_tag_hash"] == fb.player_tag_hash
    assert parsed["reason_tags"] == ["great_levels", "love_archetypes"]


def test_submit_feedback_posts_webhook_and_falls_back_on_error(tmp_path: Path) -> None:
    fb_path = tmp_path / "feedback.jsonl"
    fb = _sample_feedback()
    webhook = "https://example.com/feedback-hook"

    with (
        respx.mock(assert_all_called=True) as mock_router,
        httpx.Client() as client,
    ):
        route = mock_router.post(webhook).mock(return_value=httpx.Response(200, json={"ok": True}))
        ok_res = submit_feedback(
            fb,
            webhook_url=webhook,
            local_path=fb_path,
            http_client=client,
        )

    assert route.call_count == 1
    assert ok_res.posted_webhook is True
    assert ok_res.saved_local is True
    assert ok_res.webhook_error is None

    # Webhook 500 error must still save locally without raising.
    with (
        respx.mock(assert_all_called=True) as mock_router,
        httpx.Client() as client,
    ):
        mock_router.post(webhook).mock(return_value=httpx.Response(500, text="server error"))
        fail_res = submit_feedback(
            fb,
            webhook_url=webhook,
            local_path=fb_path,
            http_client=client,
        )

    assert fail_res.posted_webhook is False
    assert fail_res.saved_local is True
    assert fail_res.webhook_error is not None
    assert len(fb_path.read_text(encoding="utf-8").strip().splitlines()) == 2


def test_submit_feedback_follows_302_redirect(tmp_path: Path) -> None:
    fb_path = tmp_path / "feedback_redirect.jsonl"
    fb = _sample_feedback()
    webhook = "https://script.google.com/macros/s/test/exec"
    target = "https://script.googleusercontent.com/macros/echo?key=abc"

    with (
        respx.mock(assert_all_called=True) as mock_router,
        httpx.Client(follow_redirects=True) as client,
    ):
        r1 = mock_router.post(webhook).mock(
            return_value=httpx.Response(302, headers={"Location": target})
        )
        r2 = mock_router.get(target).mock(return_value=httpx.Response(200, json={"ok": True}))
        res = submit_feedback(fb, webhook_url=webhook, local_path=fb_path, http_client=client)

    assert r1.call_count == 1
    assert r2.call_count == 1
    assert res.posted_webhook is True
    assert res.saved_local is True
    assert res.webhook_error is None

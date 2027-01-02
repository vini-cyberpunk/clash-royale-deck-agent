"""Offline crash & workflow stress suite for the streamlined app/streamlit_app.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from cr_agent.domain import DeckArchetype  # noqa: E402
from cr_agent.models import CardCatalogResponse  # noqa: E402

_APP_PATH = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
_FIXTURES_DIR = Path(__file__).resolve().parents[1] / "tests" / "fixtures"


def _make_app(monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setenv("CR_OFFLINE_TEST", "1")
    monkeypatch.delenv("CR_API_TOKEN", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("FEEDBACK_WEBHOOK_URL", raising=False)
    return AppTest.from_file(_APP_PATH, default_timeout=30)


def _arena1_player_payload() -> dict[str, Any]:
    catalog = CardCatalogResponse.model_validate(
        json.loads((_FIXTURES_DIR / "cards.json").read_text(encoding="utf-8"))
    )
    cards = [
        {
            "id": item.id,
            "name": item.name,
            "level": 1,
            "maxLevel": item.max_level,
            "rarity": item.rarity.value,
            "elixirCost": item.elixir_cost,
            "evolutionLevel": 0,
            "maxEvolutionLevel": item.max_evolution_level,
        }
        for item in catalog.items[:8]
    ]
    return {
        "tag": "#ARENA1",
        "name": "<script>Newbie</script>",
        "expLevel": 4,
        "kingTowerLevel": None,
        "trophies": 150,
        "bestTrophies": 150,
        "wins": 5,
        "losses": 2,
        "battleCount": 7,
        "cards": cards,
        "supportCards": [
            {
                "id": 159000000,
                "name": "Tower Princess",
                "level": 1,
                "maxLevel": 16,
                "rarity": "common",
            }
        ],
    }


def _find_button(at: AppTest, substring: str) -> Any:
    for btn in at.button:
        if substring in btn.label:
            return btn
    raise AssertionError(f"Button containing {substring!r} not found")


def test_cold_boot_default_ladder_clean_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _make_app(monkeypatch)
    at.run()
    assert not at.exception

    _find_button(at, "Demo").click().run()
    assert not at.exception
    joined_md = "\n".join(el.value for el in at.markdown)
    assert "cr-card-grid" in joined_md
    assert "onerror=" not in joined_md.lower()
    assert "Deck Score" in joined_md
    assert "Q_set" not in joined_md
    assert "#1 Recommended" in joined_md
    assert any("Details & Matchups" in ex.label for ex in at.expander)
    assert any("More options" in ex.label for ex in at.expander)


def test_multi_format_switching_and_arena2_exclusion(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _make_app(monkeypatch)
    at.run()
    assert not at.exception

    # Switch to Seasonal Arena (2 decks together, Arena 1 real + Arena 2 Lv15 boost).
    at.session_state["selected_format"] = "seasonal_arena"
    at.run()
    assert not at.exception
    seasonal_md = "\n".join(el.value for el in at.markdown)
    assert "Arena 1 (Real Levels)" in seasonal_md
    assert "Arena 2 (Min Lv15)" in seasonal_md
    assert "16 cards" in seasonal_md

    # Switch to Arena 2 only + exclude current deck.
    seasonal_radio = next(r for r in at.radio if r.label == "Seasonal Arena Setup")
    seasonal_radio.set_value("arena2_only").run()
    assert not at.exception
    _find_button(at, "Exclude my current in-game deck").click().run()
    assert not at.exception
    assert "#1 Recommended" in "\n".join(el.value for el in at.markdown)

    # Switch to Clan War (4 unique decks, 32 cards).
    at.session_state["selected_format"] = "clan_war"
    at.run()
    assert not at.exception
    war_md = "\n".join(el.value for el in at.markdown)
    assert "32 cards" in war_md
    assert "Recommended Lineup" in war_md


@pytest.mark.parametrize(
    "bad_tag",
    ["", "   ", "###", "!@#$%^&*()", "A" * 200, "<script>alert(1)</script>"],
)
def test_hostile_tag_inputs_never_crash(monkeypatch: pytest.MonkeyPatch, bad_tag: str) -> None:
    at = _make_app(monkeypatch)
    at.run()
    assert not at.exception

    at.text_input[0].set_value(bad_tag)
    _find_button(at, "Optimize").click().run()
    assert not at.exception


def test_arena1_eight_card_player_shows_friendly_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CR_OFFLINE_TEST", "1")
    monkeypatch.setenv("CR_API_TOKEN", "synthetic-token")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("FEEDBACK_WEBHOOK_URL", raising=False)

    at = AppTest.from_file(_APP_PATH, default_timeout=30)
    with respx.mock(assert_all_called=False) as mock_router:
        mock_router.get("https://proxy.royaleapi.dev/v1/players/%23ARENA1").mock(
            return_value=httpx.Response(200, json=_arena1_player_payload())
        )
        mock_router.get("https://proxy.royaleapi.dev/v1/players/%23ARENA1/battlelog").mock(
            return_value=httpx.Response(200, json=[])
        )
        at.session_state["use_demo"] = False
        at.session_state["active_tag"] = "#ARENA1"
        at.session_state["selected_format"] = "clan_war"
        at.run()
        assert not at.exception
        assert any("32 unique cards" in w.value for w in at.warning)

        # Auto-computed Upgrades view must handle infeasible state gracefully.
        at.session_state["active_view"] = "Upgrades"
        at.run()
        assert not at.exception


def test_infeasible_constraints_and_auto_upgrades(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _make_app(monkeypatch)
    at.run()
    assert not at.exception

    # Open Upgrades view -> auto-computes overall guide without format selector.
    at.session_state["active_view"] = "Upgrades"
    at.run()
    assert not at.exception
    assert len(at.number_input) == 0
    upg_md = "\n".join(el.value for el in at.markdown)
    assert "Smart Upgrade Guide" in upg_md
    assert "Next Evolution & Hero to Unlock" in upg_md
    assert "Active Lineup" not in upg_md
    assert "cr-roi-card" in upg_md
    assert "onerror=" not in upg_md.lower()
    # Format bar and Filters drawer stay hidden on Upgrades.
    assert not any("More options" in ex.label for ex in at.expander)
    assert not any(sc.label == "Format" for sc in at.get("segmented_control"))

    # Focus pills switch smoothly between My Decks, Best Overall, and Ready Now.
    focus_pill = next(p for p in at.get("pills") if p.label == "Upgrade focus")
    focus_pill.set_value("Best Overall").run()
    assert not at.exception
    assert "cr-roi-card" in "\n".join(el.value for el in at.markdown)
    focus_pill = next(p for p in at.get("pills") if p.label == "Upgrade focus")
    focus_pill.set_value("Ready Now").run()
    assert not at.exception

    # Switching Decks (Clan War) -> Upgrades -> Decks preserves selected_format.
    at.session_state["active_view"] = "Decks"
    at.run()
    assert not at.exception
    at.session_state["selected_format"] = "clan_war"
    at.run()
    assert not at.exception
    at.session_state["active_view"] = "Upgrades"
    at.run()
    assert not at.exception
    at.session_state["active_view"] = "Decks"
    at.run()
    assert not at.exception
    assert at.session_state["selected_format"] == "clan_war"

    # Ban all archetypes -> clean warning in Decks & Upgrades unaffected.
    arch_ms = next(m for m in at.multiselect if m.label == "Ban Archetypes")
    arch_ms.set_value([a.value for a in DeckArchetype]).run()
    assert not at.exception
    assert any("no " in w.value.lower() for w in at.warning)

    at.session_state["active_view"] = "Upgrades"
    at.run()
    assert not at.exception
    assert "Smart Upgrade Guide" in "\n".join(el.value for el in at.markdown)


def test_compact_feedback_and_webhook_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import cr_agent.feedback.store as fb_store

    monkeypatch.setattr(fb_store, "DEFAULT_FEEDBACK_PATH", tmp_path / "feedback.jsonl")
    at = _make_app(monkeypatch)
    at.run()
    assert not at.exception

    # Submit button stays hidden until rating pill is selected.
    assert not any("Send Feedback" in btn.label for btn in at.button)

    monkeypatch.setenv("FEEDBACK_WEBHOOK_URL", "https://example.invalid/hook")
    with respx.mock(assert_all_called=False) as mock_router:
        mock_router.post("https://example.invalid/hook").mock(
            return_value=httpx.Response(500, text="boom")
        )
        rating_pill = next(p for p in at.get("pills") if p.label == "Feedback rating")
        rating_pill.set_value("👍 Solid").run()
        assert not at.exception
        _find_button(at, "Send Feedback").click().run()
        assert not at.exception
        assert any("Webhook delivery failed" in w.value for w in at.warning)
        assert at.session_state["fb_nonce"] == 1


def test_coach_and_scout_views(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _make_app(monkeypatch)
    at.session_state["active_view"] = "Scout & Coach"
    at.session_state["coach_subview"] = "Ask Coach"
    at.run()
    assert not at.exception

    _find_button(at, "Ban Mega Knight & Elixir Golem").click().run()
    assert not at.exception
    assert len(at.session_state["chat_history"]) == 2
    reply = at.session_state["chat_history"][1][1]
    assert "Mega Knight" in reply
    assert "Elixir Golem" in reply

    # Switch to Opponent Scout sub-view.
    at.session_state["coach_subview"] = "Opponent Scout"
    at.run()
    assert not at.exception
    _find_button(at, "Scout Demo Opponent").click().run()
    assert not at.exception
    scout_md = "\n".join(el.value for el in at.markdown)
    assert "Royal Rival" in scout_md
    assert "#RIVAL99" in scout_md
    assert "Your Counter Lineup" in scout_md
    assert "No Card Level Bias" in scout_md
    assert "Lv 11" in scout_md
    assert "cr-lv-badge low" not in scout_md
    assert "#1 Best Counter" in scout_md

    # Target one specific deck from the opponent's scouted dossier.
    target_sel = next(s for s in at.selectbox if s.label == "Target Opponent Deck")
    target_sel.set_value(0).run()
    assert not at.exception
    assert "🎯 TARGET" in "\n".join(el.value for el in at.markdown)

    fmt_radio = next(r for r in at.radio if r.label == "Counter Format")
    fmt_radio.set_value("duel").run()
    assert not at.exception
    duel_md = "\n".join(el.value for el in at.markdown)
    assert "32/32" in duel_md
    assert "Recommended Duel Matchups" in duel_md
    assert any("Unique Cards:" in el.value for el in at.markdown)

    opp_input = next(t for t in at.text_input if t.label == "Opponent #TAG")
    for bad_tag in ("", "###", "<script>alert(1)</script>"):
        opp_input.set_value(bad_tag)
        _find_button(at, "Scout & Counter").click().run()
        assert not at.exception

    # Switch to Single Deck target mode and load a Clash Royale deck copy link.
    fmt_radio = next(r for r in at.radio if r.label == "Counter Format")
    fmt_radio.set_value("snipe").run()
    assert not at.exception
    tgt_radio = next(r for r in at.radio if r.label == "Target")
    tgt_radio.set_value("single_deck").run()
    assert not at.exception
    link_input = next(t for t in at.text_input if t.label == "Paste Opponent Deck Link")
    link_input.set_value(
        "https://link.clashroyale.com/en?clashroyale://copyDeck?"
        "deck=26000021;26000014;27000000;26000038;26000030;26000010;28000000;28000011&tt=159000000"
    )
    _find_button(at, "Load Link").click().run()
    assert not at.exception
    single_md = "\n".join(el.value for el in at.markdown)
    assert "Target Opponent Deck" in single_md
    assert "#1 Best Counter" in single_md
    assert "Counter Option #2" in single_md

"""Brutal offline crash & fuzz stress suite for app/streamlit_app.py via AppTest."""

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
    return AppTest.from_file(_APP_PATH, default_timeout=20)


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


def test_cold_boot_no_token_and_try_demo(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _make_app(monkeypatch)
    at.run()
    assert not at.exception

    _find_button(at, "Try Demo").click().run()
    assert not at.exception
    joined_md = "\n".join(el.value for el in at.markdown)
    joined_captions = "\n".join(el.value for el in at.caption)
    assert "cr-card-grid" in joined_md
    assert "onerror=" not in joined_md.lower()
    assert "Lineup Score" in joined_md
    assert "Q_set" not in joined_md
    assert "Meta corpus" not in {s.label for s in at.selectbox}
    assert not any("Scorer:" in cap for cap in joined_captions)
    assert "tap your profile name" in joined_captions
    assert "Your player tag is kept anonymous." in joined_captions
    # Demo player has trophies=14000 / kingTowerLevel=16 -> auto-defaults to high_ladder,
    # while Clan War applies level-safe weighting and shows 3 diverse 4-deck lineups by default.
    assert at.session_state["selected_mode"] == "high_ladder"
    assert at.session_state["expand_variants"] is False
    assert "level-safe weighting" in joined_captions
    assert "Lineup #1" in joined_md
    assert "Lineup #2" in joined_md
    assert "Lineup #3" in joined_md
    assert "Top Skill Profile" in joined_md
    assert any("Interactions, Synergies & Matchups" in ex.label for ex in at.expander)

    # Switching Clan War strategy to "use_mode" honors High Ladder directly.
    war_radio = next(r for r in at.radio if r.label == "Clan War Strategy")
    war_radio.set_value("use_mode").run()
    assert not at.exception
    assert any(
        "High-ladder mode: pure standard meta decks" in cap.value for cap in at.caption
    )
    war_radio = next(r for r in at.radio if r.label == "Clan War Strategy")
    war_radio.set_value("balanced").run()
    assert not at.exception

    # Switch personalization across 0% / 50% / 100% with zero exceptions.
    pers_sel = next(s for s in at.selectbox if s.label == "Personalization")
    for strength in (0.5, 1.0, 0.0):
        pers_sel.set_value(strength).run()
        assert not at.exception
        assert at.session_state["personalization_strength"] == strength

    # User override must stick on the same player (no forced reset on rerun).
    mode_sel = next(s for s in at.selectbox if s.label == "Mode")
    mode_sel.set_value("balanced").run()
    assert not at.exception
    assert at.session_state["selected_mode"] == "balanced"


def test_multi_format_switching_and_arena2_exclusion(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _make_app(monkeypatch)
    at.run()
    assert not at.exception

    # Switch to Ladder (1 deck, default top_k=3).
    fmt_sel = next(s for s in at.selectbox if s.label == "Format")
    fmt_sel.set_value("ladder").run()
    assert not at.exception
    ladder_md = "\n".join(el.value for el in at.markdown)
    assert "#1 Powerhouse" in ladder_md
    assert "Deck Score" in ladder_md
    assert any("Interactions, Synergies & Matchups" in ex.label for ex in at.expander)

    # Switch to Seasonal Arena (2 decks together, Arena 1 real + Arena 2 Lv15 boost).
    fmt_sel = next(s for s in at.selectbox if s.label == "Format")
    fmt_sel.set_value("seasonal_arena").run()
    assert not at.exception
    seasonal_md = "\n".join(el.value for el in at.markdown)
    assert "Arena 1 (Real Levels)" in seasonal_md
    assert "Arena 2 (Min Lv 15 Boost)" in seasonal_md
    assert "16 unique cards" in seasonal_md
    assert "Lineup #2" in seasonal_md
    assert sum(1 for ex in at.expander if "Interactions, Synergies & Matchups" in ex.label) >= 2

    # Switch to Arena 2 only + click "Exclude my current in-game deck" -> 3 diverse options.
    seasonal_radio = next(r for r in at.radio if r.label == "Seasonal Arena Setup")
    seasonal_radio.set_value("arena2_only").run()
    assert not at.exception
    _find_button(at, "Exclude my current in-game deck").click().run()
    assert not at.exception
    arena2_md = "\n".join(el.value for el in at.markdown)
    assert "Arena 2 Option #1" in arena2_md
    assert "Arena 2 Option #2" in arena2_md
    assert "Arena 2 Option #3" in arena2_md

    # Switch back to War / Crown Series (4 decks, 32 unique cards).
    fmt_sel = next(s for s in at.selectbox if s.label == "Format")
    fmt_sel.set_value("clan_war").run()
    assert not at.exception
    war_md = "\n".join(el.value for el in at.markdown)
    assert "32 unique cards" in war_md


@pytest.mark.parametrize(
    "bad_tag",
    [
        "",
        "   ",
        "###",
        "!@#$%^&*()",
        "A" * 200,
        "<script>alert(1)</script>",
    ],
)
def test_hostile_tag_inputs_never_crash(monkeypatch: pytest.MonkeyPatch, bad_tag: str) -> None:
    at = _make_app(monkeypatch)
    at.run()
    assert not at.exception

    at.text_input[0].set_value(bad_tag)
    _find_button(at, "Optimize Decks").click().run()
    assert not at.exception


def test_arena1_eight_card_player_shows_friendly_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CR_OFFLINE_TEST", "1")
    monkeypatch.setenv("CR_API_TOKEN", "synthetic-token")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("FEEDBACK_WEBHOOK_URL", raising=False)

    at = AppTest.from_file(_APP_PATH, default_timeout=20)
    with respx.mock(assert_all_called=False) as mock_router:
        mock_router.get(
            "https://proxy.royaleapi.dev/v1/players/%23ARENA1"
        ).mock(return_value=httpx.Response(200, json=_arena1_player_payload()))
        mock_router.get(
            "https://proxy.royaleapi.dev/v1/players/%23ARENA1/battlelog"
        ).mock(return_value=httpx.Response(200, json=[]))

        at.session_state["use_demo"] = False
        at.session_state["active_tag"] = "#ARENA1"
        at.run()
        assert not at.exception
        warnings = "\n".join(w.value for w in at.warning)
        assert "32 unique unlocked cards" in warnings

        # Also test clicking roadmap under Arena 1 infeasible state.
        _find_button(at, "Compute Upgrade Roadmap").click().run()
        assert not at.exception


def test_infeasible_constraints_and_roadmap(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _make_app(monkeypatch)
    at.run()
    assert not at.exception

    # Normal roadmap click first.
    _find_button(at, "Compute Upgrade Roadmap").click().run()
    assert not at.exception

    # Ban all 8 archetypes -> INFEASIBLE, friendly warning, no exception.
    arch_ms = next(m for m in at.multiselect if m.label == "Ban Archetypes")
    arch_ms.set_value([a.value for a in DeckArchetype]).run()
    assert not at.exception
    assert any("No feasible" in w.value for w in at.warning)

    _find_button(at, "Compute Upgrade Roadmap").click().run()
    assert not at.exception

    # Clear archetype bans, ban 60+ cards instead -> still clean recovery hint.
    arch_ms.set_value([])
    card_ms = next(m for m in at.multiselect if m.label == "Ban Cards")
    card_ms.set_value(list(card_ms.options[:65])).run()
    assert not at.exception


def test_strategist_chat_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _make_app(monkeypatch)
    at.run()
    assert not at.exception

    for prompt in [
        "",
        "   ",
        "asdfghjkl",
        "ban hog rider and fireball",
        "ban siege and graveyard and beatdown and bait and cycle and control and bridge spam",
    ]:
        at.chat_input[0].set_value(prompt).run()
        assert not at.exception


def test_feedback_missing_rating_long_comment_webhook_500_and_double_submit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import cr_agent.feedback.store as fb_store

    monkeypatch.setattr(fb_store, "DEFAULT_FEEDBACK_PATH", tmp_path / "feedback.jsonl")
    at = _make_app(monkeypatch)
    at.run()
    assert not at.exception

    # Missing rating -> Submit Feedback button is disabled.
    submit_btn = _find_button(at, "Submit Feedback")
    assert submit_btn.disabled is True

    # Set webhook to failing URL + 500-char comment + rapid double submit.
    monkeypatch.setenv("FEEDBACK_WEBHOOK_URL", "https://example.invalid/hook")
    with respx.mock(assert_all_called=False) as mock_router:
        mock_router.post("https://example.invalid/hook").mock(
            return_value=httpx.Response(500, text="boom")
        )
        rating_pill = next(p for p in at.get("pills") if p.label == "Rating")
        rating_pill.set_value("Solid").run()
        comment_input = next(t for t in at.text_input if "note" in t.label.lower())
        comment_input.set_value("X" * 500)
        _find_button(at, "Submit Feedback").click().run()
        assert not at.exception
        assert any("Webhook delivery failed" in w.value for w in at.warning)
        assert at.session_state["fb_nonce"] == 1
        assert _find_button(at, "Submit Feedback").disabled is True

        # Rapid second submit with no webhook failure after picking rating again.
        monkeypatch.delenv("FEEDBACK_WEBHOOK_URL", raising=False)
        rating_pill = next(p for p in at.get("pills") if p.label == "Rating")
        rating_pill.set_value("Decent").run()
        _find_button(at, "Submit Feedback").click().run()
        assert not at.exception
        assert at.session_state["fb_nonce"] == 2


def test_tab2_zero_input_per_rarity_roi_guide(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _make_app(monkeypatch)
    at.run()
    assert not at.exception

    _find_button(at, "Compute Upgrade Roadmap").click().run()
    assert not at.exception

    # Zero manual Wild Card or Gold input boxes anywhere on the page.
    assert len(at.number_input) == 0
    for txt in at.text_input:
        lower_label = txt.label.lower()
        assert "wild card" not in lower_label
        assert "gold" not in lower_label

    # Wrapping st.pills selector replaces nested st.tabs inside Tab 2.
    assert len(at.tabs) == 4
    roi_pills = at.get("pills")
    rarity_pill = next(p for p in roi_pills if "🏆 Overall" in p.options)
    for expected_opt in (
        "🏆 Overall",
        "⚪ Common",
        "🟠 Rare",
        "🟣 Epic",
        "🌈 Legendary",
        "👑 Champion",
        "✨ Evos & Heroes",
    ):
        assert expected_opt in rarity_pill.options

    joined_md = "\n".join(el.value for el in at.markdown)
    assert "cr-roi-card" in joined_md
    assert "onerror=" not in joined_md.lower()
    assert "Score Boost" in joined_md
    assert "Used in" in joined_md
    assert "Gold" in joined_md

    rarity_pill.set_value("⚪ Common").run()
    assert not at.exception
    common_md = "\n".join(el.value for el in at.markdown)
    assert "cr-roi-card common" in common_md

    rarity_pill = next(p for p in at.get("pills") if "🏆 Overall" in p.options)
    rarity_pill.set_value("✨ Evos & Heroes").run()
    assert not at.exception
    forms_md = "\n".join(el.value for el in at.markdown)
    assert "Next Evolutions to Unlock" in forms_md
    assert "Next Heroes to Unlock" in forms_md
    assert "cr-roi-card evo" in forms_md
    assert "cr-roi-card hero" in forms_md
    assert "onerror=" not in forms_md.lower()
    assert "Unlocks" in forms_md

    # Changing Personalization invalidates roadmap_key (cache misses until recomputed).
    pers_sel = next(s for s in at.selectbox if s.label == "Personalization")
    pers_sel.set_value(1.0).run()
    assert not at.exception
    assert any(
        "Compute Upgrade Roadmap (Top 5)" in info.value for info in at.info
    )


def test_live_refresh_is_session_scoped_and_clears_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CR_OFFLINE_TEST", "1")
    monkeypatch.setenv("CR_API_TOKEN", "synthetic-token")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("FEEDBACK_WEBHOOK_URL", raising=False)

    at = AppTest.from_file(_APP_PATH, default_timeout=20)
    with respx.mock(assert_all_called=False) as mock_router:
        mock_router.get(
            "https://proxy.royaleapi.dev/v1/players/%23ARENA1"
        ).mock(return_value=httpx.Response(200, json=_arena1_player_payload()))
        mock_router.get(
            "https://proxy.royaleapi.dev/v1/players/%23ARENA1/battlelog"
        ).mock(return_value=httpx.Response(200, json=[]))

        at.session_state["use_demo"] = False
        at.session_state["active_tag"] = "#ARENA1"
        at.session_state["chat_history"] = [("user", "hi"), ("assistant", "hello")]
        at.run()
        assert not at.exception
        assert at.session_state["refresh_nonce"] == 0

        _find_button(at, "Refresh").click().run()
        assert not at.exception
        assert at.session_state["refresh_nonce"] == 1
        assert at.session_state["chat_history"] == []


def test_tab3_starter_prompt_buttons(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _make_app(monkeypatch)
    at.run()
    assert not at.exception

    for starter in (
        "Ban Mega Knight & Elixir Golem",
        "Build my best Ladder deck",
        "Which card should I upgrade first?",
    ):
        _find_button(at, starter)

    _find_button(at, "Build my best Ladder deck").click().run()
    assert not at.exception
    assert len(at.session_state["chat_history"]) == 2
    assistant_reply = at.session_state["chat_history"][1][1]
    assert "Provider:" not in assistant_reply
    # Starter buttons disappear once chat_history is non-empty.
    assert not any("Build my best Ladder deck" in btn.label for btn in at.button)
    # Tab 3 renders Loss Diagnosis gracefully and app stays at exactly 4 tabs.
    assert len(at.tabs) == 4
    assert any("Recent 1v1 Loss Diagnosis" in ex.label for ex in at.expander)
    joined_captions = "\n".join(el.value for el in at.caption)
    assert "unlock loss diagnosis" in joined_captions


def test_tab4_opponent_scout_demo_and_hostile_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _make_app(monkeypatch)
    at.run()
    assert not at.exception

    # Click "Scout Demo Opponent" (offline, no CR_API_TOKEN required).
    _find_button(at, "Scout Demo Opponent").click().run()
    assert not at.exception
    joined_md = "\n".join(el.value for el in at.markdown)
    assert "Royal Rival" in joined_md
    assert "Your Counter Lineup" in joined_md
    assert "vs. Opponent" in joined_md
    assert "cr-card-grid" in joined_md

    # Switch to Duel Counter (4 unique decks, 32 unique cards).
    fmt_radio = next(r for r in at.radio if r.label == "Counter Format")
    fmt_radio.set_value("duel").run()
    assert not at.exception
    duel_md = "\n".join(el.value for el in at.markdown)
    assert "Unique Cards: 32/32" in duel_md

    # Hostile garbage opponent #TAG inputs must never crash AppTest.
    opp_input = next(t for t in at.text_input if t.label == "Opponent #TAG")
    for bad_tag in ("", "   ", "###", "!@#$%^&*()", "<script>alert(1)</script>", "A" * 120):
        opp_input.set_value(bad_tag)
        _find_button(at, "Scout & Counter").click().run()
        assert not at.exception

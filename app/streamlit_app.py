#!/usr/bin/env python3
"""Streamlined Clash Royale multi-format Deck Optimizer, Upgrade Guide, and Coach."""

from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import streamlit as st

_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from components.data import (  # noqa: E402
    build_demo_opponent,
    build_player_icon_map,
    cache_set,
    compute_player_fingerprint,
    discover_meta_corpus_options,
    get_scorer_load_error,
    get_secret_or_env,
    hydrate_env_from_secrets,
    load_level_calibrator,
    load_meta_corpus,
    load_meta_freshness_label,
    load_opponent_dossier,
    load_player_bundle,
    load_scorer,
)
from components.deck_card import (  # noqa: E402
    render_deck_card_html,
    render_duel_assignment_html,
    render_opponent_dossier_html,
    render_single_deck_tile,
    render_target_deck_html,
)
from components.theme import DARK_ROYAL_CSS  # noqa: E402
from components.upgrades import render_upgrades_view  # noqa: E402

from cr_agent.domain.cards import (  # noqa: E402
    CARD_REGISTRY,
    TOWER_TROOP_NAMES,
    DeckArchetype,
    get_card_metadata,
)
from cr_agent.scoring.evaluator import (  # noqa: E402
    WAR_BALANCED_PRESET,
    WAR_LEVEL_SAFE_PRESET,
    ScoringMode,
    WeightPreset,
)

if TYPE_CHECKING:
    from cr_agent.ml.matchups import MatchupReport
    from cr_agent.optimizer.advisor import UpgradeRoadmap
    from cr_agent.optimizer.scout import CounterLineupResult, OpponentDossier
    from cr_agent.optimizer.solver import GameFormat, OptimizationResult, OptimizedDeckSet

_MAX_TAG_INPUT_LEN = 32
_MAX_COMMENT_LEN = 280

_FORMAT_LABELS: dict[str, str] = {
    "ladder": "🏆 Ladder (1)",
    "seasonal_arena": "⚔️ Seasonal (2)",
    "clan_war": "🛡️ Clan War (4)",
}
_BUILD_MODE_LABELS: dict[str, str] = {
    "smart_mix": "✨ Smart Mix",
    "pure_meta": "📚 Pure Meta",
    "my_collection": "🛠️ My Collection",
}
_DECK_POOL_LABELS: dict[str, str] = {
    "proven": "Proven Meta (Recommended for War)",
    "balanced": "Proven + Emerging",
    "all": "Allow Experimental / Off-Meta",
}
_DECK_POOL_SHORT_LABELS: dict[str, str] = {
    "proven": "Proven Meta",
    "balanced": "Proven + Emerging",
    "all": "Experimental Allowed",
}
_GOAL_LABELS: dict[str, str] = {
    "best_overall": "Best Overall (Meta + Levels)",
    "pure_meta": "Pure Meta (Ignore Low Levels)",
    "level_safe": "Level-Safe (Max Levels First)",
    "tournament": "Tournament (Equal Levels)",
}
_PERSONALIZATION_LABELS: dict[float, str] = {
    0.0: "Pure Meta",
    0.5: "Balanced w/ My Style",
    1.0: "My Comfort Cards",
}
_VIEW_OPTIONS: tuple[str, ...] = ("Decks", "Upgrades", "Coach & Scout")
_RATING_OPTIONS: dict[str, Literal["solid", "decent", "weak"]] = {
    "👍 Solid": "solid",
    "😐 Decent": "decent",
    "👎 Weak": "weak",
}
_REASON_LABELS: dict[str, str] = {
    "Great picks": "spot_on",
    "Levels too low": "underleveled_cards",
    "Missing Evo/Hero": "missing_evos",
    "Don't like style": "dislike_archetype",
    "Weird swap": "awkward_deck",
}
_CHAT_STARTER_PROMPTS: tuple[str, ...] = (
    "Ban Mega Knight & Elixir Golem",
    "Build my best Ladder deck",
    "What should I upgrade first?",
)


def _filter_meta_by_pool_mode(
    decks: list[Any],
    pool_mode: Any,
    *,
    min_required: int = 1,
) -> list[Any]:
    """Filter meta decks by quality guard tier with graceful fallback."""
    mode_val = str(getattr(pool_mode, "value", pool_mode))
    if mode_val == "all" or not decks:
        return list(decks)
    if mode_val == "proven":
        proven = [
            d
            for d in decks
            if d.resolved_adoption_tier == "proven"
            or (d.resolved_adoption_tier == "unknown" and d.matches >= 40)
        ]
        if len(proven) >= min_required:
            return proven
    non_exp = [
        d
        for d in decks
        if d.resolved_adoption_tier in ("proven", "emerging")
        or (d.resolved_adoption_tier == "unknown" and d.matches >= 25)
    ]
    if len(non_exp) >= min_required:
        return non_exp
    return list(decks)


def _resolve_scoring_mode(
    game_format: GameFormat,
    goal_key: str,
) -> tuple[ScoringMode, ScoringMode | WeightPreset]:
    """Map one honest user-facing Goal selector to ``(base_mode, effective_mode)``."""
    from cr_agent.optimizer.solver import GameFormat as _GameFormat

    if goal_key == "tournament":
        return ScoringMode.LEVEL_CAPPED, ScoringMode.LEVEL_CAPPED
    if goal_key == "pure_meta":
        return ScoringMode.HIGH_LADDER, ScoringMode.HIGH_LADDER
    if goal_key == "level_safe":
        if game_format is _GameFormat.CLAN_WAR:
            return ScoringMode.LADDER_PUSH, WAR_LEVEL_SAFE_PRESET
        return ScoringMode.LADDER_PUSH, ScoringMode.LADDER_PUSH
    # "best_overall"
    if game_format is _GameFormat.CLAN_WAR:
        return ScoringMode.GENERAL, WAR_BALANCED_PRESET
    return ScoringMode.GENERAL, ScoringMode.GENERAL


def _render_recovery_hint(
    unlocked_count: int,
    has_bans: bool,
    required_cards: int,
    format_label: str,
) -> None:
    if unlocked_count < required_cards:
        st.warning(
            f"Your account has **{unlocked_count}** unlocked cards with valid levels. "
            f"This format requires **{required_cards} unique cards** — unlock more cards "
            "or switch to **Ladder (1)**."
        )
    elif has_bans:
        st.warning(
            f"No {format_label} matched your current filters. Open **Filters & Options** "
            "to loosen bans or enable **1-Card Swaps**."
        )
    else:
        st.warning(
            f"No feasible {format_label} was found. Try enabling **1-Card Swaps** in "
            "**Filters & Options**."
        )


def _render_compact_feedback(
    player_tag: str,
    best_sol: OptimizedDeckSet,
    mode: ScoringMode,
    game_format: GameFormat,
    personalization_strength: float,
) -> None:
    nonce = int(st.session_state["fb_nonce"])
    st.divider()
    if "fb_warning" in st.session_state:
        st.warning(str(st.session_state.pop("fb_warning")))
    c_lbl, c_pills = st.columns([1.4, 2.6], vertical_alignment="center")
    with c_lbl:
        st.caption("How do these decks look? *(Tag kept anonymous)*")
    with c_pills:
        selected_rating = st.pills(
            "Feedback rating",
            options=list(_RATING_OPTIONS.keys()),
            selection_mode="single",
            label_visibility="collapsed",
            key=f"fb_rating_{nonce}",
        )
    if selected_rating is None:
        return

    selected_reason_labels = st.pills(
        "Optional reason tags",
        options=list(_REASON_LABELS.keys()),
        selection_mode="multi",
        label_visibility="collapsed",
        key=f"fb_reasons_{nonce}",
    )
    comment = st.text_input(
        "Optional note",
        placeholder="e.g., Wish Mortar was higher level",
        max_chars=_MAX_COMMENT_LEN,
        label_visibility="collapsed",
        key=f"fb_comment_{nonce}",
    )
    if st.button("Send Feedback", key=f"fb_submit_{nonce}"):
        from cr_agent.feedback.store import DeckFeedback, hash_player_tag, submit_feedback

        n_decks = len(best_sol.decks)
        pillar_summary = {
            "M": round(sum(d.meta_score for d in best_sol.decks) / n_decks, 4),
            "L": round(sum(d.level_score for d in best_sol.decks) / n_decks, 4),
            "E": round(sum(d.evo_tower_score for d in best_sol.decks) / n_decks, 4),
            "A": round(sum(d.affinity_score for d in best_sol.decks) / n_decks, 4),
            "S": round(sum(d.synergy_score for d in best_sol.decks) / n_decks, 4),
        }
        reason_labels = list(cast(list[str], selected_reason_labels or []))
        fb = DeckFeedback(
            player_tag_hash=hash_player_tag(player_tag),
            mode=mode.value,
            game_format=game_format.value,
            personalization_strength=personalization_strength,
            q_set=round(best_sol.set_score.total_score, 4),
            deck_ids=tuple(d.deck_id for d in best_sol.decks),
            pillar_summary=pillar_summary,
            rating=_RATING_OPTIONS[str(selected_rating)],
            reason_tags=[_REASON_LABELS[lbl] for lbl in reason_labels if lbl in _REASON_LABELS],
            comment=((comment or "").strip()[:_MAX_COMMENT_LEN] or None),
        )
        webhook_url = get_secret_or_env("FEEDBACK_WEBHOOK_URL") or None
        outcome = submit_feedback(fb, webhook_url=webhook_url)
        if webhook_url and not outcome.posted_webhook:
            if outcome.saved_local:
                st.session_state["fb_nonce"] = nonce + 1
                st.session_state["fb_warning"] = (
                    f"Webhook delivery failed ({outcome.webhook_error}); saved locally instead."
                )
                st.rerun()
            else:
                st.warning("Could not send or save feedback right now.")
        elif outcome.posted_webhook or outcome.saved_local:
            st.session_state["fb_nonce"] = nonce + 1
            st.session_state["fb_toast"] = ("Thanks! Feedback saved.", "✅")
            st.rerun()
        else:
            st.warning("Could not save feedback right now.")


def main() -> None:
    st.set_page_config(
        page_title="Clash Royale Deck Optimizer",
        page_icon="⚔️",
        layout="wide",
    )
    st.markdown(DARK_ROYAL_CSS, unsafe_allow_html=True)
    hydrate_env_from_secrets()

    freshness = load_meta_freshness_label()
    freshness_html = (
        f'<span class="cr-freshness-pill">{html.escape(freshness)}</span>' if freshness else ""
    )
    st.markdown(
        '<div class="cr-hero">'
        '<h1 class="cr-hero-title">⚔️ Clash Royale <span>Deck Optimizer</span></h1>'
        f"{freshness_html}"
        "</div>",
        unsafe_allow_html=True,
    )

    st.session_state.setdefault("use_demo", not bool(get_secret_or_env("CR_API_TOKEN")))
    st.session_state.setdefault("active_tag", "DEMO" if st.session_state["use_demo"] else "")
    st.session_state.setdefault("_saved_format", "ladder")
    st.session_state.setdefault("_saved_build_mode", "smart_mix")
    st.session_state.setdefault("_saved_goal", "best_overall")
    st.session_state.setdefault("_saved_pers", 0.0)
    st.session_state.setdefault("_saved_expand", False)
    st.session_state.setdefault("_saved_seasonal_mode", "together")
    st.session_state.setdefault("_saved_seasonal_boost", 15)
    st.session_state.setdefault("_saved_war_separate", False)
    st.session_state.setdefault("selected_format", st.session_state["_saved_format"])
    st.session_state.setdefault("selected_build_mode", st.session_state["_saved_build_mode"])
    st.session_state.setdefault("selected_goal", st.session_state["_saved_goal"])
    st.session_state.setdefault("personalization_strength", st.session_state["_saved_pers"])
    st.session_state.setdefault("expand_variants", st.session_state["_saved_expand"])
    st.session_state.setdefault("seasonal_mode", st.session_state["_saved_seasonal_mode"])
    st.session_state.setdefault("seasonal_level_boost", st.session_state["_saved_seasonal_boost"])
    st.session_state.setdefault(
        "war_keep_current_separate",
        st.session_state["_saved_war_separate"],
    )
    st.session_state.setdefault("deck_pool_ladder", "balanced")
    st.session_state.setdefault("deck_pool_seasonal_arena", "balanced")
    st.session_state.setdefault("deck_pool_clan_war", "proven")
    st.session_state.setdefault("active_view", "Decks")
    st.session_state.setdefault("coach_subview", "Ask Coach")
    if st.session_state.pop("_pending_enable_swaps", False):
        st.session_state["expand_variants"] = True
        st.session_state["_saved_expand"] = True
    st.session_state.setdefault("arena1_default_names", [])
    st.session_state.setdefault("arena1_nonce", 0)
    st.session_state.setdefault("war_excl_default_names", [])
    st.session_state.setdefault("war_excl_nonce", 0)
    st.session_state.setdefault("fb_nonce", 0)
    st.session_state.setdefault("refresh_nonce", 0)
    st.session_state.setdefault("opt_cache", {})
    st.session_state.setdefault("roadmap_cache", {})
    st.session_state.setdefault("matchup_cache", {})
    st.session_state.setdefault("scout_cache", {})
    st.session_state.setdefault("last_active_decks", ())
    st.session_state.setdefault("scout_dossier", None)
    st.session_state.setdefault("scout_format", "snipe")
    st.session_state.setdefault("scout_target_mode", "player")
    st.session_state.setdefault("scout_level_rules", "friendly")
    st.session_state.setdefault("scout_counter_focus", "hard")
    st.session_state.setdefault("scout_single_cards", [])
    st.session_state.setdefault("scout_single_nonce", 0)
    st.session_state.setdefault("scout_single_tower", 159000000)
    st.session_state.setdefault("scout_single_evos", [])
    st.session_state.setdefault("scout_single_heroes", [])
    st.session_state.setdefault("scout_top_k", 3)
    st.session_state.setdefault("chat_history", [])
    if "fb_toast" in st.session_state:
        msg, icon = st.session_state.pop("fb_toast")
        st.toast(msg, icon=icon)
    if st.session_state.pop("refresh_toast", False):
        st.toast("Refreshing live player data...", icon="🔄")

    # --- Compact Hero Bar: #TAG + Optimize + Demo (+ Refresh when live) ---
    # Drawn before loading heavy ML/Parquet modules so the shell renders immediately.
    with st.form("hero_tag_form"):
        has_live = not st.session_state["use_demo"] and bool(st.session_state["active_tag"])
        if has_live:
            c_tag, c_go, c_demo, c_ref = st.columns(
                [3.4, 1.15, 0.75, 0.65], vertical_alignment="bottom"
            )
        else:
            c_tag, c_go, c_demo = st.columns([3.7, 1.2, 0.8], vertical_alignment="bottom")
            c_ref = None
        with c_tag:
            tag_draft = st.text_input(
                "Player #TAG",
                value=(
                    ""
                    if st.session_state["active_tag"] == "DEMO"
                    else str(st.session_state["active_tag"])
                ),
                placeholder="Paste your #TAG (tap your profile name in-game)",
                max_chars=_MAX_TAG_INPUT_LEN,
                label_visibility="collapsed",
            )
        with c_go:
            submitted_tag = st.form_submit_button("Optimize", type="primary", width="stretch")
        with c_demo:
            clicked_demo = st.form_submit_button("Demo", width="stretch")
        clicked_refresh = False
        if c_ref is not None:
            with c_ref:
                clicked_refresh = st.form_submit_button(
                    "↻", help="Refresh live data", width="stretch"
                )

        if submitted_tag:
            if tag_draft.strip():
                from cr_agent.api.client import InvalidTagError, normalize_player_tag

                try:
                    clean_tag = normalize_player_tag(tag_draft)
                    if (
                        st.session_state["active_tag"] != clean_tag
                        or st.session_state["use_demo"]
                    ):
                        st.session_state["chat_history"] = []
                        st.session_state["last_active_decks"] = ()
                        st.session_state["arena1_default_names"] = []
                        st.session_state["arena1_nonce"] = int(st.session_state["arena1_nonce"]) + 1
                    st.session_state["active_tag"] = clean_tag
                    st.session_state["use_demo"] = False
                except InvalidTagError as exc:
                    st.warning(f"Invalid player tag: {exc}")
            elif not st.session_state["use_demo"]:
                st.warning("Enter a valid Clash Royale #TAG or click **Demo**.")
        elif clicked_demo:
            if not st.session_state["use_demo"] or st.session_state["active_tag"] != "DEMO":
                st.session_state["chat_history"] = []
                st.session_state["last_active_decks"] = ()
                st.session_state["arena1_default_names"] = []
                st.session_state["arena1_nonce"] = int(st.session_state["arena1_nonce"]) + 1
            st.session_state["use_demo"] = True
            st.session_state["active_tag"] = "DEMO"
            st.rerun()
        elif clicked_refresh:
            st.session_state["refresh_nonce"] = int(st.session_state["refresh_nonce"]) + 1
            st.session_state["opt_cache"] = {}
            st.session_state["roadmap_cache"] = {}
            st.session_state["matchup_cache"] = {}
            st.session_state["scout_cache"] = {}
            st.session_state["synth_cache"] = {}
            st.session_state["last_active_decks"] = ()
            st.session_state["chat_history"] = []
            st.session_state["refresh_toast"] = True
            st.rerun()

    # --- Top-Level View Switcher (keeps Upgrades cleanly decoupled from game modes) ---
    if str(st.session_state["active_view"]) not in _VIEW_OPTIONS:
        st.session_state["active_view"] = "Decks"
    st.segmented_control(
        "Section",
        options=list(_VIEW_OPTIONS),
        selection_mode="single",
        label_visibility="collapsed",
        key="active_view",
    )
    if st.session_state["active_view"] is None:
        st.session_state["active_view"] = "Decks"
    active_view = str(st.session_state["active_view"])
    is_upgrades_view = active_view == "Upgrades"

    from cr_agent.optimizer.solver import (
        FORMAT_DEFAULT_NUM_DECKS,
        DeckPoolMode,
        GameFormat,
        OptimizerConfig,
        optimize_deck_sets,
        order_deck_slots,
    )

    corpus_options = [str(p) for p in discover_meta_corpus_options()]
    if not corpus_options:
        st.error("No meta deck data found.")
        st.stop()
    selected_corpus = corpus_options[0]

    name_to_id = {meta.name: meta.id for meta in CARD_REGISTRY.values()}
    all_card_names = sorted(name_to_id.keys())

    # --- Format Bar & Filters (shown for Decks / Coach & Scout, hidden for overall Upgrades) ---
    c_flt_hint: Any = None
    must_include_names: list[str] = []
    excluded_names: list[str] = []
    excluded_arch_names: list[str] = []
    top_k = 3
    min_owned_card_level: int | None = None
    seasonal_mode = str(
        st.session_state.get("seasonal_mode", st.session_state["_saved_seasonal_mode"])
    )
    raw_saved_boost = st.session_state.get(
        "seasonal_level_boost",
        st.session_state["_saved_seasonal_boost"],
    )
    seasonal_boost: int | None = int(raw_saved_boost) if raw_saved_boost is not None else None
    war_keep_separate = bool(
        st.session_state.get("war_keep_current_separate", st.session_state["_saved_war_separate"])
    )

    if is_upgrades_view:
        # Persist mode/filter selections across unmounted rerun on Upgrades.
        st.session_state["_saved_format"] = str(st.session_state["selected_format"])
        st.session_state["_saved_build_mode"] = str(st.session_state["selected_build_mode"])
        st.session_state["_saved_goal"] = str(st.session_state["selected_goal"])
        st.session_state["_saved_pers"] = float(st.session_state["personalization_strength"])
        st.session_state["_saved_expand"] = bool(st.session_state["expand_variants"])
        st.session_state["_saved_seasonal_mode"] = seasonal_mode
        st.session_state["_saved_seasonal_boost"] = raw_saved_boost
        st.session_state["_saved_war_separate"] = war_keep_separate
        game_format = GameFormat(str(st.session_state["_saved_format"]))
        build_mode = str(st.session_state["_saved_build_mode"])
        goal_key = str(st.session_state["_saved_goal"])
        personalization_strength = float(st.session_state["_saved_pers"])
        expand_variants = bool(st.session_state["_saved_expand"])
        deck_pool_key = str(
            st.session_state.get(
                f"deck_pool_{game_format.value}",
                "proven" if game_format is GameFormat.CLAN_WAR else "balanced",
            )
        )
    else:
        format_options = list(_FORMAT_LABELS.keys())
        if str(st.session_state["selected_format"]) not in format_options:
            st.session_state["selected_format"] = GameFormat.LADDER.value
        build_options = list(_BUILD_MODE_LABELS.keys())
        if str(st.session_state["selected_build_mode"]) not in build_options:
            st.session_state["selected_build_mode"] = "smart_mix"
        c_fmt, c_bld, c_flt_hint = st.columns([2.2, 2.0, 1.4], vertical_alignment="center")
        with c_fmt:
            st.segmented_control(
                "Format",
                options=format_options,
                format_func=lambda f: _FORMAT_LABELS[f],
                selection_mode="single",
                label_visibility="collapsed",
                key="selected_format",
            )
        with c_bld:
            st.segmented_control(
                "Build Strategy",
                options=build_options,
                format_func=lambda b: _BUILD_MODE_LABELS[b],
                selection_mode="single",
                label_visibility="collapsed",
                key="selected_build_mode",
            )
        if st.session_state["selected_format"] is None:
            st.session_state["selected_format"] = GameFormat.LADDER.value
        if st.session_state["selected_build_mode"] is None:
            st.session_state["selected_build_mode"] = "smart_mix"
        game_format = GameFormat(str(st.session_state["selected_format"]))
        build_mode = str(st.session_state["selected_build_mode"])
        st.session_state["_saved_format"] = game_format.value
        st.session_state["_saved_build_mode"] = build_mode

        with st.expander("⚙️ Filters & Options", expanded=False):
            g1, g2, g3 = st.columns([1.6, 1.3, 1.1])
            with g1:
                goal_key = str(
                    st.selectbox(
                        "Goal",
                        options=list(_GOAL_LABELS.keys()),
                        format_func=lambda k: _GOAL_LABELS[k],
                        key="selected_goal",
                    )
                )
            with g2:
                pers_options = list(_PERSONALIZATION_LABELS.keys())
                if float(st.session_state["personalization_strength"]) not in pers_options:
                    st.session_state["personalization_strength"] = 0.0
                personalization_strength = float(
                    st.selectbox(
                        "Playstyle Fit",
                        options=pers_options,
                        format_func=lambda v: _PERSONALIZATION_LABELS[v],
                        key="personalization_strength",
                    )
                )
            with g3:
                top_k = st.slider(
                    "Alternatives",
                    min_value=1,
                    max_value=5,
                    value=3,
                    key=f"top_k_{game_format.value}",
                )

            if build_mode == "pure_meta":
                t1, t2, t3 = st.columns([1.4, 1.3, 1.1], vertical_alignment="bottom")
                with t1:
                    expand_variants = st.toggle(
                        "Allow 1-Card Swaps (fills underleveled slots)",
                        key="expand_variants",
                    )
                with t2:
                    pool_key_name = f"deck_pool_{game_format.value}"
                    if str(st.session_state.get(pool_key_name, "")) not in _DECK_POOL_LABELS:
                        st.session_state[pool_key_name] = (
                            "proven" if game_format is GameFormat.CLAN_WAR else "balanced"
                        )
                    deck_pool_key = str(
                        st.selectbox(
                            "Deck Pool / Quality Guard",
                            options=list(_DECK_POOL_LABELS.keys()),
                            format_func=lambda k: _DECK_POOL_LABELS[k],
                            key=pool_key_name,
                        )
                    )
                with t3:
                    min_owned_card_level = st.selectbox(
                        "Minimum Card Level (strict)",
                        options=[None, 13, 14, 15, 16],
                        index=0,
                        format_func=lambda v: "Any level" if v is None else f"Min Lv {v}",
                        key=f"min_owned_lvl_{game_format.value}",
                    )
            else:
                expand_variants = bool(st.session_state["expand_variants"])
                t_pool, t_min = st.columns(2, vertical_alignment="bottom")
                with t_pool:
                    pool_key_name = f"deck_pool_{game_format.value}"
                    if str(st.session_state.get(pool_key_name, "")) not in _DECK_POOL_LABELS:
                        st.session_state[pool_key_name] = (
                            "proven" if game_format is GameFormat.CLAN_WAR else "balanced"
                        )
                    deck_pool_key = str(
                        st.selectbox(
                            "Deck Pool / Quality Guard",
                            options=list(_DECK_POOL_LABELS.keys()),
                            format_func=lambda k: _DECK_POOL_LABELS[k],
                            key=pool_key_name,
                        )
                    )
                with t_min:
                    min_owned_card_level = st.selectbox(
                        "Minimum Card Level (strict)",
                        options=[None, 13, 14, 15, 16],
                        index=0,
                        format_func=lambda v: "Any level" if v is None else f"Min Lv {v}",
                        key=f"min_owned_lvl_{game_format.value}",
                    )
                if build_mode == "smart_mix":
                    st.caption(
                        "Smart Mix: proven meta + safe 1-card swaps + collection-gap "
                        "War builder when levels or Min Card Level require it."
                    )
                else:
                    st.caption(
                        "My Collection: custom disjoint builder prioritizing your "
                        "highest-level and comfort cards."
                    )

            if game_format is GameFormat.SEASONAL_ARENA:
                sc1, sc2 = st.columns([2, 1])
                with sc1:
                    seasonal_mode = str(
                        st.radio(
                            "Seasonal Arena Setup",
                            options=["together", "arena2_only"],
                            format_func=lambda k: (
                                "Arena 1 + Arena 2 together (16 unique cards)"
                                if k == "together"
                                else "Arena 2 only (exclude Arena 1 deck)"
                            ),
                            horizontal=True,
                            key="seasonal_mode",
                        )
                    )
                with sc2:
                    raw_boost = st.selectbox(
                        "Arena 2 Level Floor",
                        options=[None, 14, 15, 16],
                        format_func=lambda v: "No boost" if v is None else f"Min Lv {v}",
                        key="seasonal_level_boost",
                    )
                    seasonal_boost = int(raw_boost) if raw_boost is not None else None
                st.session_state["_saved_seasonal_mode"] = seasonal_mode
                st.session_state["_saved_seasonal_boost"] = raw_boost
            elif game_format is GameFormat.CLAN_WAR:
                war_keep_separate = st.toggle(
                    "Keep my current in-game deck separate from War",
                    key="war_keep_current_separate",
                )
                st.session_state["_saved_war_separate"] = war_keep_separate

            f1, f2, f3 = st.columns(3)
            with f1:
                must_include_names = st.multiselect("Must-Include Cards", options=all_card_names)
            with f2:
                excluded_names = st.multiselect("Ban Cards", options=all_card_names)
            with f3:
                excluded_arch_names = st.multiselect(
                    "Ban Archetypes",
                    options=[arch.value for arch in DeckArchetype],
                )

        goal_key = str(st.session_state["selected_goal"])
        personalization_strength = float(st.session_state["personalization_strength"])
        expand_variants = bool(st.session_state["expand_variants"])
        st.session_state["_saved_goal"] = goal_key
        st.session_state["_saved_pers"] = personalization_strength
        st.session_state["_saved_expand"] = expand_variants
    is_arena2_only = game_format is GameFormat.SEASONAL_ARENA and seasonal_mode == "arena2_only"
    effective_min_card_level = seasonal_boost if is_arena2_only else None
    slot_min_card_levels = (
        (None, seasonal_boost)
        if (game_format is GameFormat.SEASONAL_ARENA and not is_arena2_only)
        else None
    )
    effective_num_decks = (
        1
        if (game_format is GameFormat.LADDER or is_arena2_only)
        else FORMAT_DEFAULT_NUM_DECKS[game_format]
    )
    base_mode, effective_scoring_mode = _resolve_scoring_mode(game_format, goal_key)

    must_include_ids = tuple(sorted(name_to_id[n] for n in must_include_names if n in name_to_id))
    excluded_ids = tuple(sorted(name_to_id[n] for n in excluded_names if n in name_to_id))
    excluded_archs = tuple(sorted(excluded_arch_names))

    use_demo = bool(st.session_state["use_demo"])
    active_tag = str(st.session_state["active_tag"])
    if not use_demo and not active_tag:
        st.info("Paste your Clash Royale **#TAG** above and click **Optimize**, or click **Demo**.")
        st.stop()

    try:
        with st.spinner("Loading meta decks..."):
            meta_decks = load_meta_corpus(Path(selected_corpus))
    except Exception as exc:
        st.error(f"Could not load meta deck data: {exc}")
        st.stop()

    from cr_agent.api.client import ClashRoyaleAPIError, InvalidTagError

    try:
        with st.spinner("Loading player profile..."):
            player, playstyle, player_battles = load_player_bundle(
                use_demo,
                active_tag,
                refresh_nonce=int(st.session_state["refresh_nonce"]),
            )
    except InvalidTagError as exc:
        st.warning(f"Invalid or unknown player tag: {exc}")
        st.stop()
    except Exception as exc:
        st.error(f"Could not load player data: {exc}")
        if st.button("Switch to Demo Account"):
            st.session_state["use_demo"] = True
            st.session_state["active_tag"] = "DEMO"
            st.rerun()
        st.stop()

    # Format-specific deck exclusions (Arena 1 / Ranked deck)
    arena1_excluded_names: list[str] = []
    war_excluded_names: list[str] = []
    current_deck_names = sorted(
        {
            get_card_metadata(card.id).name
            for card in player.current_deck
            if get_card_metadata(card.id).name in name_to_id
        }
    )
    if not is_upgrades_view and is_arena2_only:
        arena1_nonce = int(st.session_state["arena1_nonce"])
        arena1_default = [
            name for name in st.session_state["arena1_default_names"] if name in name_to_id
        ]
        with st.expander("Arena 1 Cards to Exclude", expanded=not bool(arena1_default)):
            if st.button("Exclude my current in-game deck", key="btn_exclude_current_deck"):
                existing_sel = list(
                    cast(
                        list[str],
                        st.session_state.get(f"arena1_ms_{arena1_nonce}", arena1_default),
                    )
                )
                st.session_state["arena1_default_names"] = sorted(
                    set(existing_sel) | set(current_deck_names)
                )
                st.session_state["arena1_nonce"] = arena1_nonce + 1
                st.rerun()
            arena1_excluded_names = st.multiselect(
                "Excluded Arena 1 Cards",
                options=all_card_names,
                default=arena1_default,
                key=f"arena1_ms_{arena1_nonce}",
            )
    elif not is_upgrades_view and game_format is GameFormat.CLAN_WAR and war_keep_separate:
        war_excl_nonce = int(st.session_state["war_excl_nonce"])
        war_excl_default = [
            name
            for name in (st.session_state["war_excl_default_names"] or current_deck_names)
            if name in name_to_id
        ]
        with st.expander("Kept-Separate Ranked Cards", expanded=False):
            war_excluded_names = st.multiselect(
                "Ranked / Ladder Deck Cards",
                options=all_card_names,
                default=war_excl_default,
                key=f"war_excl_ms_{war_excl_nonce}",
            )

    arena1_excluded_ids = tuple(
        sorted(name_to_id[n] for n in arena1_excluded_names if n in name_to_id)
    )
    war_excluded_ids = tuple(
        sorted(name_to_id[n] for n in war_excluded_names if n in name_to_id)
    )
    effective_excluded_ids = tuple(
        sorted(set(excluded_ids) | set(arena1_excluded_ids) | set(war_excluded_ids))
    )

    player_levels = {
        card.id: card.normalized_level
        for card in player.cards
        if card.normalized_level is not None
    }
    tower_levels = {
        troop.id: troop.normalized_level
        for troop in player.support_cards
        if troop.normalized_level is not None
    }
    target_int = max(11, min(16, round(playstyle.target_level)))
    maxed_count = sum(1 for lv in player_levels.values() if lv >= target_int)
    icon_map = build_player_icon_map(player)

    player_fingerprint = compute_player_fingerprint(player)
    safe_player = html.escape(f"{player.name} ({player.tag})")

    if is_upgrades_view:
        from cr_agent.optimizer.advisor import compute_upgrade_roadmap

        active_focus_decks = tuple(st.session_state.get("last_active_decks") or ())
        focus_sig = tuple(tuple(d.card_ids) for d in active_focus_decks)
        roadmap_key = (active_tag, player_fingerprint, selected_corpus, focus_sig)
        roadmap_cache: dict[tuple[Any, ...], UpgradeRoadmap] = st.session_state["roadmap_cache"]
        if roadmap_key not in roadmap_cache:
            with st.spinner("Analyzing upgrades for your decks, ROI, and meta versatility..."):
                cache_set(
                    roadmap_cache,
                    roadmap_key,
                    compute_upgrade_roadmap(
                        meta_decks,
                        player,
                        playstyle,
                        top_n=6,
                        focus_decks=active_focus_decks,
                    ),
                )
        roadmap = roadmap_cache[roadmap_key]
        st.markdown(
            '<div class="cr-kpi-strip">'
            f'<span class="cr-kpi-chip">👤 <strong>{safe_player}</strong></span>'
            f'<span class="cr-kpi-chip">🏆 <strong>{player.trophies:,}</strong></span>'
            f'<span class="cr-kpi-chip">Lv{target_int}: <strong>{maxed_count}</strong> maxed</span>'
            f'<span class="cr-kpi-chip">Playable Decks: '
            f'<strong>{roadmap.playable_deck_count}/{roadmap.total_meta_decks}</strong></span>'
            "</div>",
            unsafe_allow_html=True,
        )
        render_upgrades_view(roadmap, icon_map)
        return

    with st.spinner("Loading recommendation engine..."):
        scorer = load_scorer()
    scorer_error = get_scorer_load_error()
    if scorer_error:
        st.caption(
            f"⚠️ ML matchup model unavailable ({scorer_error}); using rule-based synergy fallback."
        )
    level_calibrator = (
        load_level_calibrator()
        if (base_mode is not ScoringMode.LEVEL_CAPPED or active_view != "Decks")
        else None
    )

    deck_pool_mode = DeckPoolMode(deck_pool_key)
    synthesized_fallback_only = (
        game_format is GameFormat.CLAN_WAR
        and build_mode == "smart_mix"
        and min_owned_card_level is None
    )

    effective_pers = (
        max(0.35, personalization_strength)
        if build_mode == "my_collection"
        else personalization_strength
    )
    use_swaps = (
        expand_variants
        if build_mode == "pure_meta"
        else True
    )
    use_custom_synth = build_mode in ("smart_mix", "my_collection")
    use_disjoint_war_synth = use_custom_synth and effective_num_decks >= 2 and (
        build_mode == "my_collection"
        or min_owned_card_level is not None
        or game_format is GameFormat.CLAN_WAR
    )
    scorer_key = "ml" if scorer is not None else "rules"
    expand_levels: tuple[int | None, ...] = (
        tuple(dict.fromkeys(slot_min_card_levels))
        if slot_min_card_levels is not None
        else (effective_min_card_level,)
    )
    synth_cache_key = (
        player_fingerprint,
        selected_corpus,
        build_mode,
        effective_num_decks,
        deck_pool_mode.value,
        effective_min_card_level,
        min_owned_card_level,
        slot_min_card_levels,
        must_include_ids,
        effective_excluded_ids,
        excluded_archs,
        scorer_key,
    )
    synth_cache: dict[tuple[Any, ...], list[Any]] = st.session_state.setdefault("synth_cache", {})
    if use_swaps:
        if synth_cache_key not in synth_cache:
            from cr_agent.optimizer.candidates import (
                expand_corpus_with_safe_variants,
                synthesize_custom_decks,
                synthesize_disjoint_war_pool,
            )

            expansion_base = _filter_meta_by_pool_mode(
                meta_decks,
                deck_pool_mode,
                min_required=effective_num_decks * 2,
            )
            with st.spinner("Building decks tailored to your collection..."):
                pool: list[Any] = list(meta_decks)
                seen_keys: set[tuple[frozenset[int], int]] = {
                    (frozenset(d.card_ids), d.tower_troop_id) for d in pool
                }
                for lvl in expand_levels:
                    expanded = expand_corpus_with_safe_variants(
                        expansion_base,
                        player,
                        target_level=playstyle.target_level,
                        min_card_level=lvl,
                        min_owned_card_level=min_owned_card_level,
                    )
                    for item in expanded:
                        if not item.is_substituted:
                            continue
                        key = (frozenset(item.card_ids), item.tower_troop_id)
                        if key not in seen_keys:
                            seen_keys.add(key)
                            pool.append(item)
                if use_custom_synth:
                    seen_custom_sets: set[frozenset[int]] = set()
                    custom_decks: list[Any] = []
                    if use_disjoint_war_synth:
                        for lvl in expand_levels:
                            for cd in synthesize_disjoint_war_pool(
                                expansion_base,
                                player,
                                playstyle,
                                synergy_scorer=scorer,
                                target_level=playstyle.target_level,
                                min_card_level=lvl,
                                min_owned_card_level=min_owned_card_level,
                                must_include_cards=frozenset(must_include_ids),
                                excluded_cards=frozenset(effective_excluded_ids),
                                excluded_archetypes=frozenset(
                                    DeckArchetype(a) for a in excluded_archs
                                ),
                                num_decks=effective_num_decks,
                                max_chains=10 if build_mode == "my_collection" else 6,
                                comfort_weight=0.28 if build_mode == "my_collection" else 0.16,
                                max_pool_decks=48 if build_mode == "my_collection" else 32,
                            ):
                                cset = frozenset(cd.card_ids)
                                if cset not in seen_custom_sets:
                                    seen_custom_sets.add(cset)
                                    custom_decks.append(cd)
                    total_custom_cap = 36 if build_mode == "my_collection" else 20
                    per_level_cap = max(
                        1, (total_custom_cap + len(expand_levels) - 1) // len(expand_levels)
                    )
                    single_custom_decks: list[Any] = []
                    for lvl in expand_levels:
                        for cd in synthesize_custom_decks(
                            expansion_base,
                            player,
                            playstyle,
                            synergy_scorer=scorer,
                            target_level=playstyle.target_level,
                            min_card_level=lvl,
                            min_owned_card_level=min_owned_card_level,
                            must_include_cards=frozenset(must_include_ids),
                            excluded_cards=frozenset(effective_excluded_ids),
                            excluded_archetypes=frozenset(
                                DeckArchetype(a) for a in excluded_archs
                            ),
                            max_swaps=3 if build_mode == "my_collection" else 2,
                            max_custom_decks=per_level_cap,
                            comfort_weight=0.28 if build_mode == "my_collection" else 0.16,
                        ):
                            cset = frozenset(cd.card_ids)
                            if (
                                cset not in seen_custom_sets
                                and len(single_custom_decks) < total_custom_cap
                            ):
                                seen_custom_sets.add(cset)
                                single_custom_decks.append(cd)
                    pool = [*pool, *custom_decks, *single_custom_decks]
                cache_set(synth_cache, synth_cache_key, pool)
        candidates = synth_cache[synth_cache_key]
    else:
        candidates = meta_decks

    # --- Solve & Coverage-Rerank Once (shared across KPI, Decks, Feedback, Coach) ---
    scoring_mode_key = (
        f"war_preset_{goal_key}"
        if isinstance(effective_scoring_mode, WeightPreset)
        else base_mode.value
    )
    opt_key = (
        active_tag,
        player_fingerprint,
        selected_corpus,
        game_format.value,
        effective_num_decks,
        scoring_mode_key,
        build_mode,
        deck_pool_mode.value,
        synthesized_fallback_only,
        effective_pers,
        effective_min_card_level,
        min_owned_card_level,
        slot_min_card_levels,
        use_swaps,
        must_include_ids,
        effective_excluded_ids,
        excluded_archs,
        top_k,
    )
    opt_cache: dict[tuple[Any, ...], OptimizationResult] = st.session_state["opt_cache"]
    if opt_key not in opt_cache:
        with st.spinner("Finding your best decks..."):
            cache_set(
                opt_cache,
                opt_key,
                optimize_deck_sets(
                    candidates,
                    player,
                    playstyle,
                    config=OptimizerConfig(
                        game_format=game_format,
                        num_decks=effective_num_decks,
                        mode=effective_scoring_mode,
                        deck_pool_mode=deck_pool_mode,
                        synthesized_fallback_only=synthesized_fallback_only,
                        personalization_strength=effective_pers,
                        min_card_level=effective_min_card_level,
                        min_owned_card_level=min_owned_card_level,
                        slot_min_card_levels=slot_min_card_levels,
                        diverse_alternatives=True,
                        must_include_cards=frozenset(must_include_ids),
                        excluded_cards=frozenset(effective_excluded_ids),
                        excluded_archetypes=frozenset(DeckArchetype(a) for a in excluded_archs),
                        top_k=top_k,
                    ),
                    synergy_scorer=scorer,
                ),
            )
    result = opt_cache[opt_key]

    matchup_cache: dict[tuple[Any, ...], MatchupReport] = st.session_state["matchup_cache"]
    all_matchup_reports: dict[int, dict[str, MatchupReport]] = {}
    HybridSynergyScorer: Any = None
    if scorer is not None and result.solutions:
        from cr_agent.ml.matchups import (
            analyze_lineup_coverage,
            compute_archetype_matchups,
            rerank_lineups_by_coverage,
        )
        from cr_agent.ml.validity_gate import HybridSynergyScorer as _HybridSynergyScorer

        HybridSynergyScorer = _HybridSynergyScorer
        if isinstance(scorer, HybridSynergyScorer):
            for sol in result.solutions:
                per_sol: dict[str, MatchupReport] = {}
                for d_item in sol.decks:
                    m_key = (
                        selected_corpus,
                        d_item.deck_id,
                        d_item.active_evolutions,
                        d_item.active_heroes,
                        d_item.tower_troop_id,
                    )
                    if m_key not in matchup_cache:
                        cache_set(
                            matchup_cache,
                            m_key,
                            compute_archetype_matchups(d_item, meta_decks, scorer),
                        )
                    per_sol[d_item.deck_id] = matchup_cache[m_key]
                all_matchup_reports[sol.rank] = per_sol

    ordered_solutions = list(result.solutions)
    if effective_num_decks >= 2 and len(ordered_solutions) >= 2 and all_matchup_reports:
        reports_by_rank = {
            rk: list(rmap.values()) for rk, rmap in all_matchup_reports.items()
        }
        reranked = rerank_lineups_by_coverage(ordered_solutions, reports_by_rank)
        rank_lookup = {
            tuple(d.deck_id for d in s_orig.decks): all_matchup_reports.get(s_orig.rank, {})
            for s_orig in ordered_solutions
        }
        all_matchup_reports = {
            s_new.rank: rank_lookup.get(tuple(d.deck_id for d in s_new.decks), {})
            for s_new in reranked
        }
        ordered_solutions = reranked

    top_sol = ordered_solutions[0] if ordered_solutions else None
    if top_sol is not None:
        st.session_state["last_active_decks"] = tuple(top_sol.decks)
    best_score_label = f"{top_sol.set_score.total_score:.0f}/100" if top_sol else "No match"
    if c_flt_hint is not None:
        with c_flt_hint:
            active_filters_note = (
                f"{_GOAL_LABELS[goal_key]} · {_DECK_POOL_SHORT_LABELS[deck_pool_key]}"
            )
            if build_mode == "pure_meta" and expand_variants:
                active_filters_note += " · Swaps On"
            if effective_excluded_ids or must_include_ids or excluded_archs:
                active_filters_note += " · Custom Bans"
            st.caption(active_filters_note)

    score_lbl = "Deck Score" if effective_num_decks == 1 else "Lineup Score"
    st.markdown(
        '<div class="cr-kpi-strip">'
        f'<span class="cr-kpi-chip">👤 <strong>{safe_player}</strong></span>'
        f'<span class="cr-kpi-chip">🏆 <strong>{player.trophies:,}</strong></span>'
        f'<span class="cr-kpi-chip">Lv{target_int}: <strong>{maxed_count}</strong> maxed</span>'
        f'<span class="cr-kpi-chip">{score_lbl}: <strong>{best_score_label}</strong></span>'
        "</div>",
        unsafe_allow_html=True,
    )

    format_label = (
        "Ladder deck"
        if game_format is GameFormat.LADDER
        else (
            "Arena 2 deck"
            if is_arena2_only
            else ("2-deck Seasonal set" if effective_num_decks == 2 else "4-deck War lineup")
        )
    )

    if active_view == "Decks":
        if not ordered_solutions:
            required_cards = 8 * effective_num_decks
            if min_owned_card_level is not None:
                excl_set = set(effective_excluded_ids)
                eligible_at_min_lvl = sum(
                    1
                    for cid, lv in player_levels.items()
                    if lv >= min_owned_card_level and cid not in excl_set
                )
                if eligible_at_min_lvl < required_cards:
                    st.warning(
                        f"You have **{eligible_at_min_lvl}** cards at "
                        f"**Lv{min_owned_card_level}+**"
                        + (" (after bans)" if excl_set else "")
                        + f", but {format_label} needs **{required_cards} unique cards** — "
                        "lower **Minimum Card Level**, loosen bans, or switch format."
                    )
                else:
                    st.warning(
                        f"You have **{eligible_at_min_lvl}** cards at "
                        f"**Lv{min_owned_card_level}+**, but no {format_label} met role & "
                        "archetype constraints. Try **My Collection** mode, loosen bans, or "
                        "lower **Minimum Card Level**."
                    )
            else:
                _render_recovery_hint(
                    len(player_levels),
                    bool(must_include_ids or effective_excluded_ids or excluded_archs),
                    required_cards=required_cards,
                    format_label=format_label,
                )
        else:
            if (
                game_format is GameFormat.CLAN_WAR
                and top_sol is not None
                and deck_pool_mode is DeckPoolMode.PROVEN
                and any(d.is_synthesized for d in top_sol.decks)
            ):
                st.caption(
                    "Note: Collection-gap fallback active — one or more custom decks were used "
                    "because proven meta decks alone could not fill 4 leveled War decks."
                )
            elif (
                game_format is GameFormat.CLAN_WAR
                and not use_swaps
                and top_sol is not None
                and any(d.level_score < 0.50 for d in top_sol.decks)
            ):
                sw_l, sw_r = st.columns([3.4, 1.2], vertical_alignment="center")
                with sw_l:
                    st.info(
                        "Some War decks have low-level cards. 1-Card Swaps can fill those slots."
                    )
                with sw_r:
                    if st.button("Enable Swaps", key="btn_enable_war_swaps", width="stretch"):
                        st.session_state["_pending_enable_swaps"] = True
                        st.rerun()

            for sol_idx, sol in enumerate(ordered_solutions):
                s = sol.set_score
                m_reports = all_matchup_reports.get(sol.rank, {})
                is_primary = sol_idx == 0

                def _render_solution(
                    cur_sol: OptimizedDeckSet = sol,
                    cur_reports: dict[str, MatchupReport] = m_reports,
                ) -> None:
                    if effective_num_decks == 1:
                        deck = cur_sol.decks[0]
                        est_wr = (
                            level_calibrator.estimate_win_rate_vs_meta(
                                deck,
                                meta_decks,
                                player_levels,
                                tower_levels,
                                target_level=target_int,
                                min_card_level=effective_min_card_level,
                            )
                            if (
                                level_calibrator is not None
                                and base_mode is not ScoringMode.LEVEL_CAPPED
                            )
                            else None
                        )
                        _, center_col, _ = st.columns([0.5, 3.0, 0.5])
                        with center_col:
                            render_single_deck_tile(
                                deck,
                                cur_sol.copy_urls[deck.deck_id],
                                player_levels,
                                tower_levels,
                                icon_map,
                                base_mode,
                                target_level=target_int,
                                slot_label=(
                                    "#1 Recommended"
                                    if cur_sol.rank == 1
                                    else f"Option #{cur_sol.rank}"
                                ),
                                matchup_report=cur_reports.get(deck.deck_id),
                                personalization_strength=personalization_strength,
                                boost_min_level=effective_min_card_level,
                                display_fixed_level=(
                                    11 if base_mode is ScoringMode.LEVEL_CAPPED else None
                                ),
                                est_meta_wr=est_wr,
                            )
                    else:
                        if cur_reports:
                            cov_warns = analyze_lineup_coverage(list(cur_reports.values()))
                            if cov_warns:
                                st.warning(" · ".join(cov_warns))
                            else:
                                st.caption("✅ Balanced coverage across all meta archetypes.")
                        grid_cols = st.columns(2)
                        for idx, deck in enumerate(cur_sol.decks):
                            slot_boost = (
                                slot_min_card_levels[idx]
                                if slot_min_card_levels is not None
                                and idx < len(slot_min_card_levels)
                                else effective_min_card_level
                            )
                            est_wr = (
                                level_calibrator.estimate_win_rate_vs_meta(
                                    deck,
                                    meta_decks,
                                    player_levels,
                                    tower_levels,
                                    target_level=target_int,
                                    min_card_level=slot_boost,
                                )
                                if (
                                    level_calibrator is not None
                                    and base_mode is not ScoringMode.LEVEL_CAPPED
                                )
                                else None
                            )
                            if game_format is GameFormat.SEASONAL_ARENA:
                                boost_tag = (
                                    f" (Min Lv{slot_boost})"
                                    if slot_boost is not None
                                    else " (Real Levels)"
                                )
                                label = f"Arena {idx + 1}{boost_tag}"
                            else:
                                label = f"War Deck {idx + 1}"
                            with grid_cols[idx % 2]:
                                render_single_deck_tile(
                                    deck,
                                    cur_sol.copy_urls[deck.deck_id],
                                    player_levels,
                                    tower_levels,
                                    icon_map,
                                    base_mode,
                                    target_level=target_int,
                                    slot_label=label,
                                    matchup_report=cur_reports.get(deck.deck_id),
                                    personalization_strength=personalization_strength,
                                    boost_min_level=slot_boost,
                                    display_fixed_level=(
                                        11 if base_mode is ScoringMode.LEVEL_CAPPED else None
                                    ),
                                    est_meta_wr=est_wr,
                                    is_war_context=(game_format is GameFormat.CLAN_WAR),
                                )

                if is_primary:
                    if effective_num_decks > 1:
                        st.markdown(
                            f"### Recommended Lineup · **{s.total_score:.0f}/100** "
                            f"*(avg {s.mean_score:.0f} · min {s.min_score:.0f} · "
                            f"{sol.unique_card_count} cards)*"
                        )
                    _render_solution()
                else:
                    arch_summary = " / ".join(
                        d.archetype.value.replace("_", " ").title() for d in sol.decks
                    )
                    exp_title = (
                        f"Option #{sol.rank} · {sol.decks[0].name} ({s.total_score:.0f}/100)"
                        if effective_num_decks == 1
                        else f"Lineup #{sol.rank} · {s.total_score:.0f}/100 · {arch_summary}"
                    )
                    with st.expander(exp_title, expanded=False):
                        _render_solution()

            if top_sol is not None:
                _render_compact_feedback(
                    player.tag,
                    top_sol,
                    base_mode,
                    game_format,
                    personalization_strength,
                )

    else:
        # --- Coach & Scout combined view ---
        if str(st.session_state["coach_subview"]) not in ("Ask Coach", "Opponent Scout"):
            st.session_state["coach_subview"] = "Ask Coach"
        st.segmented_control(
            "Tool",
            options=["Ask Coach", "Opponent Scout"],
            selection_mode="single",
            label_visibility="collapsed",
            key="coach_subview",
        )
        if st.session_state["coach_subview"] is None:
            st.session_state["coach_subview"] = "Ask Coach"

        if st.session_state["coach_subview"] == "Ask Coach":
            from cr_agent.profiler.loss_diagnosis import diagnose_recent_losses

            diagnosis = diagnose_recent_losses(player, player_battles)
            nemesis_prompt: str | None = None
            with st.expander("Recent 1v1 Form & Loss Diagnosis", expanded=True):
                if diagnosis.total_standard_games == 0:
                    st.caption(diagnosis.summary_bullets[0])
                else:
                    wins_count = diagnosis.total_standard_games - diagnosis.total_losses
                    top_threat = (
                        diagnosis.top_threat_cards[0].card_name
                        if diagnosis.top_threat_cards
                        else "None"
                    )
                    top_nem = (
                        diagnosis.nemesis_archetypes[0]
                        if diagnosis.nemesis_archetypes
                        else None
                    )
                    nem_label = (
                        top_nem.archetype.value.replace("_", " ").title()
                        if (top_nem is not None and top_nem.win_rate < 0.50)
                        else "None (<50%)"
                    )
                    d1, d2, d3 = st.columns(3)
                    d1.metric("1v1 Record", f"{wins_count}W / {diagnosis.total_losses}L")
                    d2.metric("Losing Archetype", nem_label)
                    d3.metric("Top Threat Card", top_threat)
                    for bullet in diagnosis.summary_bullets:
                        st.markdown(f"- {bullet}")
                    if top_nem is not None and top_nem.win_rate < 0.50 and st.button(
                        f"Build Counter vs. {nem_label}",
                        key="diag_counter_btn",
                    ):
                        nemesis_prompt = (
                            f"Why am I losing lately to {nem_label}? "
                            f"Build my best Ladder counter deck vs. {nem_label}."
                        )

            starter_prompt: str | None = None
            if not st.session_state["chat_history"]:
                cols = st.columns(len(_CHAT_STARTER_PROMPTS))
                for idx, label in enumerate(_CHAT_STARTER_PROMPTS):
                    with cols[idx]:
                        if st.button(label, key=f"chat_starter_{idx}", width="stretch"):
                            starter_prompt = label

            for role, content in st.session_state["chat_history"]:
                with st.chat_message(role):
                    st.markdown(content)
            prompt = st.chat_input(
                "Ask e.g. 'ban Mega Knight & Elixir Golem' or 'what should I upgrade first?'"
            )
            active_prompt = nemesis_prompt or starter_prompt or prompt
            if active_prompt is not None:
                cleaned = active_prompt.strip()
                if cleaned:
                    st.session_state["chat_history"].append(("user", cleaned))
                    with st.spinner("Thinking through constraints..."):
                        from cr_agent.agent.coach import CoachTools, DeckCoachAgent

                        coach_pool_by_format = {
                            GameFormat.LADDER: DeckPoolMode(
                                str(st.session_state.get("deck_pool_ladder", "balanced"))
                            ),
                            GameFormat.SEASONAL_ARENA: DeckPoolMode(
                                str(
                                    st.session_state.get(
                                        "deck_pool_seasonal_arena", "balanced"
                                    )
                                )
                            ),
                            GameFormat.CLAN_WAR: DeckPoolMode(
                                str(st.session_state.get("deck_pool_clan_war", "proven"))
                            ),
                        }
                        tools = CoachTools(
                            player,
                            playstyle,
                            meta_decks,
                            battles=player_battles,
                            synergy_scorer=scorer,
                            personalization_strength=personalization_strength,
                            min_card_level=effective_min_card_level,
                            min_owned_card_level=min_owned_card_level,
                            slot_min_card_levels=slot_min_card_levels,
                            scoring_mode_override=(
                                effective_scoring_mode
                                if isinstance(effective_scoring_mode, WeightPreset)
                                else None
                            ),
                            base_excluded_cards=frozenset(effective_excluded_ids),
                            base_must_include_cards=frozenset(must_include_ids),
                            base_excluded_archetypes=frozenset(
                                DeckArchetype(a) for a in excluded_archs
                            ),
                            default_expand_variants=expand_variants,
                            deck_pool_mode_by_format=coach_pool_by_format,
                        )
                        response = DeckCoachAgent(tools).chat(
                            cleaned,
                            default_mode=base_mode,
                            default_format=game_format,
                        )
                    st.session_state["chat_history"].append(("assistant", response.reply))
                    st.rerun()

        else:
            from cr_agent.optimizer.scout import (
                build_single_deck_dossier,
                format_scouted_deck_label,
                parse_deck_copy_url,
                scout_opponent,
                solve_counter_lineup,
            )

            st.caption(
                "Counter an opponent's **#TAG** pool or **one specific deck** "
                "(paste link or pick 8 cards). Friendly mode removes all card & tower level bias."
            )
            sc_c1, sc_c2 = st.columns(2)
            with sc_c1:
                scout_target_mode = st.radio(
                    "Target",
                    options=["player", "single_deck"],
                    format_func=lambda v: (
                        "Player #TAG" if v == "player" else "Single Deck"
                    ),
                    horizontal=True,
                    key="scout_target_mode",
                )
            with sc_c2:
                scout_format = st.radio(
                    "Counter Format",
                    options=["snipe", "duel"],
                    format_func=lambda v: (
                        "1v1 Snipe (1 Deck)" if v == "snipe" else "Duel Counter (4 Decks)"
                    ),
                    horizontal=True,
                    key="scout_format",
                )
            sc_c3, sc_c4 = st.columns(2)
            with sc_c3:
                scout_level_rules = st.radio(
                    "Level Rules",
                    options=["friendly", "real"],
                    format_func=lambda v: (
                        "Friendly (Lv 11 Cap)"
                        if v == "friendly"
                        else "Real Levels (Ladder / War)"
                    ),
                    horizontal=True,
                    key="scout_level_rules",
                )
            with sc_c4:
                scout_counter_focus = st.radio(
                    "Counter Focus",
                    options=["hard", "balanced"],
                    format_func=lambda v: (
                        "Hard Counter (Max Win %)" if v == "hard" else "Balanced (Win % + Meta)"
                    ),
                    horizontal=True,
                    key="scout_counter_focus",
                )
            friendly_lv11 = scout_level_rules == "friendly"
            counter_weight = 0.85 if scout_counter_focus == "hard" else 0.65
            id_to_name = {meta.id: meta.name for meta in CARD_REGISTRY.values()}

            active_dossier: OpponentDossier | None = None
            target_deck_idx: int | None = None

            if scout_target_mode == "player":
                with st.form("scout_opponent_form"):
                    sc_in, sc_btn = st.columns([3.2, 1.3], vertical_alignment="bottom")
                    with sc_in:
                        opp_tag_input = st.text_input(
                            "Opponent #TAG",
                            placeholder="#2PP",
                            max_chars=_MAX_TAG_INPUT_LEN,
                            key="scout_opp_tag_input",
                        )
                    with sc_btn:
                        submitted_scout = st.form_submit_button(
                            "Scout & Counter", type="primary", width="stretch"
                        )
                if st.button("Scout Demo Opponent"):
                    opp_prof, opp_logs = build_demo_opponent(meta_decks)
                    st.session_state["scout_dossier"] = scout_opponent(opp_prof, opp_logs)

                if submitted_scout:
                    cleaned_opp = opp_tag_input.strip()
                    if not cleaned_opp:
                        st.warning("Enter an opponent #TAG or click **Scout Demo Opponent**.")
                    else:
                        try:
                            with st.spinner("Scouting opponent deck pool..."):
                                st.session_state["scout_dossier"] = load_opponent_dossier(
                                    cleaned_opp,
                                    refresh_nonce=int(st.session_state["refresh_nonce"]),
                                )
                        except InvalidTagError:
                            st.warning("Invalid opponent #TAG. Use 3-14 letters/digits.")
                        except (ClashRoyaleAPIError, ValueError) as exc:
                            st.info(str(exc))

                active_dossier = st.session_state.get("scout_dossier")
                if active_dossier is not None:
                    if scout_format == "snipe" and len(active_dossier.top_decks) >= 2:
                        deck_choice_opts: list[int | None] = [
                            None,
                            *range(len(active_dossier.top_decks)),
                        ]
                        target_idx_key = f"scout_target_idx_{active_dossier.tag}"
                        prev_idx = st.session_state.get(target_idx_key)
                        if prev_idx not in deck_choice_opts:
                            st.session_state[target_idx_key] = None
                        dossier_decks = active_dossier.top_decks
                        target_deck_idx = st.selectbox(
                            "Target Opponent Deck",
                            options=deck_choice_opts,
                            format_func=lambda idx: (
                                "All Scouted Decks (weighted avg)"
                                if idx is None
                                else format_scouted_deck_label(dossier_decks[idx], idx)
                            ),
                            key=target_idx_key,
                        )
                    st.markdown(
                        render_opponent_dossier_html(
                            active_dossier,
                            highlight_index=target_deck_idx,
                        ),
                        unsafe_allow_html=True,
                    )
            else:
                single_nonce = int(st.session_state["scout_single_nonce"])
                with st.form("scout_link_form"):
                    lk_in, lk_btn = st.columns([3.4, 1.1], vertical_alignment="bottom")
                    with lk_in:
                        link_input = st.text_input(
                            "Paste Opponent Deck Link",
                            placeholder="https://link.clashroyale.com/en?clashroyale://copyDeck?deck=...",
                            key="scout_deck_link_input",
                        )
                    with lk_btn:
                        loaded_link = st.form_submit_button("Load Link", width="stretch")
                if loaded_link:
                    try:
                        parsed_ids, parsed_tt = parse_deck_copy_url(link_input)
                        st.session_state["scout_single_cards"] = [
                            id_to_name[cid] for cid in parsed_ids if cid in id_to_name
                        ]
                        if parsed_tt is not None:
                            st.session_state["scout_single_tower"] = parsed_tt
                        st.session_state["scout_single_evos"] = []
                        st.session_state["scout_single_heroes"] = []
                        st.session_state["scout_single_nonce"] = single_nonce + 1
                        st.rerun()
                    except ValueError as exc:
                        st.warning(str(exc))

                meta_pick_options = list(range(min(40, len(meta_decks))))
                if meta_pick_options:
                    mp_in, mp_btn = st.columns([3.4, 1.1], vertical_alignment="bottom")
                    with mp_in:
                        picked_meta_idx = int(
                            st.selectbox(
                                "Or Load a Meta Deck",
                                options=meta_pick_options,
                                format_func=lambda i: (
                                    f"{meta_decks[i].name} ("
                                    + meta_decks[i].resolved_archetype.value.replace(
                                        "_", " "
                                    ).title()
                                    + ")"
                                ),
                                key="scout_meta_pick_idx",
                            )
                        )
                    with mp_btn:
                        if st.button("Load Deck", key="scout_load_meta_btn", width="stretch"):
                            picked_d = meta_decks[picked_meta_idx]
                            st.session_state["scout_single_cards"] = [
                                id_to_name[cid] for cid in picked_d.card_ids if cid in id_to_name
                            ]
                            st.session_state["scout_single_tower"] = picked_d.tower_troop_id
                            st.session_state["scout_single_evos"] = [
                                id_to_name[cid]
                                for cid in picked_d.required_evo_card_ids
                                if cid in id_to_name
                            ]
                            st.session_state["scout_single_heroes"] = [
                                id_to_name[cid]
                                for cid in picked_d.required_hero_card_ids
                                if cid in id_to_name
                            ]
                            st.session_state["scout_single_nonce"] = single_nonce + 1
                            st.rerun()

                default_single_cards = [
                    n for n in st.session_state["scout_single_cards"] if n in name_to_id
                ][:8]
                picked_single_names = list(
                    st.multiselect(
                        "Opponent 8 Cards",
                        options=all_card_names,
                        default=default_single_cards,
                        max_selections=8,
                        key=f"scout_single_ms_{single_nonce}",
                    )
                )
                st.session_state["scout_single_cards"] = picked_single_names

                with st.expander("Optional: Tower Troop, Evos & Heroes", expanded=False):
                    tower_opts = sorted(TOWER_TROOP_NAMES.keys())
                    cur_tt = int(st.session_state["scout_single_tower"])
                    if cur_tt not in tower_opts:
                        cur_tt = tower_opts[0]
                    single_tt_id = int(
                        st.selectbox(
                            "Opponent Tower Troop",
                            options=tower_opts,
                            index=tower_opts.index(cur_tt),
                            format_func=lambda tid: TOWER_TROOP_NAMES[tid],
                            key=f"scout_single_tt_{single_nonce}",
                        )
                    )
                    st.session_state["scout_single_tower"] = single_tt_id
                    default_evos = [
                        n
                        for n in st.session_state["scout_single_evos"]
                        if n in picked_single_names
                    ]
                    default_heroes = [
                        n
                        for n in st.session_state["scout_single_heroes"]
                        if n in picked_single_names
                    ]
                    evo_key = f"scout_single_evos_{single_nonce}"
                    hero_key = f"scout_single_heroes_{single_nonce}"
                    if evo_key in st.session_state:
                        st.session_state[evo_key] = [
                            n for n in st.session_state[evo_key] if n in picked_single_names
                        ]
                    if hero_key in st.session_state:
                        st.session_state[hero_key] = [
                            n for n in st.session_state[hero_key] if n in picked_single_names
                        ]
                    single_evo_names = list(
                        st.multiselect(
                            "Opponent Active Evolutions",
                            options=picked_single_names,
                            default=default_evos,
                            max_selections=2,
                            key=evo_key,
                        )
                    )
                    single_hero_names = list(
                        st.multiselect(
                            "Opponent Active Heroes",
                            options=picked_single_names,
                            default=default_heroes,
                            max_selections=2,
                            key=hero_key,
                        )
                    )
                    st.session_state["scout_single_evos"] = single_evo_names
                    st.session_state["scout_single_heroes"] = single_hero_names

                if len(picked_single_names) < 8:
                    st.info(
                        f"Select **{8 - len(picked_single_names)}** more card(s) "
                        "(or paste a deck link / load a meta deck above) to build counters."
                    )
                else:
                    single_ids = [name_to_id[n] for n in picked_single_names]
                    single_evo_ids = [name_to_id[n] for n in single_evo_names if n in name_to_id]
                    single_hero_ids = [name_to_id[n] for n in single_hero_names if n in name_to_id]
                    target_lvl = 11 if friendly_lv11 else target_int
                    active_dossier = build_single_deck_dossier(
                        single_ids,
                        tower_troop_id=single_tt_id,
                        active_evolutions=single_evo_ids,
                        active_heroes=single_hero_ids,
                        card_levels=[target_lvl] * 8,
                        tower_level=target_lvl,
                        name="Single Target Deck",
                        tag="#SINGLE",
                    )
                    st.markdown(
                        render_target_deck_html(
                            active_dossier.top_decks[0],
                            icon_map,
                            label="Target Opponent Deck",
                            display_level=11 if friendly_lv11 else None,
                        ),
                        unsafe_allow_html=True,
                    )

            if active_dossier is not None:
                scout_num_decks = 4 if scout_format == "duel" else 1
                scout_top_k = 1
                if scout_num_decks == 1:
                    if not (1 <= int(st.session_state["scout_top_k"]) <= 5):
                        st.session_state["scout_top_k"] = 3
                    scout_top_k = int(
                        st.slider(
                            "Counter Options",
                            min_value=1,
                            max_value=5,
                            key="scout_top_k",
                        )
                    )
                scout_pool_mode = (
                    DeckPoolMode(str(st.session_state.get("deck_pool_clan_war", "proven")))
                    if scout_num_decks == 4
                    else deck_pool_mode
                )
                scout_base_meta = _filter_meta_by_pool_mode(
                    meta_decks,
                    scout_pool_mode,
                    min_required=scout_num_decks * 2,
                )
                use_scout_swaps = bool(expand_variants and not friendly_lv11)
                if use_scout_swaps:
                    from cr_agent.optimizer.candidates import expand_corpus_with_safe_variants

                    scout_pool = expand_corpus_with_safe_variants(
                        scout_base_meta,
                        player,
                        target_level=playstyle.target_level,
                        min_card_level=effective_min_card_level,
                    )
                else:
                    scout_pool = scout_base_meta

                scout_cache: dict[tuple[Any, ...], CounterLineupResult] = st.session_state[
                    "scout_cache"
                ]
                dossier_sig = tuple(
                    (
                        d.card_ids,
                        d.tower_troop_id,
                        d.active_evolutions,
                        d.active_heroes,
                        d.weight,
                        d.card_levels,
                        d.tower_level,
                    )
                    for d in active_dossier.top_decks
                )
                scout_key = (
                    player_fingerprint,
                    active_dossier.tag,
                    dossier_sig,
                    scout_num_decks,
                    scout_pool_mode.value,
                    friendly_lv11,
                    counter_weight,
                    target_deck_idx,
                    scout_top_k,
                    base_mode.value,
                    selected_corpus,
                    personalization_strength,
                    must_include_ids,
                    effective_excluded_ids,
                    excluded_archs,
                    use_scout_swaps,
                )
                if scout_key not in scout_cache:
                    from cr_agent.ml.validity_gate import (
                        HybridSynergyScorer as _HybridSynergyScorer,
                    )

                    matchup_model = scorer if isinstance(scorer, _HybridSynergyScorer) else None
                    with st.spinner("Solving optimal counter..."):
                        cache_set(
                            scout_cache,
                            scout_key,
                            solve_counter_lineup(
                                player,
                                playstyle,
                                scout_pool,
                                active_dossier,
                                num_decks=scout_num_decks,
                                mode=base_mode,
                                matchup_model=matchup_model,
                                level_calibrator=level_calibrator,
                                synergy_scorer=scorer,
                                personalization_strength=personalization_strength,
                                counter_weight=counter_weight,
                                friendly_level_cap=friendly_lv11,
                                target_deck_index=target_deck_idx,
                                excluded_cards=frozenset(effective_excluded_ids),
                                must_include_cards=frozenset(must_include_ids),
                                excluded_archetypes=frozenset(
                                    DeckArchetype(a) for a in excluded_archs
                                ),
                                top_k=scout_top_k,
                            ),
                        )

                counter_result = scout_cache[scout_key]
                st.markdown("### Your Counter Lineup")
                if not counter_result.decks:
                    _render_recovery_hint(
                        len(player_levels),
                        bool(must_include_ids or effective_excluded_ids or excluded_archs),
                        required_cards=8 * scout_num_decks,
                        format_label="counter lineup",
                    )
                else:
                    if counter_result.friendly_level_cap:
                        wr_basis = "Lv 11 equal"
                    elif counter_result.is_level_adjusted:
                        wr_basis = "your levels"
                    else:
                        wr_basis = "equal level"
                    avg_lbl = (
                        "Paired Avg Win %"
                        if counter_result.assignments
                        else (
                            "Top Counter Win %"
                            if scout_num_decks == 1
                            else "Est. Win %"
                        )
                    )
                    top_wp = (
                        counter_result.decks[0].counter_win_prob
                        if scout_num_decks == 1
                        else counter_result.overall_counter_win_prob
                    )
                    kpi_bits = [
                        f'<span class="cr-kpi-chip">{avg_lbl} ({wr_basis}): '
                        f"<strong>{top_wp:.0%}</strong></span>",
                    ]
                    if counter_result.assignments or scout_num_decks == 4:
                        kpi_bits.append(
                            f'<span class="cr-kpi-chip">Worst-Case: '
                            f"<strong>{counter_result.worst_case_win_prob:.0%}</strong></span>"
                        )
                    if scout_num_decks == 4:
                        kpi_bits.append(
                            f'<span class="cr-kpi-chip">Unique Cards: '
                            f"<strong>{counter_result.unique_cards}/32</strong></span>"
                        )
                    if counter_result.friendly_level_cap:
                        kpi_bits.append(
                            '<span class="cr-kpi-chip">⚖️ <strong>No Card Level Bias</strong></span>'
                        )
                    st.markdown(
                        f'<div class="cr-kpi-strip">{"".join(kpi_bits)}</div>',
                        unsafe_allow_html=True,
                    )

                    if counter_result.assignments:
                        st.markdown(
                            render_duel_assignment_html(counter_result),
                            unsafe_allow_html=True,
                        )
                    elif scout_num_decks == 4 and len(active_dossier.top_decks) == 1:
                        st.caption(
                            "Single opponent deck targeted — all 4 disjoint decks are ranked "
                            "to counter that deck."
                        )

                    fixed_lv = 11 if counter_result.friendly_level_cap else None
                    n_show = len(counter_result.decks)
                    grid_cols = st.columns(2 if n_show > 1 else 1)
                    for idx, c_deck in enumerate(counter_result.decks):
                        with grid_cols[idx % len(grid_cols)]:
                            wp = c_deck.counter_win_prob
                            pill_cls = "good" if wp >= 0.54 else ("even" if wp >= 0.48 else "bad")
                            if c_deck.assigned_opponent_label and counter_result.assignments:
                                pill_text = (
                                    f"Est. {wp:.0%} vs {c_deck.assigned_opponent_label} "
                                    f"({wr_basis})"
                                )
                                slot_lbl = (
                                    f"Duel Deck #{idx + 1} → vs {c_deck.assigned_opponent_label}"
                                )
                            elif scout_num_decks == 4 and counter_result.assignments:
                                pill_text = f"Est. {wp:.0%} avg vs pool ({wr_basis})"
                                slot_lbl = f"Duel Deck #{idx + 1} · Flex Backup"
                            elif scout_num_decks == 4:
                                pill_text = f"Est. {wp:.0%} vs target ({wr_basis})"
                                slot_lbl = f"Duel Deck #{idx + 1}"
                            else:
                                pill_text = f"Est. {wp:.0%} vs target ({wr_basis})"
                                slot_lbl = (
                                    "#1 Best Counter"
                                    if idx == 0
                                    else f"Counter Option #{idx + 1}"
                                )
                            st.markdown(
                                f'<span class="cr-counter-pill {pill_cls}">'
                                f"{html.escape(pill_text)}</span>",
                                unsafe_allow_html=True,
                            )
                            ordered_ids = order_deck_slots(
                                c_deck.breakdown.card_ids,
                                active_evolutions=c_deck.breakdown.active_evolutions,
                                active_heroes=c_deck.breakdown.active_heroes,
                                champion_ids=[
                                    cid
                                    for cid in c_deck.breakdown.card_ids
                                    if get_card_metadata(cid).is_champion
                                ],
                            )
                            st.markdown(
                                render_deck_card_html(
                                    c_deck.breakdown,
                                    ordered_ids,
                                    player_levels,
                                    tower_levels,
                                    icon_map,
                                    target_level=11 if fixed_lv is not None else target_int,
                                    slot_label=slot_lbl,
                                    display_fixed_level=fixed_lv,
                                ),
                                unsafe_allow_html=True,
                            )
                            st.link_button(
                                "Copy Deck to Clash Royale",
                                c_deck.copy_url,
                                width="stretch",
                            )
                            if len(c_deck.per_opponent_deck_probs) >= 2:
                                with st.expander(
                                    "Matchup vs every opponent deck",
                                    expanded=False,
                                ):
                                    for opp_lbl, opp_wp in c_deck.per_opponent_deck_probs.items():
                                        st.markdown(f"- **{opp_lbl}**: `{opp_wp:.0%}`")


if __name__ == "__main__":
    main()

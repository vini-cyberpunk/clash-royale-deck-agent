#!/usr/bin/env python3
"""Interactive Streamlit dashboard for the Clash Royale 4-Unique-Deck Optimizer."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Literal, cast

import pandas as pd
import streamlit as st
from pydantic import SecretStr

from cr_agent.agent.coach import CoachTools, DeckCoachAgent
from cr_agent.api.client import DEFAULT_BASE_URL, ClashRoyaleClient, ClashRoyaleSettings
from cr_agent.domain.cards import (
    CARD_REGISTRY,
    TOWER_TROOP_NAMES,
    DeckArchetype,
    get_card_metadata,
)
from cr_agent.feedback.store import (
    FEEDBACK_REASON_TAGS,
    DeckFeedback,
    hash_player_tag,
    submit_feedback,
)
from cr_agent.ml.validity_gate import HybridSynergyScorer
from cr_agent.models.clash import BattleLogEntry, PlayerProfile
from cr_agent.optimizer.advisor import compute_upgrade_roadmap
from cr_agent.optimizer.candidates import expand_corpus_with_safe_variants
from cr_agent.optimizer.solver import (
    OptimizerConfig,
    load_seed_meta_decks,
    optimize_deck_sets,
)
from cr_agent.profiler.playstyle import PlayerPlaystyle, profile_playstyle
from cr_agent.scoring.evaluator import (
    DeckScoreBreakdown,
    MetaDeck,
    ScoringMode,
    SynergyScorer,
)

_FIXTURE_PLAYER = Path("tests/fixtures/player.json")
_FIXTURE_BATTLELOG = Path("tests/fixtures/battlelog.json")
_ARTIFACTS_DIR = Path("artifacts")
_LIVE_META_PARQUET = Path("data/meta_decks.parquet")
_SEED_META_JSON = Path("data/seed_meta_decks.json")
_MODELS_DIR = Path("models")

_RATING_OPTIONS: dict[str, Literal["solid", "decent", "weak"]] = {
    "Solid": "solid",
    "Decent": "decent",
    "Weak": "weak",
}


def _get_secret_or_env(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.environ.get(key, default).strip()


def _hydrate_env_from_secrets() -> None:
    """Propagate optional secrets (e.g., GEMINI_API_KEY) to process env for agent tools."""
    for key in ("GEMINI_API_KEY", "OPENAI_API_KEY", "FEEDBACK_WEBHOOK_URL"):
        val = _get_secret_or_env(key)
        if val and not os.environ.get(key):
            os.environ[key] = val


def _discover_meta_corpus_options() -> list[Path]:
    candidates = [
        _ARTIFACTS_DIR / "meta_decks.parquet",
        _LIVE_META_PARQUET,
        _SEED_META_JSON,
    ]
    return [path for path in candidates if path.exists()]


def _discover_ml_artifact_pair() -> tuple[Path, Path] | None:
    for base_dir in (_ARTIFACTS_DIR, _MODELS_DIR):
        syn = base_dir / "synergy_lgbm.joblib"
        gate = base_dir / "validity_gate.joblib"
        if syn.exists() and gate.exists():
            return syn, gate
    return None


def _load_meta_corpus(path: Path) -> list[MetaDeck]:
    if path.suffix.lower() == ".json":
        return load_seed_meta_decks(path)
    df = pd.read_parquet(path)
    decks: list[MetaDeck] = []
    for row in df.to_dict(orient="records"):
        deck_id = str(row["deck_id"])
        archetype = str(row.get("archetype") or "hybrid")
        name = str(
            row.get("name") or f"{archetype.replace('_', ' ').title()} ({deck_id[-6:]})"
        )
        decks.append(
            MetaDeck(
                deck_id=deck_id,
                name=name,
                card_ids=tuple(int(c) for c in row["card_ids"]),
                tower_troop_id=int(row["tower_troop_id"]),
                wins=int(row["wins"]),
                matches=int(row["matches"]),
                required_evo_card_ids=tuple(int(c) for c in row["required_evo_card_ids"]),
                required_hero_card_ids=tuple(int(c) for c in row["required_hero_card_ids"]),
            )
        )
    return decks


@st.cache_resource
def _load_scorer() -> tuple[SynergyScorer | None, str]:
    pair = _discover_ml_artifact_pair()
    if pair is not None:
        syn_path, gate_path = pair
        scorer = HybridSynergyScorer.from_paths(syn_path, gate_path)
        return scorer, f"HybridSynergyScorer ({syn_path.parent.name}/)"
    return None, "DefaultSynergyScorer (no trained artifacts found)"


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_live_player_raw(
    tag: str,
    api_token: str,
    base_url: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Cache raw Supercell API player & battlelog payloads for 5 minutes per tag."""

    async def _fetch() -> tuple[dict[str, Any], list[dict[str, Any]]]:
        settings = ClashRoyaleSettings(
            _env_file=None,
            api_token=SecretStr(api_token),
            base_url=base_url or DEFAULT_BASE_URL,
        )
        async with ClashRoyaleClient(settings) as client:
            return await client.get_player_raw(tag), await client.get_battlelog_raw(tag)

    return asyncio.run(_fetch())


def _load_player_data(
    use_demo: bool,
    tag_input: str,
) -> tuple[PlayerProfile, PlayerPlaystyle]:
    if not use_demo:
        token = _get_secret_or_env("CR_API_TOKEN")
        if not token:
            raise ValueError(
                "CR_API_TOKEN is not configured. Add it to Streamlit secrets / .env, "
                "or click 'Try Demo Account'."
            )
        base_url = _get_secret_or_env("CR_API_BASE_URL", DEFAULT_BASE_URL)
        player_raw, battlelog_raw = _fetch_live_player_raw(tag_input, token, base_url)
        player = PlayerProfile.model_validate(player_raw)
        battlelog = [BattleLogEntry.model_validate(item) for item in battlelog_raw]
    else:
        player = PlayerProfile.model_validate(
            json.loads(_FIXTURE_PLAYER.read_text(encoding="utf-8"))
        )
        battlelog = [
            BattleLogEntry.model_validate(item)
            for item in json.loads(_FIXTURE_BATTLELOG.read_text(encoding="utf-8"))
        ]
    return player, profile_playstyle(player, battlelog)


def _format_card_badge(
    card_id: int,
    deck: DeckScoreBreakdown,
    player_levels: dict[int, int],
) -> str:
    name = get_card_metadata(card_id).name
    parts: list[str] = []
    if card_id in player_levels:
        parts.append(f"Lv{player_levels[card_id]}")
    forms: list[str] = []
    if card_id in deck.active_evolutions:
        forms.append("EVO")
    if card_id in deck.active_heroes:
        forms.append("HERO")
    if forms:
        parts.append("+".join(forms))
    return f"**{name}** ({', '.join(parts)})" if parts else f"**{name}**"


def main() -> None:
    """Render the interactive Streamlit optimizer, feedback widget, and strategist chat."""
    st.set_page_config(
        page_title="Clash Royale 4-Deck Optimizer",
        layout="wide",
    )
    _hydrate_env_from_secrets()

    st.title("Clash Royale 4-Unique-Deck Optimizer")
    st.caption(
        "32-card disjoint CP-SAT solver · 5-pillar evaluator · Counterfactual ROI advisor"
    )

    if "use_demo" not in st.session_state:
        st.session_state["use_demo"] = False

    scorer, scorer_label = _load_scorer()
    st.sidebar.header("Player & Solver Settings")
    st.sidebar.caption(f"Synergy scorer: {scorer_label}")

    if st.sidebar.button("Try Demo Account", use_container_width=True):
        st.session_state["use_demo"] = True
    tag_input = st.sidebar.text_input(
        "Clash Royale #TAG",
        value="#2PP",
        help="Enter your player tag to fetch live levels & Evolutions (cached 5 min).",
    )
    if st.sidebar.button("Load Live #TAG", type="primary", use_container_width=True):
        st.session_state["use_demo"] = False

    corpus_options = [str(p) for p in _discover_meta_corpus_options()]
    selected_corpus = st.sidebar.selectbox("Meta corpus", options=corpus_options)

    mode_str = st.sidebar.selectbox(
        "Scoring mode",
        options=[
            ScoringMode.GENERAL.value,
            ScoringMode.LADDER_PUSH.value,
            ScoringMode.BALANCED.value,
            ScoringMode.LEVEL_CAPPED.value,
        ],
        index=0,
    )
    mode = ScoringMode(mode_str)
    expand_variants = st.sidebar.toggle("Expand safe 1-card variants", value=False)
    top_k = st.sidebar.slider("Top-K distinct 4-deck sets", min_value=1, max_value=3, value=1)

    name_to_id = {meta.name: meta.id for meta in CARD_REGISTRY.values()}
    all_card_names = sorted(name_to_id.keys())
    must_include_names = st.sidebar.multiselect("Must include cards", options=all_card_names)
    excluded_names = st.sidebar.multiselect("Ban cards", options=all_card_names)
    excluded_arch_names = st.sidebar.multiselect(
        "Ban archetypes",
        options=[arch.value for arch in DeckArchetype],
    )

    try:
        player, playstyle = _load_player_data(bool(st.session_state["use_demo"]), tag_input)
        meta_decks = _load_meta_corpus(Path(selected_corpus))
    except Exception as exc:  # pragma: no cover - interactive UI boundary
        st.error(f"Could not load player data: {exc}")
        if st.button("Switch to Demo Account"):
            st.session_state["use_demo"] = True
            st.rerun()
        st.stop()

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

    candidates = (
        expand_corpus_with_safe_variants(
            meta_decks,
            player,
            target_level=playstyle.target_level,
        )
        if expand_variants
        else meta_decks
    )
    result = optimize_deck_sets(
        candidates,
        player,
        playstyle,
        config=OptimizerConfig(
            mode=mode,
            must_include_cards=frozenset(name_to_id[n] for n in must_include_names),
            excluded_cards=frozenset(name_to_id[n] for n in excluded_names),
            excluded_archetypes=frozenset(DeckArchetype(a) for a in excluded_arch_names),
            top_k=top_k,
        ),
        synergy_scorer=scorer,
    )

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Player", f"{player.name} ({player.tag})")
    col_b.metric("Target Level", f"Lv{playstyle.target_level:.0f}")
    col_c.metric("Solver Status", result.status)
    if result.solutions:
        col_d.metric("Best Q_set", f"{result.solutions[0].set_score.total_score:.2f}")
    else:
        col_d.metric("Best Q_set", "Infeasible")

    for sol in result.solutions:
        s = sol.set_score
        st.subheader(
            f"Set #{sol.rank} — Q_set = {s.total_score:.2f} "
            f"(mean={s.mean_score:.2f}, min={s.min_score:.2f}, "
            f"diversity={s.archetype_diversity:.2f}, unique={sol.unique_card_count})"
        )
        cols = st.columns(2)
        for idx, deck in enumerate(sol.decks):
            with cols[idx % 2], st.container(border=True):
                tower_name = TOWER_TROOP_NAMES.get(deck.tower_troop_id, str(deck.tower_troop_id))
                if deck.tower_troop_id in tower_levels:
                    tower_name = f"{tower_name} (Lv{tower_levels[deck.tower_troop_id]})"
                st.markdown(
                    f"#### {deck.name} `{deck.archetype.value}` — **Q={deck.total_score:.2f}**"
                )
                st.caption(f"Avg Elixir: {deck.avg_elixir:.2f} · Tower: {tower_name}")
                p1, p2, p3, p4, p5 = st.columns(5)
                p1.metric("M", f"{deck.meta_score:.2f}")
                p2.metric("L", f"{deck.level_score:.2f}")
                p3.metric("E", f"{deck.evo_tower_score:.2f}")
                p4.metric("A", f"{deck.affinity_score:.2f}")
                p5.metric("S", f"{deck.synergy_score:.2f}")
                st.markdown(
                    " · ".join(
                        _format_card_badge(cid, deck, player_levels) for cid in deck.card_ids
                    )
                )
                st.link_button("Copy Deck to Clash Royale", sol.copy_urls[deck.deck_id])

    # --- 5-Second Feedback Card ---
    if result.solutions:
        best_sol = result.solutions[0]
        st.divider()
        with st.container(border=True):
            st.subheader("5-Second Feedback")
            st.caption("How do these 4 decks feel for your account? (Player tag is SHA-256 hashed)")
            selected_rating = st.pills(
                "Rating",
                options=list(_RATING_OPTIONS.keys()),
                selection_mode="single",
                key="fb_rating",
            )
            selected_reasons = st.pills(
                "Quick tags (optional)",
                options=list(FEEDBACK_REASON_TAGS),
                selection_mode="multi",
                key="fb_reasons",
            )
            comment = st.text_input(
                "Optional 1-line note",
                placeholder="e.g., Deck 2 feels great, wish Mortar was higher level",
                key="fb_comment",
            )
            if st.button("Submit Feedback"):
                if not selected_rating:
                    st.warning("Pick a quick rating first (Solid, Decent, or Weak).")
                else:
                    n_decks = len(best_sol.decks)
                    pillar_summary = {
                        "M": round(sum(d.meta_score for d in best_sol.decks) / n_decks, 4),
                        "L": round(sum(d.level_score for d in best_sol.decks) / n_decks, 4),
                        "E": round(sum(d.evo_tower_score for d in best_sol.decks) / n_decks, 4),
                        "A": round(sum(d.affinity_score for d in best_sol.decks) / n_decks, 4),
                        "S": round(sum(d.synergy_score for d in best_sol.decks) / n_decks, 4),
                    }
                    fb = DeckFeedback(
                        player_tag_hash=hash_player_tag(player.tag),
                        mode=mode.value,
                        q_set=round(best_sol.set_score.total_score, 4),
                        deck_ids=tuple(d.deck_id for d in best_sol.decks),
                        pillar_summary=pillar_summary,
                        rating=_RATING_OPTIONS[str(selected_rating)],
                        reason_tags=list(cast(list[str], selected_reasons or [])),
                        comment=comment.strip() or None,
                    )
                    outcome = submit_feedback(
                        fb,
                        webhook_url=_get_secret_or_env("FEEDBACK_WEBHOOK_URL") or None,
                    )
                    if outcome.posted_webhook or outcome.saved_local:
                        st.toast("Thanks! Feedback saved.", icon="✅")
                    else:
                        st.warning("Could not persist feedback right now.")

    st.divider()
    st.subheader("Counterfactual Upgrade & Evo/Hero ROI Advisor")
    if st.button("Compute Upgrade Roadmap (Top 5)"):
        roadmap = compute_upgrade_roadmap(
            meta_decks,
            player,
            playstyle,
            mode=mode,
            synergy_scorer=scorer,
            top_n=5,
        )
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Top Card Upgrades**")
            if roadmap.card_upgrades:
                st.dataframe(
                    [u.model_dump() for u in roadmap.card_upgrades],
                    use_container_width=True,
                )
            else:
                st.info("No under-leveled card upgrades improved Q_set in the focused pool.")
        with c2:
            st.markdown("**Top Evolution / Hero Unlocks**")
            if roadmap.form_unlocks:
                st.dataframe(
                    [f.model_dump() for f in roadmap.form_unlocks],
                    use_container_width=True,
                )
            else:
                st.info("No unowned Evo/Hero unlocks improved Q_set in the focused pool.")
        st.caption(f"Computed in {roadmap.elapsed_seconds:.2f}s.")

    st.divider()
    st.subheader("AI Deck Strategist Chat")
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    for role, content in st.session_state["chat_history"]:
        with st.chat_message(role):
            st.markdown(content)
    prompt = st.chat_input(
        "Ask e.g. 'ladder push, ban graveyard, must include Hog Rider, upgrades'"
    )
    if prompt:
        st.session_state["chat_history"].append(("user", prompt))
        agent = DeckCoachAgent(
            CoachTools(player, playstyle, meta_decks, synergy_scorer=scorer)
        )
        response = agent.chat(prompt, default_mode=mode)
        reply_md = f"{response.reply}\n\n*Provider: `{response.provider_used}`*"
        st.session_state["chat_history"].append(("assistant", reply_md))
        st.rerun()


if __name__ == "__main__":
    main()

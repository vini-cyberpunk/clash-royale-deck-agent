#!/usr/bin/env python3
"""Mobile-first Clash Royale 4-Unique-Deck Optimizer Streamlit application."""

from __future__ import annotations

import asyncio
import hashlib
import html
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast

import httpx
import pandas as pd
import streamlit as st
from pydantic import SecretStr

from cr_agent.agent.coach import CoachTools, DeckCoachAgent
from cr_agent.api.client import (
    DEFAULT_BASE_URL,
    ClashRoyaleAPIError,
    ClashRoyaleClient,
    ClashRoyaleSettings,
    InvalidTagError,
    normalize_player_tag,
)
from cr_agent.domain.cards import (
    CARD_REGISTRY,
    TOWER_TROOP_NAMES,
    DeckArchetype,
    get_card_metadata,
)
from cr_agent.feedback.store import (
    DeckFeedback,
    hash_player_tag,
    submit_feedback,
)
from cr_agent.ml.level_calibrator import LevelCalibratorModel
from cr_agent.ml.matchups import (
    MatchupReport,
    analyze_lineup_coverage,
    compute_archetype_matchups,
    rerank_lineups_by_coverage,
)
from cr_agent.ml.validity_gate import HybridSynergyScorer
from cr_agent.models.clash import BattleLogEntry, CardCatalogResponse, CardRarity, PlayerProfile
from cr_agent.optimizer.advisor import (
    CardUpgradeROI,
    FormUnlockROI,
    UpgradeRoadmap,
    compute_upgrade_roadmap,
)
from cr_agent.optimizer.candidates import expand_corpus_with_safe_variants
from cr_agent.optimizer.scout import (
    CounterLineupResult,
    OpponentDossier,
    format_scouted_deck_label,
    scout_opponent,
    solve_counter_lineup,
)
from cr_agent.optimizer.solver import (
    FORMAT_DEFAULT_NUM_DECKS,
    GameFormat,
    OptimizationResult,
    OptimizerConfig,
    humanize_deck_name,
    load_seed_meta_decks,
    optimize_deck_sets,
    order_deck_slots,
)
from cr_agent.profiler.loss_diagnosis import diagnose_recent_losses
from cr_agent.profiler.playstyle import PlayerPlaystyle, profile_playstyle, top_skill_labels
from cr_agent.scoring.evaluator import (
    WAR_BALANCED_PRESET,
    DeckScoreBreakdown,
    MetaDeck,
    ScoringMode,
    SynergyScorer,
    WeightPreset,
)

_FIXTURE_PLAYER = Path("tests/fixtures/player.json")
_FIXTURE_BATTLELOG = Path("tests/fixtures/battlelog.json")
_FIXTURE_CARDS = Path("tests/fixtures/cards.json")
_ARTIFACTS_DIR = Path("artifacts")
_LIVE_META_PARQUET = Path("data/meta_decks.parquet")
_SEED_META_JSON = Path("data/seed_meta_decks.json")
_MODELS_DIR = Path("models")

_MAX_TAG_INPUT_LEN = 32
_MAX_COMMENT_LEN = 280
_MAX_CACHE_ENTRIES = 16


def _is_safe_http_url(url: str) -> bool:
    return url.startswith(("https://", "http://"))


@st.cache_data(ttl=86400, show_spinner=False)
def _resolve_image_url(
    primary_url: str | None,
    fallback_url: str | None,
) -> str | None:
    """Resolve a card artwork URL server-side without inline JS ``onerror`` handlers."""
    safe_primary = (
        primary_url.strip() if primary_url and _is_safe_http_url(primary_url.strip()) else None
    )
    safe_fallback = (
        fallback_url.strip() if fallback_url and _is_safe_http_url(fallback_url.strip()) else None
    )
    if not safe_primary:
        return safe_fallback
    if os.environ.get("CR_OFFLINE_TEST") == "1":
        return safe_primary
    try:
        response = httpx.head(safe_primary, timeout=1.5, follow_redirects=True)
        if response.status_code < 400:
            return safe_primary
    except Exception:
        pass
    return safe_fallback


_MAX_SCOUT_CACHE_ENTRIES = 16


def _cache_set(
    cache: dict[tuple[Any, ...], Any],
    key: tuple[Any, ...],
    value: Any,
    *,
    max_entries: int = _MAX_CACHE_ENTRIES,
) -> None:
    if key not in cache and len(cache) >= max_entries:
        oldest_key = next(iter(cache))
        cache.pop(oldest_key, None)
    cache[key] = value

_FORMAT_LABELS: dict[str, str] = {
    GameFormat.LADDER.value: "🏆 Ladder / Ranked (1)",
    GameFormat.SEASONAL_ARENA.value: "⚔️ Seasonal Arena (2)",
    GameFormat.CLAN_WAR.value: "🛡️ War / Crown (4)",
}
_SEASONAL_MODES: dict[str, str] = {
    "together": "Build Arena 1 + Arena 2 together (2 unique decks, 16 cards)",
    "arena2_only": "Build Arena 2 only (exclude Arena 1 cards)",
}
_WAR_STRATEGIES: dict[str, str] = {
    "balanced": "Level-Safe 4-Deck Roster (recommended — avoids weak Deck 3 & 4)",
    "fresh": "Fresh War Set (exclude my current / Ranked deck)",
    "use_mode": "Use Mode preset weights directly",
}
_MODE_LABELS: dict[str, str] = {
    ScoringMode.HIGH_LADDER.value: "High Ladder (Pure Meta)",
    ScoringMode.GENERAL.value: "General (Unbiased)",
    ScoringMode.LADDER_PUSH.value: "Ladder Push (Levels)",
    ScoringMode.BALANCED.value: "Balanced (Personal)",
    ScoringMode.LEVEL_CAPPED.value: "Level-Capped (Tournament)",
}
_PERSONALIZATION_LABELS: dict[float, str] = {
    0.0: "Pure Meta (0%)",
    0.5: "Skill Transfer (50%)",
    1.0: "Comfort (100%)",
}
_RATING_OPTIONS: dict[str, Literal["solid", "decent", "weak"]] = {
    "Solid": "solid",
    "Decent": "decent",
    "Weak": "weak",
}
_REASON_LABELS: dict[str, str] = {
    "Spot on!": "spot_on",
    "Card levels too low": "underleveled_cards",
    "Missing Evo/Hero": "missing_evos",
    "Don't like archetype": "dislike_archetype",
    "Weird swap": "awkward_deck",
}
_ROI_VIEW_OPTIONS: tuple[str, ...] = (
    "🏆 Overall",
    "🌱 F2P Long-Term",
    "⚪ Common",
    "🟠 Rare",
    "🟣 Epic",
    "🌈 Legendary",
    "👑 Champion",
    "✨ Evos & Heroes",
)
_CHAT_STARTER_PROMPTS: tuple[str, ...] = (
    "Ban Mega Knight & Elixir Golem",
    "Build my best Ladder deck",
    "Which card should I upgrade first?",
)

_DARK_ROYAL_CSS = """
<style>
.stApp {
    background: radial-gradient(circle at 18% 0%, #15223e 0%, #0b1120 48%, #070b14 100%);
    color: #f1f5f9;
}
[data-testid="stHeader"] {
    background: rgba(11, 17, 32, 0.72);
}
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] label,
[data-testid="stWidgetLabel"] p,
[data-testid="stRadio"] label p,
[data-testid="stToggle"] label p,
[data-testid="stCheckbox"] label p,
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: #f1f5f9;
}
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p,
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p,
.stCaption {
    color: #cbd5e1;
}
[data-testid="stMetricValue"] {
    color: #f1f5f9;
}
[data-testid="stForm"] {
    background: rgba(17, 28, 51, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.25);
}
[data-baseweb="tab-list"] button {
    color: #cbd5e1;
}
[data-baseweb="tab-list"] button[aria-selected="true"] {
    color: #f1f5f9;
}
button[data-testid="stBaseButton-pills"],
button[data-testid="stBaseButton-segmented_control"],
[data-testid="stPills"] button:not([data-testid="stBaseButton-pillsActive"]) {
    color: #f1f5f9;
    background: rgba(17, 28, 51, 0.85);
    border-color: rgba(148, 163, 184, 0.35);
}
button[data-testid="stBaseButton-pillsActive"],
[data-testid="stPills"] button[data-testid="stBaseButton-pillsActive"] {
    color: #0b1120;
    background: #f59e0b;
    border-color: #f59e0b;
}
[data-testid="stTextInput"] input,
[data-testid="stChatInput"] textarea {
    color: #f1f5f9;
}
[data-testid="stTextInput"] input::placeholder,
[data-testid="stChatInput"] textarea::placeholder {
    color: #94a3b8;
}
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
    background-color: #111c33;
    color: #f1f5f9;
}
.stMarkdown > div > p,
.stMarkdown > div > ul > li,
[data-testid="stAlertContainer"] p {
    color: #f1f5f9;
}
.cr-hero {
    background: linear-gradient(135deg, rgba(22, 32, 54, 0.96), rgba(11, 17, 32, 0.98));
    border: 1px solid rgba(245, 158, 11, 0.32);
    border-radius: 16px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
}
.cr-hero-title {
    margin: 0;
    font-size: 1.55rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #f8fafc;
}
.cr-hero-title span {
    color: #f59e0b;
}
.cr-hero-sub {
    margin: 0.25rem 0 0 0;
    font-size: 0.88rem;
    color: #cbd5e1;
}
.cr-freshness-pill {
    display: inline-block;
    margin-top: 0.5rem;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.38);
    color: #a7f3d0;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.01em;
}
.cr-dossier-box {
    background: linear-gradient(145deg, rgba(22, 32, 54, 0.94), rgba(15, 23, 42, 0.96));
    border: 1px solid rgba(56, 189, 248, 0.30);
    border-radius: 14px;
    padding: 0.85rem 1rem;
    margin: 0.5rem 0 0.85rem 0;
}
.cr-dossier-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-bottom: 0.45rem;
}
.cr-dossier-name {
    font-size: 1.05rem;
    font-weight: 800;
    color: #f8fafc;
}
.cr-dossier-deck {
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 10px;
    padding: 0.5rem 0.65rem;
    margin-top: 0.45rem;
    font-size: 0.80rem;
    color: #cbd5e1;
}
.cr-counter-pill {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 800;
    margin-bottom: 0.35rem;
}
.cr-counter-pill.good {
    background: rgba(16, 185, 129, 0.18);
    border: 1px solid rgba(16, 185, 129, 0.50);
    color: #6ee7b7;
}
.cr-counter-pill.even {
    background: rgba(245, 158, 11, 0.18);
    border: 1px solid rgba(245, 158, 11, 0.48);
    color: #fcd34d;
}
.cr-counter-pill.bad {
    background: rgba(244, 63, 94, 0.18);
    border: 1px solid rgba(244, 63, 94, 0.48);
    color: #fda4af;
}
.cr-kpi-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin: 0.4rem 0 0.85rem 0;
}
.cr-kpi-chip {
    background: rgba(30, 41, 59, 0.88);
    border: 1px solid rgba(245, 158, 11, 0.25);
    border-radius: 999px;
    padding: 0.32rem 0.78rem;
    font-size: 0.82rem;
    color: #e2e8f0;
    font-weight: 600;
}
.cr-kpi-chip strong {
    color: #f59e0b;
}
.cr-deck-box {
    background: linear-gradient(160deg, #131c31 0%, #0f172a 100%);
    border: 1px solid rgba(245, 158, 11, 0.24);
    border-radius: 14px;
    padding: 0.85rem;
    margin-bottom: 0.45rem;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.32);
}
.cr-deck-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.5rem;
    margin-bottom: 0.4rem;
}
.cr-slot-label {
    font-size: 0.68rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #fbbf24;
    margin-bottom: 0.25rem;
}
.cr-deck-name {
    font-size: 1rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.2;
}
.cr-arch-pill {
    display: inline-block;
    margin-left: 0.35rem;
    padding: 0.1rem 0.48rem;
    border-radius: 999px;
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    background: rgba(245, 158, 11, 0.16);
    color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.38);
}
.cr-q-badge {
    background: linear-gradient(135deg, #f59e0b, #d97706);
    color: #0b1120;
    border-radius: 10px;
    padding: 0.2rem 0.55rem;
    font-size: 0.86rem;
    font-weight: 800;
    white-space: nowrap;
}
.cr-deck-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.78rem;
    color: #cbd5e1;
    margin-bottom: 0.45rem;
}
.cr-tower-icon {
    width: 20px;
    height: 24px;
    object-fit: contain;
    vertical-align: middle;
    margin-right: 0.18rem;
}
.cr-pillars {
    display: inline-block;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 8px;
    padding: 0.2rem 0.55rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.74rem;
    color: #e2e8f0;
    margin-bottom: 0.45rem;
}
.cr-deck-flags {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    margin-bottom: 0.5rem;
}
.cr-flag-chip {
    display: inline-block;
    border-radius: 999px;
    padding: 0.14rem 0.52rem;
    font-size: 0.68rem;
    font-weight: 700;
}
.cr-flag-chip.ok {
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.42);
    color: #a7f3d0;
}
.cr-flag-chip.warn {
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.42);
    color: #fde68a;
}
.cr-flag-chip.bad {
    background: rgba(244, 63, 94, 0.14);
    border: 1px solid rgba(244, 63, 94, 0.42);
    color: #fecdd3;
}
.cr-card-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 7px;
}
.cr-card-tile {
    position: relative;
    background: rgba(30, 41, 59, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 10px;
    padding: 4px 3px 5px 3px;
    text-align: center;
    overflow: hidden;
}
.cr-card-tile.evo {
    border: 1.5px solid #a855f7;
    box-shadow: 0 0 11px rgba(168, 85, 247, 0.45);
    background: linear-gradient(180deg, rgba(88, 28, 135, 0.36), rgba(30, 41, 59, 0.86));
}
.cr-card-tile.hero {
    border: 1.5px solid #f59e0b;
    box-shadow: 0 0 11px rgba(245, 158, 11, 0.45);
    background: linear-gradient(180deg, rgba(120, 53, 15, 0.36), rgba(30, 41, 59, 0.86));
}
.cr-form-pill {
    position: absolute;
    top: 3px;
    left: 3px;
    font-size: 0.54rem;
    font-weight: 800;
    padding: 1px 4px;
    border-radius: 5px;
    letter-spacing: 0.03em;
    z-index: 2;
}
.cr-form-pill.evo {
    background: #9333ea;
    color: #faf5ff;
}
.cr-form-pill.hero {
    background: #d97706;
    color: #0b1120;
}
.cr-card-img {
    width: 100%;
    aspect-ratio: 4 / 5;
    object-fit: contain;
    display: block;
    margin: 0 auto;
}
.cr-card-fallback {
    width: 100%;
    aspect-ratio: 4 / 5;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.72rem;
    font-weight: 700;
    color: #cbd5e1;
    background: rgba(15, 23, 42, 0.6);
    border-radius: 6px;
}
.cr-lv-badge {
    display: inline-block;
    margin-top: 2px;
    padding: 1px 5px;
    border-radius: 5px;
    font-size: 0.62rem;
    font-weight: 800;
    background: rgba(15, 23, 42, 0.9);
    color: #f8fafc;
    border: 1px solid rgba(148, 163, 184, 0.25);
}
.cr-card-caption {
    margin-top: 1px;
    font-size: 0.58rem;
    color: #cbd5e1;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
@media (max-width: 640px) {
    .cr-hero-title { font-size: 1.25rem; }
    .cr-card-grid { gap: 5px; }
    .cr-deck-box { padding: 0.65rem; }
}
.cr-roi-card {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    background: linear-gradient(160deg, #131c31 0%, #0f172a 100%);
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-left: 4px solid #94a3b8;
    border-radius: 14px;
    padding: 0.78rem 0.9rem;
    margin-bottom: 0.65rem;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28);
}
.cr-roi-card.common { border-left-color: #cbd5e1; }
.cr-roi-card.rare { border-left-color: #fb923c; }
.cr-roi-card.epic { border-left-color: #c084fc; }
.cr-roi-card.legendary {
    border-left-color: #38bdf8;
    background: linear-gradient(
        135deg,
        rgba(56, 189, 248, 0.10),
        rgba(168, 85, 247, 0.08) 45%,
        #0f172a 100%
    );
}
.cr-roi-card.champion {
    border-left-color: #facc15;
    background: linear-gradient(135deg, rgba(250, 204, 21, 0.10), #0f172a 65%);
}
.cr-roi-card.evo {
    border-left-color: #a855f7;
    background: linear-gradient(135deg, rgba(147, 51, 234, 0.14), #0f172a 70%);
}
.cr-roi-card.hero {
    border-left-color: #f59e0b;
    background: linear-gradient(135deg, rgba(217, 119, 6, 0.14), #0f172a 70%);
}
.cr-roi-art {
    position: relative;
    width: 64px;
    height: 76px;
    flex-shrink: 0;
    border-radius: 10px;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.22);
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
}
.cr-roi-art img {
    width: 100%;
    height: 100%;
    object-fit: contain;
}
.cr-roi-body {
    flex: 1;
    min-width: 0;
}
.cr-roi-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-bottom: 0.35rem;
}
.cr-roi-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #f8fafc;
}
.cr-roi-rank {
    color: #cbd5e1;
    font-size: 0.82rem;
    font-weight: 700;
    margin-right: 0.3rem;
}
.cr-roi-lv {
    display: inline-block;
    margin-left: 0.4rem;
    padding: 0.1rem 0.48rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    background: rgba(30, 41, 59, 0.9);
    color: #e2e8f0;
    border: 1px solid rgba(148, 163, 184, 0.3);
}
.cr-roi-delta {
    background: linear-gradient(135deg, #10b981, #059669);
    color: #022c22;
    border-radius: 9px;
    padding: 0.18rem 0.55rem;
    font-size: 0.78rem;
    font-weight: 800;
    white-space: nowrap;
}
.cr-roi-delta.neutral {
    background: rgba(51, 65, 85, 0.9);
    color: #e2e8f0;
}
.cr-roi-delta.expand {
    background: linear-gradient(135deg, #f59e0b, #d97706);
    color: #0b1120;
}
.cr-roi-progress-label {
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.35rem;
    font-size: 0.78rem;
    color: #cbd5e1;
    margin-bottom: 0.22rem;
}
.cr-roi-progress-track {
    width: 100%;
    height: 7px;
    border-radius: 999px;
    background: rgba(30, 41, 59, 0.95);
    overflow: hidden;
    margin-bottom: 0.42rem;
}
.cr-roi-progress-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #f59e0b, #fbbf24);
}
.cr-roi-progress-fill.ready {
    background: linear-gradient(90deg, #10b981, #34d399);
}
.cr-roi-stats {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    font-size: 0.75rem;
    color: #cbd5e1;
}
.cr-roi-chip {
    background: rgba(30, 41, 59, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.24);
    border-radius: 999px;
    padding: 0.14rem 0.56rem;
    font-weight: 600;
}
.cr-roi-bp {
    margin-top: 0.42rem;
    display: inline-block;
    background: rgba(239, 68, 68, 0.14);
    border: 1px solid rgba(248, 113, 113, 0.42);
    color: #fecaca;
    border-radius: 8px;
    padding: 0.2rem 0.52rem;
    font-size: 0.73rem;
    font-weight: 600;
}
.cr-roi-affected {
    margin-top: 0.28rem;
    font-size: 0.72rem;
    color: #cbd5e1;
}
@media (max-width: 640px) {
    .cr-roi-card {
        flex-direction: column;
        align-items: flex-start;
        padding: 0.7rem 0.75rem;
        gap: 0.55rem;
    }
    .cr-roi-art { width: 56px; height: 66px; }
    .cr-roi-body { width: 100%; }
    .cr-roi-head {
        flex-direction: column;
        align-items: flex-start;
        gap: 0.3rem;
    }
    .cr-roi-title { font-size: 0.92rem; line-height: 1.3; }
    .cr-roi-lv { margin-left: 0; margin-top: 0.18rem; }
    .cr-roi-progress-label {
        flex-direction: column;
        align-items: flex-start;
        gap: 0.12rem;
    }
    .cr-roi-stats { gap: 0.32rem; }
    .cr-roi-bp { width: 100%; box-sizing: border-box; font-size: 0.72rem; }
}
</style>
"""


def _get_secret_or_env(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.environ.get(key, default).strip()


def _hydrate_env_from_secrets() -> None:
    """Propagate optional secrets to process env for agent tools."""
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
        card_ids = tuple(int(c) for c in row["card_ids"])
        raw_name = row.get("name")
        name = (
            str(raw_name)
            if raw_name
            else humanize_deck_name(card_ids, archetype, deck_id)
        )
        decks.append(
            MetaDeck(
                deck_id=deck_id,
                name=name,
                card_ids=card_ids,
                tower_troop_id=int(row["tower_troop_id"]),
                wins=int(row["wins"]),
                matches=int(row["matches"]),
                required_evo_card_ids=tuple(int(c) for c in row["required_evo_card_ids"]),
                required_hero_card_ids=tuple(int(c) for c in row["required_hero_card_ids"]),
            )
        )
    return decks


@st.cache_resource
def _load_catalog_icon_map() -> dict[int, dict[str, str]]:
    """Load fallback card & tower troop artwork URLs from bundled cards.json fixture."""
    icon_map: dict[int, dict[str, str]] = {}
    if not _FIXTURE_CARDS.exists():
        return icon_map
    try:
        catalog = CardCatalogResponse.model_validate(
            json.loads(_FIXTURE_CARDS.read_text(encoding="utf-8"))
        )
        for item in [*catalog.items, *catalog.support_items]:
            if item.icon_urls is None:
                continue
            urls: dict[str, str] = {}
            if item.icon_urls.medium:
                urls["medium"] = item.icon_urls.medium
            if item.icon_urls.evolution_medium:
                urls["evo"] = item.icon_urls.evolution_medium
            if item.icon_urls.hero_medium:
                urls["hero"] = item.icon_urls.hero_medium
            icon_map[item.id] = urls
    except Exception:
        return {}
    return icon_map


def _build_player_icon_map(profile: PlayerProfile) -> dict[int, dict[str, str]]:
    icon_map = {cid: dict(urls) for cid, urls in _load_catalog_icon_map().items()}
    for item in [*profile.cards, *profile.support_cards]:
        if item.icon_urls is None:
            continue
        bucket = icon_map.setdefault(item.id, {})
        if item.icon_urls.medium:
            bucket["medium"] = item.icon_urls.medium
        if item.icon_urls.evolution_medium:
            bucket["evo"] = item.icon_urls.evolution_medium
        if item.icon_urls.hero_medium:
            bucket["hero"] = item.icon_urls.hero_medium
    return icon_map


@st.cache_resource
def _load_scorer() -> SynergyScorer | None:
    pair = _discover_ml_artifact_pair()
    if pair is not None:
        syn_path, gate_path = pair
        return HybridSynergyScorer.from_paths(syn_path, gate_path)
    return None


@st.cache_resource
def _load_level_calibrator() -> LevelCalibratorModel | None:
    for base_dir in (_ARTIFACTS_DIR, _MODELS_DIR):
        cal_path = base_dir / "level_calibrator.joblib"
        if cal_path.exists():
            try:
                return LevelCalibratorModel.load(cal_path)
            except (OSError, TypeError, ValueError):
                return None
    return None


@st.cache_data(ttl=60, show_spinner=False)
def _fetch_live_player_raw(
    tag: str,
    _api_token: str,
    base_url: str,
    refresh_nonce: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Cache raw Supercell API player & battlelog payloads for 60 seconds per tag and nonce.

    ``_api_token`` uses a leading underscore so Streamlit excludes it from cache hashing.
    ``refresh_nonce`` scopes manual refreshes to the current user's session only.
    """
    _ = refresh_nonce

    async def _fetch() -> tuple[dict[str, Any], list[dict[str, Any]]]:
        settings = ClashRoyaleSettings(
            _env_file=None,
            api_token=SecretStr(_api_token),
            base_url=base_url or DEFAULT_BASE_URL,
        )
        async with ClashRoyaleClient(settings) as client:
            return await client.get_player_raw(tag), await client.get_battlelog_raw(tag)

    return asyncio.run(_fetch())


def _compute_player_fingerprint(profile: PlayerProfile) -> str:
    """Hash card/support levels and Evo/Hero masks to detect live account upgrades."""
    payload = [
        *((c.id, c.level, c.evolution_level) for c in sorted(profile.cards, key=lambda x: x.id)),
        *(
            (s.id, s.level, s.evolution_level)
            for s in sorted(profile.support_cards, key=lambda x: x.id)
        ),
    ]
    return hashlib.blake2b(repr(payload).encode("utf-8"), digest_size=8).hexdigest()


def _load_player_bundle(
    use_demo: bool,
    tag_input: str,
    *,
    refresh_nonce: int = 0,
) -> tuple[PlayerProfile, PlayerPlaystyle, list[BattleLogEntry]]:
    if use_demo:
        player = PlayerProfile.model_validate(
            json.loads(_FIXTURE_PLAYER.read_text(encoding="utf-8"))
        )
        battlelog = [
            BattleLogEntry.model_validate(item)
            for item in json.loads(_FIXTURE_BATTLELOG.read_text(encoding="utf-8"))
        ]
        return player, profile_playstyle(player, battlelog), battlelog

    normalized_tag = normalize_player_tag(tag_input)
    token = _get_secret_or_env("CR_API_TOKEN")
    if not token:
        raise ValueError(
            "CR_API_TOKEN is not configured yet. Click 'Try Demo' to explore immediately, "
            "or add CR_API_TOKEN in Streamlit secrets."
        )
    base_url = _get_secret_or_env("CR_API_BASE_URL", DEFAULT_BASE_URL)
    player_raw, battlelog_raw = _fetch_live_player_raw(
        normalized_tag,
        token,
        base_url,
        refresh_nonce,
    )
    player = PlayerProfile.model_validate(player_raw)
    battlelog = [BattleLogEntry.model_validate(item) for item in battlelog_raw]
    return player, profile_playstyle(player, battlelog), battlelog


def _load_player_data(
    use_demo: bool,
    tag_input: str,
    *,
    refresh_nonce: int = 0,
) -> tuple[PlayerProfile, PlayerPlaystyle]:
    player, playstyle, _ = _load_player_bundle(
        use_demo,
        tag_input,
        refresh_nonce=refresh_nonce,
    )
    return player, playstyle


def _render_deck_card_html(
    deck: DeckScoreBreakdown,
    ordered_ids: tuple[int, ...],
    player_levels: dict[int, int],
    tower_levels: dict[int, int],
    icon_map: dict[int, dict[str, str]],
    mode: ScoringMode,
    slot_label: str | None = None,
    personalization_strength: float = 0.0,
    boost_min_level: int | None = None,
    est_meta_wr: float | None = None,
) -> str:
    safe_name = html.escape(deck.name)
    safe_arch = html.escape(deck.archetype.value)
    tower_name = TOWER_TROOP_NAMES.get(deck.tower_troop_id, f"Tower {deck.tower_troop_id}")
    if deck.tower_troop_id in tower_levels:
        tower_name = f"{tower_name} Lv{tower_levels[deck.tower_troop_id]}"
    safe_tower = html.escape(tower_name)
    tower_url = _resolve_image_url(icon_map.get(deck.tower_troop_id, {}).get("medium"), None)
    tower_img = (
        f'<img class="cr-tower-icon" src="{html.escape(tower_url)}" alt="{safe_tower}" />'
        if tower_url
        else ""
    )

    pillar_parts = [
        f"M {deck.meta_score:.2f}",
        f"L {deck.level_score:.2f}",
        f"E {deck.evo_tower_score:.2f}",
    ]
    if mode not in (ScoringMode.GENERAL, ScoringMode.HIGH_LADDER) or personalization_strength > 0.0:
        pillar_parts.append(f"A {deck.affinity_score:.2f}")
    pillar_parts.append(f"S {deck.synergy_score:.2f}")
    pillar_strip = " · ".join(pillar_parts)

    tiles_html: list[str] = []
    for slot_idx, cid in enumerate(ordered_ids):
        meta = get_card_metadata(cid)
        safe_card = html.escape(meta.name)
        urls = icon_map.get(cid, {})
        is_evo = cid in deck.active_evolutions
        is_hero = cid in deck.active_heroes
        is_champ = meta.is_champion

        tile_cls = "cr-card-tile"
        pill_html = ""
        base_url = urls.get("medium") or None
        img_url: str | None = base_url
        if slot_idx == 0 and is_evo:
            tile_cls += " evo"
            pill_html = '<span class="cr-form-pill evo">EVO</span>'
            img_url = urls.get("evo") or base_url
        elif slot_idx == 1 and is_hero:
            tile_cls += " hero"
            pill_html = '<span class="cr-form-pill hero">HERO</span>'
            img_url = urls.get("hero") or base_url
        elif slot_idx == 1 and is_champ:
            tile_cls += " hero"
            pill_html = '<span class="cr-form-pill hero">CHAMP</span>'
        elif slot_idx == 2 and is_evo:
            tile_cls += " evo"
            pill_html = '<span class="cr-form-pill evo">WILD · EVO</span>'
            img_url = urls.get("evo") or base_url
        elif slot_idx == 2 and is_hero:
            tile_cls += " hero"
            pill_html = '<span class="cr-form-pill hero">WILD · HERO</span>'
            img_url = urls.get("hero") or base_url
        elif slot_idx == 2 and is_champ:
            tile_cls += " hero"
            pill_html = '<span class="cr-form-pill hero">WILD · CHAMP</span>'

        resolved_img = _resolve_image_url(img_url, base_url)
        if resolved_img:
            media_html = (
                f'<img class="cr-card-img" loading="lazy" '
                f'src="{html.escape(resolved_img)}" alt="{safe_card}" />'
            )
        else:
            initials = html.escape(meta.name[:2].upper())
            media_html = f'<div class="cr-card-fallback">{initials}</div>'

        if cid in player_levels:
            real_lv = player_levels[cid]
            if boost_min_level is not None and real_lv < boost_min_level:
                lv_text = f"Lv {boost_min_level}↑"
            else:
                lv_text = f"Lv {real_lv}"
        else:
            lv_text = "Lv ?"
        tiles_html.append(
            f'<div class="{tile_cls}">'
            f"{pill_html}"
            f"{media_html}"
            f'<div class="cr-lv-badge">{html.escape(lv_text)}</div>'
            f'<div class="cr-card-caption">{safe_card}</div>'
            f"</div>"
        )

    slot_label_html = (
        f'<div class="cr-slot-label">{html.escape(slot_label)}</div>' if slot_label else ""
    )
    flag_chips: list[str] = []
    bp_report = deck.breakpoint_report
    if bp_report is not None and bp_report.critical_count > 0:
        bp_cards = list(
            dict.fromkeys(f"{a.card_name} Lv{a.player_level}" for a in bp_report.alerts)
        )
        bp_label = f"⚠️ {bp_report.critical_count} BP: {', '.join(bp_cards[:2])}"
        if len(bp_cards) > 2:
            bp_label += f" +{len(bp_cards) - 2}"
        flag_chips.append(f'<span class="cr-flag-chip bad">{html.escape(bp_label)}</span>')
    else:
        flag_chips.append('<span class="cr-flag-chip ok">✅ 0 fatal BPs</span>')
    syn_report = deck.synergy_report
    if syn_report is not None and syn_report.anti_synergies:
        top_anti = syn_report.anti_synergies[0]
        if "small spell" in top_anti.lower():
            short_anti = "No small spell"
        elif "heavy elixir" in top_anti.lower():
            short_anti = "Heavy / weak bait def"
        elif "reset or defensive building" in top_anti.lower():
            short_anti = "No reset / building"
        elif "tank killer" in top_anti.lower():
            short_anti = "Weak tank defense"
        elif "brick risk" in top_anti.lower():
            short_anti = f"{syn_report.brick_probability * 100:.0f}% brick risk"
        elif "air defense" in top_anti.lower():
            short_anti = "Weak air defense"
        elif "win condition" in top_anti.lower():
            short_anti = "No win condition"
        else:
            short_anti = top_anti[:28]
        extra = (
            f" +{len(syn_report.anti_synergies) - 1}"
            if len(syn_report.anti_synergies) > 1
            else ""
        )
        flag_chips.append(
            f'<span class="cr-flag-chip warn">⚡ {html.escape(short_anti + extra)}</span>'
        )
    if est_meta_wr is not None:
        wr_pct = round(est_meta_wr * 100)
        wr_cls = "ok" if wr_pct >= 50 else ("warn" if wr_pct >= 40 else "bad")
        flag_chips.append(
            f'<span class="cr-flag-chip {wr_cls}">🎯 Est. WR ~{wr_pct}%</span>'
        )
    flags_html = f'<div class="cr-deck-flags">{"".join(flag_chips)}</div>'

    return (
        '<div class="cr-deck-box">'
        f"{slot_label_html}"
        '<div class="cr-deck-head">'
        f'<div class="cr-deck-name">{safe_name}'
        f'<span class="cr-arch-pill">{safe_arch}</span></div>'
        f'<div class="cr-q-badge">Deck Score {deck.total_score:.0f}/100</div>'
        "</div>"
        f'<div class="cr-deck-meta">'
        f"<span>💧 {deck.avg_elixir:.2f}</span>"
        f"<span>{tower_img}{safe_tower}</span>"
        "</div>"
        f'<div class="cr-pillars">{html.escape(pillar_strip)}</div>'
        f"{flags_html}"
        f'<div class="cr-card-grid">{"".join(tiles_html)}</div>'
        "</div>"
    )


def _render_recovery_hint(
    unlocked_count: int,
    has_bans: bool,
    required_cards: int = 32,
    format_label: str = "32-card-disjoint 4-deck set",
) -> None:
    if unlocked_count < required_cards:
        n_decks = max(1, required_cards // 8)
        deck_phrase = "1 8-card deck" if n_decks == 1 else f"{n_decks} unique 8-card decks"
        st.warning(
            f"Your account currently has **{unlocked_count}** unlocked cards with valid levels. "
            f"Building {deck_phrase} requires at least **{required_cards} unique unlocked "
            "cards** — unlock a few more cards in Clash Royale (or try the Demo Account)!"
        )
    elif has_bans:
        st.warning(
            f"No feasible {format_label} matched your current filters. "
            "Open **Customize / Ban Cards** to remove some bans/must-include rules "
            "(or Arena 1 exclusions), or enable **Allow 1-Card Swaps**."
        )
    else:
        st.warning(
            f"No feasible {format_label} was found right now. "
            "Try enabling **Allow 1-Card Swaps** or loosening your bans."
        )


def _load_meta_freshness_label(artifacts_dir: Path = _ARTIFACTS_DIR) -> str | None:
    meta_path = artifacts_dir / "metadata.json"
    if not meta_path.exists():
        return None
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        deck_count = int(payload["meta_deck_count"])
        raw_ts = str(payload["refreshed_at_utc"])
        dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
        updated_str = f"{dt.strftime('%b')} {dt.day}"
        return f"Live Meta · {deck_count} decks · Updated {updated_str}"
    except (OSError, KeyError, TypeError, ValueError):
        return None


def _render_deck_audit_expander(
    deck: DeckScoreBreakdown,
    matchup_report: MatchupReport | None,
) -> None:
    with st.expander("🔍 Interactions, Synergies & Matchups", expanded=False):
        st.markdown("**⚠️ Fatal Breakpoints**")
        bp = deck.breakpoint_report
        if bp is not None and bp.alerts:
            for alert in bp.alerts:
                st.markdown(f"- **{alert.severity.upper()}:** {alert.summary}")
        else:
            st.markdown("✅ Zero fatal level breakpoints")

        st.markdown("**✨ Synergies & 7-Check Audit**")
        syn = deck.synergy_report
        if syn is not None:
            st.caption(
                f"4-card cycle: **{syn.four_card_cycle_cost:.1f} elixir** · "
                f"Brick risk: **{syn.brick_probability * 100:.0f}%** · "
                f"Checks: **{len(syn.checks_passed)}/7** · "
                f"Domain synergy: **{syn.domain_synergy_score:.2f}**"
            )
            if syn.motifs:
                st.markdown("Motifs: " + " · ".join(f"`{m}`" for m in syn.motifs))
            else:
                st.markdown("Motifs: *none detected*")
            if syn.anti_synergies:
                for anti in syn.anti_synergies:
                    st.warning(anti)
            if syn.checks_passed:
                st.markdown(
                    "Passed: " + " · ".join(f"✅ `{chk}`" for chk in syn.checks_passed)
                )
            if syn.checks_missing:
                st.markdown(
                    "Missing: " + " · ".join(f"❌ `{chk}`" for chk in syn.checks_missing)
                )
        else:
            st.caption("No synergy report available.")

        st.markdown("**⚔️ Meta Matchups**")
        if matchup_report is not None and matchup_report.archetype_matchups:
            best_str = ", ".join(
                f"`{m.archetype.value.replace('_', ' ').title()}` "
                f"{m.win_probability:.0%} (n={m.sample_decks})"
                for m in matchup_report.best_matchups
            )
            worst_str = ", ".join(
                f"`{m.archetype.value.replace('_', ' ').title()}` "
                f"{m.win_probability:.0%} (n={m.sample_decks})"
                for m in matchup_report.hardest_counters
            )
            st.markdown(f"Best: {best_str}")
            st.markdown(f"Hardest counters: {worst_str}")
        else:
            st.caption("Live matchup spreads are not available right now.")


def _render_roi_card_html(
    roi: CardUpgradeROI,
    rank: int,
    icon_map: dict[int, dict[str, str]],
    *,
    f2p_mode: bool = False,
) -> str:
    safe_name = html.escape(roi.card_name)
    rarity_cls = html.escape(roi.rarity.value)
    img_url = _resolve_image_url(icon_map.get(roi.card_id, {}).get("medium"), None)
    if img_url:
        art_html = (
            f'<img loading="lazy" src="{html.escape(img_url)}" '
            f'alt="{safe_name}" />'
        )
    else:
        art_html = (
            f'<div class="cr-card-fallback">{html.escape(roi.card_name[:2].upper())}</div>'
        )

    if f2p_mode:
        delta_cls = "cr-roi-delta" if roi.f2p_value_score >= 50.0 else "cr-roi-delta neutral"
        delta_label = f"F2P {roi.f2p_value_score:.0f}/100"
    else:
        delta_cls = "cr-roi-delta" if roi.delta_q_set > 0.0 else "cr-roi-delta neutral"
        delta_label = (
            f"+{roi.delta_q_set:.2f} Score Boost"
            if roi.delta_q_set > 0.0
            else "0.00 Score Boost"
        )

    progress_html = ""
    if roi.copies_needed_next > 0:
        pct = min(100, round(100.0 * roi.owned_copies / roi.copies_needed_next))
        fill_cls = (
            "cr-roi-progress-fill ready"
            if roi.copies_short_next == 0
            else "cr-roi-progress-fill"
        )
        short_text = (
            "✅ Ready"
            if roi.copies_short_next == 0
            else f"{roi.copies_short_next:,} short"
        )
        next_lv = roi.current_level + 1
        step_prefix = (
            f"Lv{next_lv} step: " if roi.target_level > next_lv else "Copies: "
        )
        progress_html = (
            '<div class="cr-roi-progress-label">'
            f"<span>{html.escape(step_prefix)}"
            f"<strong>{roi.owned_copies:,} / {roi.copies_needed_next:,}</strong> "
            f"({html.escape(short_text)})</span>"
            f"<span>🪙 <strong>{roi.gold_next:,}</strong> Gold</span>"
            "</div>"
            '<div class="cr-roi-progress-track">'
            f'<div class="{fill_cls}" style="width: {pct}%;"></div>'
            "</div>"
        )

    deck_noun = "deck" if roi.meta_deck_usage_count == 1 else "decks"
    stat_chips = [
        f'<span class="cr-roi-chip">📊 Used in {roi.meta_deck_usage_count} meta {deck_noun}</span>',
        f'<span class="cr-roi-chip">{html.escape(roi.rarity.value.title())}</span>',
    ]
    if roi.archetype_count > 0:
        stat_chips.append(
            f'<span class="cr-roi-chip">🧭 {roi.archetype_count}/8 archetypes</span>'
        )
    if f2p_mode and roi.f2p_tier_label:
        stat_chips.append(
            f'<span class="cr-roi-chip">🌱 {html.escape(roi.f2p_tier_label)}</span>'
        )
    if f2p_mode and roi.delta_q_set > 0.0:
        stat_chips.append(
            f'<span class="cr-roi-chip">📈 +{roi.delta_q_set:.2f} lineup boost</span>'
        )
    if roi.target_level - roi.current_level >= 2 and roi.gold_target > 0:
        short_lbl = (
            "copies ready"
            if roi.copies_short_target == 0
            else f"{roi.copies_short_target:,} short"
        )
        stat_chips.append(
            f'<span class="cr-roi-chip">🪙 Full to Lv{roi.target_level}: '
            f"{roi.gold_target:,} Gold ({html.escape(short_lbl)})</span>"
        )
    if not f2p_mode and roi.delta_q_set > 0.0 and roi.delta_q_per_100k_gold > 0.0:
        stat_chips.append(
            f'<span class="cr-roi-chip">⚡ +{roi.delta_q_per_100k_gold:.2f} / 100k Gold</span>'
        )
    if roi.next_step_ready:
        stat_chips.append('<span class="cr-roi-chip">✅ Next step ready</span>')

    bp_html = ""
    if roi.breakpoints_rescued:
        bp_text = html.escape(" · ".join(roi.breakpoints_rescued))
        bp_html = f'<div class="cr-roi-bp">🛡️ Breakpoints rescued: {bp_text}</div>'

    affected_html = ""
    if roi.affected_decks:
        affected_text = html.escape(", ".join(roi.affected_decks))
        affected_html = f'<div class="cr-roi-affected">Boosts: {affected_text}</div>'

    return (
        f'<div class="cr-roi-card {rarity_cls}">'
        f'<div class="cr-roi-art">{art_html}</div>'
        '<div class="cr-roi-body">'
        '<div class="cr-roi-head">'
        f'<div class="cr-roi-title"><span class="cr-roi-rank">#{rank}</span>{safe_name}'
        f'<span class="cr-roi-lv">Lv{roi.current_level} → Lv{roi.target_level}</span></div>'
        f'<div class="{delta_cls}">{html.escape(delta_label)}</div>'
        "</div>"
        f"{progress_html}"
        f'<div class="cr-roi-stats">{"".join(stat_chips)}</div>'
        f"{bp_html}"
        f"{affected_html}"
        "</div></div>"
    )


def _render_form_roi_card_html(
    roi: FormUnlockROI,
    rank: int,
    icon_map: dict[int, dict[str, str]],
) -> str:
    safe_name = html.escape(roi.card_name)
    urls = icon_map.get(roi.card_id, {})
    is_evo = roi.form == "evo"
    form_cls = "evo" if is_evo else "hero"
    form_badge = "EVO" if is_evo else "HERO"
    currency_label = "Evolution Shards" if is_evo else "Hero Coins"
    base_url = urls.get("medium") or None
    primary_url = (urls.get("evo") if is_evo else urls.get("hero")) or base_url
    img_url = _resolve_image_url(primary_url, base_url)
    if img_url:
        art_html = (
            f'<span class="cr-form-pill {form_cls}">{form_badge}</span>'
            f'<img loading="lazy" src="{html.escape(img_url)}" '
            f'alt="{safe_name}" />'
        )
    else:
        art_html = (
            f'<span class="cr-form-pill {form_cls}">{form_badge}</span>'
            f'<div class="cr-card-fallback">{html.escape(roi.card_name[:2].upper())}</div>'
        )

    deck_noun = "deck" if roi.meta_deck_usage_count == 1 else "decks"
    if roi.delta_q_set > 0.0:
        badge_cls = "cr-roi-delta"
        badge_text = roi.reason_label or f"+{roi.delta_q_set:.2f} Score Boost"
    else:
        badge_cls = "cr-roi-delta expand"
        fallback_reason = (
            f"Unlocks {roi.meta_deck_usage_count} meta {deck_noun} "
            f"(Lv{roi.card_current_level})"
            if roi.card_current_level > 0
            else f"Unlocks {roi.meta_deck_usage_count} meta {deck_noun}"
        )
        badge_text = f"🔓 {roi.reason_label or fallback_reason}"

    level_chip = (
        f'<span class="cr-roi-chip">Lv {roi.card_current_level}</span>'
        if roi.card_current_level > 0
        else ""
    )
    affected_html = ""
    if roi.affected_decks:
        affected_text = html.escape(", ".join(roi.affected_decks))
        affected_html = f'<div class="cr-roi-affected">Unlocks in: {affected_text}</div>'

    return (
        f'<div class="cr-roi-card {form_cls}">'
        f'<div class="cr-roi-art">{art_html}</div>'
        '<div class="cr-roi-body">'
        '<div class="cr-roi-head">'
        f'<div class="cr-roi-title"><span class="cr-roi-rank">#{rank}</span>{safe_name}'
        f'<span class="cr-roi-lv">{html.escape(currency_label)}</span></div>'
        f'<div class="{badge_cls}">{html.escape(badge_text)}</div>'
        "</div>"
        '<div class="cr-roi-stats">'
        f'<span class="cr-roi-chip">📊 Used in {roi.meta_deck_usage_count} meta {deck_noun}</span>'
        f"{level_chip}"
        "</div>"
        f"{affected_html}"
        "</div></div>"
    )


def _build_demo_opponent(
    meta_decks: list[MetaDeck],
) -> tuple[PlayerProfile, list[BattleLogEntry]]:
    """Build a realistic offline demo opponent with 3 standard competitive 1v1 decks."""
    pool = meta_decks if len(meta_decks) >= 3 else load_seed_meta_decks()
    chosen_decks: list[MetaDeck] = []
    seen_archs: set[DeckArchetype] = set()
    for deck in pool:
        arch = deck.resolved_archetype
        if arch not in seen_archs:
            chosen_decks.append(deck)
            seen_archs.add(arch)
        if len(chosen_decks) == 3:
            break
    if len(chosen_decks) < 3:
        chosen_decks = list(pool[:3])

    def _card_payload(cid: int, *, evo: bool = False, hero: bool = False) -> dict[str, Any]:
        meta = get_card_metadata(cid)
        evo_mask = (1 if evo else 0) | (2 if hero else 0)
        return {
            "id": cid,
            "name": meta.name,
            "level": 16,
            "maxLevel": 16,
            "rarity": "common",
            "evolutionLevel": evo_mask,
        }

    def _tower_payload(tid: int) -> dict[str, Any]:
        return {
            "id": tid,
            "name": TOWER_TROOP_NAMES.get(tid, "Tower Princess"),
            "level": 16,
            "maxLevel": 16,
            "rarity": "common",
        }

    opp_tag = "#OPPONENT99"
    opp_name = "Royal Rival"
    schedule = [(0, 2, 1), (0, 1, 2), (1, 3, 0), (1, 2, 1), (2, 1, 0), (0, 2, 0)]
    entries: list[BattleLogEntry] = []
    for idx, (deck_idx, opp_crowns, foe_crowns) in enumerate(schedule):
        d = chosen_decks[deck_idx % len(chosen_decks)]
        foe_d = chosen_decks[(deck_idx + 1) % len(chosen_decks)]
        evos = set(d.required_evo_card_ids)
        heroes = set(d.required_hero_card_ids)
        minute = max(0, 55 - idx * 5)
        entries.append(
            BattleLogEntry.model_validate(
                {
                    "type": "pathOfLegend",
                    "battleTime": f"20261225T12{minute:02d}00.000Z",
                    "deckSelection": "collection",
                    "gameMode": {"id": 72000006, "name": "Ladder"},
                    "team": [
                        {
                            "tag": opp_tag,
                            "name": opp_name,
                            "crowns": opp_crowns,
                            "cards": [
                                _card_payload(cid, evo=cid in evos, hero=cid in heroes)
                                for cid in d.card_ids
                            ],
                            "supportCards": [_tower_payload(d.tower_troop_id)],
                        }
                    ],
                    "opponent": [
                        {
                            "tag": "#FOE001",
                            "name": "Challenger",
                            "crowns": foe_crowns,
                            "cards": [_card_payload(cid) for cid in foe_d.card_ids],
                            "supportCards": [_tower_payload(foe_d.tower_troop_id)],
                        }
                    ],
                }
            )
        )

    lead = chosen_decks[0]
    profile = PlayerProfile.model_validate(
        {
            "tag": opp_tag,
            "name": opp_name,
            "expLevel": 60,
            "kingTowerLevel": 16,
            "trophies": 13850,
            "bestTrophies": 14120,
            "wins": 2400,
            "losses": 1800,
            "battleCount": 4200,
            "currentDeck": [_card_payload(cid) for cid in lead.card_ids],
            "currentDeckSupportCards": [_tower_payload(lead.tower_troop_id)],
            "supportCards": [_tower_payload(lead.tower_troop_id)],
        }
    )
    return profile, entries


def _load_opponent_dossier(
    tag_input: str,
    *,
    refresh_nonce: int = 0,
) -> OpponentDossier:
    normalized_tag = normalize_player_tag(tag_input)
    token = _get_secret_or_env("CR_API_TOKEN")
    if not token:
        raise ValueError(
            "CR_API_TOKEN is not configured yet. Click 'Scout Demo Opponent' to try "
            "offline scouting, or add CR_API_TOKEN in Streamlit secrets."
        )
    base_url = _get_secret_or_env("CR_API_BASE_URL", DEFAULT_BASE_URL)
    opp_raw, opp_log_raw = _fetch_live_player_raw(
        normalized_tag,
        token,
        base_url,
        refresh_nonce,
    )
    opp_profile = PlayerProfile.model_validate(opp_raw)
    opp_battlelog = [BattleLogEntry.model_validate(item) for item in opp_log_raw]
    return scout_opponent(opp_profile, opp_battlelog)


def _render_opponent_dossier_html(dossier: OpponentDossier) -> str:
    safe_name = html.escape(dossier.name)
    safe_tag = html.escape(dossier.tag)
    tower_label = (
        TOWER_TROOP_NAMES.get(
            dossier.preferred_tower_troop_id, f"Tower {dossier.preferred_tower_troop_id}"
        )
        if dossier.preferred_tower_troop_id is not None
        else "Unknown"
    )
    sig_names = ", ".join(get_card_metadata(cid).name for cid in dossier.signature_cards)
    sig_html = (
        f'<div class="cr-deck-meta"><span>Signature cards: {html.escape(sig_names)}</span></div>'
        if sig_names
        else ""
    )

    deck_rows: list[str] = []
    for idx, deck in enumerate(dossier.top_decks):
        label = html.escape(format_scouted_deck_label(deck, idx))
        cards_text = html.escape(", ".join(deck.card_names))
        wr = (deck.wins / deck.games_seen) * 100.0 if deck.games_seen else 0.0
        t_name = html.escape(TOWER_TROOP_NAMES.get(deck.tower_troop_id, "Tower Princess"))
        deck_rows.append(
            '<div class="cr-dossier-deck">'
            f"<strong>{label}</strong> · {deck.games_seen}g ({wr:.0f}% W) · "
            f"weight {deck.weight:.0%} · {t_name}"
            f"<br /><span>{cards_text}</span>"
            "</div>"
        )
    if not deck_rows:
        deck_rows.append(
            '<div class="cr-dossier-deck">No recent standard 1v1 or current deck found.</div>'
        )

    return (
        '<div class="cr-dossier-box">'
        '<div class="cr-dossier-head">'
        f'<div class="cr-dossier-name">🎯 {safe_name} ({safe_tag})</div>'
        f'<div class="cr-kpi-chip">🏆 {dossier.trophies:,} · {html.escape(tower_label)}</div>'
        "</div>"
        f"{sig_html}"
        f'{"".join(deck_rows)}'
        "</div>"
    )


def _render_single_deck_tile(
    deck: DeckScoreBreakdown,
    copy_url: str,
    player_levels: dict[int, int],
    tower_levels: dict[int, int],
    icon_map: dict[int, dict[str, str]],
    mode: ScoringMode,
    slot_label: str | None = None,
    matchup_report: MatchupReport | None = None,
    personalization_strength: float = 0.0,
    boost_min_level: int | None = None,
    est_meta_wr: float | None = None,
) -> None:
    ordered_ids = order_deck_slots(
        deck.card_ids,
        active_evolutions=deck.active_evolutions,
        active_heroes=deck.active_heroes,
        champion_ids=[cid for cid in deck.card_ids if get_card_metadata(cid).is_champion],
    )
    st.markdown(
        _render_deck_card_html(
            deck,
            ordered_ids,
            player_levels,
            tower_levels,
            icon_map,
            mode,
            slot_label=slot_label,
            personalization_strength=personalization_strength,
            boost_min_level=boost_min_level,
            est_meta_wr=est_meta_wr,
        ),
        unsafe_allow_html=True,
    )
    st.link_button(
        "📲 Copy Deck to Clash Royale",
        copy_url,
        width="stretch",
    )
    _render_deck_audit_expander(deck, matchup_report)


def main() -> None:
    """Render the mobile-first multi-format Clash Royale optimizer, ROI advisor, and AI chat."""
    st.set_page_config(
        page_title="Clash Royale Deck Optimizer",
        page_icon="⚔️",
        layout="wide",
    )
    st.markdown(_DARK_ROYAL_CSS, unsafe_allow_html=True)
    _hydrate_env_from_secrets()

    st.session_state.setdefault("use_demo", not bool(_get_secret_or_env("CR_API_TOKEN")))
    st.session_state.setdefault("active_tag", "DEMO" if st.session_state["use_demo"] else "")
    st.session_state.setdefault("selected_format", GameFormat.CLAN_WAR.value)
    st.session_state.setdefault("selected_mode", ScoringMode.GENERAL.value)
    st.session_state.setdefault("personalization_strength", 0.0)
    st.session_state.setdefault("expand_variants", False)
    st.session_state.setdefault("seasonal_mode", "together")
    st.session_state.setdefault("war_strategy", "balanced")
    if st.session_state.pop("_pending_enable_swaps", False):
        st.session_state["expand_variants"] = True
    if st.session_state.pop("_apply_high_ladder_defaults", False):
        st.session_state["selected_mode"] = ScoringMode.HIGH_LADDER.value
        st.session_state["expand_variants"] = False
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
    st.session_state.setdefault("scout_dossier", None)
    st.session_state.setdefault("scout_format", "snipe")
    st.session_state.setdefault("chat_history", [])
    if "fb_toast" in st.session_state:
        toast_msg, toast_icon = st.session_state.pop("fb_toast")
        st.toast(toast_msg, icon=toast_icon)
    if st.session_state.pop("high_ladder_toast", False):
        st.toast("High-ladder account detected — using Pure Meta mode", icon="🏆")
    if st.session_state.pop("refresh_toast", False):
        st.toast("Refreshing live player data...", icon="🔄")

    scorer = _load_scorer()
    level_calibrator = _load_level_calibrator()
    freshness_label = _load_meta_freshness_label()
    freshness_html = (
        f'<span class="cr-freshness-pill">{html.escape(freshness_label)}</span>'
        if freshness_label
        else ""
    )

    st.markdown(
        '<div class="cr-hero">'
        '<h1 class="cr-hero-title">⚔️ Clash Royale <span>Deck Optimizer</span></h1>'
        '<p class="cr-hero-sub">'
        "Ladder (1 deck) · Seasonal Arena (2 decks) · War / Crown Series (4 decks) · "
        "real Evo/Hero import slots"
        "</p>"
        f"{freshness_html}"
        "</div>",
        unsafe_allow_html=True,
    )

    # --- Top-of-page mobile-first #TAG Hero Bar ---
    with st.form("hero_tag_form"):
        c_tag, c_go = st.columns([3.4, 1.3], vertical_alignment="bottom")
        with c_tag:
            tag_draft = st.text_input(
                "Player #TAG",
                value=(
                    ""
                    if st.session_state["active_tag"] == "DEMO"
                    else str(st.session_state["active_tag"])
                ),
                placeholder="#2PP (paste your tag)",
                max_chars=_MAX_TAG_INPUT_LEN,
            )
        with c_go:
            submitted_tag = st.form_submit_button(
                "Optimize Decks",
                type="primary",
                width="stretch",
            )
        st.caption("In Clash Royale, tap your profile name → copy the #TAG below your name.")
        if submitted_tag:
            if tag_draft.strip():
                try:
                    clean_tag = normalize_player_tag(tag_draft)
                    if (
                        st.session_state["active_tag"] != clean_tag
                        or st.session_state["use_demo"]
                    ):
                        st.session_state["chat_history"] = []
                        st.session_state["arena1_default_names"] = []
                        st.session_state["arena1_nonce"] = (
                            int(st.session_state["arena1_nonce"]) + 1
                        )
                    st.session_state["active_tag"] = clean_tag
                    st.session_state["use_demo"] = False
                except InvalidTagError as exc:
                    st.warning(f"Invalid player tag: {exc}")
            elif not st.session_state["use_demo"]:
                st.warning("Enter a valid Clash Royale #TAG (or tap **Try Demo** below).")

    has_live_tag = not st.session_state["use_demo"] and bool(st.session_state["active_tag"])
    if has_live_tag:
        c_fmt, c_mode, c_pers, c_demo, c_refresh = st.columns(
            [1.5, 1.3, 1.2, 0.8, 0.8],
            vertical_alignment="bottom",
        )
    else:
        c_fmt, c_mode, c_pers, c_demo = st.columns(
            [1.6, 1.4, 1.3, 0.9],
            vertical_alignment="bottom",
        )
        c_refresh = None
    with c_fmt:
        format_options = list(_FORMAT_LABELS.keys())
        cur_fmt_val = str(st.session_state["selected_format"])
        if cur_fmt_val not in format_options:
            st.session_state["selected_format"] = GameFormat.CLAN_WAR.value
        st.selectbox(
            "Format",
            options=format_options,
            format_func=lambda f: _FORMAT_LABELS[f],
            key="selected_format",
        )
    with c_mode:
        mode_options = list(_MODE_LABELS.keys())
        cur_mode_val = str(st.session_state["selected_mode"])
        if cur_mode_val not in mode_options:
            st.session_state["selected_mode"] = ScoringMode.GENERAL.value
        st.selectbox(
            "Mode",
            options=mode_options,
            format_func=lambda m: _MODE_LABELS[m],
            key="selected_mode",
        )
    with c_pers:
        pers_options = list(_PERSONALIZATION_LABELS.keys())
        cur_pers = float(st.session_state["personalization_strength"])
        if cur_pers not in pers_options:
            st.session_state["personalization_strength"] = 0.0
        st.selectbox(
            "Personalization",
            options=pers_options,
            format_func=lambda v: _PERSONALIZATION_LABELS[v],
            key="personalization_strength",
        )
    with c_demo:
        if st.button("🎮 Try Demo", width="stretch"):
            if not st.session_state["use_demo"] or st.session_state["active_tag"] != "DEMO":
                st.session_state["chat_history"] = []
                st.session_state["arena1_default_names"] = []
                st.session_state["arena1_nonce"] = int(st.session_state["arena1_nonce"]) + 1
            st.session_state["use_demo"] = True
            st.session_state["active_tag"] = "DEMO"
            st.rerun()
    if c_refresh is not None:
        with c_refresh:
            if st.button("🔄 Refresh", width="stretch"):
                st.session_state["refresh_nonce"] = int(st.session_state["refresh_nonce"]) + 1
                st.session_state["opt_cache"] = {}
                st.session_state["roadmap_cache"] = {}
                st.session_state["matchup_cache"] = {}
                st.session_state["scout_cache"] = {}
                st.session_state["chat_history"] = []
                st.session_state["refresh_toast"] = True
                st.rerun()

    game_format = GameFormat(str(st.session_state["selected_format"]))
    mode = ScoringMode(str(st.session_state["selected_mode"]))
    personalization_strength = float(st.session_state["personalization_strength"])

    seasonal_mode = "together"
    war_strategy = "balanced"
    effective_min_card_level: int | None = None
    slot_min_card_levels: tuple[int | None, ...] | None = None
    if game_format is GameFormat.SEASONAL_ARENA:
        sc1, sc2 = st.columns([2, 1], vertical_alignment="bottom")
        with sc1:
            seasonal_mode = str(
                st.radio(
                    "Seasonal Arena Setup",
                    options=list(_SEASONAL_MODES.keys()),
                    format_func=lambda k: _SEASONAL_MODES[k],
                    horizontal=True,
                    key="seasonal_mode",
                )
            )
        is_arena2_only = seasonal_mode == "arena2_only"
        with sc2:
            boost_options: list[int | None] = [None, 14, 15, 16]
            selected_boost = st.selectbox(
                "Arena 2 Level Boost",
                options=boost_options,
                index=2,
                format_func=lambda v: "No boost" if v is None else f"Min Lv {v}",
                help=(
                    "Models Clash Royale's Seasonal Arena 2 card-level floor "
                    "without altering Arena 1 or your real levels."
                ),
                key=f"seasonal_level_boost_{seasonal_mode}",
            )
            boost_val = int(selected_boost) if selected_boost is not None else None
            if is_arena2_only:
                effective_min_card_level = boost_val
            else:
                slot_min_card_levels = (None, boost_val)
    elif game_format is GameFormat.CLAN_WAR:
        is_arena2_only = False
        war_strategy = str(
            st.radio(
                "Clan War Strategy",
                options=list(_WAR_STRATEGIES.keys()),
                format_func=lambda k: _WAR_STRATEGIES[k],
                horizontal=True,
                key="war_strategy",
            )
        )
    else:
        is_arena2_only = False

    effective_num_decks = (
        1
        if (game_format is GameFormat.LADDER or is_arena2_only)
        else FORMAT_DEFAULT_NUM_DECKS[game_format]
    )
    effective_scoring_mode: ScoringMode | WeightPreset = (
        WAR_BALANCED_PRESET
        if (
            game_format is GameFormat.CLAN_WAR
            and war_strategy in ("balanced", "fresh")
            and mode is not ScoringMode.LEVEL_CAPPED
        )
        else mode
    )

    if game_format is GameFormat.LADDER:
        st.caption(
            "🏆 Ladder / Ranked rules: 1 deck · no card bans · showing diverse archetypes "
            "so you can pick what fits you best."
        )
    elif is_arena2_only:
        boost_note = (
            f"Min Lv {effective_min_card_level} boost"
            if effective_min_card_level is not None
            else "real levels"
        )
        st.caption(
            f"⚔️ Seasonal Arena 2 rules: excludes your 8 Arena 1 cards · {boost_note} · "
            "showing diverse archetype options."
        )
    elif game_format is GameFormat.SEASONAL_ARENA:
        a2_boost = slot_min_card_levels[1] if slot_min_card_levels else None
        a2_note = f"Min Lv {a2_boost} boost" if a2_boost is not None else "real levels"
        st.caption(
            f"⚔️ Seasonal Arena 1 + 2 rules: Arena 1 (real levels) → Arena 2 "
            f"(16 unique cards, {a2_note}) · showing distinct 2-deck pairs."
        )
    elif war_strategy in ("balanced", "fresh") and mode is not ScoringMode.LEVEL_CAPPED:
        st.caption(
            "🛡️ Clan War rules: 4 unique decks (32 cards) · real uncapped levels · "
            "level-safe weighting (L=42%) so Decks 3 & 4 stay playable · "
            "diverse 4-deck sets (≥2 decks differ per lineup)."
        )
    elif mode is ScoringMode.HIGH_LADDER:
        st.caption(
            "High-ladder mode: pure standard meta decks, protecting maxed spells & "
            "Fireball-check troops"
        )

    corpus_options = [str(p) for p in _discover_meta_corpus_options()]
    if not corpus_options:
        st.error("No meta deck data found. Please try again later.")
        st.stop()
    selected_corpus = corpus_options[0]

    name_to_id = {meta.name: meta.id for meta in CARD_REGISTRY.values()}
    all_card_names = sorted(name_to_id.keys())

    default_top_k = 3
    with st.expander("⚙️ Customize / Ban Cards", expanded=False):
        x1, x2, x3 = st.columns([1.2, 1.4, 1.2], vertical_alignment="bottom")
        with x1:
            expand_variants = st.toggle("Allow 1-Card Swaps", key="expand_variants")
        with x2:
            top_k = st.slider(
                "Deck Options",
                min_value=1,
                max_value=5,
                value=default_top_k,
                key=f"top_k_{game_format.value}_{effective_num_decks}",
            )
        with x3:
            min_owned_card_level = st.selectbox(
                "Min Card Level",
                options=[None, 13, 14, 15, 16],
                index=0,
                format_func=lambda v: "Any level" if v is None else f"Min Lv {v} (strict)",
                help=(
                    "Strictly excludes decks containing any card whose real level "
                    "is below this threshold."
                ),
                key=f"min_owned_lvl_{game_format.value}",
            )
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

    must_include_ids = tuple(sorted(name_to_id[n] for n in must_include_names if n in name_to_id))
    excluded_ids = tuple(sorted(name_to_id[n] for n in excluded_names if n in name_to_id))
    excluded_archs = tuple(sorted(excluded_arch_names))
    use_demo = bool(st.session_state["use_demo"])
    active_tag = str(st.session_state["active_tag"])

    if not use_demo and not active_tag:
        st.info(
            "Paste your Clash Royale **#TAG** above and tap **Optimize Decks**, "
            "or tap **Try Demo** to explore instantly with a sample account."
        )
        st.stop()

    try:
        with st.spinner("Loading player profile and meta corpus..."):
            player, playstyle, player_battles = _load_player_bundle(
                use_demo,
                active_tag,
                refresh_nonce=int(st.session_state["refresh_nonce"]),
            )
            meta_decks = _load_meta_corpus(Path(selected_corpus))
    except InvalidTagError as exc:
        st.warning(f"Invalid or unknown player tag: {exc}")
        st.stop()
    except Exception as exc:  # pragma: no cover - interactive UI boundary
        st.error(f"Could not load player data: {exc}")
        if st.button("Switch to Demo Account"):
            st.session_state["use_demo"] = True
            st.session_state["active_tag"] = "DEMO"
            st.rerun()
        st.stop()

    player_key = (use_demo, active_tag)
    if st.session_state.get("auto_mode_applied_for") != player_key:
        st.session_state["auto_mode_applied_for"] = player_key
        is_high_ladder_player = player.trophies >= 9000 or (
            player.king_tower_level is not None and player.king_tower_level >= 15
        )
        if is_high_ladder_player and (
            st.session_state["selected_mode"] != ScoringMode.HIGH_LADDER.value
            or bool(st.session_state["expand_variants"])
        ):
            st.session_state["_apply_high_ladder_defaults"] = True
            st.session_state["high_ladder_toast"] = True
            st.rerun()

    arena1_excluded_names: list[str] = []
    war_excluded_names: list[str] = []
    if is_arena2_only:
        arena1_nonce = int(st.session_state["arena1_nonce"])
        arena1_default = [
            name for name in st.session_state["arena1_default_names"] if name in name_to_id
        ]
        with st.container(border=True):
            if st.button(
                "Exclude my current in-game deck",
                key="btn_exclude_current_deck",
            ):
                current_names = sorted(
                    {
                        get_card_metadata(card.id).name
                        for card in player.current_deck
                        if get_card_metadata(card.id).name in name_to_id
                    }
                )
                if not current_names:
                    st.info("No current in-game deck was returned for this account.")
                else:
                    existing_sel = list(
                        cast(
                            list[str],
                            st.session_state.get(f"arena1_ms_{arena1_nonce}", arena1_default),
                        )
                    )
                    st.session_state["arena1_default_names"] = sorted(
                        set(existing_sel) | set(current_names)
                    )
                    st.session_state["arena1_nonce"] = arena1_nonce + 1
                    st.rerun()
            arena1_excluded_names = st.multiselect(
                "Arena 1 Cards to Exclude",
                options=all_card_names,
                default=arena1_default,
                key=f"arena1_ms_{arena1_nonce}",
                placeholder="Pick your Arena 1 deck cards (or tap the button above)",
            )
    elif game_format is GameFormat.CLAN_WAR and war_strategy == "fresh":
        current_names = sorted(
            {
                get_card_metadata(card.id).name
                for card in player.current_deck
                if get_card_metadata(card.id).name in name_to_id
            }
        )
        war_excl_nonce = int(st.session_state["war_excl_nonce"])
        war_excl_default = [
            name
            for name in (st.session_state["war_excl_default_names"] or current_names)
            if name in name_to_id
        ]
        with st.container(border=True):
            if st.button(
                "Reset to my current in-game deck",
                key="btn_war_reset_current_deck",
            ):
                st.session_state["war_excl_default_names"] = current_names
                st.session_state["war_excl_nonce"] = war_excl_nonce + 1
                st.rerun()
            war_excluded_names = st.multiselect(
                "Ranked / Ladder Deck Cards to Keep Separate",
                options=all_card_names,
                default=war_excl_default,
                key=f"war_excl_ms_{war_excl_nonce}",
                placeholder="Pick cards from your Ranked deck to exclude from War",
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
    icon_map = _build_player_icon_map(player)

    candidates = (
        expand_corpus_with_safe_variants(
            meta_decks,
            player,
            target_level=playstyle.target_level,
            min_card_level=effective_min_card_level,
        )
        if expand_variants
        else meta_decks
    )
    candidates_for_chat = (
        [
            d
            for d in candidates
            if not (set(d.card_ids) & (set(arena1_excluded_ids) | set(war_excluded_ids)))
        ]
        if (arena1_excluded_ids or war_excluded_ids)
        else candidates
    )

    player_fingerprint = _compute_player_fingerprint(player)
    scoring_mode_key = (
        f"war_balanced_{mode.value}"
        if isinstance(effective_scoring_mode, WeightPreset)
        else mode.value
    )
    opt_key = (
        active_tag,
        player_fingerprint,
        selected_corpus,
        game_format.value,
        effective_num_decks,
        scoring_mode_key,
        personalization_strength,
        effective_min_card_level,
        min_owned_card_level,
        slot_min_card_levels,
        expand_variants,
        must_include_ids,
        effective_excluded_ids,
        excluded_archs,
        top_k,
    )
    opt_cache: dict[tuple[Any, ...], OptimizationResult] = st.session_state["opt_cache"]
    if opt_key not in opt_cache:
        spinner_msg = (
            "Finding diverse Ladder / Ranked decks..."
            if game_format is GameFormat.LADDER
            else (
                "Solving diverse Arena 2 options..."
                if is_arena2_only
                else f"Solving diverse {8 * effective_num_decks}-card-disjoint "
                f"{effective_num_decks}-deck lineups..."
            )
        )
        with st.spinner(spinner_msg):
            _cache_set(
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
                        personalization_strength=personalization_strength,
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

    safe_player = html.escape(f"{player.name} ({player.tag})")
    score_metric_name = "Deck Score" if effective_num_decks == 1 else "Lineup Score"
    best_score_label = (
        f"{result.solutions[0].set_score.total_score:.0f}/100"
        if result.solutions
        else "No match"
    )
    skill_chip_html = ""
    if playstyle.card_mastery_scores or not playstyle.is_neutral_fallback:
        skill_str = html.escape(" · ".join(top_skill_labels(playstyle, top_n=3)))
        skill_chip_html = (
            f'<span class="cr-kpi-chip">🧠 Top Skill Profile '
            f"<strong>{skill_str}</strong></span>"
        )
    a2_slot_boost = (
        slot_min_card_levels[1]
        if slot_min_card_levels is not None and len(slot_min_card_levels) > 1
        else None
    )
    boost_chip_html = (
        f'<span class="cr-kpi-chip">⚡ Boost <strong>Min Lv '
        f"{effective_min_card_level}</strong></span>"
        if effective_min_card_level is not None
        else (
            f'<span class="cr-kpi-chip">⚡ Arena 2 Boost <strong>Min Lv '
            f"{a2_slot_boost}</strong></span>"
            if a2_slot_boost is not None
            else ""
        )
    )
    st.markdown(
        '<div class="cr-kpi-strip">'
        f'<span class="cr-kpi-chip">👤 <strong>{safe_player}</strong></span>'
        f'<span class="cr-kpi-chip">🎯 Target '
        f"<strong>Lv {playstyle.target_level:.0f}</strong></span>"
        f"{boost_chip_html}"
        f'<span class="cr-kpi-chip">🃏 Unlocked <strong>{len(player_levels)}</strong></span>'
        f'<span class="cr-kpi-chip">🏆 {score_metric_name} '
        f"<strong>{best_score_label}</strong></span>"
        f"{skill_chip_html}"
        "</div>",
        unsafe_allow_html=True,
    )

    if game_format is GameFormat.LADDER:
        decks_tab_label = "🏆 Ladder Decks"
        format_label = "Ladder deck"
    elif is_arena2_only:
        decks_tab_label = "⚔️ Arena 2 Deck"
        format_label = "Arena 2 deck"
    elif game_format is GameFormat.SEASONAL_ARENA:
        decks_tab_label = "⚔️ Seasonal Arena (2)"
        format_label = "16-card-disjoint 2-deck set"
    else:
        decks_tab_label = "🛡️ 4 War Decks"
        format_label = "32-card-disjoint 4-deck set"

    tab_decks, tab_roi, tab_chat, tab_scout = st.tabs(
        [decks_tab_label, "📈 Upgrade & Evo ROI", "🤖 AI Strategist", "🎯 Opponent Scout"]
    )

    with tab_decks:
        if war_excluded_names:
            st.caption(
                f"Keeping separate from {len(war_excluded_names)} Ranked/current card(s): "
                f"{', '.join(war_excluded_names)}"
            )
        if not result.solutions:
            _render_recovery_hint(
                len(player_levels),
                bool(must_include_ids or effective_excluded_ids or excluded_archs),
                required_cards=8 * effective_num_decks,
                format_label=format_label,
            )
        else:
            if (
                game_format is GameFormat.CLAN_WAR
                and not expand_variants
                and any(d.level_score < 0.50 for d in result.solutions[0].decks)
            ):
                sw_l, sw_r = st.columns([3.2, 1.3], vertical_alignment="center")
                with sw_l:
                    st.info(
                        "One or more War decks have underleveled cards or fatal level "
                        "breakpoints (L < 0.50). Safe 1-card swaps can replace low-level "
                        "slots with your stronger cards."
                    )
                with sw_r:
                    if st.button("Enable 1-Card Swaps", key="btn_enable_war_swaps"):
                        st.session_state["_pending_enable_swaps"] = True
                        st.rerun()
            matchup_cache: dict[tuple[Any, ...], MatchupReport] = st.session_state[
                "matchup_cache"
            ]
            # Precompute matchup reports and softly rerank 2+/4-deck lineups by coverage.
            all_matchup_reports: dict[int, dict[str, MatchupReport]] = {}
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
                            _cache_set(
                                matchup_cache,
                                m_key,
                                compute_archetype_matchups(d_item, meta_decks, scorer),
                            )
                        per_sol[d_item.deck_id] = matchup_cache[m_key]
                    all_matchup_reports[sol.rank] = per_sol

            ordered_solutions = list(result.solutions)
            coverage_reordered = False
            if (
                effective_num_decks >= 2
                and len(ordered_solutions) >= 2
                and all_matchup_reports
            ):
                orig_top_id = tuple(d.deck_id for d in ordered_solutions[0].decks)
                reports_by_rank = {
                    rk: list(rmap.values()) for rk, rmap in all_matchup_reports.items()
                }
                reranked = rerank_lineups_by_coverage(ordered_solutions, reports_by_rank)
                new_matchup_reports: dict[int, dict[str, MatchupReport]] = {}
                rank_lookup = {
                    tuple(d.deck_id for d in s_orig.decks): all_matchup_reports.get(
                        s_orig.rank, {}
                    )
                    for s_orig in ordered_solutions
                }
                for s_new in reranked:
                    new_matchup_reports[s_new.rank] = rank_lookup.get(
                        tuple(d.deck_id for d in s_new.decks), {}
                    )
                ordered_solutions = reranked
                all_matchup_reports = new_matchup_reports
                coverage_reordered = (
                    tuple(d.deck_id for d in ordered_solutions[0].decks) != orig_top_id
                )

            if coverage_reordered:
                st.caption(
                    "🛡️ Ordered by meta archetype coverage to avoid shared blind spots "
                    "across all decks in Lineup #1."
                )

            target_int = max(11, min(16, round(playstyle.target_level)))
            for sol in ordered_solutions:
                s = sol.set_score
                matchup_reports = all_matchup_reports.get(sol.rank, {})

                if effective_num_decks == 1:
                    deck = sol.decks[0]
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
                            and mode is not ScoringMode.LEVEL_CAPPED
                        )
                        else None
                    )
                    if is_arena2_only:
                        slot_label = f"Arena 2 · Option #{sol.rank}"
                        st.markdown(f"### Arena 2 Option #{sol.rank}")
                        if arena1_excluded_names:
                            st.caption(
                                f"Excluding {len(arena1_excluded_names)} Arena 1 card(s): "
                                f"{', '.join(arena1_excluded_names)}"
                            )
                    else:
                        slot_label = (
                            "#1 Powerhouse" if sol.rank == 1 else f"#{sol.rank} Alternative"
                        )
                        st.markdown(f"### {slot_label}")
                    _, center_col, _ = st.columns([0.6, 2.8, 0.6])
                    with center_col:
                        _render_single_deck_tile(
                            deck,
                            sol.copy_urls[deck.deck_id],
                            player_levels,
                            tower_levels,
                            icon_map,
                            mode,
                            slot_label=slot_label,
                            matchup_report=matchup_reports.get(deck.deck_id),
                            personalization_strength=personalization_strength,
                            boost_min_level=effective_min_card_level,
                            est_meta_wr=est_wr,
                        )
                else:
                    st.markdown(
                        f"### Lineup #{sol.rank} · Lineup Score **{s.total_score:.0f}/100** "
                        f"*(avg {s.mean_score:.1f} · min {s.min_score:.1f} · "
                        f"{sol.unique_card_count} unique cards)*"
                    )
                    if matchup_reports:
                        cov_warns = analyze_lineup_coverage(list(matchup_reports.values()))
                        if cov_warns:
                            for cov_warn in cov_warns:
                                st.warning(f"Lineup counter alert: {cov_warn}")
                        else:
                            st.success(
                                "✅ Full archetype coverage (at least one deck >= 47% vs every "
                                "meta archetype)."
                            )
                    grid_cols = st.columns(2)
                    for idx, deck in enumerate(sol.decks):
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
                                and mode is not ScoringMode.LEVEL_CAPPED
                            )
                            else None
                        )
                        if game_format is GameFormat.SEASONAL_ARENA:
                            boost_tag = (
                                f" (Min Lv {slot_boost} Boost)"
                                if slot_boost is not None
                                else " (Real Levels)"
                            )
                            label = f"Arena {idx + 1}{boost_tag}"
                        else:
                            label = f"War Deck {idx + 1}"
                        with grid_cols[idx % 2]:
                            _render_single_deck_tile(
                                deck,
                                sol.copy_urls[deck.deck_id],
                                player_levels,
                                tower_levels,
                                icon_map,
                                mode,
                                slot_label=label,
                                matchup_report=matchup_reports.get(deck.deck_id),
                                personalization_strength=personalization_strength,
                                boost_min_level=slot_boost,
                                est_meta_wr=est_wr,
                            )

            # --- 5-Second Feedback Card ---
            best_sol = result.solutions[0]
            nonce = int(st.session_state["fb_nonce"])
            fb_subject = (
                "this deck"
                if effective_num_decks == 1
                else f"these {effective_num_decks} decks"
            )
            st.divider()
            with st.container(border=True):
                st.subheader("5-Second Feedback")
                if "fb_warning" in st.session_state:
                    st.warning(str(st.session_state.pop("fb_warning")))
                st.caption(
                    f"How does {fb_subject} feel for your account? "
                    "(Your player tag is kept anonymous.)"
                    if effective_num_decks == 1
                    else f"How do {fb_subject} feel for your account? "
                    "(Your player tag is kept anonymous.)"
                )
                selected_rating = st.pills(
                    "Rating",
                    options=list(_RATING_OPTIONS.keys()),
                    selection_mode="single",
                    key=f"fb_rating_{nonce}",
                )
                selected_reason_labels = st.pills(
                    "Quick tags (optional)",
                    options=list(_REASON_LABELS.keys()),
                    selection_mode="multi",
                    key=f"fb_reasons_{nonce}",
                )
                comment = st.text_input(
                    "Optional 1-line note (max 280 chars)",
                    placeholder="e.g., Deck feels great, wish Mortar was higher level",
                    max_chars=_MAX_COMMENT_LEN,
                    key=f"fb_comment_{nonce}",
                )
                if st.button(
                    "Submit Feedback",
                    key=f"fb_submit_{nonce}",
                    disabled=selected_rating is None,
                ):
                    n_decks = len(best_sol.decks)
                    pillar_summary = {
                        "M": round(sum(d.meta_score for d in best_sol.decks) / n_decks, 4),
                        "L": round(sum(d.level_score for d in best_sol.decks) / n_decks, 4),
                        "E": round(
                            sum(d.evo_tower_score for d in best_sol.decks) / n_decks, 4
                        ),
                        "A": round(sum(d.affinity_score for d in best_sol.decks) / n_decks, 4),
                        "S": round(sum(d.synergy_score for d in best_sol.decks) / n_decks, 4),
                    }
                    reason_labels = list(cast(list[str], selected_reason_labels or []))
                    safe_reasons = [
                        _REASON_LABELS[lbl]
                        for lbl in reason_labels
                        if lbl in _REASON_LABELS
                    ]
                    fb = DeckFeedback(
                        player_tag_hash=hash_player_tag(player.tag),
                        mode=mode.value,
                        game_format=game_format.value,
                        personalization_strength=personalization_strength,
                        q_set=round(best_sol.set_score.total_score, 4),
                        deck_ids=tuple(d.deck_id for d in best_sol.decks),
                        pillar_summary=pillar_summary,
                        rating=_RATING_OPTIONS[str(selected_rating)],
                        reason_tags=safe_reasons,
                        comment=((comment or "").strip()[:_MAX_COMMENT_LEN] or None),
                    )
                    webhook_url = _get_secret_or_env("FEEDBACK_WEBHOOK_URL") or None
                    outcome = submit_feedback(fb, webhook_url=webhook_url)
                    if webhook_url and not outcome.posted_webhook:
                        if outcome.saved_local:
                            st.session_state["fb_nonce"] = nonce + 1
                            st.session_state["fb_warning"] = (
                                f"Webhook delivery failed ({outcome.webhook_error}); "
                                "feedback was saved locally instead."
                            )
                            st.rerun()
                        else:
                            st.warning(
                                f"Webhook delivery failed ({outcome.webhook_error}) "
                                "and local save also failed."
                            )
                    elif outcome.posted_webhook or outcome.saved_local:
                        st.session_state["fb_nonce"] = nonce + 1
                        st.session_state["fb_toast"] = ("Thanks! Feedback saved.", "✅")
                        st.rerun()
                    else:
                        st.warning("Could not persist feedback right now.")

    with tab_roi:
        st.subheader("Per-Rarity Upgrade & Evo/Hero Investment Guide")
        st.caption(
            "Zero-input roadmap computed automatically from your live card copies, "
            "levels, Evolution/Hero unlocks, and the active meta corpus."
        )
        roadmap_key = (
            active_tag,
            player_fingerprint,
            selected_corpus,
            game_format.value,
            effective_num_decks,
            scoring_mode_key,
            personalization_strength,
            effective_min_card_level,
            min_owned_card_level,
            expand_variants,
            must_include_ids,
            effective_excluded_ids,
            excluded_archs,
        )
        roadmap_cache: dict[tuple[Any, ...], UpgradeRoadmap] = st.session_state["roadmap_cache"]
        if slot_min_card_levels is not None and slot_min_card_levels[1] is not None:
            st.caption(
                "Note: Combined Arena 1 + 2 ROI evaluates upgrades at real card levels. "
                "Switch to **Build Arena 2 only** to simulate upgrades with the "
                f"Min Lv {slot_min_card_levels[1]} boost."
            )
        if st.button("Compute Upgrade Roadmap (Top 5)", key="btn_compute_roadmap"):
            with st.spinner("Running counterfactual upgrade & Evo/Hero simulations..."):
                _cache_set(
                    roadmap_cache,
                    roadmap_key,
                    compute_upgrade_roadmap(
                        candidates,
                        player,
                        playstyle,
                        mode=effective_scoring_mode,
                        game_format=game_format,
                        num_decks=effective_num_decks,
                        synergy_scorer=scorer,
                        top_n=5,
                        must_include_cards=frozenset(must_include_ids),
                        excluded_cards=frozenset(effective_excluded_ids),
                        excluded_archetypes=frozenset(excluded_archs),
                        personalization_strength=personalization_strength,
                        min_card_level=effective_min_card_level,
                        min_owned_card_level=min_owned_card_level,
                    ),
                )

        roadmap = roadmap_cache.get(roadmap_key)
        if roadmap is not None:
            selected_roi_view = (
                st.pills(
                    "Investment view",
                    options=_ROI_VIEW_OPTIONS,
                    selection_mode="single",
                    default=_ROI_VIEW_OPTIONS[0],
                    required=True,
                    wrap=True,
                    label_visibility="collapsed",
                    key="roi_rarity_pills",
                )
                or _ROI_VIEW_OPTIONS[0]
            )
            rarity_by_view: dict[str, tuple[CardRarity, str]] = {
                "⚪ Common": (CardRarity.COMMON, "Common"),
                "🟠 Rare": (CardRarity.RARE, "Rare"),
                "🟣 Epic": (CardRarity.EPIC, "Epic"),
                "🌈 Legendary": (CardRarity.LEGENDARY, "Legendary"),
                "👑 Champion": (CardRarity.CHAMPION, "Champion"),
            }
            if selected_roi_view == "🏆 Overall":
                if roadmap.card_upgrades:
                    for rank, upg in enumerate(roadmap.card_upgrades, start=1):
                        st.markdown(
                            _render_roi_card_html(upg, rank, icon_map),
                            unsafe_allow_html=True,
                        )
                else:
                    st.info(
                        "No card upgrade strictly increased your score under "
                        f"the current constraints (or no feasible {format_label} exists)."
                    )
            elif selected_roi_view == "🌱 F2P Long-Term":
                st.caption(
                    "Best evergreen investments across the entire meta — scored by "
                    "**50% match volume · 20% archetype breadth · 15% breakpoints · "
                    "10% copy readiness · 5% Gold cost**."
                )
                if roadmap.f2p_long_term:
                    for rank, upg in enumerate(roadmap.f2p_long_term, start=1):
                        st.markdown(
                            _render_roi_card_html(upg, rank, icon_map, f2p_mode=True),
                            unsafe_allow_html=True,
                        )
                else:
                    st.info(
                        f"All meta-used cards are already at Lv{roadmap.target_level:.0f} "
                        "(or excluded by current filters)."
                    )
            elif selected_roi_view in rarity_by_view:
                rarity, rarity_label = rarity_by_view[selected_roi_view]
                picks = roadmap.by_rarity.get(rarity, [])
                if picks:
                    for rank, upg in enumerate(picks, start=1):
                        st.markdown(
                            _render_roi_card_html(upg, rank, icon_map),
                            unsafe_allow_html=True,
                        )
                else:
                    st.info(
                        f"All tracked {rarity_label} cards are already at "
                        f"Lv{roadmap.target_level:.0f} (or excluded by current filters)."
                    )
            else:
                st.markdown("#### Next Evolutions to Unlock")
                st.caption("Best use of your **Evolution Shards**.")
                if roadmap.evo_unlocks:
                    for rank, form_roi in enumerate(roadmap.evo_unlocks, start=1):
                        st.markdown(
                            _render_form_roi_card_html(form_roi, rank, icon_map),
                            unsafe_allow_html=True,
                        )
                else:
                    st.info(
                        "No unowned Evolution increased your optimal lineup score under "
                        "the current constraints."
                    )

                st.markdown("#### Next Heroes to Unlock")
                st.caption("Best use of your **Hero Coins**.")
                if roadmap.hero_unlocks:
                    for rank, form_roi in enumerate(roadmap.hero_unlocks, start=1):
                        st.markdown(
                            _render_form_roi_card_html(form_roi, rank, icon_map),
                            unsafe_allow_html=True,
                        )
                else:
                    st.info(
                        "No unowned Hero increased your optimal lineup score under "
                        "the current constraints."
                    )

            baseline_label = (
                "Baseline Deck Score" if effective_num_decks == 1 else "Baseline Lineup Score"
            )
            st.caption(
                f"{baseline_label}: **{roadmap.baseline_q_set:.0f}/100** · "
                f"Target **Lv {roadmap.target_level:.0f}** · "
                f"Computed in **{roadmap.elapsed_seconds:.2f}s**."
            )
        else:
            st.info(
                "Tap **Compute Upgrade Roadmap (Top 5)** to rank your best "
                "Common, Rare, Epic, Legendary, Champion, Evolution, and Hero investments."
            )

    with tab_chat:
        st.subheader("AI Deck Strategist")
        diagnosis = diagnose_recent_losses(player, player_battles)
        nemesis_prompt: str | None = None
        with st.expander("🩺 Recent 1v1 Loss Diagnosis", expanded=True):
            if diagnosis.total_standard_games == 0:
                st.caption(diagnosis.summary_bullets[0])
            else:
                wins_count = diagnosis.total_standard_games - diagnosis.total_losses
                leak_str = (
                    f"{diagnosis.avg_elixir_leaked_wins:.1f} vs. "
                    f"{diagnosis.avg_elixir_leaked_losses:.1f}"
                    if (
                        diagnosis.avg_elixir_leaked_wins is not None
                        and diagnosis.avg_elixir_leaked_losses is not None
                    )
                    else "n/a"
                )
                top_nem = (
                    diagnosis.nemesis_archetypes[0].archetype.value.replace("_", " ").title()
                    if diagnosis.nemesis_archetypes
                    else "None"
                )
                top_threats = (
                    ", ".join(t.card_name for t in diagnosis.top_threat_cards[:3])
                    if diagnosis.top_threat_cards
                    else "None"
                )
                d_c1, d_c2, d_c3 = st.columns(3)
                d_c1.metric("Standard 1v1 W/L", f"{wins_count}W / {diagnosis.total_losses}L")
                d_c2.metric("Elixir Leaked (W vs. L)", leak_str)
                d_c3.metric("#1 Nemesis", top_nem)
                st.caption(f"Top threat cards: **{top_threats}**")
                for bullet in diagnosis.summary_bullets:
                    st.markdown(f"- {bullet}")
                if diagnosis.nemesis_archetypes and st.button(
                    "Build Counter Deck vs. My Nemesis",
                    key="diag_counter_btn",
                    width="stretch",
                ):
                    nemesis_prompt = (
                        f"Why am I losing lately to {top_nem}? "
                        f"Build my best Ladder counter deck vs. {top_nem}."
                    )

        starter_prompt: str | None = None
        if not st.session_state["chat_history"]:
            st.caption("Try a quick prompt to customize your lineup:")
            starter_cols = st.columns(len(_CHAT_STARTER_PROMPTS))
            for idx, label in enumerate(_CHAT_STARTER_PROMPTS):
                with starter_cols[idx]:
                    if st.button(
                        label,
                        key=f"chat_starter_{idx}",
                        width="stretch",
                    ):
                        starter_prompt = label

        for role, content in st.session_state["chat_history"]:
            with st.chat_message(role):
                st.markdown(content)
        prompt = st.chat_input(
            "Ask e.g. 'ladder push, ban graveyard, ban hog and fireball, which evo next?'"
        )
        active_prompt = (
            nemesis_prompt
            if nemesis_prompt is not None
            else (starter_prompt if starter_prompt is not None else prompt)
        )
        if active_prompt is not None:
            cleaned_prompt = active_prompt.strip()
            if not cleaned_prompt:
                st.warning("Type a question or constraint before sending.")
            else:
                st.session_state["chat_history"].append(("user", cleaned_prompt))
                with st.spinner("Thinking through constraints and optimizing..."):
                    agent = DeckCoachAgent(
                        CoachTools(
                            player,
                            playstyle,
                            candidates_for_chat,
                            battles=player_battles,
                            synergy_scorer=scorer,
                        )
                    )
                    response = agent.chat(
                        cleaned_prompt,
                        default_mode=mode,
                        default_format=game_format,
                    )
                st.session_state["chat_history"].append(("assistant", response.reply))
                st.rerun()

    with tab_scout:
        st.subheader("Opponent Scout & Counter-Builder")
        st.caption(
            "Enter an opponent's #TAG to inspect their recent competitive 1v1 decks "
            "and solve the best counter tailored to your own card levels and Evolutions."
        )
        scout_format = st.radio(
            "Counter Format",
            options=["snipe", "duel"],
            format_func=lambda v: (
                "🎯 1v1 Snipe (1 Deck)"
                if v == "snipe"
                else "🛡️ Duel Counter (4 Unique Decks)"
            ),
            horizontal=True,
            key="scout_format",
        )
        with st.form("scout_opponent_form"):
            opp_tag_input = st.text_input(
                "Opponent #TAG",
                placeholder="#2PP (paste opponent tag)",
                max_chars=_MAX_TAG_INPUT_LEN,
                key="scout_opp_tag_input",
            )
            submitted_scout = st.form_submit_button(
                "Scout & Counter",
                type="primary",
                width="stretch",
            )

        if st.button("Scout Demo Opponent", width="stretch"):
            opp_prof, opp_logs = _build_demo_opponent(meta_decks)
            st.session_state["scout_dossier"] = scout_opponent(opp_prof, opp_logs)

        if submitted_scout:
            cleaned_opp = opp_tag_input.strip()
            if not cleaned_opp:
                st.warning("Enter an opponent #TAG or tap **Scout Demo Opponent**.")
            else:
                try:
                    with st.spinner("Scouting opponent deck pool..."):
                        st.session_state["scout_dossier"] = _load_opponent_dossier(
                            cleaned_opp,
                            refresh_nonce=int(st.session_state["refresh_nonce"]),
                        )
                except InvalidTagError:
                    st.warning("Invalid opponent #TAG. Use 3-14 letters/digits (e.g., `#2PP`).")
                except (ClashRoyaleAPIError, ValueError) as exc:
                    st.info(str(exc))

        dossier: OpponentDossier | None = st.session_state.get("scout_dossier")
        if dossier is not None:
            st.markdown(_render_opponent_dossier_html(dossier), unsafe_allow_html=True)

            scout_num_decks = 4 if scout_format == "duel" else 1
            scout_cache: dict[tuple[Any, ...], CounterLineupResult] = st.session_state[
                "scout_cache"
            ]
            dossier_sig = tuple(
                (d.card_ids, d.tower_troop_id, d.weight) for d in dossier.top_decks
            )
            scout_key = (
                player_fingerprint,
                dossier.tag,
                dossier_sig,
                scout_num_decks,
                mode.value,
                selected_corpus,
                personalization_strength,
            )
            if scout_key not in scout_cache:
                matchup_model = scorer if isinstance(scorer, HybridSynergyScorer) else None
                with st.spinner("Solving optimal counter lineup for your account..."):
                    counter_res = solve_counter_lineup(
                        player,
                        playstyle,
                        meta_decks,
                        dossier,
                        num_decks=scout_num_decks,
                        mode=mode,
                        matchup_model=matchup_model,
                        synergy_scorer=scorer,
                        personalization_strength=personalization_strength,
                    )
                _cache_set(
                    scout_cache,
                    scout_key,
                    counter_res,
                    max_entries=_MAX_SCOUT_CACHE_ENTRIES,
                )

            counter_result = scout_cache[scout_key]
            st.markdown("### Your Counter Lineup")
            if not counter_result.decks:
                _render_recovery_hint(
                    len(player_levels),
                    False,
                    required_cards=8 * scout_num_decks,
                    format_label=(
                        "32-card-disjoint duel counter lineup"
                        if scout_num_decks == 4
                        else "1v1 counter deck"
                    ),
                )
            else:
                kpi_bits = [
                    f'<span class="cr-kpi-chip">Avg Win % vs Opp: '
                    f"{counter_result.overall_counter_win_prob:.0%}</span>",
                    f'<span class="cr-kpi-chip">Worst-Case: '
                    f"{counter_result.worst_case_win_prob:.0%}</span>",
                ]
                if scout_num_decks == 4:
                    kpi_bits.append(
                        f'<span class="cr-kpi-chip">Unique Cards: '
                        f"{counter_result.unique_cards}/32</span>"
                    )
                st.markdown(
                    f'<div class="cr-kpi-strip">{"".join(kpi_bits)}</div>',
                    unsafe_allow_html=True,
                )
                grid_cols = st.columns(2 if len(counter_result.decks) > 1 else 1)
                for idx, c_deck in enumerate(counter_result.decks):
                    with grid_cols[idx % len(grid_cols)]:
                        wp = c_deck.counter_win_prob
                        pill_cls = "good" if wp >= 0.54 else ("even" if wp >= 0.48 else "bad")
                        st.markdown(
                            f'<span class="cr-counter-pill {pill_cls}">'
                            f"Win {wp:.0%} vs. Opponent</span>",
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
                        slot_lbl = (
                            f"Duel Deck #{idx + 1}" if scout_num_decks == 4 else "1v1 Snipe Counter"
                        )
                        st.markdown(
                            _render_deck_card_html(
                                c_deck.breakdown,
                                ordered_ids,
                                player_levels,
                                tower_levels,
                                icon_map,
                                mode,
                                slot_label=slot_lbl,
                                personalization_strength=personalization_strength,
                            ),
                            unsafe_allow_html=True,
                        )
                        st.link_button(
                            "📲 Copy Deck to Clash Royale",
                            c_deck.copy_url,
                            width="stretch",
                        )
                        if c_deck.per_opponent_deck_probs:
                            with st.expander(
                                "Matchup breakdown vs. opponent decks",
                                expanded=False,
                            ):
                                for opp_lbl, opp_wp in c_deck.per_opponent_deck_probs.items():
                                    st.markdown(f"- **{opp_lbl}**: `{opp_wp:.0%}` win probability")


if __name__ == "__main__":
    main()

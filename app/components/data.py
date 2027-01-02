"""Cached data loaders, API wrappers, artwork resolution, and demo fixtures."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import streamlit as st

from cr_agent.domain.cards import TOWER_TROOP_NAMES, DeckArchetype, get_card_metadata
from cr_agent.scoring.evaluator import (
    MetaDeck,
    SynergyScorer,
    get_form_slot_limits,
    meta_deck_from_record,
)

if TYPE_CHECKING:
    import httpx

    from cr_agent.ml.level_calibrator import LevelCalibratorModel
    from cr_agent.models.clash import BattleLogEntry, PlayerProfile
    from cr_agent.optimizer.scout import OpponentDossier
    from cr_agent.profiler.playstyle import PlayerPlaystyle

FIXTURE_PLAYER = Path("tests/fixtures/player.json")
FIXTURE_BATTLELOG = Path("tests/fixtures/battlelog.json")
FIXTURE_CARDS = Path("tests/fixtures/cards.json")
ARTIFACTS_DIR = Path("artifacts")
LIVE_META_PARQUET = Path("data/meta_decks.parquet")
SEED_META_JSON = Path("data/seed_meta_decks.json")
MODELS_DIR = Path("models")
MAX_CACHE_ENTRIES = 16


_IMAGE_PROBE_CLIENT: httpx.Client | None = None
_LAST_SCORER_ERROR: str | None = None


def _get_image_probe_client() -> httpx.Client:
    """Lazily initialize the shared HTTP client so module import stays instant."""
    global _IMAGE_PROBE_CLIENT
    if _IMAGE_PROBE_CLIENT is None:
        import httpx

        _IMAGE_PROBE_CLIENT = httpx.Client(timeout=1.5, follow_redirects=True)
    return _IMAGE_PROBE_CLIENT


def get_scorer_load_error() -> str | None:
    """Return the last ML artifact load error message, if ``load_scorer`` fell back."""
    return _LAST_SCORER_ERROR


def _is_safe_http_url(url: str) -> bool:
    return url.startswith(("https://", "http://"))


def cache_set(
    cache: dict[tuple[Any, ...], Any],
    key: tuple[Any, ...],
    value: Any,
    *,
    max_entries: int = MAX_CACHE_ENTRIES,
) -> None:
    if key not in cache and len(cache) >= max_entries:
        oldest_key = next(iter(cache))
        cache.pop(oldest_key, None)
    cache[key] = value


def get_secret_or_env(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.environ.get(key, default).strip()


def hydrate_env_from_secrets() -> None:
    for key in ("GEMINI_API_KEY", "OPENAI_API_KEY", "FEEDBACK_WEBHOOK_URL"):
        val = get_secret_or_env(key)
        if val and not os.environ.get(key):
            os.environ[key] = val


@st.cache_data(ttl=86400, show_spinner=False)
def _head_url_ok(url: str) -> bool:
    try:
        response = _get_image_probe_client().head(url)
        return response.status_code < 400
    except Exception:
        return False


@st.cache_data(ttl=86400, show_spinner=False)
def resolve_image_url(
    primary_url: str | None,
    fallback_url: str | None,
) -> str | None:
    """Resolve card artwork server-side without inline JS ``onerror`` handlers."""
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
    if _head_url_ok(safe_primary):
        return safe_primary
    return safe_fallback


def prefetch_image_urls(urls: list[tuple[str | None, str | None]]) -> None:
    """Warm image URL probe cache concurrently to avoid sequential TLS stalls."""
    if os.environ.get("CR_OFFLINE_TEST") == "1":
        return
    unique_primaries = list(
        dict.fromkeys(
            u.strip()
            for u, _ in urls
            if u and _is_safe_http_url(u.strip())
        )
    )
    if len(unique_primaries) <= 1:
        return
    with ThreadPoolExecutor(max_workers=min(8, len(unique_primaries))) as pool:
        list(pool.map(_head_url_ok, unique_primaries))


def discover_meta_corpus_options() -> list[Path]:
    candidates = [
        ARTIFACTS_DIR / "meta_decks.parquet",
        LIVE_META_PARQUET,
        SEED_META_JSON,
    ]
    return [path for path in candidates if path.exists()]


def _discover_ml_artifact_pair() -> tuple[Path, Path] | None:
    for base_dir in (ARTIFACTS_DIR, MODELS_DIR):
        syn = base_dir / "synergy_lgbm.joblib"
        gate = base_dir / "validity_gate.joblib"
        if syn.exists() and gate.exists():
            return syn, gate
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def _load_meta_corpus_cached(path_str: str, mtime_ns: int) -> list[MetaDeck]:
    _ = mtime_ns
    from cr_agent.optimizer.solver import (
        disambiguate_deck_names,
        humanize_deck_name,
        load_seed_meta_decks,
    )

    path = Path(path_str)
    if path.suffix.lower() == ".json":
        return load_seed_meta_decks(path)

    import pandas as pd

    df = pd.read_parquet(path)
    decks = [
        meta_deck_from_record(row, name_fn=humanize_deck_name)
        for row in df.to_dict(orient="records")
    ]
    return disambiguate_deck_names(decks)


def load_meta_corpus(path: Path) -> list[MetaDeck]:
    """Load and cache the meta-deck corpus, auto-invalidating on file mtime changes."""
    resolved = path.resolve()
    mtime_ns = resolved.stat().st_mtime_ns if resolved.exists() else 0
    return _load_meta_corpus_cached(str(resolved), mtime_ns)


@st.cache_resource
def load_catalog_icon_map() -> dict[int, dict[str, str]]:
    from cr_agent.models.clash import CardCatalogResponse

    icon_map: dict[int, dict[str, str]] = {}
    if not FIXTURE_CARDS.exists():
        return icon_map
    try:
        catalog = CardCatalogResponse.model_validate(
            json.loads(FIXTURE_CARDS.read_text(encoding="utf-8"))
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


def build_player_icon_map(profile: PlayerProfile) -> dict[int, dict[str, str]]:
    icon_map = {cid: dict(urls) for cid, urls in load_catalog_icon_map().items()}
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
def load_scorer() -> SynergyScorer | None:
    global _LAST_SCORER_ERROR
    pair = _discover_ml_artifact_pair()
    if pair is None:
        _LAST_SCORER_ERROR = None
        return None
    try:
        from cr_agent.ml.validity_gate import HybridSynergyScorer

        scorer = HybridSynergyScorer.from_paths(*pair)
        _LAST_SCORER_ERROR = None
        return scorer
    except Exception as exc:
        _LAST_SCORER_ERROR = f"{type(exc).__name__}: {exc}"
        return None


@st.cache_resource
def load_level_calibrator() -> LevelCalibratorModel | None:
    for base_dir in (ARTIFACTS_DIR, MODELS_DIR):
        cal_path = base_dir / "level_calibrator.joblib"
        if cal_path.exists():
            try:
                from cr_agent.ml.level_calibrator import LevelCalibratorModel

                return LevelCalibratorModel.load(cal_path)
            except Exception:
                return None
    return None


@st.cache_data(ttl=60, show_spinner=False)
def fetch_live_player_raw(
    tag: str,
    _api_token: str,
    base_url: str,
    refresh_nonce: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from pydantic import SecretStr

    from cr_agent.api.client import (
        DEFAULT_BASE_URL,
        ClashRoyaleClient,
        ClashRoyaleSettings,
    )

    _ = refresh_nonce

    async def _fetch() -> tuple[dict[str, Any], list[dict[str, Any]]]:
        settings = ClashRoyaleSettings(
            _env_file=None,
            api_token=SecretStr(_api_token),
            base_url=base_url or DEFAULT_BASE_URL,
        )
        async with ClashRoyaleClient(settings) as client:
            return await client.get_player_raw(tag), await client.get_battlelog_raw(tag)

    try:
        return asyncio.run(_fetch())
    except RuntimeError:
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(_fetch())).result()


def compute_player_fingerprint(profile: PlayerProfile) -> str:
    payload = [
        profile.king_tower_level,
        get_form_slot_limits(profile.trophies),
        *((c.id, c.level, c.evolution_level) for c in sorted(profile.cards, key=lambda x: x.id)),
        *(
            (s.id, s.level, s.evolution_level)
            for s in sorted(profile.support_cards, key=lambda x: x.id)
        ),
    ]
    return hashlib.blake2b(repr(payload).encode("utf-8"), digest_size=8).hexdigest()


def load_player_bundle(
    use_demo: bool,
    tag_input: str,
    *,
    refresh_nonce: int = 0,
) -> tuple[PlayerProfile, PlayerPlaystyle, list[BattleLogEntry]]:
    from cr_agent.api.client import DEFAULT_BASE_URL, normalize_player_tag
    from cr_agent.models.clash import BattleLogEntry, PlayerProfile
    from cr_agent.profiler.playstyle import profile_playstyle

    if use_demo:
        player = PlayerProfile.model_validate(
            json.loads(FIXTURE_PLAYER.read_text(encoding="utf-8"))
        )
        battlelog = [
            BattleLogEntry.model_validate(item)
            for item in json.loads(FIXTURE_BATTLELOG.read_text(encoding="utf-8"))
        ]
        return player, profile_playstyle(player, battlelog), battlelog

    normalized_tag = normalize_player_tag(tag_input)
    token = get_secret_or_env("CR_API_TOKEN")
    if not token:
        raise ValueError(
            "CR_API_TOKEN is not configured yet. Click 'Demo' to explore immediately, "
            "or add CR_API_TOKEN in Streamlit secrets."
        )
    base_url = get_secret_or_env("CR_API_BASE_URL", DEFAULT_BASE_URL)
    player_raw, battlelog_raw = fetch_live_player_raw(
        normalized_tag,
        token,
        base_url,
        refresh_nonce,
    )
    player = PlayerProfile.model_validate(player_raw)
    battlelog = [BattleLogEntry.model_validate(item) for item in battlelog_raw]
    return player, profile_playstyle(player, battlelog), battlelog


def load_meta_freshness_label(artifacts_dir: Path = ARTIFACTS_DIR) -> str | None:
    meta_path = artifacts_dir / "metadata.json"
    if not meta_path.exists():
        return None
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        deck_count = int(payload["meta_deck_count"])
        raw_ts = str(payload["refreshed_at_utc"])
        dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
        return f"Meta · {deck_count} decks · {dt.strftime('%b')} {dt.day}"
    except (OSError, KeyError, TypeError, ValueError):
        return None


def build_demo_opponent(
    meta_decks: list[MetaDeck],
) -> tuple[PlayerProfile, list[BattleLogEntry]]:
    from cr_agent.models.clash import BattleLogEntry, PlayerProfile
    from cr_agent.optimizer.solver import load_seed_meta_decks

    pool = meta_decks if len(meta_decks) >= 4 else load_seed_meta_decks()
    chosen_decks: list[MetaDeck] = []
    seen_archs: set[DeckArchetype] = set()
    for deck in pool:
        arch = deck.resolved_archetype
        if arch not in seen_archs:
            chosen_decks.append(deck)
            seen_archs.add(arch)
        if len(chosen_decks) == 4:
            break
    if len(chosen_decks) < 4:
        for deck in pool:
            if deck not in chosen_decks:
                chosen_decks.append(deck)
            if len(chosen_decks) == 4:
                break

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

    opp_tag = "#RIVAL99"
    opp_name = "Royal Rival"
    schedule = [
        (0, 2, 1),
        (0, 1, 2),
        (1, 3, 0),
        (1, 2, 1),
        (2, 1, 0),
        (2, 0, 1),
        (3, 2, 0),
        (3, 1, 2),
    ]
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
                            "tag": "#2PP",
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


def load_opponent_dossier(
    tag_input: str,
    *,
    refresh_nonce: int = 0,
) -> OpponentDossier:
    from cr_agent.api.client import DEFAULT_BASE_URL, normalize_player_tag
    from cr_agent.models.clash import BattleLogEntry, PlayerProfile
    from cr_agent.optimizer.scout import scout_opponent

    normalized_tag = normalize_player_tag(tag_input)
    token = get_secret_or_env("CR_API_TOKEN")
    if not token:
        raise ValueError(
            "CR_API_TOKEN is not configured yet. Click 'Scout Demo Opponent' to try "
            "offline scouting, or add CR_API_TOKEN in Streamlit secrets."
        )
    base_url = get_secret_or_env("CR_API_BASE_URL", DEFAULT_BASE_URL)
    opp_raw, opp_log_raw = fetch_live_player_raw(
        normalized_tag,
        token,
        base_url,
        refresh_nonce,
    )
    opp_profile = PlayerProfile.model_validate(opp_raw)
    opp_battlelog = [BattleLogEntry.model_validate(item) for item in opp_log_raw]
    return scout_opponent(opp_profile, opp_battlelog)

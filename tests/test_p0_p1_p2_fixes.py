"""Regression and feature tests for P0 stability, P1 synthesis, and P2 ROI upgrades."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
import respx

st = pytest.importorskip("streamlit")
from app.components.data import (  # noqa: E402
    get_scorer_load_error,
    load_meta_corpus,
    load_scorer,
)
from streamlit.testing.v1 import AppTest  # noqa: E402

from cr_agent.agent import CoachTools, DeckCoachAgent, parse_constraints_from_message  # noqa: E402
from cr_agent.models import BattleLogEntry, CardCatalogResponse, PlayerProfile  # noqa: E402
from cr_agent.optimizer import (  # noqa: E402
    GameFormat,
    OptimizerConfig,
    compute_upgrade_roadmap,
    disambiguate_deck_names,
    optimize_deck_sets,
    synthesize_custom_decks,
)
from cr_agent.profiler import profile_playstyle  # noqa: E402
from cr_agent.scoring import (  # noqa: E402
    MetaDeck,
    ScoringMode,
    compute_corpus_percentiles,
    empirical_bayes_win_rate,
    evaluate_corpus,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_FIXTURES_DIR = _REPO_ROOT / "tests" / "fixtures"
_META_PARQUET = _REPO_ROOT / "artifacts" / "meta_decks.parquet"
_APP_PATH = str(_REPO_ROOT / "app" / "streamlit_app.py")


def _naive_percentiles(decks: list[MetaDeck]) -> dict[str, float]:
    base = [
        d
        for d in decks
        if not d.is_substituted and not d.is_synthesized and d.substitutions_count == 0
    ]
    ref = base if len(base) >= 2 else decks
    ref_ids = {d.deck_id for d in ref}
    ref_rates = [empirical_bayes_win_rate(d.wins, d.matches) for d in ref]
    ref_logs = [math.log1p(d.matches) for d in ref]

    def _rk(val: float, vals: list[float], is_member: bool) -> float:
        n = len(vals)
        below = sum(1 for v in vals if v < val - 1e-12)
        eq = sum(1 for v in vals if math.isclose(v, val, abs_tol=1e-12))
        if is_member or eq > 0:
            return max(0.0, min(1.0, (below + 0.5 * max(0, eq - 1)) / (n - 1)))
        return max(0.0, min(1.0, (below + 0.5 * eq) / n))

    return {
        d.deck_id: (
            0.65 * _rk(empirical_bayes_win_rate(d.wins, d.matches), ref_rates, d.deck_id in ref_ids)
            + 0.35 * _rk(math.log1p(d.matches), ref_logs, d.deck_id in ref_ids)
        )
        for d in decks
    }


def _make_custom_player(
    maxed_ids: set[int],
    *,
    base_level: int = 11,
    maxed_level: int = 16,
    king_level: int | None = 16,
    trophies: int = 12000,
    tag: str = "#CUSTOM",
) -> PlayerProfile:
    raw = json.loads((_FIXTURES_DIR / "player.json").read_text(encoding="utf-8"))
    raw["tag"] = tag
    raw["kingTowerLevel"] = king_level
    raw["trophies"] = trophies
    offsets = {"common": 0, "rare": 2, "epic": 5, "legendary": 8, "champion": 10}
    for card in raw["cards"]:
        off = offsets[card["rarity"].lower()]
        lvl = maxed_level if card["id"] in maxed_ids else base_level
        card["level"] = max(1, lvl - off)
        card["evolutionLevel"] = 0
    return PlayerProfile.model_validate(raw)


def test_compute_corpus_percentiles_bisect_matches_naive_exact() -> None:
    base_ids = (26000021, 26000014, 27000000, 26000038, 26000030, 26000010, 28000000, 28000011)
    decks = [
        MetaDeck(deck_id="d1", name="D1", card_ids=base_ids, wins=10, matches=20),
        MetaDeck(deck_id="d2", name="D2", card_ids=base_ids, wins=10, matches=20),
        MetaDeck(deck_id="d3", name="D3", card_ids=base_ids, wins=30, matches=40),
        MetaDeck(
            deck_id="d_sub",
            name="Sub",
            card_ids=base_ids,
            wins=15,
            matches=25,
            is_substituted=True,
            substitutions_count=1,
        ),
        MetaDeck(
            deck_id="d_synth",
            name="Synth",
            card_ids=base_ids,
            wins=0,
            matches=0,
            is_synthesized=True,
        ),
    ]
    fast = compute_corpus_percentiles(decks)
    slow = _naive_percentiles(decks)
    for k in slow:
        assert fast[k] == pytest.approx(slow[k], abs=1e-12)


def test_coach_negation_aliases_evo_prefix_and_invalid_llm_enum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    neg = parse_constraints_from_message("don't use mega knight")
    assert 26000055 in neg.excluded_cards
    assert 26000055 not in neg.must_include_cards

    alias = parse_constraints_from_message("ban royal giant and barb barrel")
    assert 26000024 in alias.excluded_cards
    assert 28000015 in alias.excluded_cards

    evo_inc = parse_constraints_from_message("build a deck with evo knight")
    assert 26000000 in evo_inc.must_include_cards

    player = PlayerProfile.model_validate(
        json.loads((_FIXTURES_DIR / "player.json").read_text(encoding="utf-8"))
    )
    battles = [
        BattleLogEntry.model_validate(x)
        for x in json.loads((_FIXTURES_DIR / "battlelog.json").read_text(encoding="utf-8"))
    ]
    meta = load_meta_corpus(_META_PARQUET)
    tools = CoachTools(player, profile_playstyle(player, battles), meta, battles=battles)
    agent = DeckCoachAgent(tools, force_offline=True)

    # Hallucinated LLM enum values must gracefully fall back instead of raising ValueError.
    res, _, _, summary = agent._execute_tool(
        "recommend_four_decks",
        {
            "mode": "totally_fake_mode",
            "game_format": "bogus_format",
            "excluded_archetypes": ["not_an_arch", "siege"],
            "num_decks": 99,
            "top_k": "bad",
        },
        ScoringMode.GENERAL,
        GameFormat.LADDER,
    )
    assert res is not None
    assert summary["game_format"] == "ladder"

    # Gemini empty-text fallback must preserve loss_diagnosis text in reply.
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    gemini_payload: dict[str, Any] = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"functionCall": {"name": "diagnose_losses", "args": {}}},
                    ]
                }
            }
        ]
    }
    with (
        respx.mock(assert_all_called=False) as mock_router,
        httpx.Client() as client,
    ):
        mock_router.post(
            "https://generativelanguage.googleapis.com/v1beta/models/"
            "gemini-2.5-flash:generateContent"
        ).mock(return_value=httpx.Response(200, json=gemini_payload))
        resp = DeckCoachAgent(tools, http_client=client).chat("why am I losing lately?")
    assert resp.loss_diagnosis is not None
    assert "Loss Diagnosis" in resp.reply


def test_disambiguate_deck_names_removes_collisions() -> None:
    meta = load_meta_corpus(_META_PARQUET)
    # load_meta_corpus applies disambiguate_deck_names; verify zero duplicate names remain.
    names = [d.name for d in meta]
    assert len(names) == len(set(names))

    c1 = (26000021, 26000014, 27000000, 26000038, 26000030, 26000010, 28000000, 28000011)
    c2 = (26000021, 26000014, 27000006, 26000038, 26000030, 26000010, 28000000, 28000008)
    dup_decks = [
        MetaDeck(deck_id="a1", name="Same Name", card_ids=c1, wins=10, matches=20),
        MetaDeck(deck_id="a2", name="Same Name", card_ids=c2, wins=12, matches=22),
    ]
    renamed = disambiguate_deck_names(dup_decks)
    assert len({d.name for d in renamed}) == 2


def test_load_scorer_graceful_fallback_on_unpickle_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    bad_syn = tmp_path / "synergy_lgbm.joblib"
    bad_gate = tmp_path / "validity_gate.joblib"
    bad_syn.write_bytes(b"not-a-valid-pickle")
    bad_gate.write_bytes(b"not-a-valid-pickle")
    load_scorer.clear()
    monkeypatch.setattr(
        "app.components.data._discover_ml_artifact_pair",
        lambda: (bad_syn, bad_gate),
    )
    assert load_scorer() is None
    assert get_scorer_load_error() is not None
    load_scorer.clear()


def test_scout_single_deck_real_levels_fractional_target_no_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CR_OFFLINE_TEST", "1")
    monkeypatch.setenv("CR_API_TOKEN", "synthetic-token")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    catalog = CardCatalogResponse.model_validate(
        json.loads((_FIXTURES_DIR / "cards.json").read_text(encoding="utf-8"))
    )
    offsets = {"common": 0, "rare": 2, "epic": 5, "legendary": 8, "champion": 10}
    cards = [
        {
            "id": item.id,
            "name": item.name,
            "level": max(1, (14 if idx % 2 == 0 else 13) - offsets[item.rarity.value]),
            "maxLevel": item.max_level,
            "rarity": item.rarity.value,
            "elixirCost": item.elixir_cost,
            "evolutionLevel": 0,
            "maxEvolutionLevel": item.max_evolution_level,
        }
        for idx, item in enumerate(catalog.items[:16])
    ]
    player_payload = {
        "tag": "#FRAC1",
        "name": "FracPlayer",
        "expLevel": 42,
        "kingTowerLevel": None,  # produces fractional target_level from p75!
        "trophies": 6500,
        "bestTrophies": 6600,
        "wins": 200,
        "losses": 180,
        "battleCount": 380,
        "cards": cards,
        "supportCards": [
            {
                "id": 159000000,
                "name": "Tower Princess",
                "level": 13,
                "maxLevel": 16,
                "rarity": "common",
            }
        ],
    }
    at = AppTest.from_file(_APP_PATH, default_timeout=30)
    with respx.mock(assert_all_called=False) as mock_router:
        mock_router.get("https://proxy.royaleapi.dev/v1/players/%23FRAC1").mock(
            return_value=httpx.Response(200, json=player_payload)
        )
        mock_router.get("https://proxy.royaleapi.dev/v1/players/%23FRAC1/battlelog").mock(
            return_value=httpx.Response(200, json=[])
        )
        at.session_state["use_demo"] = False
        at.session_state["active_tag"] = "#FRAC1"
        at.session_state["active_view"] = "Coach & Scout"
        at.session_state["coach_subview"] = "Opponent Scout"
        at.session_state["scout_target_mode"] = "single_deck"
        at.session_state["scout_level_rules"] = "real"
        at.session_state["scout_single_cards"] = [
            "Hog Rider",
            "Musketeer",
            "Cannon",
            "Ice Golem",
            "Ice Spirit",
            "Skeletons",
            "Fireball",
            "The Log",
        ]
        at.run()
    assert not at.exception


def test_synthesize_custom_decks_uses_player_maxed_cards_fairly() -> None:
    meta = load_meta_corpus(_META_PARQUET)
    scorer = load_scorer()
    maxed = {
        26000021,  # Hog Rider
        26000055,  # Mega Knight
        26000017,  # Wizard
        26000011,  # Valkyrie
        28000008,  # Zap
        28000001,  # Arrows
        26000049,  # Bats
        26000018,  # Mini P.E.K.K.A
    }
    player = _make_custom_player(maxed, base_level=11, maxed_level=16, king_level=16)
    ps = profile_playstyle(player, [])

    meta_res = optimize_deck_sets(
        meta,
        player,
        ps,
        config=OptimizerConfig(
            game_format=GameFormat.LADDER,
            mode=ScoringMode.LADDER_PUSH,
            top_k=1,
        ),
        synergy_scorer=scorer,
    )
    meta_best = meta_res.solutions[0].decks[0]
    meta_overlap = len(set(meta_best.card_ids) & maxed)

    custom = synthesize_custom_decks(
        meta,
        player,
        ps,
        synergy_scorer=scorer,
        target_level=16.0,
        max_swaps=3,
        max_custom_decks=28,
    )
    assert custom
    assert all(d.is_synthesized for d in custom)
    assert all(len(set(d.card_ids)) == 8 for d in custom)

    combined_res = optimize_deck_sets(
        [*meta, *custom],
        player,
        ps,
        config=OptimizerConfig(
            game_format=GameFormat.LADDER,
            mode=ScoringMode.LADDER_PUSH,
            top_k=3,
        ),
        synergy_scorer=scorer,
    )
    best = combined_res.solutions[0].decks[0]
    assert best.is_synthesized is True
    assert best.source_label == "custom"
    assert len(set(best.card_ids) & maxed) > meta_overlap
    assert best.total_score > meta_best.total_score

    # Verify evaluate_corpus assigns fair meta_score using Model A (not stuck at 0.0).
    scored, _ = evaluate_corpus([*meta, *custom], player, ps, synergy_scorer=scorer)
    synth_breakdowns = [b for b in scored if b.is_synthesized]
    assert synth_breakdowns
    assert any(b.meta_score > 0.1 for b in synth_breakdowns)

    # Verify bans and must-include constraints are strictly honored.
    constrained = synthesize_custom_decks(
        meta,
        player,
        ps,
        synergy_scorer=scorer,
        must_include_cards=frozenset({26000021}),
        excluded_cards=frozenset({26000055}),
        max_custom_decks=10,
    )
    for d in constrained:
        assert 26000021 in d.card_ids
        assert 26000055 not in d.card_ids


def test_upgrade_advisor_multi_mode_personalization_and_slot_gating() -> None:
    meta = load_meta_corpus(_META_PARQUET)
    hog_deck = {26000021, 26000014, 27000000, 26000038, 26000030, 26000010, 28000000, 28000011}
    golem_deck = {26000009, 26000048, 26000015, 26000035, 28000012, 28000015, 28000007, 26000039}
    player_hog = _make_custom_player(hog_deck, base_level=12, maxed_level=14, king_level=16)
    player_golem = _make_custom_player(golem_deck, base_level=12, maxed_level=14, king_level=16)

    ps_hog = profile_playstyle(player_hog, []).model_copy(
        update={
            "is_neutral_fallback": False,
            "comfort_card_ids": frozenset({26000021, 26000014, 27000000}),
        }
    )
    ps_golem = profile_playstyle(player_golem, []).model_copy(
        update={
            "is_neutral_fallback": False,
            "comfort_card_ids": frozenset({26000009, 26000048, 26000015}),
        }
    )

    hog_focus = [
        MetaDeck(
            deck_id="my_hog",
            name="My Hog",
            card_ids=tuple(sorted(hog_deck)),
            wins=0,
            matches=0,
        )
    ]
    golem_focus = [
        MetaDeck(
            deck_id="my_golem",
            name="My Golem",
            card_ids=tuple(sorted(golem_deck)),
            wins=0,
            matches=0,
        )
    ]
    rm_hog = compute_upgrade_roadmap(meta, player_hog, ps_hog, top_n=6, focus_decks=hog_focus)
    rm_golem = compute_upgrade_roadmap(
        meta, player_golem, ps_golem, top_n=6, focus_decks=golem_focus
    )
    assert rm_hog.active_deck_upgrades
    assert rm_golem.active_deck_upgrades
    hog_act_ids = {u.card_id for u in rm_hog.active_deck_upgrades}
    golem_act_ids = {u.card_id for u in rm_golem.active_deck_upgrades}
    assert hog_act_ids != golem_act_ids
    assert hog_act_ids <= hog_deck
    assert golem_act_ids <= golem_deck

    # Best Value ranks strictly by marginal ROI/gold (+1 step), not all-zero.
    assert rm_hog.best_value_upgrades
    assert all(u.roi_per_100k_gold > 0.0 for u in rm_hog.best_value_upgrades)

    # Playstyle recommendations differentiate between Hog comfort vs Golem comfort players.
    assert {u.card_id for u in rm_hog.playstyle_upgrades[:3]} != {
        u.card_id for u in rm_golem.playstyle_upgrades[:3]
    }

    # Redundancy flag fires when player owns 2+ maxed small spells (Log, Arrows, Zap).
    red_player = _make_custom_player({28000011, 28000001, 28000008}, base_level=12, maxed_level=16)
    rm_red = compute_upgrade_roadmap(meta, red_player, profile_playstyle(red_player, []), top_n=10)
    assert any(
        u.redundancy_note is not None
        for picks in rm_red.by_rarity.values()
        for u in picks
    )

    # Arena 1 player (trophies=200 -> 0 Evo/Hero slots) gets empty Evo/Hero unlock lists.
    low_arena = _make_custom_player(
        set(), base_level=12, maxed_level=12, king_level=15, trophies=200
    )
    rm_low = compute_upgrade_roadmap(meta, low_arena, profile_playstyle(low_arena, []), top_n=5)
    assert rm_low.evo_unlocks == []
    assert rm_low.hero_unlocks == []


def test_refresh_metadata_includes_sklearn_and_model_b_gate() -> None:
    import sys

    sys.path.insert(0, str(_REPO_ROOT / "scripts"))
    import refresh_artifacts as ra

    df = pd.DataFrame([{"pool": "equal_level"}, {"pool": "unequal_level"}])
    report = {
        "model_a_equal_val": {"n": 500.0, "auroc": 0.65, "ece": 0.015},
        "model_b_unequal_val": {"n": 500.0, "auroc": 0.50, "ece": 0.09},
        "anti_bullshit": {"auroc": 1.0},
    }
    meta = ra.build_artifact_metadata(df, 200, report, refreshed_at_utc="2026-12-31T00:00:00Z")
    assert "sklearn_version" in meta
    assert meta["model_b_auroc"] == 0.5
    assert meta["model_b_ece"] == 0.09

    failures = ra.evaluate_quality_gates(200, report)
    assert any("model_b.auroc" in f for f in failures)
    assert any("model_b.ece" in f for f in failures)

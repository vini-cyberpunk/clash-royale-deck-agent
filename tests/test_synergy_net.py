"""Offline mathematical invariance and smoke tests for PyTorch DeckSynergyNet."""

from __future__ import annotations

import importlib.util
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from cr_agent.domain import classify_deck_archetype  # noqa: E402
from cr_agent.ml.synergy_net import (  # noqa: E402
    DeckSynergyNet,
    DeckSynergyNetConfig,
    SynergyNetBundle,
    TorchSynergyScorer,
    build_default_vocabs,
    sample_corrupted_decks,
)
from cr_agent.models import PlayerProfile  # noqa: E402
from cr_agent.optimizer import load_seed_meta_decks  # noqa: E402
from cr_agent.profiler import profile_playstyle  # noqa: E402
from cr_agent.scoring import ScoringMode, evaluate_deck  # noqa: E402

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _make_model() -> tuple[DeckSynergyNet, dict[int, int], dict[int, int]]:
    torch.manual_seed(0)
    card_to_idx, tower_to_idx = build_default_vocabs()
    config = DeckSynergyNetConfig(
        num_cards=len(card_to_idx) + 1,
        num_towers=len(tower_to_idx) + 1,
    )
    model = DeckSynergyNet(config)
    model.eval()
    return model, card_to_idx, tower_to_idx


def _make_synthetic_matches(n_equal: int = 40, n_unequal: int = 16) -> pd.DataFrame:
    rng = random.Random(11)
    decks = load_seed_meta_decks()
    rows: list[dict[str, Any]] = []
    base_ts = 1_766_000_000
    for i in range(n_equal):
        d_a, d_b = rng.sample(decks, 2)
        rows.append(
            {
                "match_id": f"eq_{i}",
                "battle_time_sec": base_ts + i * 60,
                "pool": "equal_level",
                "tag_a": "#A",
                "tag_b": "#B",
                "deck_a": sorted(d_a.card_ids),
                "deck_b": sorted(d_b.card_ids),
                "evo_a": sorted(d_a.required_evo_card_ids),
                "evo_b": sorted(d_b.required_evo_card_ids),
                "hero_a": sorted(d_a.required_hero_card_ids),
                "hero_b": sorted(d_b.required_hero_card_ids),
                "levels_a": [16] * 8,
                "levels_b": [16] * 8,
                "tower_a": d_a.tower_troop_id,
                "tower_b": d_b.tower_troop_id,
                "tower_level_a": 16,
                "tower_level_b": 16,
                "winner": rng.randint(0, 1),
                "archetype_a": classify_deck_archetype(d_a.card_ids).value,
                "archetype_b": classify_deck_archetype(d_b.card_ids).value,
            }
        )
    for i in range(n_unequal):
        d_a, d_b = rng.sample(decks, 2)
        rows.append(
            {
                "match_id": f"un_{i}",
                "battle_time_sec": base_ts + (n_equal + i) * 60,
                "pool": "unequal_level",
                "tag_a": "#A",
                "tag_b": "#B",
                "deck_a": sorted(d_a.card_ids),
                "deck_b": sorted(d_b.card_ids),
                "evo_a": sorted(d_a.required_evo_card_ids),
                "evo_b": sorted(d_b.required_evo_card_ids),
                "hero_a": sorted(d_a.required_hero_card_ids),
                "hero_b": sorted(d_b.required_hero_card_ids),
                "levels_a": [16] * 8,
                "levels_b": [14] * 8,
                "tower_a": d_a.tower_troop_id,
                "tower_b": d_b.tower_troop_id,
                "tower_level_a": 16,
                "tower_level_b": 14,
                "winner": 1 if i % 4 != 0 else 0,
                "archetype_a": classify_deck_archetype(d_a.card_ids).value,
                "archetype_b": classify_deck_archetype(d_b.card_ids).value,
            }
        )
    return pd.DataFrame(rows)


def test_permutation_invariance_and_zero_init_deltas() -> None:
    model, _, _ = _make_model()
    cards = torch.tensor([[1, 5, 12, 23, 44, 67, 89, 102]], dtype=torch.long)
    evos = torch.tensor([[1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    heroes = torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    tower = torch.tensor([1], dtype=torch.long)

    perm = [5, 0, 7, 2, 4, 1, 6, 3]
    with torch.no_grad():
        emb_orig = model.encode_deck(cards, evos, heroes, tower)
        emb_perm = model.encode_deck(cards[:, perm], evos[:, perm], heroes[:, perm], tower)
        emb_no_delta = model.encode_deck(
            cards,
            torch.zeros_like(evos),
            torch.zeros_like(heroes),
            tower,
        )

    assert torch.max(torch.abs(emb_orig - emb_perm)).item() < 1e-5
    # Freshly initialized Evo/Hero delta embeddings and BT biases are identically zero.
    assert torch.max(torch.abs(emb_orig - emb_no_delta)).item() < 1e-6
    assert torch.all(model.evo_bias.weight == 0.0)
    assert torch.all(model.hero_bias.weight == 0.0)
    with torch.no_grad():
        model.card_bias.weight.uniform_(-0.2, 0.2)
        model.evo_bias.weight.uniform_(-0.1, 0.1)
        b_orig = model.linear_strength_bias(cards, evos, heroes, tower)
        b_perm = model.linear_strength_bias(cards[:, perm], evos[:, perm], heroes[:, perm], tower)
    assert torch.max(torch.abs(b_orig - b_perm)).item() < 1e-5


def test_exact_antisymmetry_and_mirror_match_identity() -> None:
    model, _, _ = _make_model()
    # Non-trivial temperature and non-zero BT biases to confirm invariants hold generally.
    with torch.no_grad():
        model.log_temp.fill_(0.4)
        model.card_bias.weight.uniform_(-0.2, 0.2)
        model.evo_bias.weight.uniform_(-0.1, 0.1)
        model.tower_bias.weight.uniform_(-0.1, 0.1)

    cards_a = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
    cards_b = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]], dtype=torch.long)
    evos_a = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    evos_b = torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    heroes = torch.zeros_like(evos_a)
    tower_a = torch.tensor([1], dtype=torch.long)
    tower_b = torch.tensor([2], dtype=torch.long)

    with torch.no_grad():
        for use_temp in (False, True):
            logit_ab = model(
                cards_a,
                evos_a,
                heroes,
                tower_a,
                cards_b,
                evos_b,
                heroes,
                tower_b,
                apply_temperature=use_temp,
            )
            logit_ba = model(
                cards_b,
                evos_b,
                heroes,
                tower_b,
                cards_a,
                evos_a,
                heroes,
                tower_a,
                apply_temperature=use_temp,
            )
            logit_aa = model(
                cards_a,
                evos_a,
                heroes,
                tower_a,
                cards_a,
                evos_a,
                heroes,
                tower_a,
                apply_temperature=use_temp,
            )
            assert torch.abs(logit_ab + logit_ba).item() < 1e-5
            assert abs(torch.sigmoid(logit_aa).item() - 0.5) < 1e-5


def test_sample_corrupted_decks_preserves_shapes_and_uniqueness() -> None:
    _, card_to_idx, _ = _make_model()
    real_cards = torch.stack([torch.arange(1, 9, dtype=torch.long)] * 64)
    real_evos = torch.zeros((64, 8), dtype=torch.float32)
    real_heroes = torch.zeros((64, 8), dtype=torch.float32)
    real_towers = torch.ones(64, dtype=torch.long)

    neg_c, neg_e, neg_h, neg_t = sample_corrupted_decks(
        real_cards,
        real_evos,
        real_heroes,
        real_towers,
        card_to_idx,
        random.Random(99),
    )
    assert neg_c.shape == (64, 8)
    assert neg_e.shape == (64, 8)
    assert neg_h.shape == (64, 8)
    assert neg_t.shape == (64,)
    for row in neg_c.tolist():
        assert len(set(row)) == 8


def test_two_epoch_training_checkpoint_and_evaluator_plugin(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "train_synergy_net_test_mod", _SCRIPTS_DIR / "train_synergy_net.py"
    )
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_synergy_net_test_mod"] = mod
    spec.loader.exec_module(mod)

    matches = _make_synthetic_matches(n_equal=40, n_unequal=16)
    seed_decks = load_seed_meta_decks()
    models_dir = tmp_path / "models"

    bundle, report = mod.train_synergy_net(
        matches,
        seed_decks,
        models_dir=models_dir,
        epochs=2,
        batch_size=16,
        device_name="cpu",
    )
    ckpt_path = models_dir / "synergy_net.pt"
    assert ckpt_path.exists()
    assert (models_dir / "synergy_net_error_analysis.json").exists()
    assert report["anti_bullshit"]["n_broken"] == 50

    reloaded = SynergyNetBundle.load_checkpoint(ckpt_path)
    sample_scores_orig = bundle.score_decks(seed_decks[:5])
    sample_scores_load = reloaded.score_decks(seed_decks[:5])
    assert np.allclose(sample_scores_orig, sample_scores_load, atol=1e-5)

    scorer = TorchSynergyScorer.from_checkpoint(ckpt_path, meta_decks=seed_decks)
    t0 = time.perf_counter()
    scorer.warm_cache(seed_decks)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 500.0  # Generous CI bound; typical CPU run is a few ms.

    common_deck = seed_decks[0].model_copy(
        update={
            "card_ids": tuple(range(26000000, 26000008)),
            "required_evo_card_ids": (),
            "required_hero_card_ids": (),
        }
    )
    player = PlayerProfile.model_validate(
        {
            "tag": "#2PP",
            "name": "NetTester",
            "expLevel": 60,
            "kingTowerLevel": 16,
            "trophies": 9000,
            "bestTrophies": 9000,
            "wins": 100,
            "losses": 100,
            "battleCount": 200,
            "cards": [
                {
                    "id": cid,
                    "name": f"C{cid}",
                    "level": 16,
                    "maxLevel": 16,
                    "rarity": "common",
                }
                for cid in common_deck.card_ids
            ],
            "supportCards": [
                {
                    "id": common_deck.tower_troop_id,
                    "name": "Tower Princess",
                    "level": 16,
                    "maxLevel": 16,
                    "rarity": "common",
                }
            ],
        }
    )
    breakdown = evaluate_deck(
        common_deck,
        player,
        profile_playstyle(player, []),
        meta_percentile=0.5,
        mode=ScoringMode.GENERAL,
        synergy_scorer=scorer,
    )
    assert 0.0 <= breakdown.synergy_score <= 1.0
    assert breakdown.synergy_report is not None
    raw_s = scorer.score(common_deck)
    severe_penalty = 0.0
    for msg in breakdown.synergy_report.anti_synergies:
        if msg.startswith(("Deck lacks a win condition", "Deck has no spells")):
            severe_penalty += 0.20
        elif msg.startswith(
            (
                "Deck lacks a tank killer, reset, or defensive building",
                "Heavy deck lacks reset or defensive building",
                "Heavy elixir curve",
                "High starting-hand brick risk",
            )
        ):
            severe_penalty += 0.08
    expected_s = (
        raw_s
        if raw_s < 0.05
        else max(
            0.0,
            min(
                1.0,
                0.75 * raw_s
                + 0.25 * breakdown.synergy_report.domain_synergy_score
                - severe_penalty,
            ),
        )
    )
    assert breakdown.synergy_score == pytest.approx(expected_s, abs=1e-4)

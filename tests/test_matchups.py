"""Offline unit tests for live meta matchup and lineup hard-counter analysis."""

from __future__ import annotations

import random
import time

import numpy as np
import pandas as pd
import pytest

from cr_agent.domain import DeckArchetype
from cr_agent.ml import (
    ArchetypeMatchup,
    DeckValidityGate,
    HybridSynergyScorer,
    MatchupReport,
    SynergyLightGBMModel,
    analyze_lineup_coverage,
    compute_archetype_matchups,
)
from cr_agent.optimizer import load_seed_meta_decks


class _DeterministicMatchupModel:
    def __init__(self, scores_by_opp_card: dict[int, float]) -> None:
        self.seen_deck_keys: set[tuple[int, ...]] = set()
        self._scores = scores_by_opp_card

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray[object, np.dtype[np.float64]]:
        out = []
        for opp_cards in df["deck_b"].tolist():
            opp_set = {int(c) for c in opp_cards}
            prob = 0.50
            for cid, target in self._scores.items():
                if cid in opp_set:
                    prob = target
                    break
            out.append(prob)
        return np.asarray(out, dtype=np.float64)


def test_compute_archetype_matchups_and_lineup_coverage() -> None:
    seed_decks = load_seed_meta_decks()
    target_deck = seed_decks[0]
    mock_model = _DeterministicMatchupModel(
        {
            26000009: 0.68,  # Golem -> great matchup
            27000008: 0.64,  # X-Bow -> great matchup
            26000029: 0.38,  # Lava Hound -> hard counter
            28000010: 0.41,  # Graveyard -> hard counter
        }
    )
    report = compute_archetype_matchups(target_deck, seed_decks, mock_model)
    assert report.deck_id == target_deck.deck_id
    assert len(report.archetype_matchups) == len(DeckArchetype)
    assert len(report.best_matchups) == 2
    assert len(report.hardest_counters) == 2
    assert report.best_matchups[0].win_probability >= report.best_matchups[1].win_probability
    assert report.hardest_counters[0].win_probability <= report.hardest_counters[1].win_probability
    assert report.best_matchups[0].win_probability >= 0.58
    assert report.hardest_counters[0].win_probability <= 0.45
    for m in report.archetype_matchups:
        assert m.sample_decks == m.sample_count
        assert m.sample_decks >= 1

    # Single-deck lineup never emits a lineup warning.
    assert analyze_lineup_coverage([report]) == []

    # 2-deck lineup where BOTH decks lose (< 0.47) to siege, but split bait.
    r1 = MatchupReport(
        deck_id="d1",
        archetype_matchups=(
            ArchetypeMatchup(
                archetype=DeckArchetype.SIEGE,
                win_probability=0.40,
                sample_count=2,
                representative_deck_name="X-Bow",
            ),
            ArchetypeMatchup(
                archetype=DeckArchetype.BAIT,
                win_probability=0.42,
                sample_count=2,
                representative_deck_name="Log Bait",
            ),
        ),
    )
    r2 = MatchupReport(
        deck_id="d2",
        archetype_matchups=(
            ArchetypeMatchup(
                archetype=DeckArchetype.SIEGE,
                win_probability=0.45,
                sample_count=2,
                representative_deck_name="X-Bow",
            ),
            ArchetypeMatchup(
                archetype=DeckArchetype.BAIT,
                win_probability=0.58,
                sample_count=2,
                representative_deck_name="Log Bait",
            ),
        ),
    )
    warnings = analyze_lineup_coverage([r1, r2], counter_threshold=0.47)
    assert len(warnings) == 1
    assert "siege" in warnings[0]
    assert "45.0%" in warnings[0]


def test_compute_archetype_matchups_with_hybrid_scorer_is_fast() -> None:
    seed_decks = load_seed_meta_decks()
    rng = random.Random(11)
    rows = []
    for idx in range(50):
        d_a, d_b = rng.sample(seed_decks, 2)
        rows.append(
            {
                "match_id": f"m_{idx}",
                "battle_time_sec": 1_766_000_000 + idx * 60,
                "pool": "equal_level",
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
            }
        )
    df = pd.DataFrame(rows)
    model_a = SynergyLightGBMModel(lgbm_params={"n_estimators": 10, "num_leaves": 7})
    train_df, _ = model_a.fit(df, val_fraction=0.2)
    gate = DeckValidityGate().fit(train_df)
    hybrid = HybridSynergyScorer(model_a, gate)

    t0 = time.perf_counter()
    report = compute_archetype_matchups(seed_decks[0], seed_decks, hybrid)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert len(report.archetype_matchups) == len(DeckArchetype)
    for m in report.archetype_matchups:
        assert 0.0 <= m.win_probability <= 1.0
    assert report.best_matchups[0].win_probability == pytest.approx(
        max(m.win_probability for m in report.archetype_matchups)
    )


def test_rerank_lineups_by_coverage_prefers_blind_spot_free_close_lineup() -> None:
    from types import SimpleNamespace
    from typing import Any

    from pydantic import BaseModel, ConfigDict

    from cr_agent.ml.matchups import ArchetypeMatchup, rerank_lineups_by_coverage

    class _FakeSol(BaseModel):
        model_config = ConfigDict(frozen=True)
        rank: int
        set_score: Any

    s1 = _FakeSol(rank=1, set_score=SimpleNamespace(total_score=72.27))
    s2 = _FakeSol(rank=2, set_score=SimpleNamespace(total_score=71.68))
    s3 = _FakeSol(rank=3, set_score=SimpleNamespace(total_score=69.00))

    weak_cycle = MatchupReport(
        deck_id="d_weak",
        archetype_matchups=(
            ArchetypeMatchup(
                archetype=DeckArchetype.CYCLE,
                win_probability=0.44,
                sample_count=3,
                representative_deck_name="Hog",
            ),
        ),
    )
    strong_cycle = MatchupReport(
        deck_id="d_ok",
        archetype_matchups=(
            ArchetypeMatchup(
                archetype=DeckArchetype.CYCLE,
                win_probability=0.52,
                sample_count=3,
                representative_deck_name="Hog",
            ),
        ),
    )

    reranked = rerank_lineups_by_coverage(
        [s1, s2, s3],
        {
            1: [weak_cycle, weak_cycle],
            2: [strong_cycle, weak_cycle],
            3: [strong_cycle, strong_cycle],
        },
    )
    assert [s.set_score.total_score for s in reranked] == [71.68, 72.27, 69.00]
    assert [s.rank for s in reranked] == [1, 2, 3]


def test_select_representatives_prefers_high_volume_meta_staples() -> None:
    from cr_agent.ml.matchups import _select_representatives_by_archetype

    seed = load_seed_meta_decks()[0]
    fluke = seed.model_copy(
        update={
            "deck_id": "fluke",
            "name": "Fluke 15g",
            "archetype": DeckArchetype.HYBRID,
            "wins": 15,
            "matches": 15,
        }
    )
    staple = seed.model_copy(
        update={
            "deck_id": "staple",
            "name": "Staple 2000g",
            "archetype": DeckArchetype.HYBRID,
            "wins": 1060,
            "matches": 2000,
        }
    )
    reps = _select_representatives_by_archetype([fluke, staple], max_per_archetype=1)
    assert reps[DeckArchetype.HYBRID][0].deck_id == "staple"

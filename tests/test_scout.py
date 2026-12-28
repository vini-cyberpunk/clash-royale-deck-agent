"""Offline unit tests for Opponent Scout & Counter-Builder Mode (Phase 7B)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from cr_agent.models import BattleLogEntry, PlayerProfile
from cr_agent.optimizer import (
    OpponentDossier,
    load_seed_meta_decks,
    order_deck_slots,
    scout_opponent,
    solve_counter_lineup,
)
from cr_agent.scoring import ScoringMode


class _MockMatchupModel:
    """Deterministic matchup model assigning fixed win probabilities per deck_a signature."""

    def __init__(self, target_win_probs: dict[tuple[int, ...], float]) -> None:
        self._targets = target_win_probs
        self.call_count = 0

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray[object, np.dtype[np.float64]]:
        self.call_count += 1
        out: list[float] = []
        for cards_a in df["deck_a"].tolist():
            key = tuple(sorted(int(c) for c in cards_a))
            out.append(self._targets.get(key, 0.50))
        return np.asarray(out, dtype=np.float64)


def _card_payload(cid: int, *, evo: bool = False, hero: bool = False) -> dict[str, Any]:
    return {
        "id": cid,
        "name": f"Card{cid}",
        "level": 16,
        "maxLevel": 16,
        "rarity": "common",
        "evolutionLevel": (1 if evo else 0) | (2 if hero else 0),
    }


def _tower_payload(tid: int = 159000000) -> dict[str, Any]:
    return {
        "id": tid,
        "name": "Tower Princess",
        "level": 16,
        "maxLevel": 16,
        "rarity": "common",
    }


def _make_max_profile(card_ids: set[int], *, tag: str = "#ME", name: str = "Hero") -> PlayerProfile:
    cards = [_card_payload(cid, evo=True, hero=True) for cid in sorted(card_ids)]
    return PlayerProfile.model_validate(
        {
            "tag": tag,
            "name": name,
            "expLevel": 60,
            "kingTowerLevel": 16,
            "trophies": 12000,
            "bestTrophies": 12000,
            "wins": 1000,
            "losses": 800,
            "battleCount": 1800,
            "cards": cards,
            "supportCards": [_tower_payload()],
        }
    )


def _make_battle_entry(
    *,
    battle_time: str,
    battle_type: str,
    deck_selection: str,
    opp_tag: str,
    opp_cards: tuple[int, ...],
    foe_cards: tuple[int, ...],
    opp_crowns: int = 2,
    foe_crowns: int = 1,
    tower_id: int = 159000000,
    game_mode_name: str = "Ladder",
) -> BattleLogEntry:
    return BattleLogEntry.model_validate(
        {
            "type": battle_type,
            "battleTime": battle_time,
            "deckSelection": deck_selection,
            "gameMode": {"id": 72000006, "name": game_mode_name},
            "team": [
                {
                    "tag": opp_tag,
                    "name": "Rival",
                    "crowns": opp_crowns,
                    "cards": [_card_payload(cid) for cid in opp_cards],
                    "supportCards": [_tower_payload(tower_id)],
                }
            ],
            "opponent": [
                {
                    "tag": "#FOE",
                    "name": "Foe",
                    "crowns": foe_crowns,
                    "cards": [_card_payload(cid) for cid in foe_cards],
                    "supportCards": [_tower_payload()],
                }
            ],
        }
    )


def test_scout_opponent_filters_standard_1v1_and_deduplicates() -> None:
    seed_decks = load_seed_meta_decks()
    d0, d1, d2 = seed_decks[0], seed_decks[1], seed_decks[2]
    opp_profile = _make_max_profile(
        set(d0.card_ids) | set(d1.card_ids),
        tag="#RIVAL1",
        name="Rival",
    )

    logs = [
        # Recent standard 1v1 win with d0 (played twice -> highest weight).
        _make_battle_entry(
            battle_time="20261225T120000.000Z",
            battle_type="pathOfLegend",
            deck_selection="collection",
            opp_tag="#RIVAL1",
            opp_cards=d0.card_ids,
            foe_cards=d2.card_ids,
            opp_crowns=2,
            foe_crowns=1,
            tower_id=159000001,
        ),
        _make_battle_entry(
            battle_time="20261225T115000.000Z",
            battle_type="pathOfLegend",
            deck_selection="collection",
            opp_tag="#RIVAL1",
            opp_cards=d0.card_ids,
            foe_cards=d2.card_ids,
            opp_crowns=0,
            foe_crowns=1,
            tower_id=159000001,
        ),
        # Older standard 1v1 with d1.
        _make_battle_entry(
            battle_time="20261225T110000.000Z",
            battle_type="PvP",
            deck_selection="collection",
            opp_tag="#RIVAL1",
            opp_cards=d1.card_ids,
            foe_cards=d2.card_ids,
            opp_crowns=3,
            foe_crowns=0,
        ),
        # Gimmick/event match with d2 MUST be excluded.
        _make_battle_entry(
            battle_time="20261225T123000.000Z",
            battle_type="trail",
            deck_selection="eventDeck",
            opp_tag="#RIVAL1",
            opp_cards=d2.card_ids,
            foe_cards=d0.card_ids,
            game_mode_name="Crazy_Arena_Legendary",
        ),
    ]

    dossier = scout_opponent(opp_profile, logs, max_decks=4)
    assert isinstance(dossier, OpponentDossier)
    assert dossier.tag == "#RIVAL1"
    assert len(dossier.top_decks) == 2
    assert dossier.top_decks[0].card_ids == tuple(sorted(d0.card_ids))
    assert dossier.top_decks[0].games_seen == 2
    assert dossier.top_decks[0].wins == 1
    assert dossier.top_decks[0].weight > dossier.top_decks[1].weight
    assert sum(d.weight for d in dossier.top_decks) == pytest.approx(1.0, abs=1e-4)
    assert dossier.preferred_tower_troop_id == 159000001
    assert len(dossier.signature_cards) == 6


def test_scout_opponent_falls_back_to_current_deck_when_logs_empty_or_gimmick() -> None:
    seed_decks = load_seed_meta_decks()
    d0, d1 = seed_decks[0], seed_decks[1]
    opp_profile = PlayerProfile.model_validate(
        {
            "tag": "#FALLBACK",
            "name": "GimmickOnly",
            "expLevel": 55,
            "kingTowerLevel": 15,
            "trophies": 9000,
            "bestTrophies": 9200,
            "wins": 400,
            "losses": 300,
            "battleCount": 700,
            "currentDeck": [_card_payload(cid) for cid in d0.card_ids],
            "currentDeckSupportCards": [_tower_payload(159000002)],
            "supportCards": [_tower_payload(159000000)],
        }
    )
    gimmick_logs = [
        _make_battle_entry(
            battle_time="20261225T120000.000Z",
            battle_type="boatBattle",
            deck_selection="collection",
            opp_tag="#FALLBACK",
            opp_cards=d1.card_ids,
            foe_cards=d0.card_ids,
            game_mode_name="ClanWar_BoatBattle",
        )
    ]

    empty_dossier = scout_opponent(opp_profile, [])
    gimmick_dossier = scout_opponent(opp_profile, gimmick_logs)
    for dossier in (empty_dossier, gimmick_dossier):
        assert len(dossier.top_decks) == 1
        assert dossier.top_decks[0].card_ids == tuple(sorted(d0.card_ids))
        assert dossier.top_decks[0].tower_troop_id == 159000002
        assert dossier.top_decks[0].games_seen == 1
        assert dossier.top_decks[0].weight == pytest.approx(1.0)


def test_solve_counter_lineup_snipe_prefers_higher_matchup_prob() -> None:
    seed_decks = load_seed_meta_decks()
    # Two identical decks in stats/win-rate so Q(d | player) is equal for both.
    base_a, base_b, opp_d = seed_decks[0], seed_decks[1], seed_decks[2]
    deck_a = base_a.model_copy(update={"deck_id": "cand_a", "wins": 50, "matches": 100})
    deck_b = base_b.model_copy(update={"deck_id": "cand_b", "wins": 50, "matches": 100})

    all_cards = set(deck_a.card_ids) | set(deck_b.card_ids) | set(opp_d.card_ids)
    player = _make_max_profile(all_cards)
    opp_profile = _make_max_profile(set(opp_d.card_ids), tag="#TARGET", name="Target")
    opp_logs = [
        _make_battle_entry(
            battle_time="20261225T120000.000Z",
            battle_type="pathOfLegend",
            deck_selection="collection",
            opp_tag="#TARGET",
            opp_cards=opp_d.card_ids,
            foe_cards=deck_a.card_ids,
        )
    ]
    dossier = scout_opponent(opp_profile, opp_logs)

    mock_model = _MockMatchupModel(
        {
            tuple(sorted(deck_a.card_ids)): 0.35,
            tuple(sorted(deck_b.card_ids)): 0.72,
        }
    )
    res = solve_counter_lineup(
        player,
        None,
        [deck_a, deck_b],
        dossier,
        num_decks=1,
        mode=ScoringMode.HIGH_LADDER,
        matchup_model=mock_model,
    )
    assert mock_model.call_count == 1  # single batched predict_proba call
    assert res.status == "OPTIMAL"
    assert len(res.decks) == 1
    assert res.decks[0].breakdown.deck_id == "cand_b"
    assert res.decks[0].counter_win_prob == pytest.approx(0.72)
    assert res.overall_counter_win_prob == pytest.approx(0.72)
    assert res.worst_case_win_prob == pytest.approx(0.72)
    assert res.unique_cards == 8
    assert res.decks[0].copy_url.startswith(
        "https://link.clashroyale.com/en?clashroyale://copyDeck?deck="
    )


def test_solve_counter_lineup_duel_32_disjoint_and_heuristic_fallback() -> None:
    seed_decks = load_seed_meta_decks()
    all_cards = {cid for d in seed_decks for cid in d.card_ids}
    player = _make_max_profile(all_cards)
    opp_d = seed_decks[0]
    opp_profile = _make_max_profile(set(opp_d.card_ids), tag="#DUELOPP", name="DuelOpp")
    opp_logs = [
        _make_battle_entry(
            battle_time="20261225T120000.000Z",
            battle_type="riverRaceDuel",
            deck_selection="collection",
            opp_tag="#DUELOPP",
            opp_cards=opp_d.card_ids,
            foe_cards=seed_decks[1].card_ids,
        )
    ]
    dossier = scout_opponent(opp_profile, opp_logs)

    # Test heuristic fallback (matchup_model=None) for 4-deck disjoint duel counter.
    res_heuristic = solve_counter_lineup(
        player,
        None,
        seed_decks,
        dossier,
        num_decks=4,
        mode=ScoringMode.HIGH_LADDER,
        matchup_model=None,
    )
    assert res_heuristic.status in {"OPTIMAL", "FEASIBLE"}
    assert len(res_heuristic.decks) == 4
    assert res_heuristic.unique_cards == 32
    assert 0.0 <= res_heuristic.worst_case_win_prob <= res_heuristic.overall_counter_win_prob <= 1.0

    # Verify exact Evo/Hero/Wild slot ordering inside each deck's copy_url.
    for c_deck in res_heuristic.decks:
        b = c_deck.breakdown
        expected_order = order_deck_slots(
            b.card_ids,
            active_evolutions=b.active_evolutions,
            active_heroes=b.active_heroes,
        )
        expected_param = ";".join(str(cid) for cid in expected_order)
        assert f"deck={expected_param}&" in c_deck.copy_url
        assert len(c_deck.per_opponent_deck_probs) == 1

    # Test mocked matchup_model for 4-deck disjoint duel counter too.
    mock_model = _MockMatchupModel({tuple(sorted(seed_decks[1].card_ids)): 0.66})
    res_ml = solve_counter_lineup(
        player,
        None,
        seed_decks,
        dossier,
        num_decks=4,
        mode=ScoringMode.HIGH_LADDER,
        matchup_model=mock_model,
    )
    assert mock_model.call_count == 1
    assert res_ml.status in {"OPTIMAL", "FEASIBLE"}
    assert len(res_ml.decks) == 4
    assert res_ml.unique_cards == 32


def test_solve_counter_lineup_uses_level_calibrator_when_provided() -> None:
    seed_decks = load_seed_meta_decks()
    opp_d = seed_decks[0]
    all_cards = {cid for d in seed_decks for cid in d.card_ids}
    low_player = _make_max_profile(all_cards)
    low_cards = [
        c.model_copy(update={"level": 12}) for c in low_player.cards
    ]
    low_player = low_player.model_copy(update={"cards": low_cards})
    opp_profile = _make_max_profile(set(opp_d.card_ids), tag="#LVLOPP", name="LvlOpp")
    opp_logs = [
        _make_battle_entry(
            battle_time="20261225T120000.000Z",
            battle_type="pathOfLegend",
            deck_selection="collection",
            opp_tag="#LVLOPP",
            opp_cards=opp_d.card_ids,
            foe_cards=seed_decks[1].card_ids,
        )
    ]
    dossier = scout_opponent(opp_profile, opp_logs)
    assert len(dossier.top_decks[0].card_levels) == 8
    assert dossier.top_decks[0].tower_level == 16

    class _LevelAwareCalibrator:
        def predict_proba(self, df: pd.DataFrame) -> np.ndarray[object, np.dtype[np.float64]]:
            probs = []
            for la, lb in zip(df["levels_a"].tolist(), df["levels_b"].tolist(), strict=True):
                diff = (sum(la) / len(la)) - (sum(lb) / len(lb))
                probs.append(float(max(0.05, min(0.95, 0.50 + 0.08 * diff))))
            return np.asarray(probs, dtype=np.float64)

    res_lvl = solve_counter_lineup(
        low_player,
        None,
        seed_decks,
        dossier,
        num_decks=1,
        mode=ScoringMode.HIGH_LADDER,
        level_calibrator=_LevelAwareCalibrator(),  # type: ignore[arg-type]
    )
    assert res_lvl.is_level_adjusted is True
    assert res_lvl.decks[0].counter_win_prob < 0.30

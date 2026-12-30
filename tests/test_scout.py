"""Offline unit tests for Opponent Scout & Counter-Builder Mode (Phase 7B)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from cr_agent.models import BattleLogEntry, PlayerProfile
from cr_agent.optimizer import (
    OpponentDossier,
    ScoutedDeck,
    build_single_deck_dossier,
    format_scouted_deck_label,
    load_seed_meta_decks,
    order_deck_slots,
    parse_deck_copy_url,
    scout_opponent,
    solve_counter_lineup,
)
from cr_agent.optimizer.solver import build_deck_copy_url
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

    # Friendly Lv11 cap MUST ignore level_calibrator AND card/tower levels completely.
    res_friendly_low = solve_counter_lineup(
        low_player,
        None,
        seed_decks,
        dossier,
        num_decks=1,
        mode=ScoringMode.GENERAL,
        level_calibrator=_LevelAwareCalibrator(),  # type: ignore[arg-type]
        friendly_level_cap=True,
    )
    max_player = _make_max_profile(all_cards)
    res_friendly_max = solve_counter_lineup(
        max_player,
        None,
        seed_decks,
        dossier,
        num_decks=1,
        mode=ScoringMode.GENERAL,
        level_calibrator=_LevelAwareCalibrator(),  # type: ignore[arg-type]
        friendly_level_cap=True,
    )
    assert res_friendly_low.friendly_level_cap is True
    assert res_friendly_low.is_level_adjusted is False
    assert res_friendly_low.decks[0].breakdown.deck_id == (
        res_friendly_max.decks[0].breakdown.deck_id
    )
    assert res_friendly_low.decks[0].breakdown.total_score == pytest.approx(
        res_friendly_max.decks[0].breakdown.total_score
    )
    assert res_friendly_low.decks[0].counter_win_prob == pytest.approx(
        res_friendly_max.decks[0].counter_win_prob
    )
    assert res_friendly_low.decks[0].counter_win_prob >= 0.50


def test_parse_deck_copy_url_and_build_single_deck_dossier() -> None:
    seed_decks = load_seed_meta_decks()
    d0 = seed_decks[0]
    url = build_deck_copy_url(d0.card_ids, 159000001)
    parsed_ids, parsed_tt = parse_deck_copy_url(url)
    assert set(parsed_ids) == set(d0.card_ids)
    assert len(parsed_ids) == 8
    assert parsed_tt == 159000001

    # Also accepts bare deck= query string and URL-encoded delimiters.
    bare = "deck=" + "%3B".join(str(cid) for cid in d0.card_ids)
    bare_ids, bare_tt = parse_deck_copy_url(bare)
    assert set(bare_ids) == set(d0.card_ids)
    assert bare_tt is None

    for bad in ("", "https://example.com", "deck=26000021;26000021", "deck=99999999"):
        with pytest.raises(ValueError, match=r".+"):
            parse_deck_copy_url(bad)

    dossier = build_single_deck_dossier(
        parsed_ids,
        tower_troop_id=159000001,
        active_evolutions=(parsed_ids[0],),
        name="Custom Target",
    )
    assert len(dossier.top_decks) == 1
    assert dossier.top_decks[0].tower_troop_id == 159000001
    assert dossier.top_decks[0].active_evolutions == (parsed_ids[0],)
    assert dossier.top_decks[0].weight == pytest.approx(1.0)
    assert len(dossier.top_decks[0].card_levels) == 8


def test_format_scouted_deck_label_disambiguates_same_archetype() -> None:
    from cr_agent.domain import DeckArchetype

    s1 = ScoutedDeck(
        card_ids=(26000000, 26000010, 26000014, 26000030, 26000038, 27000008, 28000000, 28000011),
        card_names=("Knight", "Skeletons", "Musketeer", "Ice Spirit", "Ice Golem", "X-Bow",
                    "Fireball", "The Log"),
        tower_troop_id=159000000,
        archetype=DeckArchetype.SIEGE,
        games_seen=2,
        wins=1,
        weight=0.5,
    )
    s2 = ScoutedDeck(
        card_ids=(26000000, 26000010, 26000032, 26000041, 26000049, 27000002, 28000003, 28000011),
        card_names=("Knight", "Skeletons", "Miner", "Goblin Gang", "Bats", "Mortar",
                    "Rocket", "The Log"),
        tower_troop_id=159000000,
        archetype=DeckArchetype.SIEGE,
        games_seen=2,
        wins=1,
        weight=0.5,
    )
    lbl1 = format_scouted_deck_label(s1, 0)
    lbl2 = format_scouted_deck_label(s2, 1)
    assert "X-Bow" in lbl1
    assert "Mortar" in lbl2


def test_duel_assignment_pairs_specialist_counters_one_to_one() -> None:
    # Build 4 pairwise-disjoint player decks and 4 opponent decks with diagonal counter matrix.
    base_cards = list(range(26000000, 26000032))  # 32 unique real card IDs? pick from seed corpus
    seed_decks = load_seed_meta_decks()
    # Find 4 disjoint seed decks via greedy selection.
    disjoint = []
    used: set[int] = set()
    for d in seed_decks:
        if not (set(d.card_ids) & used):
            disjoint.append(d.model_copy(update={"deck_id": f"p_{len(disjoint)}",
                                                 "wins": 50, "matches": 100}))
            used.update(d.card_ids)
        if len(disjoint) == 4:
            break
    assert len(disjoint) == 4
    _ = base_cards

    # Opponent has 4 decks; player deck i hard-counters opp deck (3 - i) at 0.78, else 0.42.
    opp_decks_raw = [seed_decks[idx] for idx in range(4)]
    opp_scouted = tuple(
        ScoutedDeck(
            card_ids=tuple(sorted(od.card_ids)),
            card_names=tuple(f"C{c}" for c in sorted(od.card_ids)),
            tower_troop_id=od.tower_troop_id,
            archetype=od.resolved_archetype,
            games_seen=2,
            wins=1,
            weight=0.25,
            card_levels=(16,) * 8,
            tower_level=16,
        )
        for od in opp_decks_raw
    )
    dossier = OpponentDossier(
        tag="#RPS4",
        name="RPS",
        trophies=12000,
        top_decks=opp_scouted,
    )

    pair_probs: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
    for p_idx, pd_item in enumerate(disjoint):
        p_key = tuple(sorted(pd_item.card_ids))
        for o_idx, od_item in enumerate(opp_scouted):
            pair_probs[(p_key, od_item.card_ids)] = 0.78 if o_idx == (3 - p_idx) else 0.42

    class _MatrixModel:
        def predict_proba(self, df: pd.DataFrame) -> np.ndarray[object, np.dtype[np.float64]]:
            return np.asarray(
                [
                    pair_probs.get((tuple(sorted(a)), tuple(sorted(b))), 0.50)
                    for a, b in zip(df["deck_a"].tolist(), df["deck_b"].tolist(), strict=True)
                ],
                dtype=np.float64,
            )

    player = _make_max_profile(used)
    res = solve_counter_lineup(
        player,
        None,
        disjoint,
        dossier,
        num_decks=4,
        matchup_model=_MatrixModel(),
        friendly_level_cap=True,
        max_per_archetype=4,
    )
    assert res.status in {"OPTIMAL", "FEASIBLE"}
    assert res.unique_cards == 32
    assert len(res.assignments) == 4
    assert {a.opponent_deck_index for a in res.assignments} == {0, 1, 2, 3}
    assert res.overall_counter_win_prob == pytest.approx(0.78)
    assert res.worst_case_win_prob == pytest.approx(0.78)
    for idx, c_deck in enumerate(res.decks):
        assert c_deck.assigned_opponent_index == idx
        assert c_deck.counter_win_prob == pytest.approx(0.78)

    # Targeting a single opponent deck (#2) picks deck p_1 (which counters opp 2 at 0.78).
    res_single_target = solve_counter_lineup(
        player,
        None,
        disjoint,
        dossier,
        num_decks=1,
        matchup_model=_MatrixModel(),
        friendly_level_cap=True,
        target_deck_index=2,
        top_k=3,
    )
    assert res_single_target.target_deck_index == 2
    assert len(res_single_target.decks) == 3
    assert res_single_target.decks[0].breakdown.deck_id == "p_1"
    assert res_single_target.decks[0].counter_win_prob == pytest.approx(0.78)

    # Duel 4v3: 3 paired decks + 1 flex backup deck.
    dossier_3 = OpponentDossier(
        tag="#RPS3",
        name="RPS3",
        trophies=12000,
        top_decks=opp_scouted[:3],
    )
    res_4v3 = solve_counter_lineup(
        player,
        None,
        disjoint,
        dossier_3,
        num_decks=4,
        matchup_model=_MatrixModel(),
        friendly_level_cap=True,
        max_per_archetype=4,
    )
    assert len(res_4v3.assignments) == 3
    assert res_4v3.unique_cards == 32
    assert res_4v3.decks[3].assigned_opponent_index is None
    assert res_4v3.overall_counter_win_prob == pytest.approx(0.78)

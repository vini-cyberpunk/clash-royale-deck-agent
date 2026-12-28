"""Offline unit tests for Battlelog Loss-Diagnosis and CoachTools integration."""

from __future__ import annotations

from typing import Any

import pytest

from cr_agent.agent.coach import CoachTools, DeckCoachAgent
from cr_agent.domain import DeckArchetype
from cr_agent.models import BattleLogEntry, PlayerProfile
from cr_agent.optimizer import load_seed_meta_decks
from cr_agent.profiler import (
    EMPTY_DIAGNOSIS_MESSAGE,
    diagnose_recent_losses,
    profile_playstyle,
)


def _card_payload(cid: int) -> dict[str, Any]:
    return {
        "id": cid,
        "name": f"Card{cid}",
        "level": 16,
        "maxLevel": 16,
        "rarity": "common",
    }


def _tower_payload() -> dict[str, Any]:
    return {
        "id": 159000000,
        "name": "Tower Princess",
        "level": 16,
        "maxLevel": 16,
        "rarity": "common",
    }


def _make_profile(card_ids: set[int]) -> PlayerProfile:
    return PlayerProfile.model_validate(
        {
            "tag": "#ME123",
            "name": "Tester",
            "expLevel": 60,
            "kingTowerLevel": 16,
            "trophies": 10000,
            "bestTrophies": 10500,
            "wins": 600,
            "losses": 400,
            "battleCount": 1000,
            "cards": [_card_payload(cid) for cid in sorted(card_ids)],
            "supportCards": [_tower_payload()],
        }
    )


def _make_battle(
    *,
    battle_time: str,
    battle_type: str,
    deck_selection: str,
    my_cards: tuple[int, ...],
    foe_cards: tuple[int, ...],
    my_crowns: int,
    foe_crowns: int,
    my_elixir_leaked: float | None = None,
    game_mode_name: str = "Ladder",
) -> BattleLogEntry:
    team_entry: dict[str, Any] = {
        "tag": "#ME123",
        "name": "Tester",
        "crowns": my_crowns,
        "cards": [_card_payload(cid) for cid in my_cards],
        "supportCards": [_tower_payload()],
    }
    if my_elixir_leaked is not None:
        team_entry["elixirLeaked"] = my_elixir_leaked
    return BattleLogEntry.model_validate(
        {
            "type": battle_type,
            "battleTime": battle_time,
            "deckSelection": deck_selection,
            "gameMode": {"id": 72000006, "name": game_mode_name},
            "team": [team_entry],
            "opponent": [
                {
                    "tag": "#FOE",
                    "name": "Enemy",
                    "crowns": foe_crowns,
                    "cards": [_card_payload(cid) for cid in foe_cards],
                    "supportCards": [_tower_payload()],
                }
            ],
        }
    )


def _find_archetype_deck(arch: DeckArchetype) -> tuple[int, ...]:
    for deck in load_seed_meta_decks():
        if deck.resolved_archetype is arch:
            return deck.card_ids
    raise AssertionError(f"No seed deck for {arch}")


def test_diagnose_recent_losses_empty_and_gimmick_only() -> None:
    seed_decks = load_seed_meta_decks()
    profile = _make_profile({cid for d in seed_decks for cid in d.card_ids})
    gimmick = [
        _make_battle(
            battle_time="20261225T120000.000Z",
            battle_type="trail",
            deck_selection="eventDeck",
            my_cards=seed_decks[0].card_ids,
            foe_cards=seed_decks[1].card_ids,
            my_crowns=0,
            foe_crowns=3,
            game_mode_name="Crazy_Arena_Legendary",
        ),
        _make_battle(
            battle_time="20261225T115500.000Z",
            battle_type="boatBattle",
            deck_selection="collection",
            my_cards=seed_decks[0].card_ids,
            foe_cards=seed_decks[1].card_ids,
            my_crowns=0,
            foe_crowns=2,
            game_mode_name="ClanWar_BoatBattle",
        ),
    ]

    for logs in ([], gimmick):
        report = diagnose_recent_losses(profile, logs)
        assert report.total_standard_games == 0
        assert report.total_losses == 0
        assert report.nemesis_archetypes == ()
        assert report.summary_bullets == (EMPTY_DIAGNOSIS_MESSAGE,)


def test_diagnose_recent_losses_nemesis_elixir_and_coach_intent() -> None:
    seed_decks = load_seed_meta_decks()
    my_deck = _find_archetype_deck(DeckArchetype.CYCLE)
    beatdown_deck = _find_archetype_deck(DeckArchetype.BEATDOWN)
    bait_deck = _find_archetype_deck(DeckArchetype.BAIT)
    profile = _make_profile({cid for d in seed_decks for cid in d.card_ids})

    battles = [
        # 3 losses vs Beatdown with higher leaked elixir
        _make_battle(
            battle_time="20261225T120000.000Z",
            battle_type="pathOfLegend",
            deck_selection="collection",
            my_cards=my_deck,
            foe_cards=beatdown_deck,
            my_crowns=0,
            foe_crowns=2,
            my_elixir_leaked=3.0,
        ),
        _make_battle(
            battle_time="20261225T115000.000Z",
            battle_type="pathOfLegend",
            deck_selection="collection",
            my_cards=my_deck,
            foe_cards=beatdown_deck,
            my_crowns=1,
            foe_crowns=2,
            my_elixir_leaked=2.8,
        ),
        _make_battle(
            battle_time="20261225T114000.000Z",
            battle_type="PvP",
            deck_selection="collection",
            my_cards=my_deck,
            foe_cards=beatdown_deck,
            my_crowns=0,
            foe_crowns=3,
            my_elixir_leaked=2.9,
        ),
        # 1 win vs Beatdown with low leaked elixir
        _make_battle(
            battle_time="20261225T113000.000Z",
            battle_type="PvP",
            deck_selection="collection",
            my_cards=my_deck,
            foe_cards=beatdown_deck,
            my_crowns=2,
            foe_crowns=1,
            my_elixir_leaked=1.1,
        ),
        # 1 win vs Bait with low leaked elixir
        _make_battle(
            battle_time="20261225T112000.000Z",
            battle_type="pathOfLegend",
            deck_selection="collection",
            my_cards=my_deck,
            foe_cards=bait_deck,
            my_crowns=1,
            foe_crowns=0,
            my_elixir_leaked=1.1,
        ),
        # Gimmick loss must NOT pollute standard 1v1 diagnosis
        _make_battle(
            battle_time="20261225T121000.000Z",
            battle_type="trail",
            deck_selection="eventDeck",
            my_cards=my_deck,
            foe_cards=bait_deck,
            my_crowns=0,
            foe_crowns=3,
            my_elixir_leaked=9.9,
            game_mode_name="Draft_Event",
        ),
    ]

    report = diagnose_recent_losses(profile, battles)
    assert report.total_standard_games == 5
    assert report.total_losses == 3
    assert report.avg_elixir_leaked_wins == pytest.approx(1.1)
    assert report.avg_elixir_leaked_losses == pytest.approx(2.9)
    assert report.nemesis_archetypes[0].archetype is DeckArchetype.BEATDOWN
    assert report.nemesis_archetypes[0].losses == 3
    assert report.nemesis_archetypes[0].games == 4
    assert report.nemesis_archetypes[0].win_rate == pytest.approx(0.25)
    assert len(report.top_threat_cards) >= 1
    assert 2 <= len(report.summary_bullets) <= 4
    assert "3/4 games vs. Beatdown" in report.summary_bullets[0]
    assert "2.9" in report.summary_bullets[0]
    assert "1.1" in report.summary_bullets[0]
    assert DeckArchetype.CYCLE in report.recommended_counter_archetypes

    # Verify CoachTools + DeckCoachAgent wire "why am I losing" cleanly offline.
    playstyle = profile_playstyle(profile, battles)
    agent = DeckCoachAgent(
        CoachTools(profile, playstyle, seed_decks, battles=battles),
        force_offline=True,
    )
    resp = agent.chat("Why am I losing lately? Fix my recent losses")
    assert "diagnose_losses" in resp.tool_calls
    assert resp.loss_diagnosis is not None
    assert resp.loss_diagnosis.total_losses == 3
    assert "Recent 1v1 Loss Diagnosis:" in resp.reply
    assert "Beatdown" in resp.reply


def test_diagnose_recent_losses_winning_record_does_not_mislabel_50pct_nemesis() -> None:
    seed_decks = load_seed_meta_decks()
    my_deck = _find_archetype_deck(DeckArchetype.BAIT)
    control_deck = _find_archetype_deck(DeckArchetype.CONTROL)
    profile = _make_profile({cid for d in seed_decks for cid in d.card_ids})

    battles = [
        # 2 wins with MORE leaked elixir, 1 loss with LESS leaked elixir (67% WR vs Control)
        _make_battle(
            battle_time="20261225T120000.000Z",
            battle_type="pathOfLegend",
            deck_selection="collection",
            my_cards=my_deck,
            foe_cards=control_deck,
            my_crowns=2,
            foe_crowns=1,
            my_elixir_leaked=3.0,
        ),
        _make_battle(
            battle_time="20261225T115000.000Z",
            battle_type="pathOfLegend",
            deck_selection="collection",
            my_cards=my_deck,
            foe_cards=control_deck,
            my_crowns=1,
            foe_crowns=0,
            my_elixir_leaked=2.4,
        ),
        _make_battle(
            battle_time="20261225T114000.000Z",
            battle_type="pathOfLegend",
            deck_selection="collection",
            my_cards=my_deck,
            foe_cards=control_deck,
            my_crowns=0,
            foe_crowns=1,
            my_elixir_leaked=0.8,
        ),
    ]
    report = diagnose_recent_losses(profile, battles)
    assert report.total_standard_games == 3
    assert report.total_losses == 1
    assert "no archetype is beating you below 50%" in report.summary_bullets[0]
    assert "0.8 elixir leaked" not in " ".join(report.summary_bullets)
    assert any("Focus matchup prep" in b for b in report.summary_bullets)

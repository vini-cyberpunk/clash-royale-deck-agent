"""Shared synthetic fixtures for offline unit tests (no live API calls)."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import SecretStr

from cr_agent.api.client import ClashRoyaleSettings


@pytest.fixture
def api_settings() -> ClashRoyaleSettings:
    """Isolated settings that never read a local ``.env`` file."""
    return ClashRoyaleSettings(
        _env_file=None,
        api_token=SecretStr("synthetic-test-token"),
        base_url="https://proxy.royaleapi.dev/v1",
        max_retries=2,
        backoff_base_seconds=0.5,
    )


@pytest.fixture
def sample_player_payload() -> dict[str, Any]:
    """Synthetic Clash Royale ``GET /players/{tag}`` response payload."""
    return {
        "tag": "#2PP",
        "name": "RealPlayerName",
        "expLevel": 58,
        "trophies": 9000,
        "bestTrophies": 9000,
        "wins": 4200,
        "losses": 3100,
        "battleCount": 7300,
        "threeCrownWins": 950,
        "clan": {"tag": "#9ABC", "name": "RealClanName", "badgeId": 16000001},
        "arena": {"id": 54000024, "name": "Legendary Arena"},
        "cards": [
            {
                "name": "Knight",
                "id": 26000000,
                "level": 16,
                "maxLevel": 16,
                "rarity": "common",
                "count": 0,
                "elixirCost": 3,
                "starLevel": 3,
                "evolutionLevel": 1,
                "maxEvolutionLevel": 3,
            },
            {
                "name": "Musketeer",
                "id": 26000014,
                "level": 13,
                "maxLevel": 14,
                "rarity": "rare",
                "count": 120,
                "elixirCost": 4,
                "evolutionLevel": 2,
                "maxEvolutionLevel": 3,
            },
            {
                "name": "Balloon",
                "id": 26000006,
                "level": 11,
                "maxLevel": 11,
                "rarity": "epic",
                "count": 0,
                "elixirCost": 5,
            },
            {
                "name": "Miner",
                "id": 26000032,
                "level": 7,
                "maxLevel": 8,
                "rarity": "legendary",
                "count": 4,
                "elixirCost": 3,
                "evolutionLevel": 3,
                "maxEvolutionLevel": 3,
            },
            {
                "name": "Little Prince",
                "id": 26000093,
                "level": 6,
                "maxLevel": 6,
                "rarity": "champion",
                "count": 0,
                "elixirCost": 3,
            },
        ],
        "supportCards": [
            {
                "name": "Tower Princess",
                "id": 159000000,
                "level": 16,
                "maxLevel": 16,
                "rarity": "common",
                "count": 0,
            },
            {
                "name": "Cannoneer",
                "id": 159000001,
                "level": 10,
                "maxLevel": 11,
                "rarity": "epic",
                "count": 12,
            },
        ],
        "currentDeck": [
            {
                "name": "Knight",
                "id": 26000000,
                "level": 16,
                "maxLevel": 16,
                "rarity": "common",
                "evolutionLevel": 1,
                "maxEvolutionLevel": 3,
            }
        ],
        "currentDeckSupportCards": [
            {
                "name": "Tower Princess",
                "id": 159000000,
                "level": 16,
                "maxLevel": 16,
                "rarity": "common",
            }
        ],
        "currentFavouriteCard": {
            "name": "Knight",
            "id": 26000000,
            "maxLevel": 16,
            "rarity": "common",
        },
        "currentPathOfLegendSeasonResult": {
            "leagueNumber": 10,
            "trophies": 2100,
            "rank": 450,
        },
        "unknownFutureField": {"nested": True},
    }


@pytest.fixture
def sample_battlelog_payload() -> list[dict[str, Any]]:
    """Synthetic Clash Royale ``GET /players/{tag}/battlelog`` response payload."""
    return [
        {
            "type": "pathOfLegend",
            "battleTime": "20261224T053012.000Z",
            "isLadderTournament": False,
            "arena": {"id": 54000024, "name": "Legendary Arena"},
            "gameMode": {"id": 72000323, "name": "Ranked1v1"},
            "deckSelection": "collection",
            "team": [
                {
                    "tag": "#2PP",
                    "name": "RealPlayerName",
                    "startingTrophies": 2080,
                    "trophyChange": 20,
                    "crowns": 2,
                    "kingTowerHitPoints": 4120,
                    "princessTowersHitPoints": [1500],
                    "clan": {"tag": "#9ABC", "name": "RealClanName", "badgeId": 16000001},
                    "cards": [
                        {
                            "name": "Knight",
                            "id": 26000000,
                            "level": 16,
                            "maxLevel": 16,
                            "rarity": "common",
                            "evolutionLevel": 1,
                        }
                    ],
                    "supportCards": [
                        {
                            "name": "Tower Princess",
                            "id": 159000000,
                            "level": 16,
                            "maxLevel": 16,
                            "rarity": "common",
                        }
                    ],
                    "elixirLeaked": 1.25,
                }
            ],
            "opponent": [
                {
                    "tag": "#8XYZ",
                    "name": "SecretOpponent",
                    "startingTrophies": 2095,
                    "trophyChange": -20,
                    "crowns": 1,
                    "kingTowerHitPoints": 2200,
                    "princessTowersHitPoints": [],
                    "clan": {"tag": "#7DEF", "name": "EnemyClan", "badgeId": 16000002},
                    "cards": [
                        {
                            "name": "Little Prince",
                            "id": 26000093,
                            "level": 5,
                            "maxLevel": 6,
                            "rarity": "champion",
                        }
                    ],
                    "supportCards": [
                        {
                            "name": "Dagger Duchess",
                            "id": 159000002,
                            "level": 8,
                            "maxLevel": 8,
                            "rarity": "legendary",
                        }
                    ],
                }
            ],
            "leagueNumber": 10,
        }
    ]


@pytest.fixture
def sample_cards_payload() -> dict[str, Any]:
    """Synthetic Clash Royale ``GET /cards`` response payload."""
    return {
        "items": [
            {
                "name": "Knight",
                "id": 26000000,
                "maxLevel": 16,
                "maxEvolutionLevel": 3,
                "elixirCost": 3,
                "rarity": "common",
            },
            {
                "name": "Fireball",
                "id": 28000000,
                "maxLevel": 14,
                "elixirCost": 4,
                "rarity": "rare",
            },
        ],
        "supportItems": [
            {
                "name": "Tower Princess",
                "id": 159000000,
                "maxLevel": 16,
                "rarity": "common",
            },
            {
                "name": "Dagger Duchess",
                "id": 159000002,
                "maxLevel": 8,
                "rarity": "legendary",
            },
        ],
    }

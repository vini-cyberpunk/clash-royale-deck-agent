#!/usr/bin/env python3
"""Fetch and save sanitized Clash Royale API JSON fixtures for offline tests."""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import ValidationError

from cr_agent.api.client import (
    ClashRoyaleAPIError,
    ClashRoyaleClient,
    ClashRoyaleSettings,
    normalize_player_tag,
)
from cr_agent.models.clash import BattleLogEntry, CardCatalogResponse, PlayerProfile

app = typer.Typer(
    add_completion=False,
    help="Capture sanitized Clash Royale API JSON fixtures into tests/fixtures/.",
)

_DEFAULT_OUTPUT_DIR = Path("tests/fixtures")
_TARGET_PLAYER_PLACEHOLDER = ("#PLAYER001", "Player One")


def _assign_clan_placeholder(
    clan: dict[str, Any],
    clan_map: dict[str, tuple[str, str]],
) -> None:
    raw_tag = clan.get("tag")
    if not isinstance(raw_tag, str) or not raw_tag:
        return
    key = raw_tag.strip().upper()
    if key not in clan_map:
        idx = len(clan_map) + 1
        clan_map[key] = (f"#CLAN{idx:03d}", f"Clan {idx}")
    placeholder_tag, placeholder_name = clan_map[key]
    clan["tag"] = placeholder_tag
    clan["name"] = placeholder_name


def sanitize_player_payload(
    payload: dict[str, Any],
    *,
    clan_map: dict[str, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Return a deep copy of a player payload with PII tags and names replaced."""
    sanitized = copy.deepcopy(payload)
    mapping = clan_map if clan_map is not None else {}

    sanitized["tag"], sanitized["name"] = _TARGET_PLAYER_PLACEHOLDER
    clan = sanitized.get("clan")
    if isinstance(clan, dict):
        _assign_clan_placeholder(clan, mapping)
    return sanitized


def sanitize_battlelog_payload(
    payload: list[dict[str, Any]],
    *,
    target_player_tag: str,
    clan_map: dict[str, tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Return a deep copy of a battlelog with deterministic placeholder identities."""
    sanitized = copy.deepcopy(payload)
    clans = clan_map if clan_map is not None else {}
    target_key = normalize_player_tag(target_player_tag)

    player_map: dict[str, tuple[str, str]] = {target_key: _TARGET_PLAYER_PLACEHOLDER}
    event_map: dict[str, str] = {}
    teammate_count = 0
    opponent_count = 0
    modifier_count = 0

    for entry in sanitized:
        event_tag = entry.get("eventTag")
        if isinstance(event_tag, str) and event_tag.strip():
            event_key = event_tag.strip().upper()
            if event_key not in event_map:
                event_map[event_key] = f"#EVENT{len(event_map) + 1:03d}"
            entry["eventTag"] = event_map[event_key]

        for side_key in ("team", "opponent"):
            participants = entry.get(side_key)
            if not isinstance(participants, list):
                continue
            for participant in participants:
                if not isinstance(participant, dict):
                    continue
                raw_tag = participant.get("tag")
                if isinstance(raw_tag, str) and raw_tag.strip():
                    key = raw_tag.strip().upper()
                    if not key.startswith("#"):
                        key = f"#{key}"
                    if key not in player_map:
                        if side_key == "team":
                            teammate_count += 1
                            player_map[key] = (
                                f"#TEAM{teammate_count:03d}",
                                f"Teammate {teammate_count}",
                            )
                        else:
                            opponent_count += 1
                            player_map[key] = (
                                f"#OPP{opponent_count:03d}",
                                f"Opponent {opponent_count}",
                            )
                    participant["tag"], participant["name"] = player_map[key]
                clan = participant.get("clan")
                if isinstance(clan, dict):
                    _assign_clan_placeholder(clan, clans)

        modifiers = entry.get("modifiers")
        if isinstance(modifiers, list):
            for modifier in modifiers:
                if not isinstance(modifier, dict):
                    continue
                raw_mod_tag = modifier.get("tag")
                if isinstance(raw_mod_tag, str) and raw_mod_tag.strip():
                    mod_key = raw_mod_tag.strip().upper()
                    if not mod_key.startswith("#"):
                        mod_key = f"#{mod_key}"
                    if mod_key not in player_map:
                        modifier_count += 1
                        player_map[mod_key] = (
                            f"#MOD{modifier_count:03d}",
                            f"Modifier Player {modifier_count}",
                        )
                    modifier["tag"] = player_map[mod_key][0]
    return sanitized


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


async def capture_fixtures(
    player_tag: str,
    output_dir: Path,
    *,
    sanitize: bool = True,
    client: ClashRoyaleClient | None = None,
) -> tuple[PlayerProfile, list[BattleLogEntry], CardCatalogResponse]:
    """Fetch, optionally sanitize, validate, and write all Phase 1 JSON fixtures."""
    normalized_tag = normalize_player_tag(player_tag)

    async def _run(active_client: ClashRoyaleClient) -> tuple[Any, Any, Any]:
        player_raw = await active_client.get_player_raw(normalized_tag)
        battlelog_raw = await active_client.get_battlelog_raw(normalized_tag)
        cards_raw = await active_client.get_cards_raw()
        return player_raw, battlelog_raw, cards_raw

    if client is not None:
        player_raw, battlelog_raw, cards_raw = await _run(client)
    else:
        settings = ClashRoyaleSettings()
        async with ClashRoyaleClient(settings) as owned_client:
            player_raw, battlelog_raw, cards_raw = await _run(owned_client)

    if sanitize:
        clan_map: dict[str, tuple[str, str]] = {}
        player_data = sanitize_player_payload(player_raw, clan_map=clan_map)
        battlelog_data = sanitize_battlelog_payload(
            battlelog_raw,
            target_player_tag=normalized_tag,
            clan_map=clan_map,
        )
    else:
        player_data = player_raw
        battlelog_data = battlelog_raw

    # Validate before persisting so tests/fixtures never receive schema-invalid files.
    profile = PlayerProfile.model_validate(player_data)
    battles = [BattleLogEntry.model_validate(entry) for entry in battlelog_data]
    catalog = CardCatalogResponse.model_validate(cards_raw)

    _write_json(output_dir / "player.json", player_data)
    _write_json(output_dir / "battlelog.json", battlelog_data)
    _write_json(output_dir / "cards.json", cards_raw)
    return profile, battles, catalog


@app.command()
def main(
    player_tag: Annotated[
        str,
        typer.Option(
            "--player-tag",
            "-t",
            help="Clash Royale player tag (e.g. '#2PP' or '2PP').",
        ),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            "-o",
            help="Directory where sanitized JSON fixtures are written.",
        ),
    ] = _DEFAULT_OUTPUT_DIR,
    sanitize: Annotated[
        bool,
        typer.Option(
            "--sanitize/--no-sanitize",
            help="Replace player/clan tags and names with deterministic placeholders.",
        ),
    ] = True,
) -> None:
    """Fetch player profile, battlelog, and card catalog JSON fixtures."""
    try:
        profile, battles, catalog = asyncio.run(
            capture_fixtures(player_tag=player_tag, output_dir=output_dir, sanitize=sanitize)
        )
    except (ClashRoyaleAPIError, ValidationError, ValueError) as exc:
        typer.echo(f"Error capturing fixtures: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Saved fixtures to {output_dir}: "
        f"{len(profile.cards)} player cards ({len(profile.owned_evolutions)} evolutions), "
        f"{len(profile.support_cards)} tower troops, "
        f"{len(battles)} battles, "
        f"{len(catalog.items)} catalog cards, "
        f"{len(catalog.support_items)} catalog tower troops."
    )


if __name__ == "__main__":
    app()

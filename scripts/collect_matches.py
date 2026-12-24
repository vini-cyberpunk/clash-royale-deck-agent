#!/usr/bin/env python3
"""Async 1-hop BFS Clash Royale match crawler writing deduplicated Parquet."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import typer

from cr_agent.api.client import (
    ClashRoyaleAPIError,
    ClashRoyaleClient,
    ClashRoyaleSettings,
    normalize_player_tag,
)
from cr_agent.domain.cards import classify_deck_archetype
from cr_agent.domain.modes import classify_match_pool
from cr_agent.models.clash import BattleLogEntry, BattleParticipant

app = typer.Typer(
    add_completion=False,
    help="Crawl competitive 1v1 matches via 1-hop BFS into data/raw/matches.parquet.",
)

_DEFAULT_OUTPUT = Path("data/raw/matches.parquet")


def _extract_side_fields(
    participant: BattleParticipant,
) -> tuple[list[int], list[int], list[int], list[int], int, int]:
    """Return card/evo/hero/level lists sorted by card ID plus tower troop ID and level."""
    sorted_cards = sorted(participant.cards, key=lambda c: c.id)
    deck_ids = [card.id for card in sorted_cards]
    evo_ids = [card.id for card in sorted_cards if card.has_evolution]
    hero_ids = [card.id for card in sorted_cards if card.has_hero]
    levels = [
        card.normalized_level if card.normalized_level is not None else 0
        for card in sorted_cards
    ]
    tower_troop = participant.support_cards[0]
    tower_level = tower_troop.normalized_level if tower_troop.normalized_level is not None else 0
    return deck_ids, evo_ids, hero_ids, levels, tower_troop.id, tower_level


def entry_to_match_record(entry: BattleLogEntry) -> dict[str, Any] | None:
    """Convert a battlelog entry to a canonical match row, or ``None`` if excluded/draw."""
    pool = classify_match_pool(entry)
    if pool == "excluded":
        return None

    team_part = entry.team[0]
    opp_part = entry.opponent[0]
    if team_part.crowns == opp_part.crowns:
        return None

    tag_team = normalize_player_tag(team_part.tag)
    tag_opp = normalize_player_tag(opp_part.tag)
    if tag_team <= tag_opp:
        side_a, side_b = team_part, opp_part
        tag_a, tag_b = tag_team, tag_opp
    else:
        side_a, side_b = opp_part, team_part
        tag_a, tag_b = tag_opp, tag_team

    battle_time_sec = int(entry.battle_datetime.timestamp())
    match_id = f"{battle_time_sec}|{tag_a}|{tag_b}"

    deck_a, evo_a, hero_a, levels_a, tower_a, tower_lvl_a = _extract_side_fields(side_a)
    deck_b, evo_b, hero_b, levels_b, tower_b, tower_lvl_b = _extract_side_fields(side_b)
    if 0 in levels_a or 0 in levels_b or tower_lvl_a == 0 or tower_lvl_b == 0:
        return None

    return {
        "match_id": match_id,
        "battle_time_sec": battle_time_sec,
        "battle_type": entry.type,
        "game_mode": entry.game_mode.name if entry.game_mode and entry.game_mode.name else "",
        "pool": pool,
        "tag_a": tag_a,
        "tag_b": tag_b,
        "deck_a": deck_a,
        "deck_b": deck_b,
        "evo_a": evo_a,
        "evo_b": evo_b,
        "hero_a": hero_a,
        "hero_b": hero_b,
        "levels_a": levels_a,
        "levels_b": levels_b,
        "tower_a": tower_a,
        "tower_b": tower_b,
        "tower_level_a": tower_lvl_a,
        "tower_level_b": tower_lvl_b,
        "crowns_a": side_a.crowns,
        "crowns_b": side_b.crowns,
        "winner": 1 if side_a.crowns > side_b.crowns else 0,
        "archetype_a": classify_deck_archetype(deck_a).value,
        "archetype_b": classify_deck_archetype(deck_b).value,
    }


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    df.to_parquet(tmp_path, index=False)
    tmp_path.replace(path)


def _save_state(state_path: Path, visited_tags: set[str]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(f"{state_path.suffix}.tmp")
    tmp_path.write_text(json.dumps(sorted(visited_tags)), encoding="utf-8")
    tmp_path.replace(state_path)


def _load_existing_state(
    output_path: Path,
    state_path: Path,
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    matches: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        existing_df = pd.read_parquet(output_path)
        for row in existing_df.to_dict(orient="records"):
            match_id = str(row["match_id"])
            matches[match_id] = {str(k): v for k, v in row.items()}

    visited: set[str] = set()
    if state_path.exists():
        loaded = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            visited = {normalize_player_tag(str(tag)) for tag in loaded}
    return matches, visited


def _flush_checkpoint(
    matches: dict[str, dict[str, Any]],
    visited_tags: set[str],
    output_path: Path,
    state_path: Path,
) -> None:
    if matches:
        df = (
            pd.DataFrame(list(matches.values()))
            .sort_values("battle_time_sec")
            .reset_index(drop=True)
        )
        _atomic_write_parquet(df, output_path)
    _save_state(state_path, visited_tags)


async def _fetch_seed_tags(
    client: ClashRoyaleClient,
    seed_tags: list[str],
    location_id: str,
    seed_limit: int,
) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(raw_tag: str) -> None:
        normalized = normalize_player_tag(raw_tag)
        if normalized not in seen:
            seen.add(normalized)
            ordered.append(normalized)

    for tag in seed_tags:
        _add(tag)

    if not ordered:
        rankings = await client.get_path_of_legend_rankings(
            location_id=location_id,
            limit=seed_limit,
        )
        for player in rankings.items:
            _add(player.tag)

    if not ordered:
        raise ValueError(
            f"No seed player tags returned from Path of Legends rankings "
            f"(location_id={location_id!r}, limit={seed_limit})."
        )
    return ordered


async def crawl_matches(
    *,
    output_path: Path = _DEFAULT_OUTPUT,
    seed_tags: list[str] | None = None,
    location_id: str = "global",
    seed_limit: int = 200,
    max_players: int = 1000,
    concurrency: int = 8,
    checkpoint_every: int = 50,
    state_path: Path | None = None,
    client: ClashRoyaleClient | None = None,
) -> pd.DataFrame:
    """Run an async 1-hop BFS crawl and persist deduplicated matches to Parquet."""
    resolved_state = (
        state_path if state_path is not None else output_path.with_suffix(".state.json")
    )
    matches, visited_tags = _load_existing_state(output_path, resolved_state)
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def _run(active_client: ClashRoyaleClient) -> None:
        seeds = await _fetch_seed_tags(
            active_client,
            seed_tags or [],
            location_id=location_id,
            seed_limit=seed_limit,
        )
        pending_seeds = [tag for tag in seeds if tag not in visited_tags][:max_players]
        hop1_candidates: set[str] = set()
        fetched_count = 0

        async def _fetch_player(tag: str) -> tuple[str, list[BattleLogEntry] | None]:
            async with semaphore:
                try:
                    return tag, await active_client.get_battlelog(tag)
                except ClashRoyaleAPIError as exc:
                    typer.echo(f"Warning: skipping {tag}: {exc}", err=True)
                    return tag, None

        async def _process_batch(tags: list[str], *, collect_hop1: bool) -> None:
            nonlocal fetched_count
            for start in range(0, len(tags), checkpoint_every):
                batch = tags[start : start + checkpoint_every]
                results = await asyncio.gather(*(_fetch_player(tag) for tag in batch))
                for tag, log in results:
                    visited_tags.add(tag)
                    fetched_count += 1
                    if log is None:
                        continue
                    for entry in log:
                        record = entry_to_match_record(entry)
                        if record is None:
                            continue
                        matches.setdefault(record["match_id"], record)
                        if collect_hop1:
                            for candidate in (record["tag_a"], record["tag_b"]):
                                if candidate not in visited_tags:
                                    hop1_candidates.add(candidate)
                _flush_checkpoint(matches, visited_tags, output_path, resolved_state)

        await _process_batch(pending_seeds, collect_hop1=True)

        remaining_budget = max(0, max_players - fetched_count)
        if remaining_budget > 0 and hop1_candidates:
            hop1_tags = sorted(hop1_candidates - visited_tags)[:remaining_budget]
            await _process_batch(hop1_tags, collect_hop1=False)

    if client is not None:
        await _run(client)
    else:
        async with ClashRoyaleClient(ClashRoyaleSettings()) as owned_client:
            await _run(owned_client)

    _flush_checkpoint(matches, visited_tags, output_path, resolved_state)
    if not matches:
        return pd.DataFrame()
    return (
        pd.DataFrame(list(matches.values()))
        .sort_values("battle_time_sec")
        .reset_index(drop=True)
    )


@app.command()
def main(
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Destination Parquet path."),
    ] = _DEFAULT_OUTPUT,
    seed_tag: Annotated[
        list[str] | None,
        typer.Option("--seed-tag", help="Explicit seed player tag(s) (repeatable)."),
    ] = None,
    location_id: Annotated[
        str,
        typer.Option("--location-id", help="Leaderboard location ID when no seed tags are passed."),
    ] = "global",
    seed_limit: Annotated[
        int,
        typer.Option("--seed-limit", min=1, help="Number of leaderboard seed players to fetch."),
    ] = 200,
    max_players: Annotated[
        int,
        typer.Option("--max-players", min=1, help="Maximum players to crawl in this run."),
    ] = 1000,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", min=1, help="Max concurrent battlelog API requests."),
    ] = 8,
    checkpoint_every: Annotated[
        int,
        typer.Option("--checkpoint-every", min=1, help="Flush Parquet/state every N players."),
    ] = 50,
) -> None:
    """Crawl competitive 1v1 matches via 1-hop BFS and save deduplicated Parquet."""
    try:
        df = asyncio.run(
            crawl_matches(
                output_path=output,
                seed_tags=list(seed_tag) if seed_tag else None,
                location_id=location_id,
                seed_limit=seed_limit,
                max_players=max_players,
                concurrency=concurrency,
                checkpoint_every=checkpoint_every,
            )
        )
    except (ClashRoyaleAPIError, ValueError) as exc:
        typer.echo(f"Error crawling matches: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    equal_count = int((df["pool"] == "equal_level").sum()) if not df.empty else 0
    unequal_count = int((df["pool"] == "unequal_level").sum()) if not df.empty else 0
    typer.echo(
        f"Saved {len(df)} unique matches to {output} "
        f"(equal_level={equal_count}, unequal_level={unequal_count})."
    )


if __name__ == "__main__":
    app()

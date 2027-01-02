#!/usr/bin/env python3
"""Aggregate deduplicated match Parquet rows into a ranked meta-deck corpus."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from cr_agent.domain.cards import classify_deck_archetype
from cr_agent.scoring.evaluator import (
    EXPERIMENTAL_MIN_TOP_PLAYER_SHARE,
    MetaDeck,
    classify_adoption_tier,
    compute_corpus_percentiles,
    empirical_bayes_win_rate,
    meta_deck_from_record,
)

app = typer.Typer(
    add_completion=False,
    help="Aggregate data/raw/matches.parquet into data/meta_decks.parquet.",
)

_DEFAULT_INPUT = Path("data/raw/matches.parquet")
_DEFAULT_OUTPUT = Path("data/meta_decks.parquet")


VariantKey = tuple[tuple[int, ...], tuple[int, ...], int]


def _canonical_core_key(card_ids: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    return tuple(sorted(int(c) for c in card_ids))


def _canonical_variant_key(
    evo_ids: list[int] | tuple[int, ...],
    hero_ids: list[int] | tuple[int, ...],
    tower_troop_id: int,
) -> VariantKey:
    return (
        tuple(sorted(int(c) for c in evo_ids)),
        tuple(sorted(int(c) for c in hero_ids)),
        int(tower_troop_id),
    )


def _canonical_deck_key(
    card_ids: list[int] | tuple[int, ...],
    evo_ids: list[int] | tuple[int, ...],
    hero_ids: list[int] | tuple[int, ...],
    tower_troop_id: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], int]:
    return (
        _canonical_core_key(card_ids),
        *_canonical_variant_key(evo_ids, hero_ids, tower_troop_id),
    )


def _deck_id_from_key(
    key: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], int],
) -> str:
    payload = f"{key[0]}|{key[1]}|{key[2]}|{key[3]}"
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
    return f"deck_{digest}"


_CORPUS_COLUMNS = [
    "deck_id",
    "card_ids",
    "required_evo_card_ids",
    "required_hero_card_ids",
    "tower_troop_id",
    "archetype",
    "wins",
    "matches",
    "raw_win_rate",
    "smoothed_win_rate",
    "unique_players",
    "top_player_share",
    "war_matches",
    "mode_breakdown",
    "adoption_tier",
]


def _is_war_mode(battle_type: str, game_mode: str) -> bool:
    bt_low = battle_type.strip().lower()
    gm_low = game_mode.strip().lower()
    return bt_low.startswith("riverrace") or "riverrace" in gm_low or "clanwar" in gm_low


def build_meta_corpus(
    matches_df: pd.DataFrame,
    *,
    pool_filter: str | None = "equal_level",
    min_games: int = 25,
    min_unique_players: int = 3,
    max_top_player_share: float = EXPERIMENTAL_MIN_TOP_PLAYER_SHARE,
    include_experimental: bool = False,
    top_n: int = 1000,
) -> pd.DataFrame:
    """Aggregate win/game counts and player-breadth provenance per canonical 8-card core."""
    if matches_df.empty:
        return pd.DataFrame(columns=_CORPUS_COLUMNS)

    filtered = (
        matches_df[matches_df["pool"] == pool_filter]
        if pool_filter is not None and "pool" in matches_df.columns
        else matches_df
    )
    has_player_tags = "tag_a" in filtered.columns and "tag_b" in filtered.columns
    has_battle_type = "battle_type" in filtered.columns
    has_game_mode = "game_mode" in filtered.columns
    has_mode_meta = has_battle_type or has_game_mode

    core_totals: dict[tuple[int, ...], list[int]] = defaultdict(lambda: [0, 0])
    core_variants: dict[tuple[int, ...], dict[VariantKey, list[int]]] = defaultdict(
        lambda: defaultdict(lambda: [0, 0])
    )
    core_players: dict[tuple[int, ...], Counter[str]] = defaultdict(Counter)
    core_modes: dict[tuple[int, ...], Counter[str]] = defaultdict(Counter)
    core_war_matches: dict[tuple[int, ...], int] = defaultdict(int)

    for row in filtered.itertuples(index=False):
        winner = int(row.winner)
        core_a = _canonical_core_key(list(row.deck_a))
        variant_a = _canonical_variant_key(
            list(row.evo_a),
            list(row.hero_a),
            int(row.tower_a),
        )
        core_b = _canonical_core_key(list(row.deck_b))
        variant_b = _canonical_variant_key(
            list(row.evo_b),
            list(row.hero_b),
            int(row.tower_b),
        )
        core_totals[core_a][0] += winner
        core_totals[core_a][1] += 1
        core_variants[core_a][variant_a][0] += winner
        core_variants[core_a][variant_a][1] += 1

        core_totals[core_b][0] += 1 - winner
        core_totals[core_b][1] += 1
        core_variants[core_b][variant_b][0] += 1 - winner
        core_variants[core_b][variant_b][1] += 1

        if has_player_tags:
            tag_a = str(row.tag_a or "").strip()
            tag_b = str(row.tag_b or "").strip()
            if tag_a:
                core_players[core_a][tag_a] += 1
            if tag_b:
                core_players[core_b][tag_b] += 1

        if has_mode_meta:
            bt = str(row.battle_type or "").strip() if has_battle_type else ""
            gm = str(row.game_mode or "").strip() if has_game_mode else ""
            mode_key = bt or gm or "unknown"
            core_modes[core_a][mode_key] += 1
            core_modes[core_b][mode_key] += 1
            if _is_war_mode(bt, gm):
                core_war_matches[core_a] += 1
                core_war_matches[core_b] += 1

    records: list[dict[str, object]] = []
    for card_ids, (wins, games) in core_totals.items():
        if games < min_games:
            continue

        unique_players: int | None = None
        top_player_share: float | None = None
        if has_player_tags:
            player_counts = core_players[card_ids]
            unique_players = len(player_counts)
            top_count = player_counts.most_common(1)[0][1] if player_counts else 0
            top_player_share = top_count / games if games > 0 else 1.0

        adoption_tier = classify_adoption_tier(
            matches=games,
            unique_players=unique_players,
            top_player_share=top_player_share,
        )
        # Quarantine 1-2 player or single-player-dominated experimental brews from the
        # primary competitive corpus unless explicitly requested.
        if (
            has_player_tags
            and not include_experimental
            and (
                unique_players is None
                or top_player_share is None
                or unique_players < min_unique_players
                or top_player_share > max_top_player_share
                or adoption_tier == "experimental"
            )
        ):
            continue

        war_matches: int | None = core_war_matches[card_ids] if has_mode_meta else None
        mode_breakdown_json = (
            json.dumps(dict(sorted(core_modes[card_ids].items())))
            if has_mode_meta
            else "{}"
        )

        # Canonical variant: highest variant_games, then highest variant_wins, then lexicographic.
        best_variant = min(
            core_variants[card_ids].items(),
            key=lambda item: (-item[1][1], -item[1][0], item[0]),
        )[0]
        evo_ids, hero_ids, tower_id = best_variant
        key = (card_ids, evo_ids, hero_ids, tower_id)
        smoothed = empirical_bayes_win_rate(wins, games)
        records.append(
            {
                "deck_id": _deck_id_from_key(key),
                "card_ids": list(card_ids),
                "required_evo_card_ids": list(evo_ids),
                "required_hero_card_ids": list(hero_ids),
                "tower_troop_id": tower_id,
                "archetype": classify_deck_archetype(card_ids).value,
                "wins": wins,
                "matches": games,
                "raw_win_rate": wins / games,
                "smoothed_win_rate": smoothed,
                "unique_players": unique_players,
                "top_player_share": top_player_share,
                "war_matches": war_matches,
                "mode_breakdown": mode_breakdown_json,
                "adoption_tier": adoption_tier,
            }
        )

    if not records:
        return pd.DataFrame(columns=_CORPUS_COLUMNS)

    raw_corpus = pd.DataFrame(records)
    temp_decks = [meta_deck_from_record(row) for row in raw_corpus.to_dict(orient="records")]
    pop_quality = compute_corpus_percentiles(temp_decks)
    raw_corpus["_quality"] = [pop_quality[str(did)] for did in raw_corpus["deck_id"]]
    # Retain breadth- and volume-stabilized top decks so proven staples outrank
    # low-adoption streaks or one-trick experiments.
    corpus = (
        raw_corpus.sort_values(
            ["_quality", "smoothed_win_rate", "matches", "deck_id"],
            ascending=[False, False, False, True],
        )
        .drop(columns=["_quality"])
        .head(top_n)
        .reset_index(drop=True)
    )
    return corpus


def load_meta_decks_parquet(path: Path) -> list[MetaDeck]:
    """Load ``MetaDeck`` models from a ``meta_decks.parquet`` artifact."""
    df = pd.read_parquet(path)
    return [meta_deck_from_record(row) for row in df.to_dict(orient="records")]


@app.command()
def main(
    input_path: Annotated[
        Path,
        typer.Option("--input", "-i", help="Input matches Parquet path."),
    ] = _DEFAULT_INPUT,
    output_path: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output meta decks Parquet path."),
    ] = _DEFAULT_OUTPUT,
    pool: Annotated[
        str,
        typer.Option(
            "--pool",
            help="Match pool to aggregate ('equal_level', 'unequal_level', 'all').",
        ),
    ] = "equal_level",
    min_games: Annotated[
        int,
        typer.Option("--min-games", min=1, help="Minimum appearances for a deck to be kept."),
    ] = 25,
    min_unique_players: Annotated[
        int,
        typer.Option(
            "--min-unique-players",
            min=1,
            help="Minimum distinct players piloting a core (when tags are present).",
        ),
    ] = 3,
    max_top_player_share: Annotated[
        float,
        typer.Option(
            "--max-top-player-share",
            min=0.05,
            max=1.0,
            help="Maximum fraction of a core's matches from one player (when tags are present).",
        ),
    ] = EXPERIMENTAL_MIN_TOP_PLAYER_SHARE,
    include_experimental: Annotated[
        bool,
        typer.Option(
            "--include-experimental",
            help="Retain experimental (1-2 player / concentrated) cores in the output corpus.",
        ),
    ] = False,
    top_n: Annotated[
        int,
        typer.Option("--top-n", min=1, help="Maximum number of decks to retain."),
    ] = 1000,
) -> None:
    """Build data/meta_decks.parquet from crawled competitive matches."""
    if not input_path.exists():
        typer.echo(f"Input Parquet not found: {input_path}", err=True)
        raise typer.Exit(code=1)

    matches_df = pd.read_parquet(input_path)
    pool_filter = None if pool == "all" else pool
    corpus_df = build_meta_corpus(
        matches_df,
        pool_filter=pool_filter,
        min_games=min_games,
        min_unique_players=min_unique_players,
        max_top_player_share=max_top_player_share,
        include_experimental=include_experimental,
        top_n=top_n,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    corpus_df.to_parquet(output_path, index=False)
    tier_counts = (
        corpus_df["adoption_tier"].value_counts().to_dict()
        if "adoption_tier" in corpus_df.columns and not corpus_df.empty
        else {}
    )
    typer.echo(
        f"Wrote {len(corpus_df)} meta decks to {output_path} "
        f"(from {len(matches_df)} matches, pool={pool}, min_games={min_games}, "
        f"min_unique_players={min_unique_players}, tiers={tier_counts})."
    )


if __name__ == "__main__":
    app()

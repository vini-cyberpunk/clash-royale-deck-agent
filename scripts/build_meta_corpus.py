#!/usr/bin/env python3
"""Aggregate deduplicated match Parquet rows into a ranked meta-deck corpus."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from cr_agent.domain.cards import classify_deck_archetype
from cr_agent.scoring.evaluator import MetaDeck, empirical_bayes_win_rate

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


def build_meta_corpus(
    matches_df: pd.DataFrame,
    *,
    pool_filter: str | None = "equal_level",
    min_games: int = 10,
    top_n: int = 1000,
) -> pd.DataFrame:
    """Aggregate win/game counts per canonical 8-card core and pick its top variant."""
    if matches_df.empty:
        return pd.DataFrame(
            columns=[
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
            ]
        )

    filtered = (
        matches_df[matches_df["pool"] == pool_filter]
        if pool_filter is not None and "pool" in matches_df.columns
        else matches_df
    )
    core_totals: dict[tuple[int, ...], list[int]] = defaultdict(lambda: [0, 0])
    core_variants: dict[tuple[int, ...], dict[VariantKey, list[int]]] = defaultdict(
        lambda: defaultdict(lambda: [0, 0])
    )

    for row in filtered.itertuples(index=False):
        winner = int(row.winner)  # type: ignore[arg-type]
        core_a = _canonical_core_key(list(row.deck_a))  # type: ignore[arg-type]
        variant_a = _canonical_variant_key(
            list(row.evo_a),  # type: ignore[arg-type]
            list(row.hero_a),  # type: ignore[arg-type]
            int(row.tower_a),  # type: ignore[arg-type]
        )
        core_b = _canonical_core_key(list(row.deck_b))  # type: ignore[arg-type]
        variant_b = _canonical_variant_key(
            list(row.evo_b),  # type: ignore[arg-type]
            list(row.hero_b),  # type: ignore[arg-type]
            int(row.tower_b),  # type: ignore[arg-type]
        )
        core_totals[core_a][0] += winner
        core_totals[core_a][1] += 1
        core_variants[core_a][variant_a][0] += winner
        core_variants[core_a][variant_a][1] += 1

        core_totals[core_b][0] += 1 - winner
        core_totals[core_b][1] += 1
        core_variants[core_b][variant_b][0] += 1 - winner
        core_variants[core_b][variant_b][1] += 1

    records: list[dict[str, object]] = []
    for card_ids, (wins, games) in core_totals.items():
        if games < min_games:
            continue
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
            }
        )

    if not records:
        return pd.DataFrame(
            columns=[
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
            ]
        )

    corpus = (
        pd.DataFrame(records)
        .sort_values(["smoothed_win_rate", "matches", "deck_id"], ascending=[False, False, True])
        .head(top_n)
        .reset_index(drop=True)
    )
    return corpus


def load_meta_decks_parquet(path: Path) -> list[MetaDeck]:
    """Load ``MetaDeck`` models from a ``meta_decks.parquet`` artifact."""
    df = pd.read_parquet(path)
    decks: list[MetaDeck] = []
    for row in df.to_dict(orient="records"):
        deck_id = str(row["deck_id"])
        archetype = str(row["archetype"])
        decks.append(
            MetaDeck(
                deck_id=deck_id,
                name=f"{archetype.replace('_', ' ').title()} ({deck_id[-6:]})",
                card_ids=tuple(int(c) for c in row["card_ids"]),
                tower_troop_id=int(row["tower_troop_id"]),
                wins=int(row["wins"]),
                matches=int(row["matches"]),
                archetype=None,
                required_evo_card_ids=tuple(int(c) for c in row["required_evo_card_ids"]),
                required_hero_card_ids=tuple(int(c) for c in row["required_hero_card_ids"]),
            )
        )
    return decks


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
    ] = 10,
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
        top_n=top_n,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    corpus_df.to_parquet(output_path, index=False)
    typer.echo(
        f"Wrote {len(corpus_df)} meta decks to {output_path} "
        f"(from {len(matches_df)} matches, pool={pool}, min_games={min_games})."
    )


if __name__ == "__main__":
    app()

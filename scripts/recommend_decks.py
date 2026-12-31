#!/usr/bin/env python3
"""CLI to recommend Top-K disjoint 4-deck sets from a meta-deck corpus."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from cr_agent.domain.cards import TOWER_TROOP_NAMES, get_card_metadata
from cr_agent.ml.validity_gate import HybridSynergyScorer
from cr_agent.models.clash import BattleLogEntry, PlayerProfile
from cr_agent.optimizer.candidates import expand_corpus_with_safe_variants
from cr_agent.optimizer.solver import (
    GameFormat,
    OptimizationResult,
    OptimizerConfig,
    disambiguate_deck_names,
    humanize_deck_name,
    load_seed_meta_decks,
    optimize_deck_sets,
    order_deck_slots,
)
from cr_agent.profiler.playstyle import profile_playstyle
from cr_agent.scoring.evaluator import (
    DeckScoreBreakdown,
    MetaDeck,
    ScoringMode,
    SynergyScorer,
)

app = typer.Typer(
    add_completion=False,
    help="Recommend optimal Clash Royale decks for Ladder, Seasonal Arena, or Clan War.",
)

_DEFAULT_PLAYER_JSON = Path("tests/fixtures/player.json")
_DEFAULT_BATTLELOG_JSON = Path("tests/fixtures/battlelog.json")
_DEFAULT_META_DECKS = Path("data/meta_decks.parquet")
_DEFAULT_SYNERGY_MODEL = Path("models/synergy_lgbm.joblib")
_DEFAULT_VALIDITY_GATE = Path("models/validity_gate.joblib")


def load_meta_decks(path: Path) -> list[MetaDeck]:
    """Load candidate ``MetaDeck`` models from a ``.parquet`` or ``.json`` corpus."""
    if path.suffix.lower() == ".json":
        return load_seed_meta_decks(path)

    df = pd.read_parquet(path)
    decks: list[MetaDeck] = []
    for row in df.to_dict(orient="records"):
        deck_id = str(row["deck_id"])
        archetype = str(row.get("archetype") or "hybrid")
        raw_name = row.get("name")
        card_ids = tuple(int(c) for c in row["card_ids"])
        name = (
            str(raw_name)
            if raw_name
            else humanize_deck_name(card_ids, archetype, deck_id)
        )
        decks.append(
            MetaDeck(
                deck_id=deck_id,
                name=name,
                card_ids=card_ids,
                tower_troop_id=int(row["tower_troop_id"]),
                wins=int(row["wins"]),
                matches=int(row["matches"]),
                archetype=None,
                required_evo_card_ids=tuple(int(c) for c in row["required_evo_card_ids"]),
                required_hero_card_ids=tuple(int(c) for c in row["required_hero_card_ids"]),
            )
        )
    return disambiguate_deck_names(decks)


def _resolve_synergy_scorer(
    synergy_model_path: Path | None,
    validity_gate_path: Path | None,
) -> tuple[SynergyScorer | None, str]:
    if synergy_model_path is None or validity_gate_path is None:
        return None, "Using DefaultSynergyScorer (no ML model paths supplied)."
    if synergy_model_path.exists() and validity_gate_path.exists():
        scorer = HybridSynergyScorer.from_paths(synergy_model_path, validity_gate_path)
        return (
            scorer,
            f"Using HybridSynergyScorer ({synergy_model_path} + {validity_gate_path}).",
        )
    missing = [str(p) for p in (synergy_model_path, validity_gate_path) if not p.exists()]
    return (
        None,
        f"Using DefaultSynergyScorer fallback (missing: {', '.join(missing)}).",
    )


def recommend_for_player(
    player_json: Path,
    battlelog_json: Path,
    meta_decks_path: Path,
    *,
    mode: ScoringMode = ScoringMode.BALANCED,
    game_format: GameFormat = GameFormat.CLAN_WAR,
    num_decks: int | None = None,
    exclude_current_deck: bool = False,
    excluded_cards: frozenset[int] = frozenset(),
    expand_variants: bool = False,
    top_k: int | None = None,
    max_per_archetype: int = 2,
    synergy_model_path: Path | None = _DEFAULT_SYNERGY_MODEL,
    validity_gate_path: Path | None = _DEFAULT_VALIDITY_GATE,
) -> tuple[OptimizationResult, PlayerProfile, str]:
    """Profile player, optionally expand safe 1-card variants, and solve deck sets."""
    player = PlayerProfile.model_validate(
        json.loads(player_json.read_text(encoding="utf-8"))
    )
    battlelog_raw = json.loads(battlelog_json.read_text(encoding="utf-8"))
    battlelog = [BattleLogEntry.model_validate(entry) for entry in battlelog_raw]
    decks = load_meta_decks(meta_decks_path)

    playstyle = profile_playstyle(player, battlelog)
    if expand_variants:
        decks = expand_corpus_with_safe_variants(
            decks,
            player,
            target_level=playstyle.target_level,
        )

    all_excluded = set(excluded_cards)
    if exclude_current_deck:
        current_ids = {card.id for card in player.current_deck}
        all_excluded.update(current_ids)
        typer.echo(f"Excluding {len(current_ids)} current-deck card(s).")

    effective_top_k = top_k if top_k is not None else 3
    synergy_scorer, scorer_note = _resolve_synergy_scorer(
        synergy_model_path,
        validity_gate_path,
    )
    result = optimize_deck_sets(
        decks,
        player,
        playstyle,
        config=OptimizerConfig(
            game_format=game_format,
            num_decks=num_decks,
            mode=mode,
            excluded_cards=frozenset(all_excluded),
            top_k=max(1, effective_top_k),
            max_per_archetype=max_per_archetype,
        ),
        synergy_scorer=synergy_scorer,
    )
    return result, player, scorer_note


def _format_card_label(
    card_id: int,
    deck: DeckScoreBreakdown,
    player_levels: dict[int, int],
) -> str:
    name = get_card_metadata(card_id).name
    tags: list[str] = []
    if card_id in player_levels:
        tags.append(f"Lv{player_levels[card_id]}")
    forms: list[str] = []
    if card_id in deck.active_evolutions:
        forms.append("EVO")
    if card_id in deck.active_heroes:
        forms.append("HERO")
    if forms:
        tags.append("+".join(forms))
    return f"{name} ({', '.join(tags)})" if tags else name


def format_recommendation(
    result: OptimizationResult,
    profile: PlayerProfile | None = None,
) -> str:
    """Format an ``OptimizationResult`` into a clean human-readable summary."""
    player_levels: dict[int, int] = {}
    tower_levels: dict[int, int] = {}
    if profile is not None:
        player_levels = {
            card.id: card.normalized_level
            for card in profile.cards
            if card.normalized_level is not None
        }
        tower_levels = {
            troop.id: troop.normalized_level
            for troop in profile.support_cards
            if troop.normalized_level is not None
        }

    lines: list[str] = [
        f"Solver status: {result.status} "
        f"(candidates={result.candidate_count}, feasible={result.feasible_count}, "
        f"solutions={len(result.solutions)})"
    ]
    for sol in result.solutions:
        s = sol.set_score
        if len(sol.decks) == 1:
            lines.append(
                f"\n=== Option #{sol.rank} | Q={s.total_score:.2f} "
                f"(unique_cards={sol.unique_card_count}) ==="
            )
        else:
            lines.append(
                f"\n=== Set #{sol.rank} | Q_set={s.total_score:.2f} "
                f"(mean={s.mean_score:.2f}, min={s.min_score:.2f}, "
                f"diversity={s.archetype_diversity:.2f}, unique_cards={sol.unique_card_count}) ==="
            )
        for idx, deck in enumerate(sol.decks, start=1):
            ordered_ids = order_deck_slots(
                deck.card_ids,
                active_evolutions=deck.active_evolutions,
                active_heroes=deck.active_heroes,
                champion_ids=[
                    cid for cid in deck.card_ids if get_card_metadata(cid).is_champion
                ],
            )
            card_names = ", ".join(
                _format_card_label(cid, deck, player_levels) for cid in ordered_ids
            )
            tower_name = TOWER_TROOP_NAMES.get(
                deck.tower_troop_id, f"Tower ({deck.tower_troop_id})"
            )
            if deck.tower_troop_id in tower_levels:
                tower_name = f"{tower_name} (Lv{tower_levels[deck.tower_troop_id]})"
            sub_tag = " [substituted]" if deck.is_substituted else ""
            lines.append(
                f"  Deck {idx}: {deck.name} [{deck.archetype.value}]{sub_tag} "
                f"| Q={deck.total_score:.2f} | elixir={deck.avg_elixir:.2f} "
                f"| tower={tower_name}"
            )
            lines.append(
                f"    Pillars: M={deck.meta_score:.2f} L={deck.level_score:.2f} "
                f"E={deck.evo_tower_score:.2f} A={deck.affinity_score:.2f} "
                f"S={deck.synergy_score:.2f}"
            )
            lines.append(f"    Cards: {card_names}")
            lines.append(f"    Copy: {sol.copy_urls[deck.deck_id]}")
    return "\n".join(lines)


@app.command()
def main(
    player_json: Annotated[
        Path,
        typer.Option("--player-json", help="Path to player profile JSON."),
    ] = _DEFAULT_PLAYER_JSON,
    battlelog_json: Annotated[
        Path,
        typer.Option("--battlelog-json", help="Path to player battlelog JSON."),
    ] = _DEFAULT_BATTLELOG_JSON,
    meta_decks: Annotated[
        Path,
        typer.Option("--meta-decks", help="Path to meta_decks.parquet or seed JSON corpus."),
    ] = _DEFAULT_META_DECKS,
    mode: Annotated[
        ScoringMode,
        typer.Option(
            "--mode",
            help="Scoring preset: balanced, general, ladder_push, or level_capped.",
        ),
    ] = ScoringMode.BALANCED,
    game_format: Annotated[
        GameFormat,
        typer.Option(
            "--format",
            help="Format: ladder (1 deck), seasonal_arena (2 decks), or clan_war (4 decks).",
        ),
    ] = GameFormat.CLAN_WAR,
    exclude_current_deck: Annotated[
        bool,
        typer.Option(
            "--exclude-current-deck",
            help="Exclude cards from the player's current in-game deck (e.g., Arena 1).",
        ),
    ] = False,
    expand_variants: Annotated[
        bool,
        typer.Option(
            "--expand-variants/--no-expand-variants",
            help="Generate safe role-equivalent 1-card variants for under-leveled slots.",
        ),
    ] = False,
    top_k: Annotated[
        int | None,
        typer.Option(
            "--top-k",
            min=1,
            help="Distinct diverse deck sets to return (default: 3).",
        ),
    ] = None,
    synergy_model: Annotated[
        Path,
        typer.Option(
            "--synergy-model",
            help="Optional LightGBM synergy model (.joblib) for HybridSynergyScorer.",
        ),
    ] = _DEFAULT_SYNERGY_MODEL,
    validity_gate: Annotated[
        Path,
        typer.Option(
            "--validity-gate",
            help="Optional DeckValidityGate (.joblib) for HybridSynergyScorer.",
        ),
    ] = _DEFAULT_VALIDITY_GATE,
) -> None:
    """Print Top-K optimal disjoint deck recommendations for the selected format."""
    for required_path in (player_json, battlelog_json, meta_decks):
        if not required_path.exists():
            typer.echo(f"Input file not found: {required_path}", err=True)
            raise typer.Exit(code=1)

    result, player, scorer_note = recommend_for_player(
        player_json,
        battlelog_json,
        meta_decks,
        mode=mode,
        game_format=game_format,
        exclude_current_deck=exclude_current_deck,
        expand_variants=expand_variants,
        top_k=top_k,
        synergy_model_path=synergy_model,
        validity_gate_path=validity_gate,
    )
    typer.echo(scorer_note)
    typer.echo(format_recommendation(result, profile=player))
    if not result.solutions:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()

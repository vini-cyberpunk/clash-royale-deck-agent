#!/usr/bin/env python3
"""Multi-player brutal benchmark CLI comparing CP-SAT vs. Greedy & Top-Meta baselines."""

from __future__ import annotations

import asyncio
import itertools
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Final

import pandas as pd
import typer

from cr_agent.api.client import ClashRoyaleAPIError, ClashRoyaleClient
from cr_agent.domain.cards import get_card_metadata
from cr_agent.domain.synergy import four_card_cycle_cost
from cr_agent.ml.validity_gate import HybridSynergyScorer
from cr_agent.models.clash import BattleLogEntry, PlayerProfile
from cr_agent.optimizer.candidates import expand_corpus_with_safe_variants
from cr_agent.optimizer.solver import (
    GameFormat,
    OptimizerConfig,
    load_seed_meta_decks,
    optimize_deck_sets,
)
from cr_agent.profiler.playstyle import profile_playstyle
from cr_agent.scoring.evaluator import (
    DeckScoreBreakdown,
    MetaDeck,
    ScoringMode,
    SynergyScorer,
    evaluate_corpus,
    score_deck_set,
)

app = typer.Typer(
    add_completion=False,
    help="Benchmark the deck optimizer across clan members vs. Greedy and Top-Meta baselines.",
)

_DEFAULT_SEED_TAG: Final[str] = "#PJ0JJYJGV"
_DEFAULT_META_DECKS: Final[Path] = Path("data/meta_decks.parquet")
_DEFAULT_SYNERGY_MODEL: Final[Path] = Path("models/synergy_lgbm.joblib")
_DEFAULT_VALIDITY_GATE: Final[Path] = Path("models/validity_gate.joblib")
_CONCURRENCY: Final[int] = 4
_TROPHY_BANDS: Final[tuple[str, ...]] = ("< 7k", "7k-11k", "11k+")


@dataclass(frozen=True)
class FormatMetrics:
    """Benchmark metrics for a single player and competitive format."""

    game_format: GameFormat
    feasible: bool
    status: str
    latency_ms: float
    q_set: float | None
    min_deck_score: float | None
    brick_prob: float | None
    cycle_cost: float | None
    win_con_deficit: int | None
    critical_breakpoints: int | None


@dataclass(frozen=True)
class BaselineComparison:
    """War 4-deck baseline scores (CP-SAT vs. Greedy vs. Naive Top-Meta)."""

    cpsat_q_set: float
    cpsat_min_deck: float
    cpsat_critical_bp: int
    greedy_q_set: float
    greedy_min_deck: float
    greedy_critical_bp: int
    top_meta_q_set: float
    top_meta_min_deck: float
    top_meta_critical_bp: int


@dataclass(frozen=True)
class PlayerBenchmarkRecord:
    """Complete benchmark outcome for one clan member."""

    tag: str
    name: str
    trophies: int
    target_level: float
    formats: dict[GameFormat, FormatMetrics]
    war_baselines: BaselineComparison | None


@dataclass(frozen=True)
class EdgeCase:
    """Notable optimizer edge case surfaced in the brutal benchmark summary."""

    tag: str
    name: str
    trophies: int
    game_format: GameFormat
    reason: str
    severity: tuple[int, int, float]


def trophy_band(trophies: int) -> str:
    """Map player trophies into one of the three benchmark reporting bands."""
    if trophies < 7000:
        return "< 7k"
    if trophies < 11000:
        return "7k-11k"
    return "11k+"


def compute_brick_probability(card_ids: Sequence[int]) -> float:
    """Return exact fraction of ``C(8, 4) = 70`` starting hands where all 4 cards cost >= 4."""
    if len(card_ids) < 4:
        return 0.0
    hands = list(itertools.combinations(card_ids, 4))
    bricked = 0
    for hand in hands:
        costs = [get_card_metadata(int(cid)).elixir_cost for cid in hand]
        if all(cost is not None and cost >= 4 for cost in costs):
            bricked += 1
    return bricked / float(len(hands))


def stratify_members_by_trophies(
    members: Sequence[Mapping[str, Any]],
    max_players: int,
) -> list[dict[str, Any]]:
    """Select up to ``max_players`` clan members evenly spanning lowest to highest trophies."""
    valid = [dict(m) for m in members if isinstance(m.get("tag"), str) and str(m["tag"]).strip()]
    valid.sort(key=lambda m: (int(m.get("trophies", 0)), str(m["tag"])))
    if max_players < 1 or not valid:
        return []
    if len(valid) <= max_players:
        return valid
    if max_players == 1:
        return [valid[len(valid) // 2]]

    n = len(valid)
    indices: list[int] = []
    seen: set[int] = set()
    for i in range(max_players):
        idx = round(i * (n - 1) / (max_players - 1))
        if idx not in seen:
            seen.add(idx)
            indices.append(idx)
    return [valid[idx] for idx in indices]


def _pick_disjoint(
    ordered: Sequence[DeckScoreBreakdown],
    num_decks: int,
) -> tuple[DeckScoreBreakdown, ...]:
    selected: list[DeckScoreBreakdown] = []
    used_cards: set[int] = set()
    for deck in ordered:
        deck_set = set(deck.card_ids)
        if deck_set & used_cards:
            continue
        selected.append(deck)
        used_cards.update(deck_set)
        if len(selected) >= num_decks:
            break
    return tuple(selected)


def select_greedy_disjoint(
    breakdowns: Sequence[DeckScoreBreakdown],
    num_decks: int = 4,
) -> tuple[DeckScoreBreakdown, ...]:
    """Greedy disjoint baseline: pick highest-``Q`` Deck 1, then best disjoint decks."""
    ordered = sorted(breakdowns, key=lambda b: (-b.total_score, b.deck_id))
    return _pick_disjoint(ordered, num_decks)


def select_top_meta_disjoint(
    breakdowns: Sequence[DeckScoreBreakdown],
    num_decks: int = 4,
) -> tuple[DeckScoreBreakdown, ...]:
    """Naive Top-Meta baseline: pick top disjoint decks by ``meta_score`` alone."""
    ordered = sorted(breakdowns, key=lambda b: (-b.meta_score, -b.total_score, b.deck_id))
    return _pick_disjoint(ordered, num_decks)


def count_critical_breakpoints(decks: Sequence[DeckScoreBreakdown]) -> int:
    """Sum critical breakpoint alerts across ``decks``."""
    return sum(
        deck.breakpoint_report.critical_count
        for deck in decks
        if deck.breakpoint_report is not None
    )


def compute_worst_win_con_deficit(
    decks: Sequence[DeckScoreBreakdown],
    player_levels: Mapping[int, int],
    target_level: float,
) -> int:
    """Return worst ``max(0, round(target_level) - norm_level)`` across win conditions."""
    target_int = round(target_level)
    worst = 0
    for deck in decks:
        for cid in deck.card_ids:
            if not get_card_metadata(cid).is_win_condition:
                continue
            norm_lvl = player_levels.get(cid)
            if norm_lvl is None:
                continue
            worst = max(worst, max(0, target_int - norm_lvl))
    return worst


def compute_percentile(values: Sequence[float], pct: float) -> float:
    """Return nearest-rank percentile ``pct`` (0..100) for ``values``."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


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
        name = (
            str(raw_name)
            if raw_name
            else f"{archetype.replace('_', ' ').title()} ({deck_id[-6:]})"
        )
        decks.append(
            MetaDeck(
                deck_id=deck_id,
                name=name,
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


def _resolve_synergy_scorer(
    synergy_model_path: Path | None,
    validity_gate_path: Path | None,
) -> SynergyScorer | None:
    if synergy_model_path is None or validity_gate_path is None:
        return None
    if synergy_model_path.exists() and validity_gate_path.exists():
        return HybridSynergyScorer.from_paths(synergy_model_path, validity_gate_path)
    return None


def evaluate_player_benchmark(
    player: PlayerProfile,
    battlelog: Sequence[BattleLogEntry],
    base_decks: Sequence[MetaDeck],
    *,
    mode: ScoringMode = ScoringMode.GENERAL,
    expand_variants: bool = False,
    synergy_scorer: SynergyScorer | None = None,
) -> PlayerBenchmarkRecord:
    """Run Ladder, Seasonal Arena, and War benchmarks plus War baselines for one player."""
    playstyle = profile_playstyle(player, battlelog)
    decks = (
        expand_corpus_with_safe_variants(
            base_decks,
            player,
            target_level=playstyle.target_level,
        )
        if expand_variants
        else list(base_decks)
    )
    player_levels = {
        card.id: card.normalized_level
        for card in player.cards
        if card.normalized_level is not None
    }

    formats: dict[GameFormat, FormatMetrics] = {}
    war_solution_decks: tuple[DeckScoreBreakdown, ...] = ()
    for fmt in (GameFormat.LADDER, GameFormat.SEASONAL_ARENA, GameFormat.CLAN_WAR):
        t0 = time.perf_counter()
        result = optimize_deck_sets(
            decks,
            player,
            playstyle,
            config=OptimizerConfig(game_format=fmt, mode=mode, top_k=1),
            synergy_scorer=synergy_scorer,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if result.solutions:
            sol = result.solutions[0]
            brick_probs = [compute_brick_probability(d.card_ids) for d in sol.decks]
            cycle_costs = [four_card_cycle_cost(d.card_ids) for d in sol.decks]
            if fmt is GameFormat.CLAN_WAR:
                war_solution_decks = sol.decks
            formats[fmt] = FormatMetrics(
                game_format=fmt,
                feasible=True,
                status=result.status,
                latency_ms=latency_ms,
                q_set=sol.set_score.total_score,
                min_deck_score=sol.set_score.min_score,
                brick_prob=max(brick_probs),
                cycle_cost=sum(cycle_costs) / len(cycle_costs),
                win_con_deficit=compute_worst_win_con_deficit(
                    sol.decks,
                    player_levels,
                    playstyle.target_level,
                ),
                critical_breakpoints=count_critical_breakpoints(sol.decks),
            )
        else:
            formats[fmt] = FormatMetrics(
                game_format=fmt,
                feasible=False,
                status=result.status,
                latency_ms=latency_ms,
                q_set=None,
                min_deck_score=None,
                brick_prob=None,
                cycle_cost=None,
                win_con_deficit=None,
                critical_breakpoints=None,
            )

    war_baselines: BaselineComparison | None = None
    if len(war_solution_decks) == 4:
        feasible_breakdowns, _ = evaluate_corpus(
            decks,
            player,
            playstyle,
            mode=mode,
            synergy_scorer=synergy_scorer,
        )
        greedy = select_greedy_disjoint(feasible_breakdowns, 4)
        top_meta = select_top_meta_disjoint(feasible_breakdowns, 4)
        if len(greedy) == 4 and len(top_meta) == 4:
            cp_score = score_deck_set(war_solution_decks)
            greedy_score = score_deck_set(greedy)
            meta_score = score_deck_set(top_meta)
            war_baselines = BaselineComparison(
                cpsat_q_set=cp_score.total_score,
                cpsat_min_deck=cp_score.min_score,
                cpsat_critical_bp=count_critical_breakpoints(war_solution_decks),
                greedy_q_set=greedy_score.total_score,
                greedy_min_deck=greedy_score.min_score,
                greedy_critical_bp=count_critical_breakpoints(greedy),
                top_meta_q_set=meta_score.total_score,
                top_meta_min_deck=meta_score.min_score,
                top_meta_critical_bp=count_critical_breakpoints(top_meta),
            )

    return PlayerBenchmarkRecord(
        tag=player.tag,
        name=player.name,
        trophies=player.trophies,
        target_level=playstyle.target_level,
        formats=formats,
        war_baselines=war_baselines,
    )


def find_worst_edge_cases(
    records: Sequence[PlayerBenchmarkRecord],
    limit: int = 3,
) -> list[EdgeCase]:
    """Return top ``limit`` worst edge cases (INFEASIBLE, wc_def >= 3, or brick >= 0.15)."""
    cases: list[EdgeCase] = []
    for rec in records:
        for fmt, fm in rec.formats.items():
            if not fm.feasible:
                cases.append(
                    EdgeCase(
                        tag=rec.tag,
                        name=rec.name,
                        trophies=rec.trophies,
                        game_format=fmt,
                        reason=f"{fm.status}",
                        severity=(3, 0, 0.0),
                    )
                )
                continue
            reasons: list[str] = []
            wc_def = fm.win_con_deficit or 0
            brick = fm.brick_prob or 0.0
            if wc_def >= 3:
                reasons.append(f"win_con_deficit={wc_def}")
            if brick >= 0.15:
                reasons.append(f"brick_prob={brick:.3f}")
            if reasons:
                cases.append(
                    EdgeCase(
                        tag=rec.tag,
                        name=rec.name,
                        trophies=rec.trophies,
                        game_format=fmt,
                        reason=", ".join(reasons),
                        severity=(2 if wc_def >= 3 else 1, wc_def, brick),
                    )
                )
    cases.sort(key=lambda c: c.severity, reverse=True)
    return cases[:limit]


def format_benchmark_report(records: Sequence[PlayerBenchmarkRecord]) -> str:
    """Format trophy-band summary, War baseline lift, and worst edge cases."""
    lines: list[str] = []
    lines.append(f"Brutal Benchmark Report ({len(records)} player(s))")
    lines.append("=" * 92)
    lines.append(
        f"{'Band':<8} {'N':>2}  {'Lad%':>5} {'Sea%':>5} {'War%':>5}  "
        f"{'p50ms':>6} {'p95ms':>6}  {'Brick':>6} {'Cycle':>5} {'WCDef':>5} {'CritBP':>6}"
    )
    lines.append("-" * 92)

    groups: list[tuple[str, list[PlayerBenchmarkRecord]]] = [
        (band, [r for r in records if trophy_band(r.trophies) == band])
        for band in _TROPHY_BANDS
    ]
    groups.append(("ALL", list(records)))

    for label, group in groups:
        if not group:
            continue
        n = len(group)
        lad_ok = sum(1 for r in group if r.formats[GameFormat.LADDER].feasible) / n * 100.0
        sea_ok = (
            sum(1 for r in group if r.formats[GameFormat.SEASONAL_ARENA].feasible) / n * 100.0
        )
        war_ok = sum(1 for r in group if r.formats[GameFormat.CLAN_WAR].feasible) / n * 100.0

        all_lat = [fm.latency_ms for r in group for fm in r.formats.values()]
        feasible_fms = [fm for r in group for fm in r.formats.values() if fm.feasible]
        mean_brick = (
            sum(fm.brick_prob or 0.0 for fm in feasible_fms) / len(feasible_fms)
            if feasible_fms
            else 0.0
        )
        mean_cycle = (
            sum(fm.cycle_cost or 0.0 for fm in feasible_fms) / len(feasible_fms)
            if feasible_fms
            else 0.0
        )
        mean_wc = (
            sum(fm.win_con_deficit or 0 for fm in feasible_fms) / len(feasible_fms)
            if feasible_fms
            else 0.0
        )
        mean_bp = (
            sum(fm.critical_breakpoints or 0 for fm in feasible_fms) / len(feasible_fms)
            if feasible_fms
            else 0.0
        )
        lines.append(
            f"{label:<8} {n:>2}  {lad_ok:>4.0f}% {sea_ok:>4.0f}% {war_ok:>4.0f}%  "
            f"{compute_percentile(all_lat, 50):>6.1f} {compute_percentile(all_lat, 95):>6.1f}  "
            f"{mean_brick:>6.3f} {mean_cycle:>5.2f} {mean_wc:>5.2f} {mean_bp:>6.2f}"
        )

    war_rows = [r.war_baselines for r in records if r.war_baselines is not None]
    lines.append("")
    lines.append(f"War 4-Deck Baseline Lift (n={len(war_rows)})")
    lines.append("-" * 64)
    if war_rows:
        cnt = float(len(war_rows))
        lines.append(f"{'Method':<14} {'Mean Q_set':>12} {'Mean MinDeck':>14} {'Mean CritBP':>14}")
        lines.append(
            f"{'CP-SAT':<14} "
            f"{sum(w.cpsat_q_set for w in war_rows) / cnt:>12.2f} "
            f"{sum(w.cpsat_min_deck for w in war_rows) / cnt:>14.2f} "
            f"{sum(w.cpsat_critical_bp for w in war_rows) / cnt:>14.2f}"
        )
        lines.append(
            f"{'Greedy':<14} "
            f"{sum(w.greedy_q_set for w in war_rows) / cnt:>12.2f} "
            f"{sum(w.greedy_min_deck for w in war_rows) / cnt:>14.2f} "
            f"{sum(w.greedy_critical_bp for w in war_rows) / cnt:>14.2f}"
        )
        lines.append(
            f"{'Top-Meta':<14} "
            f"{sum(w.top_meta_q_set for w in war_rows) / cnt:>12.2f} "
            f"{sum(w.top_meta_min_deck for w in war_rows) / cnt:>14.2f} "
            f"{sum(w.top_meta_critical_bp for w in war_rows) / cnt:>14.2f}"
        )
    else:
        lines.append("No players had a complete 4-deck War comparison.")

    lines.append("")
    lines.append("Top 3 Worst Edge Cases")
    lines.append("-" * 64)
    edge_cases = find_worst_edge_cases(records, limit=3)
    if edge_cases:
        for idx, case in enumerate(edge_cases, start=1):
            lines.append(
                f"  {idx}. {case.name} ({case.tag}, {case.trophies} trophies) "
                f"[{case.game_format.value}]: {case.reason}"
            )
    else:
        lines.append("  None! Zero INFEASIBLE, win_con_deficit >= 3, or brick_prob >= 0.15.")
    return "\n".join(lines)


async def fetch_clan_benchmark_inputs(
    seed_tag: str,
    max_players: int,
    *,
    concurrency: int = _CONCURRENCY,
) -> list[tuple[PlayerProfile, list[BattleLogEntry]]]:
    """Fetch seed player's clan members stratified by trophies with profile + battlelog."""
    sem = asyncio.Semaphore(max(1, concurrency))
    async with ClashRoyaleClient() as client:
        seed_raw = await client.get_player_raw(seed_tag)
        clan_obj = seed_raw.get("clan")
        if not isinstance(clan_obj, dict) or not isinstance(clan_obj.get("tag"), str):
            raise ClashRoyaleAPIError(f"Seed player {seed_tag} is not in a clan.")
        clan_tag = str(clan_obj["tag"])
        members = await client.get_clan_members_raw(clan_tag)
        selected = stratify_members_by_trophies(members, max_players)

        async def _fetch_one(member: dict[str, Any]) -> tuple[PlayerProfile, list[BattleLogEntry]]:
            tag = str(member["tag"])
            async with sem:
                profile = await client.get_player(tag)
                battlelog = await client.get_battlelog(tag)
                return profile, battlelog

        return await asyncio.gather(*(_fetch_one(m) for m in selected))


@app.command()
def main(
    seed_tag: Annotated[
        str,
        typer.Option("--seed-tag", help="Seed player tag whose clan members are benchmarked."),
    ] = _DEFAULT_SEED_TAG,
    max_players: Annotated[
        int,
        typer.Option("--max-players", min=1, help="Max stratified clan members to evaluate."),
    ] = 20,
    mode: Annotated[
        ScoringMode,
        typer.Option(
            "--mode",
            help="Scoring mode: general, high_ladder, or ladder_push.",
        ),
    ] = ScoringMode.GENERAL,
    expand_variants: Annotated[
        bool,
        typer.Option(
            "--expand-variants/--no-expand-variants",
            help="Enable safe 1-card variant expansion during benchmarking.",
        ),
    ] = False,
    meta_decks: Annotated[
        Path,
        typer.Option("--meta-decks", help="Path to meta_decks.parquet or seed JSON corpus."),
    ] = _DEFAULT_META_DECKS,
    synergy_model: Annotated[
        Path,
        typer.Option("--synergy-model", help="Optional LightGBM synergy model (.joblib)."),
    ] = _DEFAULT_SYNERGY_MODEL,
    validity_gate: Annotated[
        Path,
        typer.Option("--validity-gate", help="Optional DeckValidityGate (.joblib)."),
    ] = _DEFAULT_VALIDITY_GATE,
) -> None:
    """Benchmark CP-SAT vs. Greedy and Top-Meta baselines across real clan players."""
    if not meta_decks.exists():
        typer.echo(f"Meta-deck corpus not found: {meta_decks}", err=True)
        raise typer.Exit(code=1)

    base_decks = load_meta_decks(meta_decks)
    scorer = _resolve_synergy_scorer(synergy_model, validity_gate)
    inputs = asyncio.run(fetch_clan_benchmark_inputs(seed_tag, max_players))
    if not inputs:
        typer.echo("No clan members fetched.", err=True)
        raise typer.Exit(code=1)

    records = [
        evaluate_player_benchmark(
            profile,
            battlelog,
            base_decks,
            mode=mode,
            expand_variants=expand_variants,
            synergy_scorer=scorer,
        )
        for profile, battlelog in inputs
    ]
    typer.echo(format_benchmark_report(records))


if __name__ == "__main__":
    app()

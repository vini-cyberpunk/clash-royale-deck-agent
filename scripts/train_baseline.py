#!/usr/bin/env python3
"""Train pure-CPU Model A (bilinear default or LightGBM) + Model B baselines and report metrics."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Annotated, Any, Literal

import pandas as pd
import typer

from cr_agent.ml.bilinear import SkewSymmetricBilinearModel
from cr_agent.ml.evaluation import run_error_analysis
from cr_agent.ml.level_calibrator import CalibratorBackend, LevelCalibratorModel
from cr_agent.ml.synergy_lgbm import CalibrationMethod, SynergyLightGBMModel
from cr_agent.ml.validity_gate import DeckValidityGate, HybridSynergyScorer
from cr_agent.optimizer.solver import load_seed_meta_decks
from cr_agent.scoring.evaluator import MetaDeck

ModelArch = Literal["bilinear", "lgbm"]

app = typer.Typer(
    add_completion=False,
    help="Train Model A (equal-level synergy) and Model B (level calibrator) on Parquet matches.",
)

_DEFAULT_MATCHES = Path("data/raw/matches.parquet")
_DEFAULT_META_PARQUET = Path("data/meta_decks.parquet")
_DEFAULT_MODELS_DIR = Path("models")


def _fmt_metric(val: float) -> str:
    if math.isnan(val):
        return "n/a"
    return f"{val:.4f}"


def _load_meta_decks_for_benchmark(meta_parquet: Path) -> list[MetaDeck]:
    if meta_parquet.exists():
        df = pd.read_parquet(meta_parquet)
        if not df.empty:
            decks: list[MetaDeck] = []
            for row in df.head(200).to_dict(orient="records"):
                deck_id = str(row["deck_id"])
                decks.append(
                    MetaDeck(
                        deck_id=deck_id,
                        name=deck_id,
                        card_ids=tuple(int(c) for c in row["card_ids"]),
                        tower_troop_id=int(row["tower_troop_id"]),
                        wins=int(row["wins"]),
                        matches=int(row["matches"]),
                        required_evo_card_ids=tuple(int(c) for c in row["required_evo_card_ids"]),
                        required_hero_card_ids=tuple(int(c) for c in row["required_hero_card_ids"]),
                    )
                )
            return decks
    return load_seed_meta_decks()


def _print_report(report: dict[str, Any]) -> None:
    typer.echo("\n=== Phase 3A Error Analysis Report ===")
    for section, label in (
        ("model_a_equal_val", "Model A (Equal-Level Val)"),
        ("model_a_on_unequal_val", "Model A only (Unequal-Level Val)"),
        ("model_b_unequal_val", "Model B (Unequal-Level Val)"),
    ):
        metrics = report.get(section) or {}
        if not metrics:
            continue
        typer.echo(
            f"{label}: n={int(metrics['n'])} "
            f"log_loss={_fmt_metric(metrics['log_loss'])} "
            f"brier={_fmt_metric(metrics['brier'])} "
            f"ece={_fmt_metric(metrics['ece'])} "
            f"auroc={_fmt_metric(metrics['auroc'])}"
        )

    ab = report.get("anti_bullshit") or {}
    if ab:
        typer.echo(
            f"Anti-Bullshit Check: AUROC={_fmt_metric(ab['auroc'])} "
            f"(real_mean={ab['real_mean_score']:.4f} [n={ab['n_real']}], "
            f"broken_mean={ab['broken_mean_score']:.4f} [n={ab['n_broken']}])"
        )

    for slice_name, buckets in (report.get("slices") or {}).items():
        typer.echo(f"\nSlice: {slice_name}")
        for bucket, metrics in buckets.items():
            typer.echo(
                f"  {bucket:<14} n={int(metrics['n']):<5} "
                f"log_loss={_fmt_metric(metrics['log_loss'])} "
                f"ece={_fmt_metric(metrics['ece'])} "
                f"auroc={_fmt_metric(metrics['auroc'])}"
            )


def train_and_evaluate(
    matches_df: pd.DataFrame,
    meta_decks: list[MetaDeck],
    *,
    models_dir: Path = _DEFAULT_MODELS_DIR,
    val_fraction: float = 0.2,
    model_arch: ModelArch = "bilinear",
    calibration_method: CalibrationMethod = "temperature",
    calibrator_backend: CalibratorBackend = "logistic",
) -> dict[str, Any]:
    """Train Model A + optional Model B, save artifacts, and return the error report.

    The default ``bilinear`` architecture learns a strictly anti-symmetric skew-symmetric
    card-vs-card counter matrix with a 3-way chronological ``train / cal / untouched test``
    split, keeping ``synergy_lgbm.joblib`` as the artifact filename for compatibility.
    """
    equal_df = matches_df[matches_df["pool"] == "equal_level"].reset_index(drop=True)
    unequal_df = matches_df[matches_df["pool"] == "unequal_level"].reset_index(drop=True)

    if equal_df.empty:
        raise ValueError("No equal_level matches found; cannot train Model A")

    model_a: SkewSymmetricBilinearModel | SynergyLightGBMModel
    if model_arch == "bilinear":
        model_a = SkewSymmetricBilinearModel()
        train_equal_df, val_equal_df = model_a.fit(equal_df, val_fraction=val_fraction)
    else:
        model_a = SynergyLightGBMModel(calibration_method=calibration_method)
        train_equal_df, val_equal_df = model_a.fit(equal_df, val_fraction=val_fraction)
    model_a.save(models_dir / "synergy_lgbm.joblib")

    validity_gate = DeckValidityGate()
    validity_gate.fit(train_equal_df)
    validity_gate.save(models_dir / "validity_gate.joblib")
    hybrid_scorer = HybridSynergyScorer(model_a, validity_gate)

    model_b: LevelCalibratorModel | None = None
    val_unequal_df = pd.DataFrame()
    if not unequal_df.empty:
        model_b = LevelCalibratorModel(model_a, backend=calibrator_backend)
        _, val_unequal_df = model_b.fit(unequal_df, val_fraction=val_fraction)
        model_b.save(models_dir / "level_calibrator.joblib")

    report = run_error_analysis(
        hybrid_scorer,
        model_b,
        val_equal_df,
        val_unequal_df,
        meta_decks,
        seen_deck_keys=model_a.seen_deck_keys,
    )
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "error_analysis.json").write_text(
        json.dumps(report, indent=2, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    return report


@app.command()
def main(
    matches_path: Annotated[
        Path,
        typer.Option("--matches", "-m", help="Input matches Parquet path."),
    ] = _DEFAULT_MATCHES,
    meta_decks_path: Annotated[
        Path,
        typer.Option(
            "--meta-decks",
            help="Optional meta_decks.parquet for anti-bullshit benchmark.",
        ),
    ] = _DEFAULT_META_PARQUET,
    models_dir: Annotated[
        Path,
        typer.Option("--models-dir", "-o", help="Directory for joblib models and JSON report."),
    ] = _DEFAULT_MODELS_DIR,
    val_fraction: Annotated[
        float,
        typer.Option("--val-fraction", min=0.05, max=0.5, help="Temporal validation fraction."),
    ] = 0.2,
    model_arch: Annotated[
        ModelArch,
        typer.Option(
            "--arch",
            help="Model A architecture ('bilinear' [default] or 'lgbm').",
        ),
    ] = "bilinear",
    calibration: Annotated[
        CalibrationMethod,
        typer.Option(
            "--calibration",
            help="LightGBM calibration method ('temperature' or 'isotonic').",
        ),
    ] = "temperature",
    calibrator_backend: Annotated[
        CalibratorBackend,
        typer.Option("--calibrator-backend", help="Model B backend ('logistic' or 'lightgbm')."),
    ] = "logistic",
) -> None:
    """Train Model A + Model B and emit JSON + terminal Error Analysis Report."""
    if not matches_path.exists():
        typer.echo(f"Matches Parquet not found: {matches_path}", err=True)
        raise typer.Exit(code=1)

    matches_df = pd.read_parquet(matches_path)
    meta_decks = _load_meta_decks_for_benchmark(meta_decks_path)
    report = train_and_evaluate(
        matches_df,
        meta_decks,
        models_dir=models_dir,
        val_fraction=val_fraction,
        model_arch=model_arch,
        calibration_method=calibration,
        calibrator_backend=calibrator_backend,
    )
    _print_report(report)
    typer.echo(f"\nSaved artifacts to {models_dir}/")


if __name__ == "__main__":
    app()

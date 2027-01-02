#!/usr/bin/env python3
"""Quality-gated daily meta corpus & ML artifact refresh pipeline.

Orchestrates:
  1. ``collect_matches`` -> deduplicated competitive matches Parquet.
  2. ``build_meta_corpus`` -> ``data/meta_decks.parquet``.
  3. ``train_baseline`` -> ``models/synergy_lgbm.joblib`` + ``models/validity_gate.joblib``
     + error analysis report.

Enforces strict fail-closed quality gates BEFORE modifying ``artifacts/``:
  - ``meta_deck_count >= 150``
  - ``equal_level.auroc >= 0.54``
  - ``equal_level.ece <= 0.03``
  - ``anti_bullshit.auroc >= 0.95``
"""

from __future__ import annotations

import asyncio
import json
import math
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Final

import pandas as pd
import sklearn
import typer

SCRIPTS_DIR: Final[Path] = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_meta_corpus import build_meta_corpus, load_meta_decks_parquet  # noqa: E402
from collect_matches import crawl_matches  # noqa: E402
from cr_agent.scoring.evaluator import MetaDeck  # noqa: E402
from train_baseline import train_and_evaluate  # noqa: E402

app = typer.Typer(
    add_completion=False,
    help="Refresh live meta corpus and ML artifacts behind strict quality gates.",
)

DEFAULT_MATCHES_PATH: Final[Path] = Path("data/raw/matches.parquet")
DEFAULT_META_PATH: Final[Path] = Path("data/meta_decks.parquet")
DEFAULT_MODELS_DIR: Final[Path] = Path("models")
DEFAULT_ARTIFACTS_DIR: Final[Path] = Path("artifacts")
DEFAULT_ROLLING_DAYS: Final[int] = 14

MIN_META_DECKS: Final[int] = 150
MIN_MATCHUP_AUROC: Final[float] = 0.54
MAX_MATCHUP_ECE: Final[float] = 0.03
MIN_ANTI_BULLSHIT_AUROC: Final[float] = 0.95
MIN_MODEL_B_SAMPLES: Final[int] = 200
MIN_MODEL_B_AUROC: Final[float] = 0.54
MAX_MODEL_B_ECE: Final[float] = 0.06

REQUIRED_ARTIFACT_FILES: Final[tuple[str, ...]] = (
    "meta_decks.parquet",
    "synergy_lgbm.joblib",
    "validity_gate.joblib",
)


@dataclass(frozen=True)
class QualityGateThresholds:
    """Fail-closed thresholds required before promoting refreshed artifacts."""

    min_meta_decks: int = MIN_META_DECKS
    min_matchup_auroc: float = MIN_MATCHUP_AUROC
    max_matchup_ece: float = MAX_MATCHUP_ECE
    min_anti_bullshit_auroc: float = MIN_ANTI_BULLSHIT_AUROC


@dataclass(frozen=True)
class RefreshResult:
    """Outcome summary returned by :func:`refresh_artifacts`."""

    promoted: bool
    gate_failures: tuple[str, ...]
    metadata: dict[str, Any] | None = None


def _as_finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def validate_corpus_provenance_schema(
    matches_df: pd.DataFrame,
    corpus_df: pd.DataFrame,
) -> list[str]:
    """Ensure player-breadth provenance columns exist when raw matches carry player tags."""
    if matches_df.empty or not {"tag_a", "tag_b"}.issubset(matches_df.columns):
        return []
    failures: list[str] = []
    required_cols = ("unique_players", "adoption_tier")
    missing = [col for col in required_cols if col not in corpus_df.columns]
    if missing:
        failures.append(f"missing_provenance_columns={missing}")
        return failures
    if not corpus_df.empty:
        if corpus_df["unique_players"].isna().all():
            failures.append("unique_players_all_null")
        tiers = {str(t).strip().lower() for t in corpus_df["adoption_tier"].dropna().tolist()}
        if not tiers or tiers == {"unknown"}:
            failures.append("adoption_tier_all_unknown")
    return failures


def evaluate_quality_gates(
    meta_deck_count: int,
    report: dict[str, Any],
    *,
    thresholds: QualityGateThresholds | None = None,
) -> list[str]:
    """Return a list of quality-gate failure messages (empty when all gates pass)."""
    cfg = thresholds or QualityGateThresholds()
    failures: list[str] = []

    if meta_deck_count < cfg.min_meta_decks:
        failures.append(
            f"meta_deck_count={meta_deck_count} < {cfg.min_meta_decks}"
        )

    eq_metrics = report.get("model_a_equal_val") or {}
    matchup_auroc = _as_finite_float(eq_metrics.get("auroc"))
    if matchup_auroc is None or matchup_auroc < cfg.min_matchup_auroc:
        failures.append(
            f"equal_level.auroc={matchup_auroc} < {cfg.min_matchup_auroc}"
        )

    matchup_ece = _as_finite_float(eq_metrics.get("ece"))
    if matchup_ece is None or matchup_ece > cfg.max_matchup_ece:
        failures.append(
            f"equal_level.ece={matchup_ece} > {cfg.max_matchup_ece}"
        )

    ab_metrics = report.get("anti_bullshit") or {}
    ab_auroc = _as_finite_float(ab_metrics.get("auroc"))
    if ab_auroc is None or ab_auroc < cfg.min_anti_bullshit_auroc:
        failures.append(
            f"anti_bullshit.auroc={ab_auroc} < {cfg.min_anti_bullshit_auroc}"
        )

    b_metrics = report.get("model_b_unequal_val") or {}
    b_n = _as_finite_float(b_metrics.get("n")) or 0.0
    if b_n >= MIN_MODEL_B_SAMPLES:
        b_auroc = _as_finite_float(b_metrics.get("auroc"))
        if b_auroc is None or b_auroc < MIN_MODEL_B_AUROC:
            failures.append(f"model_b.auroc={b_auroc} < {MIN_MODEL_B_AUROC}")
        b_ece = _as_finite_float(b_metrics.get("ece"))
        if b_ece is None or b_ece > MAX_MODEL_B_ECE:
            failures.append(f"model_b.ece={b_ece} > {MAX_MODEL_B_ECE}")

    return failures


def build_artifact_metadata(
    matches_df: pd.DataFrame,
    meta_deck_count: int,
    report: dict[str, Any],
    *,
    refreshed_at_utc: str | None = None,
) -> dict[str, Any]:
    """Construct the ``artifacts/metadata.json`` payload."""
    eq_metrics = report.get("model_a_equal_val") or {}
    un_metrics = report.get("model_b_unequal_val") or {}
    ab_metrics = report.get("anti_bullshit") or {}
    equal_level_matches = (
        int((matches_df["pool"] == "equal_level").sum())
        if "pool" in matches_df.columns
        else len(matches_df)
    )
    unequal_level_matches = (
        int((matches_df["pool"] == "unequal_level").sum())
        if "pool" in matches_df.columns
        else 0
    )
    timestamp = refreshed_at_utc or datetime.now(UTC).isoformat().replace("+00:00", "Z")
    payload: dict[str, Any] = {
        "refreshed_at_utc": timestamp,
        "total_matches": len(matches_df),
        "equal_level_matches": equal_level_matches,
        "unequal_level_matches": unequal_level_matches,
        "meta_deck_count": int(meta_deck_count),
        "matchup_auroc": round(float(eq_metrics["auroc"]), 6),
        "ece": round(float(eq_metrics["ece"]), 6),
        "anti_bullshit_auroc": round(float(ab_metrics["auroc"]), 6),
        "sklearn_version": str(sklearn.__version__),
    }
    b_auroc = _as_finite_float(un_metrics.get("auroc"))
    b_ece = _as_finite_float(un_metrics.get("ece"))
    if b_auroc is not None:
        payload["model_b_auroc"] = round(b_auroc, 6)
    if b_ece is not None:
        payload["model_b_ece"] = round(b_ece, 6)
    return payload


def _promote_artifacts(
    *,
    meta_output: Path,
    models_dir: Path,
    artifacts_dir: Path,
    metadata: dict[str, Any],
) -> None:
    sources = {
        "meta_decks.parquet": meta_output,
        "synergy_lgbm.joblib": models_dir / "synergy_lgbm.joblib",
        "validity_gate.joblib": models_dir / "validity_gate.joblib",
    }
    missing = [name for name, src in sources.items() if not src.exists()]
    if missing:
        raise FileNotFoundError(f"Missing expected artifact(s) for promotion: {missing}")

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    for name, src in sources.items():
        dst = artifacts_dir / name
        tmp = artifacts_dir / f".{name}.tmp"
        shutil.copy2(src, tmp)
        tmp.replace(dst)

    # Optionally promote Model B (level calibrator) when trained on unequal-level matches.
    calibrator_src = models_dir / "level_calibrator.joblib"
    if calibrator_src.exists():
        cal_dst = artifacts_dir / "level_calibrator.joblib"
        cal_tmp = artifacts_dir / ".level_calibrator.joblib.tmp"
        shutil.copy2(calibrator_src, cal_tmp)
        cal_tmp.replace(cal_dst)

    meta_dst = artifacts_dir / "metadata.json"
    meta_tmp = artifacts_dir / ".metadata.json.tmp"
    meta_tmp.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    meta_tmp.replace(meta_dst)


def merge_rolling_matches(
    existing_df: pd.DataFrame,
    new_df: pd.DataFrame,
    *,
    rolling_days: int = DEFAULT_ROLLING_DAYS,
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    """Merge old & new match rows, deduplicate by key, and prune older than ``rolling_days``."""
    frames = [df for df in (existing_df, new_df) if not df.empty]
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)

    dedup_col = "match_id" if "match_id" in combined.columns else None
    if dedup_col is not None:
        combined = combined.drop_duplicates(subset=[dedup_col], keep="last")

    if rolling_days > 0 and "battle_time_sec" in combined.columns:
        anchor = now_utc or datetime.now(UTC)
        cutoff_sec = int(anchor.timestamp()) - rolling_days * 86400
        combined = combined[combined["battle_time_sec"].astype("int64") >= cutoff_sec]

    if "battle_time_sec" in combined.columns:
        combined = combined.sort_values("battle_time_sec")
    return combined.reset_index(drop=True)


def refresh_artifacts(
    *,
    seed_limit: int = 250,
    ladder_seed_limit: int = 0,
    max_players: int = 2000,
    concurrency: int = 8,
    rolling_days: int = DEFAULT_ROLLING_DAYS,
    refresh_ttl_hours: float | None = 12.0,
    matches_output: Path = DEFAULT_MATCHES_PATH,
    meta_output: Path = DEFAULT_META_PATH,
    models_dir: Path = DEFAULT_MODELS_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    thresholds: QualityGateThresholds | None = None,
    crawl_fn: Callable[..., pd.DataFrame] | None = None,
    build_corpus_fn: Callable[..., pd.DataFrame] | None = None,
    train_fn: Callable[..., dict[str, Any]] | None = None,
    load_meta_fn: Callable[[Path], list[MetaDeck]] | None = None,
    refreshed_at_utc: str | None = None,
    now_utc: datetime | None = None,
) -> RefreshResult:
    """Run crawl -> rolling merge -> corpus -> train -> gate -> atomic promote."""
    active_crawl = crawl_fn or (
        lambda **kwargs: asyncio.run(
            crawl_matches(
                ladder_seed_limit=ladder_seed_limit,
                refresh_ttl_hours=refresh_ttl_hours,
                **kwargs,
            )
        )
    )
    active_build = build_corpus_fn or build_meta_corpus
    active_train = train_fn or train_and_evaluate
    active_load_meta = load_meta_fn or load_meta_decks_parquet

    existing_df = (
        pd.read_parquet(matches_output)
        if rolling_days > 0 and matches_output.exists()
        else pd.DataFrame()
    )
    new_matches_df = active_crawl(
        output_path=matches_output,
        seed_limit=seed_limit,
        max_players=max_players,
        concurrency=concurrency,
    )
    matches_df = merge_rolling_matches(
        existing_df,
        new_matches_df,
        rolling_days=rolling_days,
        now_utc=now_utc,
    )
    if not matches_df.empty:
        matches_output.parent.mkdir(parents=True, exist_ok=True)
        matches_df.to_parquet(matches_output, index=False)

    corpus_df = active_build(matches_df)
    meta_output.parent.mkdir(parents=True, exist_ok=True)
    corpus_df.to_parquet(meta_output, index=False)

    meta_decks = active_load_meta(meta_output)
    report = active_train(matches_df, meta_decks, models_dir=models_dir)

    meta_deck_count = len(corpus_df)
    failures = [
        *validate_corpus_provenance_schema(matches_df, corpus_df),
        *evaluate_quality_gates(
            meta_deck_count,
            report,
            thresholds=thresholds,
        ),
    ]
    if failures:
        return RefreshResult(promoted=False, gate_failures=tuple(failures), metadata=None)

    metadata = build_artifact_metadata(
        matches_df,
        meta_deck_count,
        report,
        refreshed_at_utc=refreshed_at_utc,
    )
    _promote_artifacts(
        meta_output=meta_output,
        models_dir=models_dir,
        artifacts_dir=artifacts_dir,
        metadata=metadata,
    )
    return RefreshResult(promoted=True, gate_failures=(), metadata=metadata)


@app.command()
def main(
    seed_limit: Annotated[
        int,
        typer.Option("--seed-limit", min=1, help="PoL leaderboard seed players to crawl."),
    ] = 500,
    ladder_seed_limit: Annotated[
        int,
        typer.Option(
            "--ladder-seed-limit",
            min=0,
            help="Additional Ladder leaderboard seed players to crawl.",
        ),
    ] = 200,
    max_players: Annotated[
        int,
        typer.Option("--max-players", min=1, help="Maximum players to crawl."),
    ] = 4000,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", min=1, help="Concurrent battlelog requests."),
    ] = 8,
    rolling_days: Annotated[
        int,
        typer.Option(
            "--rolling-days",
            min=1,
            help="Rolling window in days for merging & pruning cached matches.",
        ),
    ] = 30,
    refresh_ttl_hours: Annotated[
        float,
        typer.Option(
            "--refresh-ttl-hours",
            min=0.0,
            help="Re-fetch previously visited players older than N hours.",
        ),
    ] = 12.0,
    matches_output: Annotated[
        Path,
        typer.Option("--matches-output", help="Path for raw matches Parquet."),
    ] = DEFAULT_MATCHES_PATH,
    meta_output: Annotated[
        Path,
        typer.Option("--meta-output", help="Path for meta_decks.parquet."),
    ] = DEFAULT_META_PATH,
    models_dir: Annotated[
        Path,
        typer.Option("--models-dir", help="Staging directory for trained joblib models."),
    ] = DEFAULT_MODELS_DIR,
    artifacts_dir: Annotated[
        Path,
        typer.Option("--artifacts-dir", help="Target directory for promoted artifacts."),
    ] = DEFAULT_ARTIFACTS_DIR,
) -> None:
    """Run quality-gated daily meta & ML artifact refresh."""
    result = refresh_artifacts(
        seed_limit=seed_limit,
        ladder_seed_limit=ladder_seed_limit,
        max_players=max_players,
        concurrency=concurrency,
        rolling_days=rolling_days,
        refresh_ttl_hours=refresh_ttl_hours,
        matches_output=matches_output,
        meta_output=meta_output,
        models_dir=models_dir,
        artifacts_dir=artifacts_dir,
    )
    if not result.promoted:
        typer.echo("Quality gates FAILED — artifacts/ was NOT modified:", err=True)
        for reason in result.gate_failures:
            typer.echo(f"  - {reason}", err=True)
        raise typer.Exit(code=1)

    meta = result.metadata or {}
    typer.echo(
        f"Quality gates PASSED — promoted artifacts to {artifacts_dir}/ "
        f"(decks={meta.get('meta_deck_count')}, "
        f"matches={meta.get('total_matches')}, "
        f"auroc={meta.get('matchup_auroc')}, "
        f"ece={meta.get('ece')}, "
        f"anti_bullshit={meta.get('anti_bullshit_auroc')})."
    )


if __name__ == "__main__":
    app()

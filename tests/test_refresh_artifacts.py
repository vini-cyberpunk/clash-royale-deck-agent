"""Offline unit tests for scripts/refresh_artifacts.py quality gates."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import refresh_artifacts as refresh  # noqa: E402


def _passing_report() -> dict[str, Any]:
    return {
        "model_a_equal_val": {"n": 2000.0, "auroc": 0.57, "ece": 0.012},
        "anti_bullshit": {"n_real": 50, "n_broken": 50, "auroc": 0.99},
    }


def _fake_matches_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"match_id": f"m_{i}", "pool": "equal_level" if i < 180 else "unequal_level"}
            for i in range(200)
        ]
    )


def _fake_corpus_df(count: int) -> pd.DataFrame:
    return pd.DataFrame([{"deck_id": f"deck_{i}"} for i in range(count)])


def _seed_existing_artifacts(artifacts_dir: Path) -> dict[str, bytes]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    sentinels = {
        "meta_decks.parquet": b"OLD_META_BYTES",
        "synergy_lgbm.joblib": b"OLD_LGBM_BYTES",
        "validity_gate.joblib": b"OLD_GATE_BYTES",
    }
    for name, payload in sentinels.items():
        (artifacts_dir / name).write_bytes(payload)
    return sentinels


def _write_staged_models(models_dir: Path) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "synergy_lgbm.joblib").write_bytes(b"NEW_LGBM_BYTES")
    (models_dir / "validity_gate.joblib").write_bytes(b"NEW_GATE_BYTES")


def test_evaluate_quality_gates_pass_and_individual_failures() -> None:
    assert refresh.evaluate_quality_gates(200, _passing_report()) == []

    low_decks = refresh.evaluate_quality_gates(149, _passing_report())
    assert len(low_decks) == 1
    assert "meta_deck_count" in low_decks[0]

    bad_auroc_report = _passing_report()
    bad_auroc_report["model_a_equal_val"]["auroc"] = 0.53
    low_auroc = refresh.evaluate_quality_gates(200, bad_auroc_report)
    assert len(low_auroc) == 1
    assert "equal_level.auroc" in low_auroc[0]

    bad_ece_report = _passing_report()
    bad_ece_report["model_a_equal_val"]["ece"] = 0.031
    high_ece = refresh.evaluate_quality_gates(200, bad_ece_report)
    assert len(high_ece) == 1
    assert "equal_level.ece" in high_ece[0]

    bad_ab_report = _passing_report()
    bad_ab_report["anti_bullshit"]["auroc"] = 0.94
    low_ab = refresh.evaluate_quality_gates(200, bad_ab_report)
    assert len(low_ab) == 1
    assert "anti_bullshit.auroc" in low_ab[0]

    nan_report = {
        "model_a_equal_val": {"auroc": float("nan"), "ece": 0.01},
        "anti_bullshit": {"auroc": 0.99},
    }
    nan_failures = refresh.evaluate_quality_gates(200, nan_report)
    assert len(nan_failures) == 1
    assert "equal_level.auroc" in nan_failures[0]


@pytest.mark.parametrize(
    ("bad_report_patch", "expected_token"),
    [
        ({"anti_bullshit": {"auroc": 0.90}}, "anti_bullshit.auroc"),
        ({"model_a_equal_val": {"auroc": 0.52, "ece": 0.01}}, "equal_level.auroc"),
        ({"model_a_equal_val": {"auroc": 0.58, "ece": 0.05}}, "equal_level.ece"),
    ],
)
def test_refresh_artifacts_refuses_to_overwrite_on_gate_failure(
    tmp_path: Path,
    bad_report_patch: dict[str, Any],
    expected_token: str,
) -> None:
    artifacts_dir = tmp_path / "artifacts"
    sentinels = _seed_existing_artifacts(artifacts_dir)
    models_dir = tmp_path / "models"
    meta_out = tmp_path / "data" / "meta_decks.parquet"

    bad_report = _passing_report()
    bad_report.update(bad_report_patch)

    def _fake_train(
        matches_df: pd.DataFrame,
        meta_decks: list[Any],
        *,
        models_dir: Path,
    ) -> dict[str, Any]:
        _write_staged_models(models_dir)
        return bad_report

    result = refresh.refresh_artifacts(
        matches_output=tmp_path / "data" / "raw" / "matches.parquet",
        meta_output=meta_out,
        models_dir=models_dir,
        artifacts_dir=artifacts_dir,
        crawl_fn=lambda **kwargs: _fake_matches_df(),
        build_corpus_fn=lambda df: _fake_corpus_df(200),
        load_meta_fn=lambda path: [],
        train_fn=_fake_train,
    )

    assert result.promoted is False
    assert result.metadata is None
    assert any(expected_token in msg for msg in result.gate_failures)
    for name, expected_bytes in sentinels.items():
        assert (artifacts_dir / name).read_bytes() == expected_bytes
    assert not (artifacts_dir / "metadata.json").exists()


def test_refresh_artifacts_promotes_and_writes_metadata_when_gates_pass(
    tmp_path: Path,
) -> None:
    artifacts_dir = tmp_path / "artifacts"
    _seed_existing_artifacts(artifacts_dir)
    models_dir = tmp_path / "models"
    meta_out = tmp_path / "data" / "meta_decks.parquet"

    def _fake_train(
        matches_df: pd.DataFrame,
        meta_decks: list[Any],
        *,
        models_dir: Path,
    ) -> dict[str, Any]:
        _write_staged_models(models_dir)
        return _passing_report()

    result = refresh.refresh_artifacts(
        matches_output=tmp_path / "data" / "raw" / "matches.parquet",
        meta_output=meta_out,
        models_dir=models_dir,
        artifacts_dir=artifacts_dir,
        crawl_fn=lambda **kwargs: _fake_matches_df(),
        build_corpus_fn=lambda df: _fake_corpus_df(250),
        load_meta_fn=lambda path: [],
        train_fn=_fake_train,
        refreshed_at_utc="2026-12-25T18:00:00Z",
    )

    assert result.promoted is True
    assert result.gate_failures == ()
    assert (artifacts_dir / "synergy_lgbm.joblib").read_bytes() == b"NEW_LGBM_BYTES"
    assert (artifacts_dir / "validity_gate.joblib").read_bytes() == b"NEW_GATE_BYTES"
    assert (artifacts_dir / "meta_decks.parquet").exists()

    written_meta = json.loads((artifacts_dir / "metadata.json").read_text(encoding="utf-8"))
    sklearn_version = written_meta.pop("sklearn_version")
    assert isinstance(sklearn_version, str)
    assert sklearn_version
    assert written_meta == {
        "refreshed_at_utc": "2026-12-25T18:00:00Z",
        "total_matches": 200,
        "equal_level_matches": 180,
        "unequal_level_matches": 20,
        "meta_deck_count": 250,
        "matchup_auroc": 0.57,
        "ece": 0.012,
        "anti_bullshit_auroc": 0.99,
    }


def test_merge_rolling_matches_dedups_and_prunes_stale_rows() -> None:
    anchor = datetime(2026, 12, 25, 12, 0, tzinfo=UTC)
    now_sec = int(anchor.timestamp())
    existing_df = pd.DataFrame(
        [
            {
                "match_id": "stale_20d",
                "battle_time_sec": now_sec - 20 * 86400,
                "pool": "equal_level",
            },
            {"match_id": "keep_5d", "battle_time_sec": now_sec - 5 * 86400, "pool": "equal_level"},
            {"match_id": "dup_2d", "battle_time_sec": now_sec - 2 * 86400, "pool": "equal_level"},
        ]
    )
    new_df = pd.DataFrame(
        [
            {"match_id": "dup_2d", "battle_time_sec": now_sec - 2 * 86400, "pool": "equal_level"},
            {"match_id": "fresh_1h", "battle_time_sec": now_sec - 3600, "pool": "equal_level"},
        ]
    )

    merged = refresh.merge_rolling_matches(
        existing_df,
        new_df,
        rolling_days=14,
        now_utc=anchor,
    )
    ids = merged["match_id"].tolist()
    assert "stale_20d" not in ids
    assert ids == ["keep_5d", "dup_2d", "fresh_1h"]


def test_refresh_artifacts_merges_existing_rolling_parquet(tmp_path: Path) -> None:
    anchor = datetime(2026, 12, 25, 12, 0, tzinfo=UTC)
    now_sec = int(anchor.timestamp())
    matches_out = tmp_path / "data" / "raw" / "matches.parquet"
    matches_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"match_id": "old_20d", "battle_time_sec": now_sec - 20 * 86400, "pool": "equal_level"},
            {"match_id": "keep_3d", "battle_time_sec": now_sec - 3 * 86400, "pool": "equal_level"},
        ]
    ).to_parquet(matches_out, index=False)

    def _fake_crawl(**kwargs: Any) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "match_id": "keep_3d",
                    "battle_time_sec": now_sec - 3 * 86400,
                    "pool": "equal_level",
                },
                {"match_id": "new_1h", "battle_time_sec": now_sec - 3600, "pool": "equal_level"},
            ]
        )

    def _fake_train(
        matches_df: pd.DataFrame,
        meta_decks: list[Any],
        *,
        models_dir: Path,
    ) -> dict[str, Any]:
        _write_staged_models(models_dir)
        return _passing_report()

    result = refresh.refresh_artifacts(
        rolling_days=14,
        matches_output=matches_out,
        meta_output=tmp_path / "data" / "meta_decks.parquet",
        models_dir=tmp_path / "models",
        artifacts_dir=tmp_path / "artifacts",
        crawl_fn=_fake_crawl,
        build_corpus_fn=lambda df: _fake_corpus_df(200),
        load_meta_fn=lambda path: [],
        train_fn=_fake_train,
        now_utc=anchor,
        refreshed_at_utc="2026-12-25T12:00:00Z",
    )
    assert result.promoted is True
    assert result.metadata is not None
    assert result.metadata["total_matches"] == 2  # keep_3d + new_1h (old_20d pruned, dup merged)
    persisted = pd.read_parquet(matches_out)
    assert persisted["match_id"].tolist() == ["keep_3d", "new_1h"]

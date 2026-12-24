#!/usr/bin/env python3
"""Kaggle-GPU-ready training & apples-to-apples Error Analysis CLI for DeckSynergyNet."""

from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import torch
import typer
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cr_agent.ml.evaluation import run_error_analysis
from cr_agent.ml.features import temporal_train_val_split
from cr_agent.ml.synergy_net import (
    DeckSynergyNet,
    DeckSynergyNetConfig,
    SynergyNetBundle,
    build_default_vocabs,
    dataframe_to_tensors,
    fit_temperature_lbfgs,
    sample_corrupted_decks,
    select_torch_device,
)
from cr_agent.optimizer.solver import load_seed_meta_decks
from cr_agent.scoring.evaluator import MetaDeck

app = typer.Typer(
    add_completion=False,
    help="Train permutation-invariant PyTorch DeckSynergyNet on equal-level matches.",
)

_DEFAULT_MATCHES = Path("data/raw/matches.parquet")
_DEFAULT_META_PARQUET = Path("data/meta_decks.parquet")
_DEFAULT_MODELS_DIR = Path("models")


def _fmt_metric(val: float) -> str:
    if math.isnan(val):
        return "n/a"
    return f"{val:.4f}"


def _load_meta_decks(meta_parquet: Path, *, limit: int = 128) -> list[MetaDeck]:
    if meta_parquet.exists():
        df = pd.read_parquet(meta_parquet)
        if not df.empty:
            decks: list[MetaDeck] = []
            for row in df.head(limit).to_dict(orient="records"):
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


def _stage1_lr(epoch: int, total_epochs: int, base_lr: float, warmup_epochs: int) -> float:
    """Compute linear warmup followed by cosine decay learning rate."""
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return base_lr * float(epoch + 1) / float(warmup_epochs)
    decay_epochs = max(1, total_epochs - warmup_epochs)
    progress = float(epoch - warmup_epochs) / float(decay_epochs)
    progress = max(0.0, min(1.0, progress))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_synergy_net(
    matches_df: pd.DataFrame,
    meta_decks: list[MetaDeck],
    *,
    models_dir: Path = _DEFAULT_MODELS_DIR,
    epochs: int = 25,
    validity_epochs: int = 6,
    warmup_epochs: int = 2,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 3e-2,
    patience: int = 6,
    val_fraction: float = 0.2,
    device_name: str | None = None,
    seed: int = 42,
) -> tuple[SynergyNetBundle, dict[str, Any]]:
    """Run 2-stage decoupled training for ``DeckSynergyNet`` on equal-level matches.

    Stage 1 trains the encoder + Bradley-Terry skip + anti-symmetric matchup head
    purely on matchup log-loss with Frobenius regularization on ``S``.
    Stage 2 freezes all Stage-1 parameters and trains only ``validity_head``
    against corrupted negative decks, followed by L-BFGS temperature scaling.
    """
    equal_df = matches_df[matches_df["pool"] == "equal_level"].reset_index(drop=True)
    unequal_df = matches_df[matches_df["pool"] == "unequal_level"].reset_index(drop=True)
    if equal_df.empty:
        raise ValueError("No equal_level matches found; cannot train DeckSynergyNet")

    random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = select_torch_device(device_name)

    train_df, val_equal_df = temporal_train_val_split(equal_df, val_fraction=val_fraction)
    _, val_unequal_df = (
        temporal_train_val_split(unequal_df, val_fraction=val_fraction)
        if not unequal_df.empty
        else (unequal_df, unequal_df)
    )

    seen_deck_keys = {
        tuple(sorted(int(c) for c in deck))
        for col in ("deck_a", "deck_b")
        for deck in train_df[col].tolist()
    }

    card_to_idx, tower_to_idx = build_default_vocabs()
    config = DeckSynergyNetConfig(
        num_cards=len(card_to_idx) + 1,
        num_towers=len(tower_to_idx) + 1,
    )
    model = DeckSynergyNet(config).to(device)
    bce = nn.BCEWithLogitsLoss()

    train_tensors = dataframe_to_tensors(train_df, card_to_idx, tower_to_idx)
    train_ds = TensorDataset(
        train_tensors["cards_a"],
        train_tensors["evos_a"],
        train_tensors["heroes_a"],
        train_tensors["tower_a"],
        train_tensors["cards_b"],
        train_tensors["evos_b"],
        train_tensors["heroes_b"],
        train_tensors["tower_b"],
        train_tensors["y"],
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    has_val = not val_equal_df.empty
    val_tensors = dataframe_to_tensors(val_equal_df, card_to_idx, tower_to_idx) if has_val else {}
    val_targets_np = (
        val_equal_df["winner"].to_numpy(dtype=np.int64) if has_val else np.zeros(0, dtype=np.int64)
    )
    val_has_both_classes = has_val and int(np.unique(val_targets_np).size) == 2

    # --- Stage 1: Matchup-only training ---
    stage1_params = [
        p
        for name, p in model.named_parameters()
        if p.requires_grad and not name.startswith("validity_head.")
    ]
    optimizer = torch.optim.AdamW(stage1_params, lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0

    for epoch in range(epochs):
        current_lr = _stage1_lr(epoch, epochs, lr, warmup_epochs)
        for group in optimizer.param_groups:
            group["lr"] = current_lr

        model.train()
        running_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            ca, ea, ha, ta, cb, eb, hb, tb, y = (t.to(device) for t in batch)
            optimizer.zero_grad()

            u_a, bias_a = model.encode_deck_with_bias(ca, ea, ha, ta)
            u_b, bias_b = model.encode_deck_with_bias(cb, eb, hb, tb)
            match_logits = model.matchup_logit_from_embeddings(
                u_a,
                u_b,
                bias_a=bias_a,
                bias_b=bias_b,
            )
            loss_match = bce(match_logits, y)
            skew = model.skew_matrix
            loss_reg = 1e-3 * torch.sum(skew * skew)

            total_loss = loss_match + loss_reg
            total_loss.backward()
            optimizer.step()
            running_loss += float(total_loss.item())
            n_batches += 1

        train_loss = running_loss / max(1, n_batches)

        if has_val:
            model.eval()
            with torch.no_grad():
                val_logits = model(
                    val_tensors["cards_a"].to(device),
                    val_tensors["evos_a"].to(device),
                    val_tensors["heroes_a"].to(device),
                    val_tensors["tower_a"].to(device),
                    val_tensors["cards_b"].to(device),
                    val_tensors["evos_b"].to(device),
                    val_tensors["heroes_b"].to(device),
                    val_tensors["tower_b"].to(device),
                )
                val_loss = float(bce(val_logits, val_tensors["y"].to(device)).item())
                val_probs = torch.sigmoid(val_logits).cpu().numpy()
            val_auroc = (
                float(roc_auc_score(val_targets_np, val_probs))
                if val_has_both_classes
                else float("nan")
            )
            typer.echo(
                f"Stage 1 Epoch {epoch + 1:02d}/{epochs:02d} | "
                f"lr={current_lr:.2e} | train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | val_auroc={_fmt_metric(val_auroc)}"
            )
            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    typer.echo(
                        f"Stage 1 early stopping at epoch {epoch + 1} (patience={patience})."
                    )
                    break
        else:
            typer.echo(
                f"Stage 1 Epoch {epoch + 1:02d}/{epochs:02d} | "
                f"lr={current_lr:.2e} | train_loss={train_loss:.4f}"
            )
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)

    # --- Stage 2: Frozen-encoder contrastive validity head ---
    for param in model.parameters():
        param.requires_grad = False
    for param in model.validity_head.parameters():
        param.requires_grad = True

    val_head_opt = torch.optim.AdamW(
        model.validity_head.parameters(),
        lr=lr,
        weight_decay=1e-2,
    )
    model.eval()
    model.validity_head.train()
    for _v_epoch in range(max(0, validity_epochs)):
        for batch in train_loader:
            ca, ea, ha, ta, cb, eb, hb, tb, _y = (t.to(device) for t in batch)
            val_head_opt.zero_grad()
            with torch.no_grad():
                u_a = model.encode_deck(ca, ea, ha, ta)
                u_b = model.encode_deck(cb, eb, hb, tb)
                neg_c, neg_e, neg_h, neg_t = sample_corrupted_decks(
                    ca, ea, ha, ta, card_to_idx, rng
                )
                u_neg = model.encode_deck(neg_c, neg_e, neg_h, neg_t)

            valid_logits = torch.cat(
                [model.validity_logit(u_a), model.validity_logit(u_b), model.validity_logit(u_neg)],
                dim=0,
            )
            valid_targets = torch.cat(
                [
                    torch.ones(u_a.shape[0], device=device),
                    torch.ones(u_b.shape[0], device=device),
                    torch.zeros(u_neg.shape[0], device=device),
                ],
                dim=0,
            )
            loss_valid = bce(valid_logits, valid_targets)
            loss_valid.backward()
            val_head_opt.step()

    model.eval()

    # Post-hoc L-BFGS temperature calibration on temporal validation logits.
    if has_val and int(val_equal_df["winner"].nunique()) == 2:
        with torch.no_grad():
            val_raw_logits = model(
                val_tensors["cards_a"].to(device),
                val_tensors["evos_a"].to(device),
                val_tensors["heroes_a"].to(device),
                val_tensors["tower_a"].to(device),
                val_tensors["cards_b"].to(device),
                val_tensors["evos_b"].to(device),
                val_tensors["heroes_b"].to(device),
                val_tensors["tower_b"].to(device),
            )
        fit_temperature_lbfgs(model, val_raw_logits, val_tensors["y"].to(device))

    bundle = SynergyNetBundle(
        model,
        card_to_idx,
        tower_to_idx,
        seen_deck_keys=seen_deck_keys,
        device=device,
    )
    bundle.set_meta_reference(meta_decks)
    checkpoint_path = models_dir / "synergy_net.pt"
    bundle.save_checkpoint(checkpoint_path)

    report = run_error_analysis(
        bundle,
        None,
        val_equal_df,
        val_unequal_df,
        meta_decks,
        seen_deck_keys=seen_deck_keys,
    )
    report["device"] = str(device)
    report["temperature"] = float(torch.exp(model.log_temp).item())
    (models_dir / "synergy_net_error_analysis.json").write_text(
        json.dumps(report, indent=2, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    return bundle, report


def _print_comparison(report: dict[str, Any], lgbm_report_path: Path) -> None:
    typer.echo(
        f"\n=== Phase 3B DeckSynergyNet Report "
        f"(device={report.get('device')}, temp={report.get('temperature', 1.0):.3f}) ==="
    )
    metrics = report.get("model_a_equal_val") or {}
    if metrics:
        typer.echo(
            f"Equal-Level Val: n={int(metrics['n'])} "
            f"log_loss={_fmt_metric(metrics['log_loss'])} "
            f"brier={_fmt_metric(metrics['brier'])} "
            f"ece={_fmt_metric(metrics['ece'])} "
            f"auroc={_fmt_metric(metrics['auroc'])}"
        )
    ab = report.get("anti_bullshit") or {}
    if ab:
        typer.echo(
            f"Anti-Bullshit Check: AUROC={_fmt_metric(ab['auroc'])} "
            f"(real_mean={ab['real_mean_score']:.4f}, broken_mean={ab['broken_mean_score']:.4f})"
        )
    seen_slices = (report.get("slices") or {}).get("by_seen_status") or {}
    if seen_slices:
        typer.echo("\nSlice: by_seen_status")
        for bucket, s_metrics in seen_slices.items():
            typer.echo(
                f"  {bucket:<14} n={int(s_metrics['n']):<5} "
                f"log_loss={_fmt_metric(s_metrics['log_loss'])} "
                f"auroc={_fmt_metric(s_metrics['auroc'])}"
            )

    if lgbm_report_path.exists():
        lgbm = json.loads(lgbm_report_path.read_text(encoding="utf-8"))
        lgbm_eq = lgbm.get("model_a_equal_val") or {}
        lgbm_ab = lgbm.get("anti_bullshit") or {}
        lgbm_unseen = ((lgbm.get("slices") or {}).get("by_seen_status") or {}).get(
            "both_unseen"
        ) or {}
        nn_unseen = seen_slices.get("both_unseen") or {}
        typer.echo("\n--- Apples-to-Apples vs LightGBM (Phase 3A) ---")
        if lgbm_eq and metrics:
            typer.echo(
                f"  Equal-Val Log-Loss: LGBM={_fmt_metric(lgbm_eq['log_loss'])} "
                f"-> Net={_fmt_metric(metrics['log_loss'])}"
            )
            typer.echo(
                f"  Equal-Val AUROC:    LGBM={_fmt_metric(lgbm_eq['auroc'])} "
                f"-> Net={_fmt_metric(metrics['auroc'])}"
            )
        if lgbm_ab and ab:
            typer.echo(
                f"  Anti-Bullshit AUC:  LGBM={_fmt_metric(lgbm_ab['auroc'])} "
                f"-> Net={_fmt_metric(ab['auroc'])}"
            )
        if lgbm_unseen and nn_unseen:
            typer.echo(
                f"  both_unseen AUROC:  LGBM={_fmt_metric(lgbm_unseen['auroc'])} "
                f"-> Net={_fmt_metric(nn_unseen['auroc'])}"
            )


@app.command()
def main(
    matches_path: Annotated[
        Path,
        typer.Option("--matches", "-m", help="Input matches Parquet path."),
    ] = _DEFAULT_MATCHES,
    meta_decks_path: Annotated[
        Path,
        typer.Option("--meta-decks", help="Optional meta_decks.parquet reference bank."),
    ] = _DEFAULT_META_PARQUET,
    models_dir: Annotated[
        Path,
        typer.Option("--models-dir", "-o", help="Directory for synergy_net.pt and JSON report."),
    ] = _DEFAULT_MODELS_DIR,
    epochs: Annotated[int, typer.Option("--epochs", min=1)] = 25,
    validity_epochs: Annotated[int, typer.Option("--validity-epochs", min=0)] = 6,
    warmup_epochs: Annotated[int, typer.Option("--warmup-epochs", min=0)] = 2,
    batch_size: Annotated[int, typer.Option("--batch-size", min=8)] = 256,
    lr: Annotated[float, typer.Option("--lr")] = 2e-3,
    weight_decay: Annotated[float, typer.Option("--weight-decay", min=0.0)] = 3e-2,
    patience: Annotated[int, typer.Option("--patience", min=1)] = 6,
    val_fraction: Annotated[float, typer.Option("--val-fraction", min=0.05, max=0.5)] = 0.2,
    device: Annotated[
        str | None,
        typer.Option("--device", help="Override auto-detected device (cuda/mps/cpu)."),
    ] = None,
) -> None:
    """Train DeckSynergyNet and report side-by-side metrics vs. LightGBM baseline."""
    if lr <= 0.0:
        typer.echo(f"Error: --lr must be > 0, got {lr}", err=True)
        raise typer.Exit(code=1)
    if not matches_path.exists():
        typer.echo(f"Matches Parquet not found: {matches_path}", err=True)
        raise typer.Exit(code=1)

    matches_df = pd.read_parquet(matches_path)
    meta_decks = _load_meta_decks(meta_decks_path)
    _, report = train_synergy_net(
        matches_df,
        meta_decks,
        models_dir=models_dir,
        epochs=epochs,
        validity_epochs=validity_epochs,
        warmup_epochs=warmup_epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        patience=patience,
        val_fraction=val_fraction,
        device_name=device,
    )
    _print_comparison(report, models_dir / "error_analysis.json")
    typer.echo(f"\nSaved checkpoint to {models_dir / 'synergy_net.pt'}")


if __name__ == "__main__":
    app()

"""Model A v2: Permutation-invariant PyTorch Set-Attention + anti-symmetric matchup net."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from cr_agent.domain.cards import CARD_REGISTRY, TOWER_TROOP_NAMES, get_card_metadata
from cr_agent.scoring.evaluator import MetaDeck


def build_default_vocabs() -> tuple[dict[int, int], dict[int, int]]:
    """Build deterministic 1-indexed vocab maps (index 0 reserved for unknown tokens)."""
    card_to_idx = {cid: idx + 1 for idx, cid in enumerate(sorted(CARD_REGISTRY.keys()))}
    tower_to_idx = {tid: idx + 1 for idx, tid in enumerate(sorted(TOWER_TROOP_NAMES.keys()))}
    return card_to_idx, tower_to_idx


def select_torch_device(preferred: str | None = None) -> torch.device:
    """Resolve explicit device or auto-detect ``cuda`` -> ``mps`` -> ``cpu``."""
    if preferred is not None and preferred.strip():
        return torch.device(preferred.strip())
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass(frozen=True)
class DeckSynergyNetConfig:
    """Architecture hyperparameters persisted inside portable ``.pt`` checkpoints."""

    num_cards: int
    num_towers: int
    d_model: int = 64
    nhead: int = 4
    dim_feedforward: int = 128
    num_layers: int = 1
    dropout: float = 0.25
    d_embed: int = 32


class DeckSynergyNet(nn.Module):
    """Permutation-invariant Set-Attention encoder with anti-symmetric and validity heads."""

    def __init__(self, config: DeckSynergyNetConfig) -> None:
        super().__init__()
        self.config = config

        self.card_emb = nn.Embedding(config.num_cards, config.d_model)
        self.evo_delta_emb = nn.Embedding(config.num_cards, config.d_model)
        self.hero_delta_emb = nn.Embedding(config.num_cards, config.d_model)
        self.tower_emb = nn.Embedding(config.num_towers, config.d_model)
        self.role_type_emb = nn.Embedding(2, config.d_model)

        # Zero-initialize Evo/Hero deltas so base card representations start intact.
        nn.init.normal_(self.card_emb.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.evo_delta_emb.weight)
        nn.init.zeros_(self.hero_delta_emb.weight)
        nn.init.normal_(self.tower_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.role_type_emb.weight, mean=0.0, std=0.02)

        # Bradley-Terry linear skip embeddings added to intrinsic strength g(d).
        self.card_bias = nn.Embedding(config.num_cards, 1)
        self.evo_bias = nn.Embedding(config.num_cards, 1)
        self.hero_bias = nn.Embedding(config.num_cards, 1)
        self.tower_bias = nn.Embedding(config.num_towers, 1)
        nn.init.zeros_(self.card_bias.weight)
        nn.init.zeros_(self.evo_bias.weight)
        nn.init.zeros_(self.hero_bias.weight)
        nn.init.zeros_(self.tower_bias.weight)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # No positional encoding: strictly permutation-invariant over the 8 card slots.
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.num_layers,
            enable_nested_tensor=False,
        )

        # 1-seed Pooling by Multihead Attention (PMA).
        self.pma_seed = nn.Parameter(torch.empty(1, 1, config.d_model))
        nn.init.normal_(self.pma_seed, mean=0.0, std=0.02)
        self.pma_attn = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=config.nhead,
            dropout=config.dropout,
            batch_first=True,
        )
        self.pool_norm = nn.LayerNorm(config.d_model)
        self.embed_proj = nn.Linear(config.d_model, config.d_embed)
        self.embed_norm = nn.LayerNorm(config.d_embed)

        # Head 1: Anti-symmetric matchup (intrinsic scalar g(u) + skew-symmetric u_A^T S u_B).
        self.strength_head = nn.Sequential(
            nn.Linear(config.d_embed, config.d_embed // 2),
            nn.GELU(),
            nn.Linear(config.d_embed // 2, 1),
        )
        self.bilinear_w = nn.Parameter(torch.empty(config.d_embed, config.d_embed))
        nn.init.normal_(self.bilinear_w, mean=0.0, std=0.02)

        # Head 2: Contrastive deck-validity classifier.
        self.validity_head = nn.Sequential(
            nn.Linear(config.d_embed, config.d_embed // 2),
            nn.GELU(),
            nn.Linear(config.d_embed // 2, 1),
        )

        # Frozen during training; tuned post-hoc via L-BFGS on temporal validation logits.
        self.log_temp = nn.Parameter(torch.zeros(1), requires_grad=False)

    @property
    def skew_matrix(self) -> Tensor:
        """Exact skew-symmetric matrix ``S = 0.5 * (W - W^T)``."""
        return 0.5 * (self.bilinear_w - self.bilinear_w.transpose(0, 1))

    @property
    def temperature(self) -> Tensor:
        """Clamped positive temperature scalar ``exp(log_temp)``."""
        return torch.exp(self.log_temp).clamp(min=0.1, max=20.0)

    def encode_deck(
        self,
        card_ids: Tensor,
        evo_flags: Tensor,
        hero_flags: Tensor,
        tower_ids: Tensor,
    ) -> Tensor:
        """Encode ``[B, 8]`` cards + ``[B]`` tower troop into ``[B, d_embed]``."""
        batch_size = card_ids.shape[0]
        device = card_ids.device

        card_type_idx = torch.zeros(1, dtype=torch.long, device=device)
        tower_type_idx = torch.ones(1, dtype=torch.long, device=device)

        card_tokens = (
            self.card_emb(card_ids)
            + evo_flags.unsqueeze(-1).to(dtype=self.card_emb.weight.dtype)
            * self.evo_delta_emb(card_ids)
            + hero_flags.unsqueeze(-1).to(dtype=self.card_emb.weight.dtype)
            * self.hero_delta_emb(card_ids)
            + self.role_type_emb(card_type_idx).unsqueeze(1)
        )
        tower_tokens = (
            self.tower_emb(tower_ids).unsqueeze(1)
            + self.role_type_emb(tower_type_idx).unsqueeze(1)
        )

        tokens = torch.cat([card_tokens, tower_tokens], dim=1)  # [B, 9, d_model]
        encoded = self.encoder(tokens)

        seed = self.pma_seed.expand(batch_size, -1, -1)
        pooled, _ = self.pma_attn(seed, encoded, encoded, need_weights=False)
        pooled_vec = self.pool_norm(pooled.squeeze(1))
        return cast(Tensor, self.embed_norm(self.embed_proj(pooled_vec)))

    def linear_strength_bias(
        self,
        card_ids: Tensor,
        evo_flags: Tensor,
        hero_flags: Tensor,
        tower_ids: Tensor,
    ) -> Tensor:
        """Compute Bradley-Terry additive strength skip over 8 cards + Tower Troop."""
        dtype = self.card_bias.weight.dtype
        card_terms = (
            self.card_bias(card_ids).squeeze(-1)
            + evo_flags.to(dtype=dtype) * self.evo_bias(card_ids).squeeze(-1)
            + hero_flags.to(dtype=dtype) * self.hero_bias(card_ids).squeeze(-1)
        )
        return cast(Tensor, card_terms.sum(dim=1) + self.tower_bias(tower_ids).squeeze(-1))

    def encode_deck_with_bias(
        self,
        card_ids: Tensor,
        evo_flags: Tensor,
        hero_flags: Tensor,
        tower_ids: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return ``(u_d, linear_bias)`` for a batch of decks."""
        u_embed = self.encode_deck(card_ids, evo_flags, hero_flags, tower_ids)
        bias = self.linear_strength_bias(card_ids, evo_flags, hero_flags, tower_ids)
        return u_embed, bias

    def intrinsic_strength(self, u_embed: Tensor) -> Tensor:
        """Compute nonlinear scalar deck strength ``g_mlp(u_d)`` with shape ``[B]``."""
        return cast(Tensor, self.strength_head(u_embed).squeeze(-1))

    def validity_logit(self, u_embed: Tensor) -> Tensor:
        """Compute deck-validity logit with shape ``[B]``."""
        return cast(Tensor, self.validity_head(u_embed).squeeze(-1))

    def matchup_logit_from_embeddings(
        self,
        u_a: Tensor,
        u_b: Tensor,
        *,
        bias_a: Tensor | None = None,
        bias_b: Tensor | None = None,
        apply_temperature: bool = False,
    ) -> Tensor:
        """Compute anti-symmetric matchup logit ``g(d_A) - g(d_B) + u_A^T S u_B``."""
        g_a = self.intrinsic_strength(u_a)
        g_b = self.intrinsic_strength(u_b)
        if bias_a is not None:
            g_a = g_a + bias_a
        if bias_b is not None:
            g_b = g_b + bias_b
        bilinear = torch.sum((u_a @ self.skew_matrix) * u_b, dim=-1)
        logits = (g_a - g_b) + bilinear
        if apply_temperature:
            return logits / self.temperature
        return logits

    def forward(
        self,
        cards_a: Tensor,
        evos_a: Tensor,
        heroes_a: Tensor,
        tower_a: Tensor,
        cards_b: Tensor,
        evos_b: Tensor,
        heroes_b: Tensor,
        tower_b: Tensor,
        *,
        apply_temperature: bool = False,
    ) -> Tensor:
        """Predict anti-symmetric equal-level matchup logit ``logit(P(A beats B))``."""
        u_a, bias_a = self.encode_deck_with_bias(cards_a, evos_a, heroes_a, tower_a)
        u_b, bias_b = self.encode_deck_with_bias(cards_b, evos_b, heroes_b, tower_b)
        return self.matchup_logit_from_embeddings(
            u_a,
            u_b,
            bias_a=bias_a,
            bias_b=bias_b,
            apply_temperature=apply_temperature,
        )


def encode_deck_tensors(
    card_ids: Sequence[int],
    evo_ids: Sequence[int],
    hero_ids: Sequence[int],
    tower_troop_id: int,
    card_to_idx: dict[int, int],
    tower_to_idx: dict[int, int],
) -> tuple[list[int], list[float], list[float], int]:
    """Convert raw Clash Royale IDs into vocab-indexed lists for ``DeckSynergyNet``."""
    evo_set = {int(c) for c in evo_ids}
    hero_set = {int(c) for c in hero_ids}
    c_idx: list[int] = []
    e_flags: list[float] = []
    h_flags: list[float] = []
    for raw_cid in card_ids:
        cid = int(raw_cid)
        c_idx.append(card_to_idx.get(cid, 0))
        e_flags.append(1.0 if cid in evo_set else 0.0)
        h_flags.append(1.0 if cid in hero_set else 0.0)
    t_idx = tower_to_idx.get(int(tower_troop_id), 0)
    return c_idx, e_flags, h_flags, t_idx


def dataframe_to_tensors(
    df: pd.DataFrame,
    card_to_idx: dict[int, int],
    tower_to_idx: dict[int, int],
) -> dict[str, Tensor]:
    """Vectorize a matches DataFrame into CPU tensors ready for batching."""
    n_rows = len(df)
    cards_a = np.zeros((n_rows, 8), dtype=np.int64)
    evos_a = np.zeros((n_rows, 8), dtype=np.float32)
    heroes_a = np.zeros((n_rows, 8), dtype=np.float32)
    tower_a = np.zeros(n_rows, dtype=np.int64)

    cards_b = np.zeros((n_rows, 8), dtype=np.int64)
    evos_b = np.zeros((n_rows, 8), dtype=np.float32)
    heroes_b = np.zeros((n_rows, 8), dtype=np.float32)
    tower_b = np.zeros(n_rows, dtype=np.int64)

    for i, (da, ea, ha, ta, db, eb, hb, tb) in enumerate(
        zip(
            df["deck_a"].tolist(),
            df["evo_a"].tolist(),
            df["hero_a"].tolist(),
            df["tower_a"].tolist(),
            df["deck_b"].tolist(),
            df["evo_b"].tolist(),
            df["hero_b"].tolist(),
            df["tower_b"].tolist(),
            strict=True,
        )
    ):
        ca, eva, hia, twa = encode_deck_tensors(da, ea, ha, int(ta), card_to_idx, tower_to_idx)
        cb, evb, hib, twb = encode_deck_tensors(db, eb, hb, int(tb), card_to_idx, tower_to_idx)
        cards_a[i] = ca
        evos_a[i] = eva
        heroes_a[i] = hia
        tower_a[i] = twa
        cards_b[i] = cb
        evos_b[i] = evb
        heroes_b[i] = hib
        tower_b[i] = twb

    y = df["winner"].to_numpy(dtype=np.float32)
    return {
        "cards_a": torch.from_numpy(cards_a),
        "evos_a": torch.from_numpy(evos_a),
        "heroes_a": torch.from_numpy(heroes_a),
        "tower_a": torch.from_numpy(tower_a),
        "cards_b": torch.from_numpy(cards_b),
        "evos_b": torch.from_numpy(evos_b),
        "heroes_b": torch.from_numpy(heroes_b),
        "tower_b": torch.from_numpy(tower_b),
        "y": torch.from_numpy(y),
    }


def _card_role_pools(card_to_idx: dict[int, int]) -> dict[str, list[int]]:
    all_idx = sorted(card_to_idx.values())
    spells: list[int] = []
    non_spells: list[int] = []
    win_cons: list[int] = []
    non_air: list[int] = []
    non_wc_non_spell: list[int] = []
    for cid, idx in card_to_idx.items():
        meta = get_card_metadata(cid)
        if meta.is_spell:
            spells.append(idx)
        else:
            non_spells.append(idx)
        if meta.is_win_condition:
            win_cons.append(idx)
        if not meta.is_air_defense:
            non_air.append(idx)
        if not meta.is_win_condition and not meta.is_spell:
            non_wc_non_spell.append(idx)
    return {
        "all": all_idx,
        "spells": spells,
        "non_spells": non_spells,
        "win_cons": win_cons,
        "non_air": non_air,
        "non_wc_non_spell": non_wc_non_spell,
    }


def sample_corrupted_decks(
    real_cards: Tensor,
    real_evos: Tensor,
    real_heroes: Tensor,
    real_towers: Tensor,
    card_to_idx: dict[int, int],
    rng: random.Random,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Generate on-the-fly invalid negative decks matching the real batch shape."""
    batch_size = real_cards.shape[0]
    device = real_cards.device
    pools = _card_role_pools(card_to_idx)
    all_idx = pools["all"]
    non_spells = pools["non_spells"]
    win_cons = pools["win_cons"]
    non_air = pools["non_air"]
    non_wc_non_spell = pools["non_wc_non_spell"]

    neg_cards = np.zeros((batch_size, 8), dtype=np.int64)
    neg_evos = np.zeros((batch_size, 8), dtype=np.float32)
    neg_heroes = np.zeros((batch_size, 8), dtype=np.float32)
    neg_towers = real_towers.detach().cpu().numpy().copy()

    src_cards = real_cards.detach().cpu().numpy()
    src_evos = real_evos.detach().cpu().numpy()
    src_heroes = real_heroes.detach().cpu().numpy()

    for i in range(batch_size):
        pattern = rng.randrange(5)
        if pattern == 0:
            # Uniform random 8-card deck.
            neg_cards[i] = rng.sample(all_idx, 8)
        elif pattern == 1:
            # Zero-spell deck.
            neg_cards[i] = rng.sample(non_spells, 8)
        elif pattern == 2:
            # 3-4 win-condition bloated deck.
            n_wc = rng.choice((3, 4))
            picked = rng.sample(win_cons, n_wc) + rng.sample(non_wc_non_spell, 8 - n_wc)
            neg_cards[i] = picked
        elif pattern == 3:
            # Zero-air-defense deck.
            neg_cards[i] = rng.sample(non_air, 8)
        else:
            # Random 2-card swap into a real deck (dropping swapped evo/hero flags).
            deck = src_cards[i].copy()
            evos = src_evos[i].copy()
            heroes = src_heroes[i].copy()
            existing = set(int(c) for c in deck.tolist())
            replacements_pool = [c for c in all_idx if c not in existing]
            swap_positions = rng.sample(range(8), 2)
            new_cards = rng.sample(replacements_pool, 2)
            for pos, new_c in zip(swap_positions, new_cards, strict=True):
                deck[pos] = new_c
                evos[pos] = 0.0
                heroes[pos] = 0.0
            neg_cards[i] = deck
            neg_evos[i] = evos
            neg_heroes[i] = heroes

    return (
        torch.from_numpy(neg_cards).to(device),
        torch.from_numpy(neg_evos).to(device),
        torch.from_numpy(neg_heroes).to(device),
        torch.from_numpy(neg_towers).to(device),
    )


def fit_temperature_lbfgs(
    model: DeckSynergyNet,
    val_raw_logits: Tensor,
    val_targets: Tensor,
) -> float:
    """Optimize frozen ``model.log_temp`` post-hoc via L-BFGS on validation NLL."""
    logits = val_raw_logits.detach().float()
    targets = val_targets.detach().float()
    log_temp = torch.zeros(1, dtype=torch.float32, device=logits.device, requires_grad=True)
    bce = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def _closure() -> float:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.1, max=20.0)
        loss = cast(Tensor, bce(logits / temp, targets))
        loss.backward()  # type: ignore[no-untyped-call]
        return float(loss.item())

    optimizer.step(_closure)  # type: ignore[no-untyped-call]
    fitted = float(log_temp.detach().clamp(min=-2.3, max=3.0).item())
    with torch.no_grad():
        model.log_temp.fill_(fitted)
    return float(torch.exp(model.log_temp).item())


class SynergyNetBundle:
    """Inference wrapper exposing ``DeckSynergyNet`` with fast vectorized CPU scoring."""

    def __init__(
        self,
        model: DeckSynergyNet,
        card_to_idx: dict[int, int],
        tower_to_idx: dict[int, int],
        *,
        meta_embeddings: Tensor | None = None,
        meta_strengths: Tensor | None = None,
        seen_deck_keys: set[tuple[int, ...]] | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.device = device if device is not None else torch.device("cpu")
        self.model = model.to(self.device)
        self.model.eval()
        self.card_to_idx = card_to_idx
        self.tower_to_idx = tower_to_idx
        self.seen_deck_keys: set[tuple[int, ...]] = seen_deck_keys or set()
        self.meta_embeddings: Tensor | None = (
            meta_embeddings.to(self.device) if meta_embeddings is not None else None
        )
        self.meta_strengths: Tensor | None = (
            meta_strengths.to(self.device) if meta_strengths is not None else None
        )

    @torch.no_grad()
    def encode_decks(self, decks: Sequence[MetaDeck]) -> tuple[Tensor, Tensor, Tensor]:
        """Encode candidate decks into ``(embeddings, strengths, validity_probs)``."""
        n_decks = len(decks)
        cards = np.zeros((n_decks, 8), dtype=np.int64)
        evos = np.zeros((n_decks, 8), dtype=np.float32)
        heroes = np.zeros((n_decks, 8), dtype=np.float32)
        towers = np.zeros(n_decks, dtype=np.int64)
        for i, deck in enumerate(decks):
            c_idx, e_fl, h_fl, t_idx = encode_deck_tensors(
                deck.card_ids,
                deck.required_evo_card_ids,
                deck.required_hero_card_ids,
                deck.tower_troop_id,
                self.card_to_idx,
                self.tower_to_idx,
            )
            cards[i] = c_idx
            evos[i] = e_fl
            heroes[i] = h_fl
            towers[i] = t_idx

        u_mat, linear_bias = self.model.encode_deck_with_bias(
            torch.from_numpy(cards).to(self.device),
            torch.from_numpy(evos).to(self.device),
            torch.from_numpy(heroes).to(self.device),
            torch.from_numpy(towers).to(self.device),
        )
        g_vec = self.model.intrinsic_strength(u_mat) + linear_bias
        v_probs = torch.sigmoid(self.model.validity_logit(u_mat))
        return u_mat, g_vec, v_probs

    @torch.no_grad()
    def set_meta_reference(self, meta_decks: Sequence[MetaDeck]) -> None:
        """Precompute reference meta deck embeddings for fast ``U_cand @ S @ U_meta.T`` serving."""
        if not meta_decks:
            self.meta_embeddings = None
            self.meta_strengths = None
            return
        u_meta, g_meta, _ = self.encode_decks(meta_decks)
        self.meta_embeddings = u_meta.detach()
        self.meta_strengths = g_meta.detach()

    @torch.no_grad()
    def predict_logits(self, df: pd.DataFrame, *, batch_size: int = 512) -> np.ndarray[Any, Any]:
        """Predict temperature-calibrated equal-level matchup logits for ``df``."""
        if df.empty:
            return np.zeros(0, dtype=np.float64)
        tensors = dataframe_to_tensors(df, self.card_to_idx, self.tower_to_idx)
        n_rows = len(df)
        outputs: list[Tensor] = []
        for start in range(0, n_rows, batch_size):
            end = min(n_rows, start + batch_size)
            logits = self.model(
                tensors["cards_a"][start:end].to(self.device),
                tensors["evos_a"][start:end].to(self.device),
                tensors["heroes_a"][start:end].to(self.device),
                tensors["tower_a"][start:end].to(self.device),
                tensors["cards_b"][start:end].to(self.device),
                tensors["evos_b"][start:end].to(self.device),
                tensors["heroes_b"][start:end].to(self.device),
                tensors["tower_b"][start:end].to(self.device),
                apply_temperature=True,
            )
            outputs.append(logits.cpu())
        return np.asarray(torch.cat(outputs, dim=0).numpy(), dtype=np.float64)

    @torch.no_grad()
    def predict_proba(self, df: pd.DataFrame, *, batch_size: int = 512) -> np.ndarray[Any, Any]:
        """Predict calibrated equal-level win probabilities ``P(A beats B)``."""
        logits = self.predict_logits(df, batch_size=batch_size)
        return np.asarray(1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0))), dtype=np.float64)

    @torch.no_grad()
    def score_decks(self, decks: Sequence[MetaDeck]) -> np.ndarray[Any, Any]:
        """Vectorized single-deck scoring via ``U_cand @ S @ U_meta.T`` gated by validity."""
        if not decks:
            return np.zeros(0, dtype=np.float64)
        u_cand, g_cand, v_probs = self.encode_decks(decks)
        temp = self.model.temperature

        if self.meta_embeddings is not None and self.meta_strengths is not None:
            skew = self.model.skew_matrix
            logits = (
                (g_cand.unsqueeze(1) - self.meta_strengths.unsqueeze(0))
                + (u_cand @ skew) @ self.meta_embeddings.transpose(0, 1)
            ) / temp
            expected_wr = torch.sigmoid(logits).mean(dim=1)
        else:
            expected_wr = torch.sigmoid(g_cand / temp)

        gated = (expected_wr * v_probs).clamp(0.0, 1.0)
        return np.asarray(gated.cpu().numpy(), dtype=np.float64)

    def score_single_deck(self, deck: MetaDeck) -> float:
        """Score a single deck in ``[0.0, 1.0]`` gated by the contrastive validity head."""
        return float(self.score_decks([deck])[0])

    def save_checkpoint(self, path: Path) -> None:
        """Save portable ``.pt`` checkpoint safe for ``weights_only=True`` loading."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "config": asdict(self.model.config),
            "card_to_idx": self.card_to_idx,
            "tower_to_idx": self.tower_to_idx,
            "log_temp": float(self.model.log_temp.detach().cpu().item()),
            "seen_deck_keys": [list(key) for key in sorted(self.seen_deck_keys)],
            "meta_embeddings": (
                self.meta_embeddings.detach().cpu() if self.meta_embeddings is not None else None
            ),
            "meta_strengths": (
                self.meta_strengths.detach().cpu() if self.meta_strengths is not None else None
            ),
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(
        cls,
        path: Path,
        *,
        device: torch.device | None = None,
    ) -> SynergyNetBundle:
        """Load a portable ``.pt`` checkpoint safely onto ``device`` (default CPU)."""
        target_device = device if device is not None else torch.device("cpu")
        payload = torch.load(path, map_location=target_device, weights_only=True)
        config = DeckSynergyNetConfig(**payload["config"])
        model = DeckSynergyNet(config)
        model.load_state_dict(payload["state_dict"])
        with torch.no_grad():
            model.log_temp.fill_(float(payload.get("log_temp", 0.0)))
        seen = {tuple(int(c) for c in key) for key in payload.get("seen_deck_keys", [])}
        card_to_idx = {int(k): int(v) for k, v in payload["card_to_idx"].items()}
        tower_to_idx = {int(k): int(v) for k, v in payload["tower_to_idx"].items()}
        return cls(
            model,
            card_to_idx,
            tower_to_idx,
            meta_embeddings=payload.get("meta_embeddings"),
            meta_strengths=payload.get("meta_strengths"),
            seen_deck_keys=seen,
            device=target_device,
        )


class TorchSynergyScorer:
    """Adapter exposing ``SynergyNetBundle`` via Phase 2's ``SynergyScorer`` protocol."""

    def __init__(self, bundle: SynergyNetBundle) -> None:
        self._bundle = bundle
        self._cache: dict[str, float] = {}

    @classmethod
    def from_checkpoint(
        cls,
        path: Path,
        *,
        meta_decks: Sequence[MetaDeck] | None = None,
        device: torch.device | None = None,
    ) -> TorchSynergyScorer:
        """Load checkpoint and optionally override the top-K meta reference deck bank."""
        bundle = SynergyNetBundle.load_checkpoint(path, device=device)
        if meta_decks is not None:
            bundle.set_meta_reference(meta_decks)
        return cls(bundle)

    def warm_cache(self, decks: Sequence[MetaDeck]) -> None:
        """Batch-score ``decks`` in one vectorized pass for instant lookup during solving."""
        scores = self._bundle.score_decks(decks)
        for deck, score in zip(decks, scores.tolist(), strict=True):
            self._cache[deck.deck_id] = float(score)

    def score(self, deck: MetaDeck) -> float:
        """Return validity-gated expected matchup synergy score in ``[0.0, 1.0]``."""
        cached = self._cache.get(deck.deck_id)
        if cached is not None:
            return cached
        score = self._bundle.score_single_deck(deck)
        self._cache[deck.deck_id] = score
        return score


__all__ = [
    "DeckSynergyNet",
    "DeckSynergyNetConfig",
    "SynergyNetBundle",
    "TorchSynergyScorer",
    "build_default_vocabs",
    "dataframe_to_tensors",
    "encode_deck_tensors",
    "fit_temperature_lbfgs",
    "sample_corrupted_decks",
    "select_torch_device",
]

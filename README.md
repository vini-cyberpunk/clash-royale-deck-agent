# clash-royale-deck-agent

AI-powered Clash Royale **4-unique-deck (32-card disjoint)** optimizer combining strict competitive data curation, hybrid ML deck-synergy/validity scoring, exact OR-Tools CP-SAT optimization, counterfactual upgrade/Evo ROI simulation, and a tool-calling AI strategist UI.

## Architecture

```mermaid
flowchart LR
    API["Clash Royale API<br/>(PoL Rankings + 1-Hop BFS)"] --> Filter["Strict Mode Filter<br/>(modes.py)"]
    Filter --> Corpus["Meta Corpus Builder<br/>(meta_decks.parquet)"]
    Filter --> ML["Hybrid ML Scoring<br/>(LightGBM + ValidityGate<br/>/ PyTorch DeckSynergyNet)"]
    API --> Profiler["Playstyle Profiler<br/>(playstyle.py)"]
    Corpus --> Eval["5-Pillar Evaluator<br/>(evaluator.py)"]
    ML --> Eval
    Profiler --> Eval
    Eval --> Solver["OR-Tools CP-SAT<br/>(32-Card Disjoint + Top-K)"]
    Solver --> Advisor["Counterfactual ROI Advisor<br/>(advisor.py)"]
    Solver --> Agent["AI Strategist Agent<br/>(coach.py + Streamlit)"]
    Advisor --> Agent
```

| Layer | Modules | Responsibility |
| --- | --- | --- |
| **Data & Domain** | `models/clash.py`, `api/client.py`, `domain/cards.py`, `domain/modes.py` | Strict Pydantic v2 schemas, rarity-offset level normalizer (`1–16`), Evo/Hero bitmask parsing (`1`/`2`/`3`), 124-card role & sensitivity registry, and strict competitive mode allowlist (excludes Chaos/Draft/7x/2v2/modifiers). |
| **ML Scoring** | `ml/features.py`, `ml/synergy_lgbm.py`, `ml/level_calibrator.py`, `ml/validity_gate.py`, `ml/synergy_net.py` | Anti-symmetric LightGBM Model A + monotonic Model B level calibrator, scale-invariant `DeckValidityGate`, `HybridSynergyScorer`, and optional PyTorch Set-Attention `DeckSynergyNet` with Bradley-Terry skip & 2-stage training. |
| **Optimization & ROI** | `profiler/playstyle.py`, `scoring/evaluator.py`, `optimizer/candidates.py`, `optimizer/solver.py`, `optimizer/advisor.py` | Win-weighted playstyle profiling, hard feasibility gates, 5-pillar scoring (`general`, `balanced`, `ladder_push`, `level_capped`), safe 1-card substitutions, stratified CP-SAT 32-card-disjoint solver, and counterfactual upgrade/Evo ROI advisor. |
| **Agent & UI** | `agent/coach.py`, `scripts/recommend_decks.py`, `app/streamlit_app.py` | Natural-language constraint parsing + optional Gemini/OpenAI-compatible tool calling (with offline deterministic fallback), CLI recommender, and Streamlit dashboard with 1-click Clash Royale copy URLs. |

## Verified Benchmarks

- **Dataset**: 21,287 live deduplicated competitive 1v1 matches (`19,169` equal-level, `2,118` unequal-level) via Path of Legends global seeding & 1-hop BFS.
- **Model A (LightGBM equal-level matchup)**: `ECE = 0.0092`, `AUROC = 0.5701`, `log_loss = 0.6853`.
- **Anti-Bullshit `DeckValidityGate`** (after scale-invariant + symmetric OOF co-occurrence fix): `real_mean = 0.9800` (median `0.9950`, p10 `0.9698`), `broken_mean = 0.0128`, **`AUROC = 1.0000`**.
- **CP-SAT Solver**: `OPTIMAL` on 1,931 expanded candidates (stratified pruning to top 300, 8 workers), guaranteeing exact **32 unique cards** and archetype diversity.
- **Quality Gates**: `ruff check`, `mypy --strict src`, and `150+` offline unit/invariance/CLI tests passing in `< 10s`.

## Quickstart

### 1. Environment & API Key

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev,ml]"       # Core + LightGBM baseline
uv pip install -e ".[dev,ml,app]"   # Add Streamlit dashboard
uv pip install -e ".[torch]"        # Optional PyTorch DeckSynergyNet

cp .env.example .env                # Set CR_API_TOKEN (and optional GEMINI_API_KEY / OPENAI_API_KEY)
```

### 2. Crawl Live Data & Train Models

```bash
# Optional: capture sanitized fixtures for offline testing
.venv/bin/python scripts/fetch_fixtures.py --player-tag "#YOURTAG"

# Crawl global Path of Legends 1v1 matches (1-hop BFS, resumable Parquet)
.venv/bin/python scripts/collect_matches.py --seed-limit 200 --max-players 1000 --concurrency 8

# Aggregate top competitive meta decks
.venv/bin/python scripts/build_meta_corpus.py --input data/raw/matches.parquet --output data/meta_decks.parquet

# Train LightGBM Model A + DeckValidityGate + Model B calibrator
.venv/bin/python scripts/train_baseline.py --matches data/raw/matches.parquet --meta-decks data/meta_decks.parquet

# Optional (GPU/CPU): Train permutation-invariant PyTorch DeckSynergyNet
.venv/bin/python scripts/train_synergy_net.py --matches data/raw/matches.parquet --meta-decks data/meta_decks.parquet
```

### 3. Recommend 4 Unique Decks (CLI & Streamlit UI)

```bash
# CLI (auto-loads HybridSynergyScorer if models/*.joblib exist)
.venv/bin/python scripts/recommend_decks.py \
  --player-json tests/fixtures/player.json \
  --battlelog-json tests/fixtures/battlelog.json \
  --meta-decks data/meta_decks.parquet \
  --mode general \
  --expand-variants \
  --top-k 2

# Interactive Streamlit dashboard
.venv/bin/streamlit run app/streamlit_app.py
```

## Verification

```bash
.venv/bin/ruff check
.venv/bin/mypy src
.venv/bin/pytest
```

## Repository Structure

```text
app/streamlit_app.py        Interactive dashboard & AI strategist chat
data/seed_meta_decks.json   Curated 30-deck seed corpus across all 8 archetypes
scripts/
  fetch_fixtures.py         Sanitized API fixture capture CLI
  collect_matches.py        Resumable async 1-hop BFS match crawler
  build_meta_corpus.py      Live meta-deck Parquet aggregator
  train_baseline.py         LightGBM Model A + ValidityGate + Model B training CLI
  train_synergy_net.py      2-stage PyTorch DeckSynergyNet training CLI
  recommend_decks.py        CLI 4-deck recommender with copy URLs
src/cr_agent/
  api/                      Typed async Clash Royale API client
  models/                   Pydantic v2 domain models & level normalizer
  domain/                   124-card role registry & strict mode allowlist
  profiler/                 Battlelog playstyle profiler
  scoring/                  Feasibility gates & 5-pillar evaluator
  optimizer/                Safe 1-card variants, CP-SAT solver, ROI advisor
  ml/                       LightGBM, ValidityGate, calibrator, DeckSynergyNet
  agent/                    Tool-calling AI strategist with offline fallback
tests/                      Offline unit, invariance, anti-greedy, & CLI smoke tests
```

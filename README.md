# clash-royale-deck-agent

[![Live App](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?logo=streamlit&logoColor=white)](https://clash-royale-deck-agent.streamlit.app/)
[![CI](https://github.com/vini-cyberpunk/clash-royale-deck-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/vini-cyberpunk/clash-royale-deck-agent/actions)

AI-powered Clash Royale **Multi-Format (`Ladder 1` / `Seasonal 2` / `War 4`)** deck optimizer combining strict competitive data curation, a data-driven **Level-11 Spell + Tower-Troop Breakpoint Simulator**, hybrid ML deck-synergy/validity scoring, exact OR-Tools CP-SAT optimization, **2026 3-slot Evo/Hero/Wild rules**, a mode-independent overall **Versatility & Deck-Unlock Upgrade Advisor**, and a tool-calling AI strategist UI.

**Live app:** https://clash-royale-deck-agent.streamlit.app/

## v2.0 Feature Highlights

- **Multi-Format CP-SAT Optimization**: Solve exact disjoint optimal rosters for **Ladder (`1` deck)**, **Seasonal (`2` decks)**, or **Clan War (`4` decks, 32 unique cards)** with archetype diversity, steep `-3+` win-condition floor penalty, and Top-K alternatives.
- **2026 3-Slot Evo / Hero / Wild Rules**: Enforces Arena-aware Evolution, Hero, Champion, and Wild slot limits, awarding `1.0` credit for exact meta forms and `0.75` partial credit (with auto-slotting into Slots 1–3) for alternative owned Evos/Heroes inside the same 8 cards.
- **Core Synergy Protection & Smart Tower Troops**: `domain/synergy.py` locks 18 protected two-card cores and sole win conditions during 1-card swaps, rejects swaps that introduce new anti-synergies, scores Tower Troop ↔ archetype fit (auto-selecting the player's best legal owned Tower Troop), and flags exact 70-hand starting-hand brick risk (`>= 15%` all `4+` elixir hands).
- **`HIGH_LADDER` Preset**: Dedicated high-ladder scoring preset alongside `general`, `balanced`, `ladder_push`, and `level_capped`.
- **Data-Driven Exact `Lv11–16` Breakpoint Simulator**:
  - Backed by `data/card_stats_lv11.json` (zero hardcoded victim/miss lists) with exact `Lv11–16` tables (`resolve_stat()`), fallback 10% per-level scaling, wave-by-wave shield absorption (`Guards`), ground-only spell filtering, **troop-vs-troop swarm/splash 1-shot flips**, and **all 4 Tower Troops** (`Tower Princess`, `Cannoneer`, `Dagger Duchess`, `Royal Chef`) using physics-based `hit_speed <= 0.5` burst-tower rules.
  - **Daily MediaWiki Auto-Sync**: `.github/workflows/sync_stats.yml` runs daily (`cron: "0 5 * * *"`), parses Fandom's rendered HTML `unit-statistics-table` for exact `Lv11–16` values (`scripts/sync_card_stats.py`), enforces `value > 0`, `±40%` anti-vandalism guardrails, and monotonicity checks, runs full CI gates (`ruff check`, `mypy src`, `pytest`), opens a PR scoped strictly to `data/card_stats_lv11.json`, and auto-merges + promotes `production` once checks pass.
- **Batched ML Synergy & Validity Scoring**: Vectorized `score_batch()` across `SynergyLightGBMModel`, `DeckValidityGate`, and `HybridSynergyScorer` for fast corpus evaluation.
- **Zero-Propensity Mastery + 6D Skill-Transfer Personalization**: Profiles player mastery and playstyle without propensity bias and transfers learned skill across 6D deck features.
- **Overall Versatility & Deck-Unlock Upgrade Advisor**: Mode-independent upgrade and Evo/Hero recommendations scored across the entire real meta corpus (`All`, `Ready Now`, `Unlock Decks`, and per-rarity views) to maximize archetype breadth and unlock stronger playable decks rather than tunnel-visioning on one active lineup.
- **5-Second Google Sheet Feedback Loop**: Lightweight in-app feedback capture feeding directly into a Google Sheet for continuous evaluation and tuning.
- **Opponent Scout & Counter Builder**: Counter a player `#TAG` pool or a **single deck** (copy-deck link, 8-card picker, or meta preset), target one scouted deck or all decks with **Top 1–5** counters, run **4v4 Duel CP-SAT 1-to-1 pairing** with a color-coded matchup matrix, and toggle **Friendly (Lv 11 Cap)** for zero card/tower/elixir bias.
- **CI/CD Pipeline (`main -> CI -> production`)**: Every push/PR to `main` runs `ruff check`, `mypy src` (`strict = true` in `pyproject.toml`), and `pytest` (**298 passing tests**); green `CI` runs automatically fast-forward `production` via `.github/workflows/cd.yml`.

## Architecture

```mermaid
flowchart LR
    API["Clash Royale API<br/>(PoL Rankings + 1-Hop BFS)"] --> Filter["Strict Mode Filter<br/>(modes.py)"]
    Filter --> Corpus["Meta Corpus Builder<br/>(meta_decks.parquet)"]
    Filter --> ML["Hybrid ML Scoring<br/>(Skew-Symmetric Bilinear<br/>+ ValidityGate)"]
    API --> Profiler["Playstyle Profiler<br/>(Zero-Propensity Mastery<br/>+ 6D Skill Transfer)"]
    Stats["Level-11 Stats JSON<br/>(MediaWiki PR Auto-Sync)"] --> BP["Breakpoint Simulator<br/>(Spells + 4 Tower Troops)"]
    Corpus --> Eval["5-Pillar Evaluator<br/>(HIGH_LADDER + 2026 Slots)"]
    ML --> Eval
    Profiler --> Eval
    BP --> Eval
    Eval --> Solver["OR-Tools CP-SAT<br/>(Ladder 1 / Seasonal 2 / War 4)"]
    Solver --> Advisor["Per-Rarity Upgrade &<br/>Evo/Hero ROI Advisor"]
    Solver --> Agent["AI Strategist Agent<br/>(coach.py + Streamlit)"]
    Advisor --> Agent
    Agent --> Sheet["5s Google Sheet<br/>Feedback Loop"]
```

| Layer | Modules | Responsibility |
| --- | --- | --- |
| **Data & Domain** | `models/clash.py`, `api/client.py`, `domain/cards.py`, `domain/modes.py`, `domain/economy.py`, `domain/interactions.py`, `domain/synergy.py` | Strict Pydantic v2 schemas, rarity-offset level normalizer (`1–16`), Evo/Hero bitmask parsing (`1`/`2`/`3`), 124-card role & sensitivity registry, strict competitive mode allowlist, upgrade economy tables, exact `Lv11–16` Spell/Troop/Tower-Troop breakpoint simulator, and synergy module (protected core pairs, tower troop synergy, 70-hand starting-hand brick probability, 4-card cycle). |
| **ML Scoring** | `ml/features.py`, `ml/bilinear.py`, `ml/synergy_lgbm.py`, `ml/level_calibrator.py`, `ml/validity_gate.py`, `ml/matchups.py` | Anti-symmetric `SkewSymmetricBilinearModel` (default) + optional LightGBM baseline, monotonic Model B level calibrator, scale-invariant `DeckValidityGate`, `HybridSynergyScorer`, and volume-weighted meta matchup analyzer. |
| **Optimization & ROI** | `profiler/playstyle.py`, `scoring/evaluator.py`, `optimizer/candidates.py`, `optimizer/solver.py`, `optimizer/advisor.py` | Zero-Propensity Mastery + 6D Skill-Transfer profiling, hard feasibility gates, 2026 3-slot Evo/Hero/Wild rules, 5-pillar scoring (`general`, `balanced`, `ladder_push`, `high_ladder`, `level_capped`), safe 1-card substitutions, Multi-Format CP-SAT solver (`1`/`2`/`4` decks), and per-rarity counterfactual upgrade & Evo/Hero ROI advisor. |
| **Agent, Feedback & UI** | `agent/coach.py`, `feedback/store.py`, `scripts/recommend_decks.py`, `app/streamlit_app.py` | Natural-language constraint parsing + optional Gemini/OpenAI-compatible tool calling (with offline deterministic fallback), CLI recommender, 5-second Google Sheet feedback loop, and live Streamlit dashboard with 1-click Clash Royale copy URLs. |

## Verified Benchmarks

> *Note: Live dataset and model metrics auto-refresh daily at `04:00 UTC` via GitHub Actions (`.github/workflows/refresh_meta.yml`); see [`artifacts/metadata.json`](artifacts/metadata.json) for the latest snapshot. Snapshot below: **`2026-12-30`**.*

- **Dataset**: 118,770 live deduplicated competitive 1v1 matches (`94,559` equal-level, `24,211` unequal-level) via Path of Legends global seeding & 1-hop BFS (`1,000` meta decks).
- **Model A (Skew-Symmetric Bilinear equal-level matchup)**: `ECE = 0.0150`, `AUROC = 0.6510`.
- **Anti-Bullshit `DeckValidityGate`**: `AUROC = 1.0000` (real mean `0.476` combined hybrid score vs. broken `0.003`).
- **20-Player Real Clan Benchmark (`scripts/benchmark_players.py`, prior 91K bilinear `artifacts/`)**: **`100%`** Ladder / Seasonal / War feasibility, `WCDef = 1.52`, `CritBP = 3.70`, and **War 4-Deck CP-SAT** `Mean Q_set = 72.39` / `MinDeck = 64.65` vs. Greedy `69.64 / 60.18` vs. Top-Meta `64.55 / 55.55` (run under shared CPU load; idle `p50 ≈ 1.2s`).
- **CP-SAT Solver**: `OPTIMAL` on expanded candidates (stratified pruning to top 300, up to 4 workers), guaranteeing exact disjoint rosters across `Ladder 1` / `Seasonal 2` / `War 4`.
- **Quality Gates**: `ruff check`, `mypy src` (`strict = true` in `pyproject.toml`), and **298 passing tests** (enforced in CI before CD promotes `main` → `production`).

## Quickstart

### 1. Environment & API Key

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev,ml]"       # Core + bilinear/LightGBM ML stack
uv pip install -e ".[dev,ml,app]"   # Add Streamlit dashboard

cp .env.example .env                # Set CR_API_TOKEN (and optional GEMINI_API_KEY / OPENAI_API_KEY)
```

### 2. Crawl Live Data, Sync Stats & Train Models

```bash
# Optional: capture sanitized fixtures for offline testing
.venv/bin/python scripts/fetch_fixtures.py --player-tag "#YOURTAG"

# Sync Level-11 spell, troop, and Tower Troop stats from Fandom MediaWiki (--dry-run to preview)
.venv/bin/python scripts/sync_card_stats.py --dry-run

# Crawl global Path of Legends 1v1 matches (1-hop BFS, resumable Parquet)
.venv/bin/python scripts/collect_matches.py --seed-limit 200 --max-players 1000 --concurrency 8

# Aggregate top competitive meta decks
.venv/bin/python scripts/build_meta_corpus.py --input data/raw/matches.parquet --output data/meta_decks.parquet

# Train Skew-Symmetric Bilinear Model A + DeckValidityGate + Model B calibrator
.venv/bin/python scripts/train_baseline.py --matches data/raw/matches.parquet --meta-decks data/meta_decks.parquet
```

### 3. Recommend Decks (CLI & Streamlit UI)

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

## Verification & CI/CD

```bash
.venv/bin/ruff check
.venv/bin/mypy src
.venv/bin/pytest
```

- **CI** (`.github/workflows/ci.yml`): Runs `ruff check`, `mypy src` (`strict = true` in `pyproject.toml`), and `pytest` on pushes and PRs to `main`.
- **CD** (`.github/workflows/cd.yml`): Fast-forwards `main` → `production` automatically after `CI` succeeds.
- **Meta Refresh** (`.github/workflows/refresh_meta.yml`): Runs daily (`cron: "0 4 * * *"`) + manual `workflow_dispatch`; runs a 30-day rolling match crawl, builds the 8-card core de-fragmented corpus, retrains bilinear artifacts behind quality gates, runs full CI (`ruff`, `mypy src`, `pytest`), and auto-merges + promotes `production`.
- **Stat Auto-Sync** (`.github/workflows/sync_stats.yml`): Runs daily (`cron: "0 5 * * *"`) + manual `workflow_dispatch`; syncs exact `Lv11–16` stats from Fandom MediaWiki with `±40%` guardrails, runs full CI (`ruff`, `mypy src`, `pytest`), and auto-merges + promotes `production`.
- **Keep-Alive** (`.github/workflows/keep_alive.yml`): Runs every 6 hours (`cron: "0 */6 * * *"`) + manual `workflow_dispatch` to wake the hosted Streamlit app if sleeping.

## Repository Structure

```text
.github/workflows/
  ci.yml                    Lint, strict mypy (via pyproject.toml), and pytest on main
  cd.yml                    Promote green main -> production
  keep_alive.yml            6-hour Playwright wake-up ping for Streamlit app
  refresh_meta.yml          Daily 30-day rolling crawl, corpus & bilinear refresh (auto-merge)
  sync_stats.yml            Daily MediaWiki exact Lv11-16 stat sync (auto-merge)
app/streamlit_app.py        Live dashboard, ROI guide, feedback loop & AI chat
data/
  card_stats_lv11.json      Exact Lv11-16 stats (spells, troops, 4 tower troops)
  seed_meta_decks.json      Curated 30-deck seed corpus across all 8 archetypes
scripts/
  sync_card_stats.py        MediaWiki exact Lv11-16 stat sync & --verify-only checker
  fetch_fixtures.py         Sanitized API fixture capture CLI
  collect_matches.py        Resumable async 1-hop BFS match crawler
  build_meta_corpus.py      8-card core de-fragmented meta-deck Parquet aggregator
  refresh_artifacts.py      Quality-gated 30-day rolling meta & ML refresh pipeline
  train_baseline.py         Bilinear/LightGBM Model A + ValidityGate + Model B training CLI
  recommend_decks.py        CLI Multi-Format recommender with copy URLs
  benchmark_players.py      Multi-player clan benchmark CLI vs. Greedy & Top-Meta
src/cr_agent/
  api/                      Typed async Clash Royale API client
  models/                   Pydantic v2 domain models & level normalizer
  domain/                   Card registry, modes, economy, interactions & synergy
  profiler/                 Zero-Propensity Mastery + 6D Skill-Transfer profiler
  scoring/                  Feasibility gates & 5-pillar evaluator
  optimizer/                Safe 1-card variants, Multi-Format CP-SAT & ROI advisor
  ml/                       Bilinear, LightGBM, ValidityGate, calibrator & matchups
  feedback/                 Feedback store & Google Sheet loop
  agent/                    Tool-calling AI strategist with offline fallback
tests/                      Unit, invariance, sync, stress & CLI tests
```

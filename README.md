# clash-royale-deck-agent

[![Live App](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?logo=streamlit&logoColor=white)](https://clash-royale-deck-agent.streamlit.app/)
[![CI](https://github.com/clash-royale-deck-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/clash-royale-deck-agent/actions)

AI-powered Clash Royale **Multi-Format (`Ladder 1` / `Seasonal 2` / `War 4`)** deck optimizer combining strict competitive data curation, a data-driven **Level-11 Spell + Tower-Troop Breakpoint Simulator**, hybrid ML deck-synergy/validity scoring, exact OR-Tools CP-SAT optimization, **2026 3-slot Evo/Hero/Wild rules**, counterfactual per-rarity upgrade & Evo/Hero ROI simulation, and a tool-calling AI strategist UI.

**Live app:** https://clash-royale-deck-agent.streamlit.app/

## v1.0 Feature Highlights

- **Multi-Format CP-SAT Optimization**: Solve exact disjoint optimal rosters for **Ladder (`1` deck)**, **Seasonal (`2` decks)**, or **Clan War (`4` decks, 32 unique cards)** with archetype diversity and Top-K alternatives.
- **2026 3-Slot Evo / Hero / Wild Rules**: Enforces Evolution, Hero, and Wild slot eligibility and synergy scoring accurately across every deck candidate.
- **`HIGH_LADDER` Preset**: Dedicated high-ladder scoring preset alongside `general`, `balanced`, `ladder_push`, and `level_capped`.
- **Data-Driven Level-11 Spell + Tower-Troop Breakpoint Simulator**:
  - Backed by `data/card_stats_lv11.json` (zero hardcoded victim/miss lists) with exact 10% per-level scaling (`round(base_lv11 * 1.1^(level - 11))`), wave-by-wave shield absorption (`Guards`), ground-only spell filtering (`The Log`, `Barbarian Barrel`, `Earthquake`), and **all 4 Tower Troops** (`Tower Princess`, `Cannoneer`, `Dagger Duchess`, `Royal Chef`).
  - **Scheduled MediaWiki Auto-Sync**: `.github/workflows/sync_stats.yml` runs twice weekly (`cron: "0 6 * * 1,4"`), parses Fandom's rendered HTML `unit-statistics-table` by column header for row `11` (`scripts/sync_card_stats.py`), enforces `value > 0` and `±40%` anti-vandalism guardrails, runs `pytest tests/test_interactions.py`, and opens a review PR scoped strictly to `data/card_stats_lv11.json` against `main`.
- **Zero-Propensity Mastery + 6D Skill-Transfer Personalization**: Profiles player mastery and playstyle without propensity bias and transfers learned skill across 6D deck features.
- **Per-Rarity Upgrade & Evo/Hero ROI Guide**: Counterfactual `ΔQ` simulator ranking the highest-impact upgrades and Evo/Hero unlocks per rarity, including exact fatal breakpoints rescued.
- **5-Second Google Sheet Feedback Loop**: Lightweight in-app feedback capture feeding directly into a Google Sheet for continuous evaluation and tuning.
- **CI/CD Pipeline (`main -> CI -> production`)**: Every push/PR to `main` runs `ruff check`, `mypy --strict src`, and `pytest` (**216 passing tests**); green `CI` runs automatically fast-forward `production` via `.github/workflows/cd.yml`.

## Architecture

```mermaid
flowchart LR
    API["Clash Royale API<br/>(PoL Rankings + 1-Hop BFS)"] --> Filter["Strict Mode Filter<br/>(modes.py)"]
    Filter --> Corpus["Meta Corpus Builder<br/>(meta_decks.parquet)"]
    Filter --> ML["Hybrid ML Scoring<br/>(LightGBM + ValidityGate<br/>/ PyTorch DeckSynergyNet)"]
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
| **Data & Domain** | `models/clash.py`, `api/client.py`, `domain/cards.py`, `domain/modes.py`, `domain/economy.py`, `domain/interactions.py` | Strict Pydantic v2 schemas, rarity-offset level normalizer (`1–16`), Evo/Hero bitmask parsing (`1`/`2`/`3`), 124-card role & sensitivity registry, strict competitive mode allowlist, upgrade economy tables, and data-driven Level-11 Spell + Tower-Troop breakpoint simulator. |
| **ML Scoring** | `ml/features.py`, `ml/synergy_lgbm.py`, `ml/level_calibrator.py`, `ml/validity_gate.py`, `ml/synergy_net.py` | Anti-symmetric LightGBM Model A + monotonic Model B level calibrator, scale-invariant `DeckValidityGate`, `HybridSynergyScorer`, and optional PyTorch Set-Attention `DeckSynergyNet` with Bradley-Terry skip & 2-stage training. |
| **Optimization & ROI** | `profiler/playstyle.py`, `scoring/evaluator.py`, `optimizer/candidates.py`, `optimizer/solver.py`, `optimizer/advisor.py` | Zero-Propensity Mastery + 6D Skill-Transfer profiling, hard feasibility gates, 2026 3-slot Evo/Hero/Wild rules, 5-pillar scoring (`general`, `balanced`, `ladder_push`, `high_ladder`, `level_capped`), safe 1-card substitutions, Multi-Format CP-SAT solver (`1`/`2`/`4` decks), and per-rarity counterfactual upgrade & Evo/Hero ROI advisor. |
| **Agent, Feedback & UI** | `agent/coach.py`, `feedback/store.py`, `scripts/recommend_decks.py`, `app/streamlit_app.py` | Natural-language constraint parsing + optional Gemini/OpenAI-compatible tool calling (with offline deterministic fallback), CLI recommender, 5-second Google Sheet feedback loop, and live Streamlit dashboard with 1-click Clash Royale copy URLs. |

## Verified Benchmarks

- **Dataset**: 21,287 live deduplicated competitive 1v1 matches (`19,169` equal-level, `2,118` unequal-level) via Path of Legends global seeding & 1-hop BFS.
- **Model A (LightGBM equal-level matchup)**: `ECE = 0.0092`, `AUROC = 0.5701`, `log_loss = 0.6853`.
- **Anti-Bullshit `DeckValidityGate`**: `real_mean = 0.9800` (median `0.9950`, p10 `0.9698`), `broken_mean = 0.0128`, **`AUROC = 1.0000`**.
- **CP-SAT Solver**: `OPTIMAL` on 1,931 expanded candidates (stratified pruning to top 300, 8 workers), guaranteeing exact disjoint rosters across `Ladder 1` / `Seasonal 2` / `War 4`.
- **Quality Gates**: `ruff check`, `mypy --strict src`, and **216 passing tests** (enforced in CI before CD promotes `main` → `production`).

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

# Train LightGBM Model A + DeckValidityGate + Model B calibrator
.venv/bin/python scripts/train_baseline.py --matches data/raw/matches.parquet --meta-decks data/meta_decks.parquet

# Optional (GPU/CPU): Train permutation-invariant PyTorch DeckSynergyNet
.venv/bin/python scripts/train_synergy_net.py --matches data/raw/matches.parquet --meta-decks data/meta_decks.parquet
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

- **CI** (`.github/workflows/ci.yml`): Runs `ruff check`, `mypy src`, and `pytest` (216 tests) on pushes and PRs to `main`.
- **CD** (`.github/workflows/cd.yml`): Fast-forwards `main` → `production` automatically after `CI` succeeds.
- **Stat Auto-Sync** (`.github/workflows/sync_stats.yml`): Runs twice weekly (`Mon`/`Thu` `06:00 UTC`) + manual `workflow_dispatch`, verifies `pytest tests/test_interactions.py`, and opens a PR scoped strictly to `data/card_stats_lv11.json` via `peter-evans/create-pull-request@v6`.

## Repository Structure

```text
.github/workflows/
  ci.yml                    Lint, strict mypy, and pytest on main
  cd.yml                    Promote green main -> production
  sync_stats.yml            Scheduled MediaWiki Level-11 stat sync PR workflow
app/streamlit_app.py        Live dashboard, ROI guide, feedback loop & AI chat
data/
  card_stats_lv11.json      Level-11 base stats (spells, troops, 4 tower troops)
  seed_meta_decks.json      Curated 30-deck seed corpus across all 8 archetypes
scripts/
  sync_card_stats.py        MediaWiki HTML table stat sync with ±40% guardrails
  fetch_fixtures.py         Sanitized API fixture capture CLI
  collect_matches.py        Resumable async 1-hop BFS match crawler
  build_meta_corpus.py      Live meta-deck Parquet aggregator
  train_baseline.py         LightGBM Model A + ValidityGate + Model B training CLI
  train_synergy_net.py      2-stage PyTorch DeckSynergyNet training CLI
  recommend_decks.py        CLI Multi-Format recommender with copy URLs
src/cr_agent/
  api/                      Typed async Clash Royale API client
  models/                   Pydantic v2 domain models & level normalizer
  domain/                   Card registry, modes, economy & breakpoint simulator
  profiler/                 Zero-Propensity Mastery + 6D Skill-Transfer profiler
  scoring/                  Feasibility gates & 5-pillar evaluator
  optimizer/                Safe 1-card variants, Multi-Format CP-SAT & ROI advisor
  ml/                       LightGBM, ValidityGate, calibrator, DeckSynergyNet
  feedback/                 Feedback store & Google Sheet loop
  agent/                    Tool-calling AI strategist with offline fallback
tests/                      216 offline unit, invariance, sync, & CLI tests
```

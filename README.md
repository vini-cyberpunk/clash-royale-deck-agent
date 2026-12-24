# clash-royale-deck-agent

AI-powered Clash Royale 4-unique-deck (32-card disjoint) optimizer.

## Phase 1 Setup

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env  # fill in CR_API_TOKEN
```

## Capture Sanitized Fixtures

Run manually in your terminal once `CR_API_TOKEN` is configured in `.env`:

```bash
.venv/bin/python scripts/fetch_fixtures.py --player-tag "#YOURTAG"
```

This fetches and sanitizes `player.json`, `battlelog.json`, and `cards.json` into
`tests/fixtures/` after validating all responses against the Pydantic models.

## Verification

```bash
.venv/bin/ruff check
.venv/bin/mypy src
.venv/bin/pytest
```

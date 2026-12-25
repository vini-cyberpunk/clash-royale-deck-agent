#!/usr/bin/env python3
"""Sync Level-11 Clash Royale stats from the public Fandom MediaWiki API.

Queries ``https://clashroyale.fandom.com/api.php`` for the Tournament Standard
(Level 11) stats of every entry in ``data/card_stats_lv11.json``, applies strict
anti-vandalism guardrails (value > 0 and within ±40% of the prior value), prints
a readable diff of changes, and updates the JSON file unless ``--dry-run`` is set.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Final

import httpx
import typer

logger = logging.getLogger("sync_card_stats")

MEDIAWIKI_API_URL: Final[str] = "https://clashroyale.fandom.com/api.php"
DEFAULT_STATS_PATH: Final[Path] = (
    Path(__file__).resolve().parents[1] / "data" / "card_stats_lv11.json"
)
MAX_CHANGE_RATIO: Final[float] = 0.40
MEDIAWIKI_BATCH_SIZE: Final[int] = 25
USER_AGENT: Final[str] = "clash-royale-deck-agent-stat-sync/1.0 (automated balance checker)"

# Map canonical card names to Fandom wiki page titles when they differ.
WIKI_TITLE_OVERRIDES: Final[dict[str, str]] = {
    "P.E.K.K.A": "P.E.K.K.A.",
    "Mini P.E.K.K.A": "Mini P.E.K.K.A.",
}

app = typer.Typer(
    add_completion=False,
    help="Sync data/card_stats_lv11.json from the Clash Royale Fandom MediaWiki API.",
)


@dataclass(frozen=True)
class StatChange:
    """Single validated stat modification detected during sync."""

    section: str
    card_id: str
    card_name: str
    field: str
    old_value: int
    new_value: int

    @property
    def pct_delta(self) -> float:
        return ((self.new_value - self.old_value) / self.old_value) * 100.0

    def format_line(self) -> str:
        return (
            f"CHANGED {self.section:<12} {self.card_name} ({self.card_id}): "
            f"{self.field} {self.old_value} -> {self.new_value} ({self.pct_delta:+.1f}%)"
        )


def is_within_guardrail(
    old_value: int,
    new_value: int,
    max_ratio: float = MAX_CHANGE_RATIO,
) -> bool:
    """Return True iff ``new_value`` is positive and within ±``max_ratio`` of ``old_value``."""
    if new_value <= 0 or old_value <= 0:
        return False
    return abs(new_value - old_value) <= (old_value * max_ratio + 1e-9)


def _extract_first_int(raw: str) -> int | None:
    cleaned = raw.replace(",", "").strip()
    match = re.search(r"-?\d+", cleaned)
    if match is None:
        return None
    return int(match.group(0))


def _extract_lv11_row_cells(wikitext: str) -> list[str] | None:
    """Extract cell values from a Level 11 wikitable row if present."""
    # Single-line row: | 11 || 720 || 240 ...
    single = re.search(
        r"^\|\s*(?:'''|\*\*)?11(?:'''|\*\*)?\s*\|\|([^\n]+)",
        wikitext,
        flags=re.MULTILINE,
    )
    if single is not None:
        return [cell.strip() for cell in single.group(1).split("||")]

    # Multi-line row: |- \n | 11 \n | 720 \n | 240 ...
    block = re.search(
        r"^\|\s*(?:'''|\*\*)?11(?:'''|\*\*)?\s*\n((?:\|(?!-|\}).*\n?)+)",
        wikitext,
        flags=re.MULTILINE,
    )
    if block is not None:
        cells: list[str] = []
        for line in block.group(1).splitlines():
            stripped = line.strip()
            if stripped.startswith("|") and not stripped.startswith(("|-", "|}")):
                cells.append(stripped.lstrip("|").strip())
        if cells:
            return cells
    return None


def _extract_named_int(wikitext: str, patterns: tuple[str, ...]) -> int | None:
    for pattern in patterns:
        match = re.search(pattern, wikitext, flags=re.IGNORECASE)
        if match is not None:
            val = _extract_first_int(match.group(1))
            if val is not None:
                return val
    return None


def parse_spell_damage_from_wikitext(wikitext: str) -> int | None:
    """Extract Level-11 per-wave spell damage from Fandom wikitext."""
    named = _extract_named_int(
        wikitext,
        (
            r"\|\s*(?:damage_per_wave_lv11|area_damage_lv11|damage_lv11)\s*=\s*([^\n|{}]+)",
            r"damage_per_wave\s*=\s*([^\n|{}]+)",
        ),
    )
    if named is not None:
        return named

    # Fallback: table row for Level 11, first numeric column is per-wave/area damage.
    cells = _extract_lv11_row_cells(wikitext)
    if cells:
        return _extract_first_int(cells[0])
    return None


def parse_troop_stats_from_wikitext(
    wikitext: str,
    *,
    expects_shield: bool = False,
) -> tuple[int | None, int | None]:
    """Extract Level-11 ``(hp, shield_hp)`` from Fandom wikitext."""
    hp = _extract_named_int(
        wikitext,
        (
            r"\|\s*(?:hp_lv11|hitpoints_lv11|health_lv11)\s*=\s*([^\n|{}]+)",
            r"(?:hitpoints|hp)\s*=\s*([^\n|{}]+)",
        ),
    )
    shield = _extract_named_int(
        wikitext,
        (
            r"\|\s*(?:shield_hp_lv11|shield_lv11|shield_hitpoints_lv11)\s*=\s*([^\n|{}]+)",
            r"shield_hp\s*=\s*([^\n|{}]+)",
        ),
    )

    if hp is None or (expects_shield and shield is None):
        cells = _extract_lv11_row_cells(wikitext)
        if cells:
            if hp is None:
                hp = _extract_first_int(cells[0])
            if expects_shield and shield is None and len(cells) >= 2:
                shield = _extract_first_int(cells[1])
    return hp, shield


def parse_tower_damage_from_wikitext(wikitext: str) -> int | None:
    """Extract Level-11 Tower Troop per-shot damage from Fandom wikitext."""
    named = _extract_named_int(
        wikitext,
        (
            r"\|\s*(?:damage_lv11|tower_damage_lv11)\s*=\s*([^\n|{}]+)",
            r"tower_damage\s*=\s*([^\n|{}]+)",
        ),
    )
    if named is not None:
        return named

    cells = _extract_lv11_row_cells(wikitext)
    if cells:
        return _extract_first_int(cells[0])
    return None


def _wiki_title(card_name: str) -> str:
    return WIKI_TITLE_OVERRIDES.get(card_name, card_name)


def fetch_wikitext_batch(
    titles: list[str],
    *,
    client: httpx.Client,
    api_url: str = MEDIAWIKI_API_URL,
) -> dict[str, str]:
    """Fetch revision wikitext for a list of MediaWiki page titles."""
    pages_by_title: dict[str, str] = {}
    for start in range(0, len(titles), MEDIAWIKI_BATCH_SIZE):
        batch = titles[start : start + MEDIAWIKI_BATCH_SIZE]
        response = client.get(
            api_url,
            params={
                "action": "query",
                "prop": "revisions",
                "rvprop": "content",
                "rvslots": "main",
                "format": "json",
                "formatversion": "2",
                "redirects": "1",
                "titles": "|".join(batch),
            },
        )
        response.raise_for_status()
        payload: dict[str, Any] = response.json()
        query = payload.get("query", {})

        redirect_map: dict[str, str] = {}
        for redir in query.get("redirects", []):
            src = redir.get("from")
            dst = redir.get("to")
            if isinstance(src, str) and isinstance(dst, str):
                redirect_map[dst] = src

        for page in query.get("pages", []):
            if page.get("missing"):
                continue
            title = page.get("title")
            revisions = page.get("revisions", [])
            if not isinstance(title, str) or not revisions:
                continue
            slots = revisions[0].get("slots", {})
            main_slot = slots.get("main", {})
            content = main_slot.get("content") or revisions[0].get("*")
            if isinstance(content, str):
                pages_by_title[title] = content
                if title in redirect_map:
                    pages_by_title[redirect_map[title]] = content
    return pages_by_title


def _apply_validated_update(
    *,
    changes: list[StatChange],
    section: str,
    card_id: str,
    card_name: str,
    entry: dict[str, Any],
    field: str,
    candidate: int | None,
    max_ratio: float,
) -> None:
    if candidate is None:
        return
    old_value = int(entry[field])
    if candidate == old_value:
        return
    if not is_within_guardrail(old_value, candidate, max_ratio=max_ratio):
        logger.warning(
            "REJECTED %s %s (%s) %s: %s -> %s violates guardrail (>0 and ±%.0f%%); keeping %s",
            section,
            card_name,
            card_id,
            field,
            old_value,
            candidate,
            max_ratio * 100.0,
            old_value,
        )
        return
    entry[field] = candidate
    changes.append(
        StatChange(
            section=section,
            card_id=card_id,
            card_name=card_name,
            field=field,
            old_value=old_value,
            new_value=candidate,
        )
    )


def sync_stats_payload(
    payload: dict[str, Any],
    wikitext_by_title: dict[str, str],
    *,
    max_ratio: float = MAX_CHANGE_RATIO,
    today: str | None = None,
) -> tuple[dict[str, Any], list[StatChange]]:
    """Apply parsed wikitext updates to a stats JSON dict with anti-vandalism checks."""
    updated: dict[str, Any] = json.loads(json.dumps(payload))
    changes: list[StatChange] = []

    for card_id, entry in updated.get("spells", {}).items():
        name = str(entry["name"])
        text = wikitext_by_title.get(_wiki_title(name))
        if text is None:
            continue
        dmg = parse_spell_damage_from_wikitext(text)
        _apply_validated_update(
            changes=changes,
            section="spell",
            card_id=str(card_id),
            card_name=name,
            entry=entry,
            field="damage_per_wave",
            candidate=dmg,
            max_ratio=max_ratio,
        )

    for card_id, entry in updated.get("tower_troops", {}).items():
        name = str(entry["name"])
        text = wikitext_by_title.get(_wiki_title(name))
        if text is None:
            continue
        dmg = parse_tower_damage_from_wikitext(text)
        _apply_validated_update(
            changes=changes,
            section="tower_troop",
            card_id=str(card_id),
            card_name=name,
            entry=entry,
            field="damage",
            candidate=dmg,
            max_ratio=max_ratio,
        )

    for card_id, entry in updated.get("troops", {}).items():
        name = str(entry["name"])
        text = wikitext_by_title.get(_wiki_title(name))
        if text is None:
            continue
        expects_shield = int(entry.get("shield_hp", 0)) > 0
        hp, shield = parse_troop_stats_from_wikitext(text, expects_shield=expects_shield)
        _apply_validated_update(
            changes=changes,
            section="troop",
            card_id=str(card_id),
            card_name=name,
            entry=entry,
            field="hp",
            candidate=hp,
            max_ratio=max_ratio,
        )
        if expects_shield:
            _apply_validated_update(
                changes=changes,
                section="troop",
                card_id=str(card_id),
                card_name=name,
                entry=entry,
                field="shield_hp",
                candidate=shield,
                max_ratio=max_ratio,
            )

    if changes:
        stamp = today or datetime.now(UTC).strftime("%Y-%m-%d")
        updated["patch_version"] = f"{stamp}-auto-sync"

    return updated, changes


def sync_card_stats(
    stats_path: Path = DEFAULT_STATS_PATH,
    *,
    dry_run: bool = False,
    api_url: str = MEDIAWIKI_API_URL,
    max_ratio: float = MAX_CHANGE_RATIO,
    client: httpx.Client | None = None,
) -> list[StatChange]:
    """Load stats JSON, fetch MediaWiki pages, validate changes, and optionally write."""
    payload: dict[str, Any] = json.loads(stats_path.read_text(encoding="utf-8"))
    titles: list[str] = []
    for section in ("spells", "tower_troops", "troops"):
        for entry in payload.get(section, {}).values():
            title = _wiki_title(str(entry["name"]))
            if title not in titles:
                titles.append(title)

    owns_client = client is None
    http_client = client or httpx.Client(
        timeout=20.0,
        headers={"User-Agent": USER_AGENT},
    )
    try:
        wikitext_by_title = fetch_wikitext_batch(titles, client=http_client, api_url=api_url)
    finally:
        if owns_client:
            http_client.close()

    updated, changes = sync_stats_payload(payload, wikitext_by_title, max_ratio=max_ratio)
    if changes and not dry_run:
        stats_path.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
    return changes


@app.command()
def main(
    stats_path: Annotated[
        Path,
        typer.Option("--stats-path", help="Path to card_stats_lv11.json."),
    ] = DEFAULT_STATS_PATH,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print detected stat diffs without writing the file."),
    ] = False,
    max_ratio: Annotated[
        float,
        typer.Option("--max-ratio", help="Maximum allowed relative change per stat (0.40 = ±40%)."),
    ] = MAX_CHANGE_RATIO,
) -> None:
    """Sync Level-11 Clash Royale stats from Fandom MediaWiki with anti-vandalism checks."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    changes = sync_card_stats(stats_path, dry_run=dry_run, max_ratio=max_ratio)
    if not changes:
        typer.echo("No stat changes detected.")
        return

    mode = "DRY RUN - " if dry_run else ""
    typer.echo(f"{mode}{len(changes)} stat change(s) detected:")
    for change in changes:
        typer.echo(f"  {change.format_line()}")


if __name__ == "__main__":
    app()

#!/usr/bin/env python3
"""Sync Level-11 Clash Royale stats from the public Fandom MediaWiki API.

Queries ``https://clashroyale.fandom.com/api.php`` (``action=parse&prop=text``)
for the rendered HTML ``unit-statistics-table`` of every entry in
``data/card_stats_lv11.json``, locates columns strictly by header name for row
``11`` (never reading the ``Level`` column as a stat or ``Hitpoints`` as Tower
Troop damage), applies anti-vandalism guardrails (``value > 0`` and within ±40%
of the prior value), prints a clean diff, and updates the JSON file unless
``--dry-run`` is set.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from html.parser import HTMLParser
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
TARGET_LEVEL_STR: Final[str] = "11"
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


@dataclass(frozen=True)
class ParsedTable:
    """Structured representation of a single rendered HTML table."""

    table_id: str
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


class _HTMLTableParser(HTMLParser):
    """Minimal stdlib HTML parser extracting ``<table>`` headers and body rows."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: list[ParsedTable] = []
        self._table_depth = 0
        self._current_id = ""
        self._headers: list[str] = []
        self._rows: list[tuple[str, ...]] = []
        self._in_tr = False
        self._row_headers: list[str] = []
        self._row_cells: list[str] = []
        self._cell_tag: str | None = None
        self._cell_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            self._table_depth += 1
            if self._table_depth == 1:
                attr_map = dict(attrs)
                self._current_id = attr_map.get("id") or ""
                self._headers = []
                self._rows = []
            return
        if self._table_depth != 1:
            return
        if tag == "tr":
            self._in_tr = True
            self._row_headers = []
            self._row_cells = []
        elif self._in_tr and tag in {"th", "td"}:
            self._cell_tag = tag
            self._cell_parts = []
        elif self._cell_tag is not None and tag == "br":
            self._cell_parts.append(" ")

    def handle_data(self, data: str) -> None:
        if self._table_depth == 1 and self._cell_tag is not None:
            self._cell_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._table_depth == 1:
            if tag in {"th", "td"} and self._cell_tag == tag:
                text = " ".join("".join(self._cell_parts).split())
                if tag == "th":
                    self._row_headers.append(text)
                else:
                    self._row_cells.append(text)
                self._cell_tag = None
                self._cell_parts = []
            elif tag == "tr" and self._in_tr:
                if self._row_headers and not self._headers:
                    self._headers = self._row_headers
                elif self._row_cells:
                    self._rows.append(tuple(self._row_cells))
                self._in_tr = False
        if tag == "table" and self._table_depth > 0:
            if self._table_depth == 1 and (self._headers or self._rows):
                self.tables.append(
                    ParsedTable(
                        table_id=self._current_id,
                        headers=tuple(self._headers),
                        rows=tuple(self._rows),
                    )
                )
            self._table_depth -= 1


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


def _norm_header(header: str) -> str:
    return " ".join(header.lower().split())


def _extract_stats_tables(html: str) -> list[ParsedTable]:
    parser = _HTMLTableParser()
    parser.feed(html)
    preferred = [
        tbl for tbl in parser.tables if tbl.table_id.startswith("unit-statistics-table")
    ]
    if preferred:
        return preferred
    return [
        tbl
        for tbl in parser.tables
        if any(_norm_header(h) == "level" for h in tbl.headers)
    ]


def _find_level_col(headers: tuple[str, ...]) -> int | None:
    for idx, header in enumerate(headers):
        norm = _norm_header(header)
        if norm == "level" or norm.startswith("level "):
            return idx
    return None


def _find_level_row(
    table: ParsedTable,
    level_idx: int,
    target_level: str = TARGET_LEVEL_STR,
) -> tuple[str, ...] | None:
    for row in table.rows:
        if level_idx < len(row) and row[level_idx].strip() == target_level:
            return row
    return None


def _find_header_col(
    headers: tuple[str, ...],
    level_idx: int,
    predicates: tuple[Callable[[str], bool], ...],
) -> int | None:
    normed = [_norm_header(h) for h in headers]
    for predicate in predicates:
        for idx, norm in enumerate(normed):
            if idx == level_idx:
                continue
            if predicate(norm):
                return idx
    return None


def _lookup_row_int(
    html: str,
    predicates: tuple[Callable[[str], bool], ...],
    target_level: str = TARGET_LEVEL_STR,
) -> int | None:
    for table in _extract_stats_tables(html):
        level_idx = _find_level_col(table.headers)
        if level_idx is None:
            continue
        row = _find_level_row(table, level_idx, target_level=target_level)
        if row is None:
            continue
        col_idx = _find_header_col(table.headers, level_idx, predicates)
        if col_idx is None or col_idx >= len(row):
            continue
        value = _extract_first_int(row[col_idx])
        if value is not None:
            return value
    return None


_SPELL_DAMAGE_PREDICATES: Final[tuple[Callable[[str], bool], ...]] = (
    lambda h: "area damage" in h
    and "crown" not in h
    and "tower" not in h
    and "second" not in h
    and "dps" not in h,
    lambda h: h == "damage",
    lambda h: "damage" in h
    and "crown" not in h
    and "tower" not in h
    and "building" not in h
    and "second" not in h
    and "dps" not in h
    and "death" not in h,
)

_TROOP_HP_PREDICATES: Final[tuple[Callable[[str], bool], ...]] = (
    lambda h: h in {"hitpoints", "hp", "health"},
    lambda h: "hitpoints" in h
    and "shield" not in h
    and "lost" not in h
    and "second" not in h
    and "spear" not in h,
    lambda h: ("hitpoints" in h or "hp" in h)
    and "shield" not in h
    and "lost" not in h
    and "second" not in h,
)

_TROOP_SHIELD_PREDICATES: Final[tuple[Callable[[str], bool], ...]] = (
    lambda h: "shield" in h and ("hitpoints" in h or "hp" in h),
    lambda h: "shield" in h and "second" not in h,
)

_TROOP_ATTACK_DAMAGE_PREDICATES: Final[tuple[Callable[[str], bool], ...]] = (
    lambda h: h == "area damage",
    lambda h: h == "damage",
    lambda h: ("area damage" in h or "damage" in h)
    and "crown" not in h
    and "tower" not in h
    and "building" not in h
    and "second" not in h
    and "dps" not in h
    and "death" not in h
    and "spawn" not in h
    and "zap" not in h
    and "charge" not in h
    and "skeleton" not in h
    and "hitpoint" not in h
    and "hp" not in h,
)

_TROOP_NOVA_DAMAGE_PREDICATES: Final[tuple[Callable[[str], bool], ...]] = (
    lambda h: "death damage" in h and "second" not in h and "dps" not in h,
    lambda h: "spawn damage" in h and "second" not in h and "dps" not in h,
    lambda h: "zap damage" in h and "second" not in h and "dps" not in h,
    lambda h: ("death" in h or "spawn" in h)
    and "damage" in h
    and "crown" not in h
    and "tower" not in h
    and "second" not in h
    and "dps" not in h,
)

_TOWER_DAMAGE_PREDICATES: Final[tuple[Callable[[str], bool], ...]] = (
    lambda h: h == "damage",
    lambda h: "damage" in h
    and "hitpoint" not in h
    and "hp" not in h
    and "second" not in h
    and "dps" not in h
    and "crown" not in h
    and "empty" not in h,
)


def parse_spell_damage_from_html(html: str) -> int | None:
    """Extract Level-11 per-wave spell damage from rendered Fandom HTML."""
    return _lookup_row_int(html, _SPELL_DAMAGE_PREDICATES)


def parse_troop_stats_from_html(
    html: str,
    *,
    expects_shield: bool = False,
) -> tuple[int | None, int | None]:
    """Extract Level-11 ``(hp, shield_hp)`` from rendered Fandom HTML."""
    hp = _lookup_row_int(html, _TROOP_HP_PREDICATES)
    shield = _lookup_row_int(html, _TROOP_SHIELD_PREDICATES) if expects_shield else None
    return hp, shield


def parse_troop_attack_damage_from_html(html: str) -> int | None:
    """Extract Level-11 per-hit attack/area damage (excluding DPS/death/spawn/charge)."""
    return _lookup_row_int(html, _TROOP_ATTACK_DAMAGE_PREDICATES)


def parse_troop_nova_damage_from_html(html: str) -> int | None:
    """Extract Level-11 Death/Spawn/Zap nova damage from rendered Fandom HTML."""
    return _lookup_row_int(html, _TROOP_NOVA_DAMAGE_PREDICATES)


def parse_tower_damage_from_html(html: str) -> int | None:
    """Extract Level-11 Tower Troop per-shot ``Damage`` (never ``Hitpoints``)."""
    return _lookup_row_int(html, _TOWER_DAMAGE_PREDICATES)


def _wiki_title(card_name: str) -> str:
    return WIKI_TITLE_OVERRIDES.get(card_name, card_name)


def fetch_rendered_html_pages(
    titles: list[str],
    *,
    client: httpx.Client,
    api_url: str = MEDIAWIKI_API_URL,
) -> dict[str, str]:
    """Fetch rendered HTML for each title via MediaWiki ``action=parse&prop=text``."""
    html_by_title: dict[str, str] = {}
    for title in titles:
        response = client.get(
            api_url,
            params={
                "action": "parse",
                "prop": "text",
                "format": "json",
                "formatversion": "2",
                "redirects": "1",
                "page": title,
            },
        )
        response.raise_for_status()
        payload: dict[str, Any] = response.json()
        if "error" in payload:
            logger.warning("Skipping %s: MediaWiki error %s", title, payload["error"].get("code"))
            continue
        parse_obj = payload.get("parse", {})
        text = parse_obj.get("text")
        if isinstance(text, str):
            html_by_title[title] = text
        elif isinstance(text, dict) and isinstance(text.get("*"), str):
            html_by_title[title] = text["*"]
    return html_by_title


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
    html_by_title: dict[str, str],
    *,
    max_ratio: float = MAX_CHANGE_RATIO,
    today: str | None = None,
) -> tuple[dict[str, Any], list[StatChange]]:
    """Apply parsed HTML table updates to a stats JSON dict with anti-vandalism checks."""
    updated: dict[str, Any] = json.loads(json.dumps(payload))
    changes: list[StatChange] = []

    for card_id, entry in updated.get("spells", {}).items():
        name = str(entry["name"])
        html = html_by_title.get(_wiki_title(name))
        if html is None:
            continue
        dmg = parse_spell_damage_from_html(html)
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
        html = html_by_title.get(_wiki_title(name))
        if html is None:
            continue
        dmg = parse_tower_damage_from_html(html)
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
        html = html_by_title.get(_wiki_title(name))
        if html is None:
            continue
        expects_shield = int(entry.get("shield_hp", 0)) > 0
        hp, shield = parse_troop_stats_from_html(html, expects_shield=expects_shield)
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
        if entry.get("swarm_clear_attacker"):
            if int(entry.get("attack_damage", 0)) > 0:
                atk = parse_troop_attack_damage_from_html(html)
                _apply_validated_update(
                    changes=changes,
                    section="troop",
                    card_id=str(card_id),
                    card_name=name,
                    entry=entry,
                    field="attack_damage",
                    candidate=atk,
                    max_ratio=max_ratio,
                )
            if int(entry.get("area_or_nova_damage", 0)) > 0:
                nova = parse_troop_nova_damage_from_html(html)
                _apply_validated_update(
                    changes=changes,
                    section="troop",
                    card_id=str(card_id),
                    card_name=name,
                    entry=entry,
                    field="area_or_nova_damage",
                    candidate=nova,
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
    """Load stats JSON, fetch rendered MediaWiki HTML, validate, and optionally write."""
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
        html_by_title = fetch_rendered_html_pages(titles, client=http_client, api_url=api_url)
    finally:
        if owns_client:
            http_client.close()

    updated, changes = sync_stats_payload(payload, html_by_title, max_ratio=max_ratio)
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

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

import itertools
import json
import logging
import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Annotated, Any, Final

import httpx
import typer

SRC_DIR: Final[Path] = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cr_agent.domain.interactions import (  # noqa: E402
    EXACT_LEVEL_RANGE,
    CardStatsTable,
    scale_stat,
)

logger = logging.getLogger("sync_card_stats")

MEDIAWIKI_API_URL: Final[str] = "https://clashroyale.fandom.com/api.php"
DEFAULT_STATS_PATH: Final[Path] = (
    Path(__file__).resolve().parents[1] / "data" / "card_stats_lv11.json"
)
MAX_CHANGE_RATIO: Final[float] = 0.40
MAX_DRIFT_RATIO: Final[float] = 0.03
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


def _lookup_levels_ints(
    html: str,
    predicates: tuple[Callable[[str], bool], ...],
    levels: tuple[int, ...] = EXACT_LEVEL_RANGE,
) -> dict[int, int]:
    for table in _extract_stats_tables(html):
        level_idx = _find_level_col(table.headers)
        if level_idx is None:
            continue
        col_idx = _find_header_col(table.headers, level_idx, predicates)
        if col_idx is None:
            continue
        found: dict[int, int] = {}
        for lv in levels:
            row = _find_level_row(table, level_idx, target_level=str(lv))
            if row is None or col_idx >= len(row):
                continue
            value = _extract_first_int(row[col_idx])
            if value is not None:
                found[lv] = value
        if found:
            return found
    return {}


def _lookup_row_int(
    html: str,
    predicates: tuple[Callable[[str], bool], ...],
    target_level: str = TARGET_LEVEL_STR,
) -> int | None:
    level_int = int(target_level)
    return _lookup_levels_ints(html, predicates, levels=(level_int,)).get(level_int)


_SPELL_DAMAGE_PREDICATES: Final[tuple[Callable[[str], bool], ...]] = (
    lambda h: "2-4 targets damage" in h and "crown" not in h and "tower" not in h,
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


def parse_spell_damage_by_level_from_html(
    html: str,
    levels: tuple[int, ...] = EXACT_LEVEL_RANGE,
) -> dict[int, int]:
    """Extract exact per-wave spell damage for ``levels`` in one pass."""
    return _lookup_levels_ints(html, _SPELL_DAMAGE_PREDICATES, levels=levels)


def parse_tower_damage_by_level_from_html(
    html: str,
    levels: tuple[int, ...] = EXACT_LEVEL_RANGE,
) -> dict[int, int]:
    """Extract exact Tower Troop per-shot ``Damage`` for ``levels`` in one pass."""
    return _lookup_levels_ints(html, _TOWER_DAMAGE_PREDICATES, levels=levels)


def parse_troop_hp_by_level_from_html(
    html: str,
    levels: tuple[int, ...] = EXACT_LEVEL_RANGE,
) -> dict[int, int]:
    """Extract exact troop ``Hitpoints`` for ``levels`` in one pass."""
    return _lookup_levels_ints(html, _TROOP_HP_PREDICATES, levels=levels)


def parse_troop_shield_by_level_from_html(
    html: str,
    levels: tuple[int, ...] = EXACT_LEVEL_RANGE,
) -> dict[int, int]:
    """Extract exact troop ``Shield Hitpoints`` for ``levels`` in one pass."""
    return _lookup_levels_ints(html, _TROOP_SHIELD_PREDICATES, levels=levels)


def parse_troop_attack_damage_by_level_from_html(
    html: str,
    levels: tuple[int, ...] = EXACT_LEVEL_RANGE,
) -> dict[int, int]:
    """Extract exact troop per-hit attack/area damage for ``levels`` in one pass."""
    return _lookup_levels_ints(html, _TROOP_ATTACK_DAMAGE_PREDICATES, levels=levels)


def parse_troop_nova_damage_by_level_from_html(
    html: str,
    levels: tuple[int, ...] = EXACT_LEVEL_RANGE,
) -> dict[int, int]:
    """Extract exact troop Death/Spawn/Zap nova damage for ``levels`` in one pass."""
    return _lookup_levels_ints(html, _TROOP_NOVA_DAMAGE_PREDICATES, levels=levels)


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


def _apply_validated_level_map(
    *,
    changes: list[StatChange],
    section: str,
    card_id: str,
    card_name: str,
    entry: dict[str, Any],
    base_field: str,
    map_field: str,
    candidates: Mapping[int, int],
    max_ratio: float,
) -> None:
    if not candidates:
        return
    base_lv11 = int(entry[base_field])
    existing_raw = entry.get(map_field)
    merged: dict[int, int] = (
        {int(k): int(v) for k, v in existing_raw.items()}
        if isinstance(existing_raw, dict)
        else {}
    )
    updated_any = False
    for lv in sorted(candidates):
        candidate = int(candidates[lv])
        if lv == 11 and candidate != base_lv11:
            # Base Lv11 field was already validated (and rejected if out of guardrail).
            continue
        old_value = merged.get(lv)
        ref_value = old_value if old_value is not None else scale_stat(base_lv11, lv)
        if old_value is not None and candidate == old_value:
            continue
        if not is_within_guardrail(ref_value, candidate, max_ratio=max_ratio):
            logger.warning(
                "REJECTED %s %s (%s) %s[%s]: %s -> %s violates guardrail (>0 and ±%.0f%%); "
                "keeping %s",
                section,
                card_name,
                card_id,
                map_field,
                lv,
                ref_value,
                candidate,
                max_ratio * 100.0,
                old_value if old_value is not None else "unset",
            )
            continue
        merged[lv] = candidate
        updated_any = True
        if old_value is not None:
            changes.append(
                StatChange(
                    section=section,
                    card_id=card_id,
                    card_name=card_name,
                    field=f"{map_field}[{lv}]",
                    old_value=old_value,
                    new_value=candidate,
                )
            )
    if updated_any:
        entry[map_field] = {str(lv): merged[lv] for lv in sorted(merged)}


def _verify_stat_progression(
    errors: list[str],
    *,
    section: str,
    card_id: int,
    card_name: str,
    field: str,
    base_lv11: int,
    exact_by_level: Mapping[int, int],
    max_drift_ratio: float,
) -> None:
    if not exact_by_level:
        return
    levels = sorted(exact_by_level)
    for lv in levels:
        val = exact_by_level[lv]
        if val <= 0:
            errors.append(
                f"{section} {card_name} ({card_id}) {field}[{lv}] must be > 0, got {val}"
            )
    lv11_ref = exact_by_level.get(11, base_lv11)
    if 11 in exact_by_level and exact_by_level[11] != base_lv11:
        errors.append(
            f"{section} {card_name} ({card_id}) {field}[11]={exact_by_level[11]} "
            f"does not match base {base_lv11}"
        )
    for prev_lv, next_lv in itertools.pairwise(levels):
        if exact_by_level[next_lv] < exact_by_level[prev_lv]:
            errors.append(
                f"{section} {card_name} ({card_id}) {field} is non-monotonic: "
                f"Lv{prev_lv}={exact_by_level[prev_lv]} > Lv{next_lv}={exact_by_level[next_lv]}"
            )
    for lv in levels:
        if lv <= 11:
            continue
        expected = scale_stat(lv11_ref, lv)
        actual = exact_by_level[lv]
        if expected > 0 and abs(actual - expected) > expected * max_drift_ratio + 1e-9:
            pct = ((actual - expected) / expected) * 100.0
            errors.append(
                f"{section} {card_name} ({card_id}) {field}[{lv}]={actual} drifts "
                f"{pct:+.2f}% from scaled {expected} (limit ±{max_drift_ratio * 100.0:.0f}%)"
            )


def _parse_int_level_map(raw: Any) -> dict[int, int]:
    if not isinstance(raw, Mapping):
        return {}
    return {int(k): int(v) for k, v in raw.items()}


def _verify_single_entry(
    errors: list[str],
    *,
    section: str,
    card_id: int,
    entry: Mapping[str, Any],
    max_drift_ratio: float = MAX_DRIFT_RATIO,
) -> None:
    card_name = str(entry["name"])
    if section == "spell":
        _verify_stat_progression(
            errors,
            section="spell",
            card_id=card_id,
            card_name=card_name,
            field="damage_by_level",
            base_lv11=int(entry["damage_per_wave"]),
            exact_by_level=_parse_int_level_map(entry.get("damage_by_level")),
            max_drift_ratio=max_drift_ratio,
        )
    elif section == "tower_troop":
        _verify_stat_progression(
            errors,
            section="tower_troop",
            card_id=card_id,
            card_name=card_name,
            field="damage_by_level",
            base_lv11=int(entry["damage"]),
            exact_by_level=_parse_int_level_map(entry.get("damage_by_level")),
            max_drift_ratio=max_drift_ratio,
        )
    elif section == "troop":
        _verify_stat_progression(
            errors,
            section="troop",
            card_id=card_id,
            card_name=card_name,
            field="hp_by_level",
            base_lv11=int(entry["hp"]),
            exact_by_level=_parse_int_level_map(entry.get("hp_by_level")),
            max_drift_ratio=max_drift_ratio,
        )
        shield_hp = int(entry.get("shield_hp", 0))
        if shield_hp > 0:
            _verify_stat_progression(
                errors,
                section="troop",
                card_id=card_id,
                card_name=card_name,
                field="shield_by_level",
                base_lv11=shield_hp,
                exact_by_level=_parse_int_level_map(entry.get("shield_by_level")),
                max_drift_ratio=max_drift_ratio,
            )
        attack_damage = int(entry.get("attack_damage", 0))
        if attack_damage > 0:
            _verify_stat_progression(
                errors,
                section="troop",
                card_id=card_id,
                card_name=card_name,
                field="attack_by_level",
                base_lv11=attack_damage,
                exact_by_level=_parse_int_level_map(entry.get("attack_by_level")),
                max_drift_ratio=max_drift_ratio,
            )
        nova_damage = int(entry.get("area_or_nova_damage", 0))
        if nova_damage > 0:
            _verify_stat_progression(
                errors,
                section="troop",
                card_id=card_id,
                card_name=card_name,
                field="nova_by_level",
                base_lv11=nova_damage,
                exact_by_level=_parse_int_level_map(entry.get("nova_by_level")),
                max_drift_ratio=max_drift_ratio,
            )


def _rollback_if_invalid(
    *,
    section_map: dict[str, Any],
    section: str,
    card_id: str,
    card_name: str,
    prior_entry: dict[str, Any],
    changes: list[StatChange],
    changes_start: int,
) -> None:
    entry_errors: list[str] = []
    _verify_single_entry(
        entry_errors,
        section=section,
        card_id=int(card_id),
        entry=section_map[card_id],
    )
    if entry_errors:
        logger.warning(
            "SKIPPED %s %s (%s): %s; keeping prior valid entry",
            section,
            card_name,
            card_id,
            "; ".join(entry_errors),
        )
        section_map[card_id] = prior_entry
        del changes[changes_start:]


def verify_stats_table(
    table: CardStatsTable,
    *,
    max_drift_ratio: float = MAX_DRIFT_RATIO,
) -> list[str]:
    """Validate monotonicity and ±3% scaling alignment for exact ``Lv11..16`` stats."""
    errors: list[str] = []
    for card_id, spell in table.spells.items():
        _verify_single_entry(
            errors,
            section="spell",
            card_id=card_id,
            entry=spell.model_dump(),
            max_drift_ratio=max_drift_ratio,
        )
    for card_id, tower in table.tower_troops.items():
        _verify_single_entry(
            errors,
            section="tower_troop",
            card_id=card_id,
            entry=tower.model_dump(),
            max_drift_ratio=max_drift_ratio,
        )
    for card_id, troop in table.troops.items():
        _verify_single_entry(
            errors,
            section="troop",
            card_id=card_id,
            entry=troop.model_dump(),
            max_drift_ratio=max_drift_ratio,
        )
    return errors


def sync_stats_payload(
    payload: dict[str, Any],
    html_by_title: dict[str, str],
    *,
    max_ratio: float = MAX_CHANGE_RATIO,
    today: str | None = None,
) -> tuple[dict[str, Any], list[StatChange]]:
    """Apply parsed HTML table updates to a stats JSON dict with anti-vandalism checks.

    Any individual card whose updated entry fails ``Lv11..16`` monotonicity or ±3%
    scaling verification is logged and reverted to its prior valid entry so a single
    wiki typo never aborts syncing other cards.
    """
    updated: dict[str, Any] = json.loads(json.dumps(payload))
    changes: list[StatChange] = []

    spells_map: dict[str, Any] = updated.get("spells", {})
    for card_id, entry in list(spells_map.items()):
        name = str(entry["name"])
        html = html_by_title.get(_wiki_title(name))
        if html is None:
            continue
        prior_entry: dict[str, Any] = json.loads(json.dumps(entry))
        changes_start = len(changes)
        dmg_levels = parse_spell_damage_by_level_from_html(html)
        _apply_validated_update(
            changes=changes,
            section="spell",
            card_id=str(card_id),
            card_name=name,
            entry=entry,
            field="damage_per_wave",
            candidate=dmg_levels.get(11),
            max_ratio=max_ratio,
        )
        _apply_validated_level_map(
            changes=changes,
            section="spell",
            card_id=str(card_id),
            card_name=name,
            entry=entry,
            base_field="damage_per_wave",
            map_field="damage_by_level",
            candidates=dmg_levels,
            max_ratio=max_ratio,
        )
        _rollback_if_invalid(
            section_map=spells_map,
            section="spell",
            card_id=str(card_id),
            card_name=name,
            prior_entry=prior_entry,
            changes=changes,
            changes_start=changes_start,
        )

    towers_map: dict[str, Any] = updated.get("tower_troops", {})
    for card_id, entry in list(towers_map.items()):
        name = str(entry["name"])
        html = html_by_title.get(_wiki_title(name))
        if html is None:
            continue
        prior_entry = json.loads(json.dumps(entry))
        changes_start = len(changes)
        dmg_levels = parse_tower_damage_by_level_from_html(html)
        _apply_validated_update(
            changes=changes,
            section="tower_troop",
            card_id=str(card_id),
            card_name=name,
            entry=entry,
            field="damage",
            candidate=dmg_levels.get(11),
            max_ratio=max_ratio,
        )
        _apply_validated_level_map(
            changes=changes,
            section="tower_troop",
            card_id=str(card_id),
            card_name=name,
            entry=entry,
            base_field="damage",
            map_field="damage_by_level",
            candidates=dmg_levels,
            max_ratio=max_ratio,
        )
        _rollback_if_invalid(
            section_map=towers_map,
            section="tower_troop",
            card_id=str(card_id),
            card_name=name,
            prior_entry=prior_entry,
            changes=changes,
            changes_start=changes_start,
        )

    troops_map: dict[str, Any] = updated.get("troops", {})
    for card_id, entry in list(troops_map.items()):
        name = str(entry["name"])
        html = html_by_title.get(_wiki_title(name))
        if html is None:
            continue
        prior_entry = json.loads(json.dumps(entry))
        changes_start = len(changes)
        expects_shield = int(entry.get("shield_hp", 0)) > 0
        hp_levels = parse_troop_hp_by_level_from_html(html)
        _apply_validated_update(
            changes=changes,
            section="troop",
            card_id=str(card_id),
            card_name=name,
            entry=entry,
            field="hp",
            candidate=hp_levels.get(11),
            max_ratio=max_ratio,
        )
        _apply_validated_level_map(
            changes=changes,
            section="troop",
            card_id=str(card_id),
            card_name=name,
            entry=entry,
            base_field="hp",
            map_field="hp_by_level",
            candidates=hp_levels,
            max_ratio=max_ratio,
        )
        if expects_shield:
            shield_levels = parse_troop_shield_by_level_from_html(html)
            _apply_validated_update(
                changes=changes,
                section="troop",
                card_id=str(card_id),
                card_name=name,
                entry=entry,
                field="shield_hp",
                candidate=shield_levels.get(11),
                max_ratio=max_ratio,
            )
            _apply_validated_level_map(
                changes=changes,
                section="troop",
                card_id=str(card_id),
                card_name=name,
                entry=entry,
                base_field="shield_hp",
                map_field="shield_by_level",
                candidates=shield_levels,
                max_ratio=max_ratio,
            )
        if entry.get("swarm_clear_attacker"):
            if int(entry.get("attack_damage", 0)) > 0:
                atk_levels = parse_troop_attack_damage_by_level_from_html(html)
                _apply_validated_update(
                    changes=changes,
                    section="troop",
                    card_id=str(card_id),
                    card_name=name,
                    entry=entry,
                    field="attack_damage",
                    candidate=atk_levels.get(11),
                    max_ratio=max_ratio,
                )
                _apply_validated_level_map(
                    changes=changes,
                    section="troop",
                    card_id=str(card_id),
                    card_name=name,
                    entry=entry,
                    base_field="attack_damage",
                    map_field="attack_by_level",
                    candidates=atk_levels,
                    max_ratio=max_ratio,
                )
            if int(entry.get("area_or_nova_damage", 0)) > 0:
                nova_levels = parse_troop_nova_damage_by_level_from_html(html)
                _apply_validated_update(
                    changes=changes,
                    section="troop",
                    card_id=str(card_id),
                    card_name=name,
                    entry=entry,
                    field="area_or_nova_damage",
                    candidate=nova_levels.get(11),
                    max_ratio=max_ratio,
                )
                _apply_validated_level_map(
                    changes=changes,
                    section="troop",
                    card_id=str(card_id),
                    card_name=name,
                    entry=entry,
                    base_field="area_or_nova_damage",
                    map_field="nova_by_level",
                    candidates=nova_levels,
                    max_ratio=max_ratio,
                )
        _rollback_if_invalid(
            section_map=troops_map,
            section="troop",
            card_id=str(card_id),
            card_name=name,
            prior_entry=prior_entry,
            changes=changes,
            changes_start=changes_start,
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
    """Load stats JSON, fetch rendered MediaWiki HTML, validate, verify, and write."""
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
    if not dry_run and updated != payload:
        table = CardStatsTable.model_validate(updated)
        errors = verify_stats_table(table)
        if errors:
            raise ValueError("Stats table verification failed:\n" + "\n".join(errors))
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
    verify_only: Annotated[
        bool,
        typer.Option(
            "--verify-only",
            help="Verify local card_stats_lv11.json monotonicity and ±3% scaling drift.",
        ),
    ] = False,
    max_ratio: Annotated[
        float,
        typer.Option("--max-ratio", help="Maximum allowed relative change per stat (0.40 = ±40%)."),
    ] = MAX_CHANGE_RATIO,
) -> None:
    """Sync Level-11..16 Clash Royale stats from Fandom MediaWiki with anti-vandalism checks."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if verify_only:
        raw = json.loads(stats_path.read_text(encoding="utf-8"))
        table = CardStatsTable.model_validate(raw)
        errors = verify_stats_table(table)
        if errors:
            typer.echo(f"Verification FAILED ({len(errors)} error(s)):", err=True)
            for err in errors:
                typer.echo(f"  - {err}", err=True)
            raise typer.Exit(code=1)
        typer.echo("Stats table verification passed.")
        return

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

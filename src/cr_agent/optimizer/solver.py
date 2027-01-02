"""Multi-format disjoint deck optimizer using Google OR-Tools CP-SAT."""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cr_agent.domain.cards import DeckArchetype, get_card_metadata
from cr_agent.models.clash import PlayerProfile
from cr_agent.profiler.playstyle import PlayerPlaystyle, profile_playstyle
from cr_agent.scoring.evaluator import (
    PROVEN_MIN_MATCHES,
    DeckScoreBreakdown,
    DeckSetScore,
    FeasibilityResult,
    MetaDeck,
    ScoringMode,
    SynergyScorer,
    WeightPreset,
    evaluate_corpus,
    score_deck_set,
)

if TYPE_CHECKING:
    from ortools.sat.python import cp_model

_SCORE_SCALE: Final[int] = 1000
_BIG_M: Final[int] = 100 * _SCORE_SCALE
_MAX_DECKS: Final[int] = 4
_WAR_MIN_DECK_WEIGHT: Final[float] = 0.35
_DEFAULT_MIN_DECK_WEIGHT: Final[float] = 0.20
_WAR_FIRST_EVO_BONUS_PTS: Final[float] = 1.6
_WAR_SECOND_EVO_BONUS_PTS: Final[float] = 1.1
_WAR_HC_PRESENCE_BONUS_PTS: Final[float] = 1.4
_WAR_FULL_THREE_SLOT_BONUS_PTS: Final[float] = 0.6
_WAR_MISSING_SMALL_SPELL_PENALTY_PTS: Final[float] = 2.5
_WAR_WEAK_AIR_PENALTY_PTS: Final[float] = 2.2
_WAR_LOW_CHECKS_PENALTY_PTS: Final[float] = 2.0
_WAR_FALLBACK_MIN_SCORE: Final[float] = 52.0
_WAR_FALLBACK_LEVEL_FLOOR: Final[float] = 0.45
_WAR_FALLBACK_IMPROVE_DELTA: Final[float] = 3.0
_LEGACY_BALANCED_MIN_MATCHES: Final[int] = 25
_DEFAULT_COPY_URL_BASE: Final[str] = "https://link.clashroyale.com/en?clashroyale://copyDeck"
_SIGNATURE_ANCHOR_IDS: Final[frozenset[int]] = frozenset(
    {
        26000004,  # P.E.K.K.A
        26000055,  # Mega Knight
        26000108,  # Barbarian King
        26000033,  # Sparky
        26000061,  # Fisherman
        26000048,  # Night Witch
        26000026,  # Princess
        26000040,  # Dart Goblin
        26000064,  # Firecracker
        26000045,  # Executioner
        26000062,  # Magic Archer
        26000065,  # Mighty Miner
        26000072,  # Archer Queen
        28000003,  # Rocket
        28000005,  # Freeze
        28000007,  # Lightning
        28000009,  # Poison
        28000014,  # Earthquake
        28000012,  # Tornado
        28000013,  # Clone
        27000007,  # Elixir Collector
        27000006,  # Tesla
        27000003,  # Inferno Tower
    }
)
_ARCHETYPE_SHORT_LABELS: Final[dict[DeckArchetype, str]] = {
    DeckArchetype.CYCLE: "Cycle",
    DeckArchetype.BEATDOWN: "Beatdown",
    DeckArchetype.BAIT: "Bait",
    DeckArchetype.BRIDGE_SPAM: "Bridge Spam",
    DeckArchetype.SIEGE: "Siege",
    DeckArchetype.CONTROL: "Control",
    DeckArchetype.GRAVEYARD: "Graveyard",
    DeckArchetype.HYBRID: "Hybrid",
}
DEFAULT_SEED_CORPUS_PATH: Final[Path] = (
    Path(__file__).resolve().parents[3] / "data" / "seed_meta_decks.json"
)


def humanize_deck_name(
    card_ids: Sequence[int],
    archetype: DeckArchetype | str,
    deck_id: str | None = None,
) -> str:
    """Build a readable signature-card deck name (e.g. ``P.E.K.K.A · Ram Rider Bridge Spam``)."""
    resolved_arch = (
        archetype
        if isinstance(archetype, DeckArchetype)
        else DeckArchetype(str(archetype).strip().lower())
    )
    arch_label = _ARCHETYPE_SHORT_LABELS[resolved_arch]

    metas = [get_card_metadata(int(cid)) for cid in dict.fromkeys(card_ids)]
    win_cons = sorted(
        (m for m in metas if m.is_win_condition),
        key=lambda m: (-(m.elixir_cost or 0), m.name),
    )
    anchors = sorted(
        (m for m in metas if not m.is_win_condition and m.id in _SIGNATURE_ANCHOR_IDS),
        key=lambda m: (-(m.elixir_cost or 0), m.name),
    )

    picked_names: list[str] = []
    # Prefer a flagship heavy tank (PEKKA / MK / Barbarian King) first for BS/Beatdown readability.
    heavy_leads = [m for m in anchors if m.id in (26000004, 26000055, 26000108)]
    if heavy_leads and win_cons:
        picked_names.extend([heavy_leads[0].name, win_cons[0].name])
    else:
        for meta in (*win_cons, *anchors):
            if meta.name not in picked_names:
                picked_names.append(meta.name)
            if len(picked_names) >= 2:
                break

    # Add a 3rd distinguishing building/signature card when available so similar variants differ.
    if len(picked_names) == 2:
        distinguishing = sorted(
            (
                m
                for m in metas
                if m.name not in picked_names
                and (
                    m.id in (27000000, 27000003, 27000004, 27000006, 27000009, 27000010, 27000012)
                    or m.id in (26000083, 26000061, 26000045, 26000023, 26000062, 26000042)
                )
            ),
            key=lambda m: (-(m.elixir_cost or 0), m.name),
        )
        if distinguishing:
            picked_names.append(distinguishing[0].name)

    if not picked_names:
        suffix = f" ({deck_id[-4:]})" if deck_id else ""
        return f"{arch_label}{suffix}"

    title = " · ".join(picked_names)
    if arch_label.lower() in title.lower():
        return title
    return f"{title} {arch_label}"


def disambiguate_deck_names(decks: Sequence[MetaDeck]) -> list[MetaDeck]:
    """Append distinguishing card names when multiple decks share a humanized title."""
    name_counts: dict[str, int] = defaultdict(int)
    for deck in decks:
        name_counts[deck.name] += 1
    collisions = {name for name, cnt in name_counts.items() if cnt > 1}
    if not collisions:
        return list(decks)

    # Group colliding decks so we can pick the highest-rarity/most-distinguishing diff cards.
    groups: dict[str, list[MetaDeck]] = defaultdict(list)
    for deck in decks:
        if deck.name in collisions:
            groups[deck.name].append(deck)

    overrides: dict[str, str] = {}
    for base_name, members in groups.items():
        card_sets = [set(m.card_ids) for m in members]
        common_cards = set.intersection(*card_sets) if card_sets else set()
        used_names: set[str] = set()
        # Sort stably by matches desc then deck_id so popular variants get the cleanest label.
        for member in sorted(members, key=lambda d: (-d.matches, d.deck_id)):
            diff_cards = [
                get_card_metadata(cid)
                for cid in member.card_ids
                if cid not in common_cards
            ]
            # Prefer spells/buildings/higher-elixir signature cards for readability.
            diff_cards.sort(
                key=lambda m: (
                    0 if m.is_win_condition else (1 if m.is_spell else 2),
                    -(m.elixir_cost or 0),
                    m.name,
                )
            )
            candidate_name = base_name
            for pick_count in (1, 2):
                if len(diff_cards) >= pick_count:
                    extras = " · ".join(m.name for m in diff_cards[:pick_count])
                    trial = f"{base_name} [{extras}]"
                    if trial not in used_names:
                        candidate_name = trial
                        break
            if candidate_name == base_name or candidate_name in used_names:
                candidate_name = f"{base_name} [{member.deck_id[-4:]}]"
            used_names.add(candidate_name)
            overrides[member.deck_id] = candidate_name

    return [
        d.model_copy(update={"name": overrides[d.deck_id]}) if d.deck_id in overrides else d
        for d in decks
    ]


class GameFormat(StrEnum):
    """Supported Clash Royale competitive deck-building formats."""

    LADDER = "ladder"
    SEASONAL_ARENA = "seasonal_arena"
    CLAN_WAR = "clan_war"


FORMAT_DEFAULT_NUM_DECKS: Final[dict[GameFormat, int]] = {
    GameFormat.LADDER: 1,
    GameFormat.SEASONAL_ARENA: 2,
    GameFormat.CLAN_WAR: 4,
}


class DeckPoolMode(StrEnum):
    """Quality guard controlling which meta adoption tiers enter optimization."""

    PROVEN = "proven"
    BALANCED = "balanced"
    ALL = "all"


class OptimizerConfig(BaseModel):
    """Constraints and search parameters for multi-format CP-SAT optimization."""

    model_config = ConfigDict(frozen=True)

    game_format: GameFormat = GameFormat.CLAN_WAR
    num_decks: int | None = Field(default=None, ge=1, le=_MAX_DECKS)
    max_per_archetype: int = Field(default=2, ge=1, le=_MAX_DECKS)
    must_include_cards: frozenset[int] = frozenset()
    excluded_cards: frozenset[int] = frozenset()
    excluded_archetypes: frozenset[DeckArchetype] = frozenset()
    mode: ScoringMode | WeightPreset = ScoringMode.BALANCED
    deck_pool_mode: DeckPoolMode = DeckPoolMode.BALANCED
    synthesized_fallback_only: bool | None = None
    min_deck_weight: float | None = Field(default=None, ge=0.0, le=0.5)
    balance_evos: bool = True
    personalization_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    min_card_level: int | None = Field(default=None, ge=1, le=16)
    min_owned_card_level: int | None = Field(default=None, ge=1, le=16)
    slot_min_card_levels: tuple[int | None, ...] | None = None
    diverse_alternatives: bool = True
    require_complete_deck: bool = True
    top_k: int = Field(default=1, ge=1)
    max_candidates: int = Field(default=300, ge=1)
    max_time_seconds: float = Field(default=10.0, gt=0.0)

    @model_validator(mode="after")
    def _resolve_num_decks(self) -> OptimizerConfig:
        if self.num_decks is None:
            object.__setattr__(self, "num_decks", FORMAT_DEFAULT_NUM_DECKS[self.game_format])
        if self.slot_min_card_levels is not None:
            resolved_n = self.num_decks or FORMAT_DEFAULT_NUM_DECKS[self.game_format]
            if len(self.slot_min_card_levels) != resolved_n:
                raise ValueError(
                    f"slot_min_card_levels length {len(self.slot_min_card_levels)} "
                    f"must match num_decks {resolved_n}"
                )
            for lvl in self.slot_min_card_levels:
                if lvl is not None and not (1 <= lvl <= 16):
                    raise ValueError(
                        f"slot_min_card_levels entries must be in [1, 16] or None, got {lvl}"
                    )
        return self

    @property
    def effective_num_decks(self) -> int:
        """Resolved number of unique decks to select (1, 2, 3, or 4)."""
        if self.num_decks is not None:
            return self.num_decks
        return FORMAT_DEFAULT_NUM_DECKS[self.game_format]

    @property
    def effective_synthesized_fallback_only(self) -> bool:
        """Treat synthesized decks strictly as collection-gap fallbacks in 4-deck War."""
        if self.synthesized_fallback_only is not None:
            return self.synthesized_fallback_only
        return self.game_format is GameFormat.CLAN_WAR and self.effective_num_decks == 4

    @property
    def effective_min_deck_weight(self) -> float:
        """Worst-deck floor weight used inside the CP-SAT objective."""
        if self.min_deck_weight is not None:
            return self.min_deck_weight
        if self.game_format is GameFormat.CLAN_WAR and self.effective_num_decks >= 2:
            return _WAR_MIN_DECK_WEIGHT
        return _DEFAULT_MIN_DECK_WEIGHT


class OptimizedDeckSet(BaseModel):
    """Single 4-unique-deck solution with full scoring breakdowns and copy URLs."""

    model_config = ConfigDict(frozen=True)

    rank: int = Field(ge=1)
    decks: tuple[DeckScoreBreakdown, ...]
    set_score: DeckSetScore
    copy_urls: dict[str, str]
    unique_card_count: int = Field(ge=0)
    objective_score: float | None = None


class OptimizationResult(BaseModel):
    """Result container returned by the CP-SAT optimizer."""

    model_config = ConfigDict(frozen=True)

    solutions: tuple[OptimizedDeckSet, ...]
    status: str
    candidate_count: int = Field(ge=0)
    feasible_count: int = Field(ge=0)
    rejected_decks: dict[str, FeasibilityResult] = Field(default_factory=dict)


def order_deck_slots(
    card_ids: Sequence[int],
    active_evolutions: Sequence[int] = (),
    active_heroes: Sequence[int] = (),
    champion_ids: Sequence[int] = (),
) -> tuple[int, ...]:
    """Order 8 unique card IDs for Clash Royale's 3-form import slot layout.

    Placement matches in-game import slots:
    - Slot 1 (index 0 - Evo slot): 1st active Evolution (or non-form filler).
    - Slot 2 (index 1 - Hero/Champion slot): 1st active Hero or Champion not in Slot 1
      (or non-form filler).
    - Slot 3 (index 2 - Wild slot): next unplaced active Evolution, active Hero, or
      Champion (or remaining card).
    - Slots 4-8 (indices 3-7): remaining cards in original order.
    """
    if len(card_ids) != 8 or len(set(card_ids)) != 8:
        raise ValueError(f"Expected 8 unique card IDs for copy URL, got {len(card_ids)}")

    card_set = set(card_ids)
    evos = list(dict.fromkeys(cid for cid in active_evolutions if cid in card_set))
    heroes = list(dict.fromkeys(cid for cid in active_heroes if cid in card_set))
    champs = list(dict.fromkeys(cid for cid in champion_ids if cid in card_set))
    if not evos and not heroes and not champs:
        return tuple(card_ids)

    form_set = set(evos) | set(heroes) | set(champs)
    used: set[int] = set()

    def _pick(pool: Sequence[int]) -> int | None:
        for cid in pool:
            if cid not in used:
                used.add(cid)
                return cid
        return None

    def _pick_filler() -> int:
        for cid in card_ids:
            if cid not in used and cid not in form_set:
                used.add(cid)
                return cid
        for cid in card_ids:
            if cid not in used:
                used.add(cid)
                return cid
        raise AssertionError("Expected 8 unique card IDs")

    slot_1 = _pick(evos)
    slot_2 = _pick(heroes) or _pick(champs)
    slot_3 = _pick(evos) or _pick(heroes) or _pick(champs)

    # Pad any empty special slot before an occupied later slot so indices stay aligned.
    if slot_1 is None and (slot_2 is not None or slot_3 is not None):
        slot_1 = _pick_filler()
    if slot_2 is None and slot_3 is not None:
        slot_2 = _pick_filler()

    ordered: list[int] = [s for s in (slot_1, slot_2, slot_3) if s is not None]
    ordered.extend(cid for cid in card_ids if cid not in used)
    return tuple(ordered)


def build_deck_copy_url(
    card_ids: Sequence[int],
    tower_troop_id: int | None = None,
    *,
    active_evolutions: Sequence[int] = (),
    active_heroes: Sequence[int] = (),
    champion_ids: Sequence[int] = (),
) -> str:
    """Generate a Clash Royale copy URL aligned to Evo (1), Hero/Champ (2), Wild (3)."""
    resolved_champs = (
        champion_ids
        if champion_ids
        else tuple(cid for cid in card_ids if get_card_metadata(cid).is_champion)
    )
    ordered = order_deck_slots(
        card_ids,
        active_evolutions=active_evolutions,
        active_heroes=active_heroes,
        champion_ids=resolved_champs,
    )
    deck_param = ";".join(str(cid) for cid in ordered)
    url = f"{_DEFAULT_COPY_URL_BASE}?deck={deck_param}&l=Royals"
    if tower_troop_id is not None:
        url = f"{url}&tt={tower_troop_id}"
    return url


def load_seed_meta_decks(path: Path | None = None) -> list[MetaDeck]:
    """Load the curated seed meta-deck corpus from JSON."""
    corpus_path = path if path is not None else DEFAULT_SEED_CORPUS_PATH
    payload = json.loads(corpus_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON array of decks in {corpus_path}")
    return [MetaDeck.model_validate(item) for item in payload]


_INCOMPLETE_DECK_MARKERS: Final[tuple[str, ...]] = (
    "Deck lacks a win condition",
    "Deck has no spells",
)


def _is_incomplete_deck(breakdown: DeckScoreBreakdown) -> bool:
    if breakdown.synergy_report is None:
        return False
    return any(
        msg.startswith(_INCOMPLETE_DECK_MARKERS)
        for msg in breakdown.synergy_report.anti_synergies
    )


def _is_proven_tier_deck(breakdown: DeckScoreBreakdown) -> bool:
    if breakdown.is_synthesized:
        return False
    tier = breakdown.adoption_tier
    if tier == "proven":
        return True
    if tier in ("emerging", "experimental"):
        return False
    # Legacy corpora without player counts fall back to match volume;
    # pure synthetic fixtures (matches=0, tier=None) stay eligible.
    return breakdown.matches >= PROVEN_MIN_MATCHES or breakdown.matches == 0


def _is_non_experimental_deck(breakdown: DeckScoreBreakdown) -> bool:
    if breakdown.adoption_tier == "experimental":
        return False
    if breakdown.adoption_tier in ("proven", "emerging"):
        return True
    return breakdown.matches >= _LEGACY_BALANCED_MIN_MATCHES or breakdown.matches == 0


def _apply_deck_pool_guard(
    candidates: list[DeckScoreBreakdown],
    pool_mode: DeckPoolMode,
    *,
    min_required: int = 1,
) -> list[DeckScoreBreakdown]:
    if pool_mode is DeckPoolMode.ALL or not candidates:
        return candidates
    if pool_mode is DeckPoolMode.PROVEN:
        proven = [b for b in candidates if _is_proven_tier_deck(b)]
        if len(proven) >= min_required:
            return proven
        non_exp = [b for b in candidates if _is_non_experimental_deck(b)]
        if len(non_exp) >= min_required:
            return non_exp
        return candidates
    # BALANCED: keep proven + emerging (plus synthesized if caller allowed them).
    non_exp = [b for b in candidates if _is_non_experimental_deck(b)]
    if len(non_exp) >= min_required:
        return non_exp
    return candidates


def _war_provenance_adj_pts(
    breakdown: DeckScoreBreakdown,
    *,
    allow_synth_peer: bool = False,
) -> float:
    """Return objective adjustment (in Q_set-equivalent points) for 4-deck War cohesion."""
    if breakdown.is_synthesized:
        return -0.25 if allow_synth_peer else -2.0
    tier = breakdown.adoption_tier
    sub_pen = -0.35 if breakdown.is_substituted else 0.0
    if tier == "proven":
        return sub_pen
    if tier == "emerging":
        return -1.2 + sub_pen
    if tier == "experimental":
        return -4.5 + sub_pen
    if breakdown.matches > 0:
        if breakdown.matches >= PROVEN_MIN_MATCHES:
            return sub_pen
        if breakdown.matches >= _LEGACY_BALANCED_MIN_MATCHES:
            return -1.5 + sub_pen
        return -3.5 + sub_pen
    return sub_pen


def _filter_candidates(
    breakdowns: Sequence[DeckScoreBreakdown],
    config: OptimizerConfig,
    *,
    min_required: int = 1,
    apply_pool_guard: bool = True,
) -> list[DeckScoreBreakdown]:
    base = [
        b
        for b in breakdowns
        if b.archetype not in config.excluded_archetypes
        and not (set(b.card_ids) & config.excluded_cards)
    ]
    if config.require_complete_deck:
        complete = [b for b in base if not _is_incomplete_deck(b)]
        # Gracefully fall back if a tiny collection or heavy bans cannot meet the format count.
        if len(complete) >= min_required:
            base = complete
    if apply_pool_guard:
        base = _apply_deck_pool_guard(base, config.deck_pool_mode, min_required=min_required)
    return base


def _prune_candidates_stratified(
    candidates: list[DeckScoreBreakdown],
    max_candidates: int,
    *,
    score_key: Callable[[DeckScoreBreakdown], float] | None = None,
    min_pure_meta_frac: float = 0.60,
    min_synth_frac: float = 0.0,
) -> list[DeckScoreBreakdown]:
    """Keep top-scoring candidates stratified across archetypes while protecting cores.

    Reserves at least ``min_pure_meta_frac`` of each archetype quota (and overflow budget)
    for unmodified meta decks — and optionally ``min_synth_frac`` for disjoint synthesized
    decks in ``My Collection`` / strict min-level mode — so 1-card swap clones never crowd
    out genuine cores before CP-SAT.
    """
    if len(candidates) <= max_candidates:
        return candidates

    rank_fn: Callable[[DeckScoreBreakdown], float] = (
        score_key if score_key is not None else lambda b: b.total_score
    )

    def _is_pure_meta(deck: DeckScoreBreakdown) -> bool:
        return not deck.is_substituted and not deck.is_synthesized

    def _select_with_pure_reserve(
        group: Sequence[DeckScoreBreakdown],
        limit: int,
    ) -> list[DeckScoreBreakdown]:
        if limit <= 0 or not group:
            return []
        pure = sorted(
            (d for d in group if _is_pure_meta(d)),
            key=lambda b: (rank_fn(b), b.total_score, b.deck_id),
            reverse=True,
        )
        synth = sorted(
            (d for d in group if d.is_synthesized),
            key=lambda b: (rank_fn(b), b.total_score, b.deck_id),
            reverse=True,
        )
        swaps = sorted(
            (d for d in group if d.is_substituted and not d.is_synthesized),
            key=lambda b: (rank_fn(b), b.total_score, b.deck_id),
            reverse=True,
        )
        if not swaps and not synth:
            return pure[:limit]
        pure_reserve = min(len(pure), math.ceil(limit * min_pure_meta_frac))
        picked = list(pure[:pure_reserve])
        if min_synth_frac > 0.0 and synth and len(picked) < limit:
            synth_reserve = min(
                len(synth),
                max(0, limit - len(picked)),
                math.ceil(limit * min_synth_frac),
            )
            picked.extend(synth[:synth_reserve])
            synth_left = synth[synth_reserve:]
        else:
            synth_left = synth
        leftover_slots = limit - len(picked)
        if leftover_slots > 0:
            rest = sorted(
                (*pure[pure_reserve:], *synth_left, *swaps),
                key=lambda b: (rank_fn(b), b.total_score, b.deck_id),
                reverse=True,
            )
            picked.extend(rest[:leftover_slots])
        return picked

    by_archetype: dict[DeckArchetype, list[DeckScoreBreakdown]] = defaultdict(list)
    for deck in candidates:
        by_archetype[deck.archetype].append(deck)

    n_groups = max(1, len(by_archetype))
    per_arch_quota = max(1, max_candidates // n_groups)

    selected: list[DeckScoreBreakdown] = []
    selected_ids: set[str] = set()
    for archetype in sorted(by_archetype.keys(), key=lambda a: a.value):
        for deck in _select_with_pure_reserve(by_archetype[archetype], per_arch_quota):
            if len(selected) >= max_candidates:
                return selected
            selected.append(deck)
            selected_ids.add(deck.deck_id)

    remaining_budget = max_candidates - len(selected)
    if remaining_budget > 0:
        remaining = [d for d in candidates if d.deck_id not in selected_ids]
        selected.extend(_select_with_pure_reserve(remaining, remaining_budget))
    return selected


def _select_diverse_single_decks(
    candidates: Sequence[DeckScoreBreakdown],
    top_k: int,
    *,
    max_card_overlap: int = 5,
) -> list[DeckScoreBreakdown]:
    """Select up to ``top_k`` distinct single-deck options favoring archetype diversity.

    Pass 1 picks the top deck from each distinct archetype (so the global #1 deck is
    always included). Pass 2 fills remaining slots with low-overlap decks
    (``<= max_card_overlap`` shared cards). Pass 3 backfills strictly by score.
    The returned list is sorted descending by ``total_score``.
    """
    ordered = sorted(candidates, key=lambda b: (b.total_score, b.deck_id), reverse=True)
    if top_k <= 1 or len(ordered) <= 1:
        return ordered[:top_k]

    chosen: list[DeckScoreBreakdown] = []
    chosen_ids: set[str] = set()
    chosen_archs: set[DeckArchetype] = set()
    chosen_sets: list[frozenset[int]] = []

    for deck in ordered:
        if len(chosen) >= top_k:
            break
        if deck.archetype in chosen_archs:
            continue
        chosen.append(deck)
        chosen_ids.add(deck.deck_id)
        chosen_archs.add(deck.archetype)
        chosen_sets.append(frozenset(deck.card_ids))

    if len(chosen) < top_k:
        for deck in ordered:
            if len(chosen) >= top_k:
                break
            if deck.deck_id in chosen_ids:
                continue
            dset = frozenset(deck.card_ids)
            if all(len(dset & prev) <= max_card_overlap for prev in chosen_sets):
                chosen.append(deck)
                chosen_ids.add(deck.deck_id)
                chosen_sets.append(dset)

    if len(chosen) < top_k:
        for deck in ordered:
            if len(chosen) >= top_k:
                break
            if deck.deck_id in chosen_ids:
                continue
            chosen.append(deck)
            chosen_ids.add(deck.deck_id)

    chosen.sort(key=lambda b: (b.total_score, b.deck_id), reverse=True)
    return chosen


def _strict_max_shared_decks(n_decks: int) -> int:
    """Return target maximum shared decks allowed between alternative multi-deck sets."""
    if n_decks <= 2:
        return 0
    return max(0, n_decks - 2)


def _deck_active_hc_count(deck: DeckScoreBreakdown) -> int:
    champ_cnt = sum(1 for cid in deck.card_ids if get_card_metadata(cid).is_champion)
    return len(deck.active_heroes) + champ_cnt


def _war_deck_adj_pts(
    deck: DeckScoreBreakdown,
    cfg: OptimizerConfig,
    *,
    pool_has_evos: bool,
    pool_has_hc: bool,
) -> float:
    allow_synth_peer = (
        not cfg.effective_synthesized_fallback_only
        or cfg.min_owned_card_level is not None
    )
    adj_pts = _war_provenance_adj_pts(deck, allow_synth_peer=allow_synth_peer)
    if cfg.balance_evos:
        evo_cnt = min(2, len(deck.active_evolutions))
        hc_cnt = _deck_active_hc_count(deck)
        if pool_has_evos:
            if evo_cnt >= 1:
                adj_pts += _WAR_FIRST_EVO_BONUS_PTS
            if evo_cnt >= 2:
                adj_pts += _WAR_SECOND_EVO_BONUS_PTS
        if pool_has_hc and hc_cnt >= 1:
            adj_pts += _WAR_HC_PRESENCE_BONUS_PTS
        if pool_has_evos and pool_has_hc and evo_cnt >= 1 and hc_cnt >= 1 and (
            evo_cnt + hc_cnt >= 3
        ):
            adj_pts += _WAR_FULL_THREE_SLOT_BONUS_PTS
    syn = deck.synergy_report
    if syn is not None:
        if any(msg.lower().startswith("deck lacks a small spell") for msg in syn.anti_synergies):
            adj_pts -= _WAR_MISSING_SMALL_SPELL_PENALTY_PTS
        if any("weak air defense" in msg.lower() for msg in syn.anti_synergies):
            adj_pts -= _WAR_WEAK_AIR_PENALTY_PTS
        if len(syn.checks_passed) <= 4:
            adj_pts -= _WAR_LOW_CHECKS_PENALTY_PTS
    return adj_pts


def _solve_cp_sat_pool(
    candidates_in: Sequence[DeckScoreBreakdown],
    cfg: OptimizerConfig,
) -> tuple[list[OptimizedDeckSet], str]:
    from ortools.sat.python import cp_model

    n_decks = cfg.effective_num_decks
    is_war = cfg.game_format is GameFormat.CLAN_WAR and n_decks >= 2
    in_has_evos = any(bool(d.active_evolutions) for d in candidates_in)
    in_has_hc = any(_deck_active_hc_count(d) >= 1 for d in candidates_in)
    protect_synth = (
        (not cfg.effective_synthesized_fallback_only or cfg.min_owned_card_level is not None)
        and any(d.is_synthesized for d in candidates_in)
    )
    prune_score_key: Callable[[DeckScoreBreakdown], float] | None = (
        (
            lambda d: d.total_score
            + 4.0
            * _war_deck_adj_pts(
                d,
                cfg,
                pool_has_evos=in_has_evos,
                pool_has_hc=in_has_hc,
            )
        )
        if is_war
        else None
    )
    candidates = _prune_candidates_stratified(
        list(candidates_in),
        max(n_decks, cfg.max_candidates),
        score_key=prune_score_key,
        min_pure_meta_frac=0.50 if protect_synth else 0.60,
        min_synth_frac=0.35 if protect_synth else 0.0,
    )
    if len(candidates) < n_decks:
        return [], "INFEASIBLE"

    model = cp_model.CpModel()
    x_vars = [model.new_bool_var(f"deck_{idx}") for idx in range(len(candidates))]
    model.add(sum(x_vars) == n_decks)

    # Hard 8 * n_decks unique-card disjointness constraint.
    card_to_indices: dict[int, list[int]] = defaultdict(list)
    archetype_to_indices: dict[DeckArchetype, list[int]] = defaultdict(list)
    for idx, deck in enumerate(candidates):
        for card_id in deck.card_ids:
            card_to_indices[card_id].append(idx)
        archetype_to_indices[deck.archetype].append(idx)

    for indices in card_to_indices.values():
        if len(indices) > 1:
            model.add(sum(x_vars[i] for i in indices) <= 1)

    for required_card in sorted(cfg.must_include_cards):
        indices = card_to_indices.get(required_card, [])
        if not indices:
            return [], "INFEASIBLE"
        model.add(sum(x_vars[i] for i in indices) == 1)

    # Archetype diversity indicator variables y[a] and max_per_archetype cap.
    effective_max_per_arch = min(cfg.max_per_archetype, n_decks)
    y_vars: list[cp_model.IntVar] = []
    for archetype, indices in archetype_to_indices.items():
        model.add(sum(x_vars[i] for i in indices) <= effective_max_per_arch)
        y_var = model.new_bool_var(f"arch_{archetype.value}")
        model.add(y_var <= sum(x_vars[i] for i in indices))
        model.add(sum(x_vars[i] for i in indices) <= effective_max_per_arch * y_var)
        y_vars.append(y_var)

    # Auxiliary variable z <= Q(d_i) for every selected deck i (exact floor linearization).
    q_ints = [round(deck.total_score * _SCORE_SCALE) for deck in candidates]
    z_var = model.new_int_var(0, _BIG_M, "min_deck_score")
    for idx, q_val in enumerate(q_ints):
        model.add(z_var <= q_val + _BIG_M * (1 - x_vars[idx]))

    # Exact integer linearization on denominator (20 * n_decks * _SCORE_SCALE):
    #   Q_obj = mean_w * (sum q_i x_i)/n + min_w * z + 0.10 * 100 * (sum y_a)/n
    # Default (min_w=0.20): 14*sum(q*x) + 4*n*z + 200*S*sum(y)
    # War     (min_w=0.35): 11*sum(q*x) + 7*n*z + 200*S*sum(y)
    min_units = round(20.0 * cfg.effective_min_deck_weight)
    div_units = 2  # 20 * 0.10
    mean_units = max(0, 20 - min_units - div_units)
    one_set_pt = 20 * n_decks * _SCORE_SCALE

    pool_has_evos = any(bool(d.active_evolutions) for d in candidates)
    pool_has_hc = any(_deck_active_hc_count(d) >= 1 for d in candidates)
    deck_bonus_ints: list[int] = [0] * len(candidates)
    if is_war:
        for idx, deck in enumerate(candidates):
            adj_pts = _war_deck_adj_pts(
                deck,
                cfg,
                pool_has_evos=pool_has_evos,
                pool_has_hc=pool_has_hc,
            )
            deck_bonus_ints[idx] = round(adj_pts * one_set_pt)

    objective_terms = (
        sum(
            (mean_units * q_ints[i] + deck_bonus_ints[i]) * x_vars[i]
            for i in range(len(candidates))
        )
        + (min_units * n_decks) * z_var
        + (div_units * 100 * _SCORE_SCALE) * sum(y_vars)
    )
    model.maximize(objective_terms)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = cfg.max_time_seconds
    solver.parameters.num_search_workers = min(4, os.cpu_count() or 2)

    solutions: list[OptimizedDeckSet] = []
    final_status = "UNKNOWN"
    strict_overlap = _strict_max_shared_decks(n_decks)
    active_strict_lits: list[cp_model.IntVar] = []
    previous_sets: list[list[int]] = []

    for rank in range(1, cfg.top_k + 1):
        status = cp_model.INFEASIBLE
        status_name = "INFEASIBLE"
        if cfg.diverse_alternatives and previous_sets:
            # Try enforcing strict deck-count AND card-overlap diversity against EVERY prior
            # solution so 1-card swap clones (e.g., 30/32 identical cards) cannot masquerade
            # as distinct alternatives.
            max_shared_cards = (8 * n_decks) - (8 if n_decks >= 3 else 4)
            rank_lits: list[cp_model.IntVar] = []
            for prev_idx, prev_chosen in enumerate(previous_sets):
                lit = model.new_bool_var(f"strict_div_{rank}_{prev_idx}")
                model.add(
                    sum(x_vars[idx] for idx in prev_chosen) <= strict_overlap
                ).only_enforce_if(lit)
                prev_cards = {
                    cid for idx in prev_chosen for cid in candidates[idx].card_ids
                }
                overlap_terms = [
                    len(set(candidates[idx].card_ids) & prev_cards) * x_vars[idx]
                    for idx in range(len(candidates))
                    if set(candidates[idx].card_ids) & prev_cards
                ]
                if overlap_terms:
                    model.add(
                        cp_model.LinearExpr.sum(overlap_terms) <= max_shared_cards
                    ).only_enforce_if(lit)
                rank_lits.append(lit)
            model.clear_assumptions()
            for lit in (*active_strict_lits, *rank_lits):
                model.add_assumption(lit)
            status = solver.solve(model)
            status_name = solver.status_name(status)
            if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                active_strict_lits.extend(rank_lits)
            else:
                # Fallback 1: enforce strict diversity against the immediately preceding set only.
                last_lit = rank_lits[-1]
                model.clear_assumptions()
                for lit in (*active_strict_lits, last_lit):
                    model.add_assumption(lit)
                status = solver.solve(model)
                status_name = solver.status_name(status)
                if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                    active_strict_lits.append(last_lit)
                else:
                    # Fallback 2: relax cleanly to the unconditional exact-set cut.
                    model.clear_assumptions()
                    for lit in active_strict_lits:
                        model.add_assumption(lit)
                    status = solver.solve(model)
                    status_name = solver.status_name(status)
                    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE) and active_strict_lits:
                        model.clear_assumptions()
                        active_strict_lits.clear()
                        status = solver.solve(model)
                        status_name = solver.status_name(status)
        else:
            model.clear_assumptions()
            status = solver.solve(model)
            status_name = solver.status_name(status)

        if rank == 1:
            final_status = status_name
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            break

        chosen_indices = [idx for idx, var in enumerate(x_vars) if solver.boolean_value(var)]
        chosen_decks = tuple(
            sorted(
                (candidates[idx] for idx in chosen_indices),
                key=lambda b: b.total_score,
                reverse=True,
            )
        )
        unique_cards = {cid for deck in chosen_decks for cid in deck.card_ids}
        copy_urls = {
            deck.deck_id: build_deck_copy_url(
                deck.card_ids,
                deck.tower_troop_id,
                active_evolutions=deck.active_evolutions,
                active_heroes=deck.active_heroes,
            )
            for deck in chosen_decks
        }
        obj_score = round(float(solver.objective_value) / float(one_set_pt), 4)
        solutions.append(
            OptimizedDeckSet(
                rank=rank,
                decks=chosen_decks,
                set_score=score_deck_set(chosen_decks),
                copy_urls=copy_urls,
                unique_card_count=len(unique_cards),
                objective_score=obj_score,
            )
        )
        previous_sets.append(chosen_indices)

        # Unconditional no-good cut: never repeat the exact same deck set.
        if rank < cfg.top_k:
            model.add(sum(x_vars[idx] for idx in chosen_indices) <= n_decks - 1)

    solutions.sort(
        key=lambda s: (
            s.objective_score if s.objective_score is not None else s.set_score.total_score,
            s.set_score.total_score,
        ),
        reverse=True,
    )
    re_ranked = [
        sol.model_copy(update={"rank": rank})
        for rank, sol in enumerate(solutions, start=1)
    ]
    return re_ranked, final_status


def _war_solution_needs_fallback(solutions: Sequence[OptimizedDeckSet]) -> bool:
    if not solutions:
        return True
    best = solutions[0]
    if best.set_score.min_score < _WAR_FALLBACK_MIN_SCORE:
        return True
    return any(d.level_score < _WAR_FALLBACK_LEVEL_FLOOR for d in best.decks)


def solve_from_breakdowns(
    breakdowns: Sequence[DeckScoreBreakdown],
    config: OptimizerConfig | None = None,
) -> tuple[list[OptimizedDeckSet], str]:
    """Solve for Top-K disjoint ``num_decks`` sets directly from pre-scored breakdowns."""
    cfg = config if config is not None else OptimizerConfig()
    n_decks = cfg.effective_num_decks
    base_all = _filter_candidates(
        breakdowns, cfg, min_required=n_decks, apply_pool_guard=False
    )

    if n_decks == 1:
        filtered = _apply_deck_pool_guard(base_all, cfg.deck_pool_mode, min_required=1)
        single_candidates = [
            b
            for b in filtered
            if cfg.must_include_cards.issubset(b.card_ids)
        ]
        if not single_candidates:
            # Loosen pool guard once if must_include card only appears in emerging/experimental.
            single_candidates = [
                b
                for b in base_all
                if cfg.must_include_cards.issubset(b.card_ids)
            ]
        if not single_candidates:
            return [], "INFEASIBLE"
        selected_singles = (
            _select_diverse_single_decks(single_candidates, cfg.top_k)
            if cfg.diverse_alternatives
            else sorted(
                single_candidates, key=lambda b: (b.total_score, b.deck_id), reverse=True
            )[: cfg.top_k]
        )
        solutions: list[OptimizedDeckSet] = []
        for rank, deck in enumerate(selected_singles, start=1):
            copy_url = build_deck_copy_url(
                deck.card_ids,
                deck.tower_troop_id,
                active_evolutions=deck.active_evolutions,
                active_heroes=deck.active_heroes,
            )
            solutions.append(
                OptimizedDeckSet(
                    rank=rank,
                    decks=(deck,),
                    set_score=DeckSetScore(
                        mean_score=deck.total_score,
                        min_score=deck.total_score,
                        archetype_diversity=1.0,
                        total_score=deck.total_score,
                    ),
                    copy_urls={deck.deck_id: copy_url},
                    unique_card_count=len(set(deck.card_ids)),
                )
            )
        return solutions, "OPTIMAL"

    # In 4-deck War with synthesized_fallback_only=True, first solve strictly from
    # real meta + safe 1-swap decks so noisy Model A variance never displaces proven staples.
    has_synth = any(b.is_synthesized for b in base_all)
    if cfg.effective_synthesized_fallback_only and has_synth:
        non_synth = [b for b in base_all if not b.is_synthesized]
        primary_pool = _apply_deck_pool_guard(
            non_synth, cfg.deck_pool_mode, min_required=n_decks
        )
        best_sols, best_status = _solve_cp_sat_pool(primary_pool, cfg)
        # If PROVEN guard yielded an unplayable Deck 3/4, try BALANCED (proven + emerging).
        if (
            cfg.deck_pool_mode is DeckPoolMode.PROVEN
            and _war_solution_needs_fallback(best_sols)
        ):
            bal_pool = _apply_deck_pool_guard(
                non_synth, DeckPoolMode.BALANCED, min_required=n_decks
            )
            if len(bal_pool) > len(primary_pool):
                bal_sols, bal_status = _solve_cp_sat_pool(bal_pool, cfg)
                if bal_sols and (
                    not best_sols
                    or bal_sols[0].set_score.min_score
                    > best_sols[0].set_score.min_score + _WAR_FALLBACK_IMPROVE_DELTA
                ):
                    best_sols, best_status = bal_sols, bal_status
        # Only invoke synthesized custom decks as a true collection-gap fallback.
        if _war_solution_needs_fallback(best_sols):
            fallback_pool = _apply_deck_pool_guard(
                base_all, cfg.deck_pool_mode, min_required=n_decks
            )
            fallback_ids = {b.deck_id for b in fallback_pool}
            synth_pool = [
                b for b in base_all if b.is_synthesized or b.deck_id in fallback_ids
            ]
            fb_sols, fb_status = _solve_cp_sat_pool(synth_pool, cfg)
            if fb_sols and (
                not best_sols
                or fb_sols[0].set_score.min_score
                > best_sols[0].set_score.min_score + _WAR_FALLBACK_IMPROVE_DELTA
            ):
                return fb_sols, fb_status
        return best_sols, best_status

    filtered = _apply_deck_pool_guard(base_all, cfg.deck_pool_mode, min_required=n_decks)
    best_sols, best_status = _solve_cp_sat_pool(filtered, cfg)
    if (
        not best_sols
        and cfg.deck_pool_mode is not DeckPoolMode.ALL
        and len(base_all) > len(filtered)
    ):
        return _solve_cp_sat_pool(base_all, cfg)
    if (
        cfg.game_format is GameFormat.CLAN_WAR
        and cfg.deck_pool_mode is DeckPoolMode.PROVEN
        and _war_solution_needs_fallback(best_sols)
    ):
        bal_pool = _apply_deck_pool_guard(
            base_all, DeckPoolMode.BALANCED, min_required=n_decks
        )
        if len(bal_pool) > len(filtered):
            bal_sols, bal_status = _solve_cp_sat_pool(bal_pool, cfg)
            if bal_sols and (
                not best_sols
                or bal_sols[0].set_score.min_score
                > best_sols[0].set_score.min_score + _WAR_FALLBACK_IMPROVE_DELTA
            ):
                return bal_sols, bal_status
    return best_sols, best_status


def solve_slot_assigned_from_breakdowns(
    slot_breakdowns: Sequence[Sequence[DeckScoreBreakdown]],
    config: OptimizerConfig | None = None,
) -> tuple[list[OptimizedDeckSet], str]:
    """Solve Top-K disjoint sets when each slot uses its own scoring/boost pool.

    For example, Seasonal Arena (``Arena 1 + Arena 2``) passes real-level scores
    in slot 0 and ``min_card_level=15`` boosted scores in slot 1. Chosen decks
    are returned in exact slot order.
    """
    cfg = config if config is not None else OptimizerConfig()
    n_slots = len(slot_breakdowns)
    if n_slots == 0:
        return [], "INFEASIBLE"
    if n_slots == 1:
        return solve_from_breakdowns(slot_breakdowns[0], config=cfg)

    pruned_slots = [
        _prune_candidates_stratified(
            _filter_candidates(slot_list, cfg, min_required=1),
            max(n_slots, cfg.max_candidates),
        )
        for slot_list in slot_breakdowns
    ]
    if any(not pool for pool in pruned_slots):
        return [], "INFEASIBLE"

    from ortools.sat.python import cp_model

    model = cp_model.CpModel()
    x_vars: list[list[cp_model.IntVar]] = []
    card_to_vars: dict[int, list[cp_model.IntVar]] = defaultdict(list)
    deck_id_to_vars: dict[str, list[cp_model.IntVar]] = defaultdict(list)
    arch_to_vars: dict[DeckArchetype, list[cp_model.IntVar]] = defaultdict(list)
    all_q_terms: list[Any] = []
    z_var = model.new_int_var(0, _BIG_M, "min_deck_score")

    for s_idx, pool in enumerate(pruned_slots):
        slot_vars: list[cp_model.IntVar] = []
        for d_idx, deck in enumerate(pool):
            var = model.new_bool_var(f"s{s_idx}_d{d_idx}")
            slot_vars.append(var)
            for cid in deck.card_ids:
                card_to_vars[cid].append(var)
            deck_id_to_vars[deck.deck_id].append(var)
            arch_to_vars[deck.archetype].append(var)
            q_int = round(deck.total_score * _SCORE_SCALE)
            all_q_terms.append(q_int * var)
            model.add(z_var <= q_int + _BIG_M * (1 - var))
        model.add(sum(slot_vars) == 1)
        x_vars.append(slot_vars)

    for var_list in card_to_vars.values():
        if len(var_list) > 1:
            model.add(sum(var_list) <= 1)

    for required_card in sorted(cfg.must_include_cards):
        var_list = card_to_vars.get(required_card, [])
        if not var_list:
            return [], "INFEASIBLE"
        model.add(sum(var_list) == 1)

    effective_max_per_arch = min(cfg.max_per_archetype, n_slots)
    y_vars: list[cp_model.IntVar] = []
    for archetype, var_list in arch_to_vars.items():
        model.add(sum(var_list) <= effective_max_per_arch)
        y_var = model.new_bool_var(f"arch_{archetype.value}")
        model.add(y_var <= sum(var_list))
        model.add(sum(var_list) <= effective_max_per_arch * y_var)
        y_vars.append(y_var)

    min_units = round(20.0 * cfg.effective_min_deck_weight)
    div_units = 2  # 20 * 0.10
    mean_units = max(0, 20 - min_units - div_units)
    one_set_pt = 20 * n_slots * _SCORE_SCALE
    objective_terms = (
        mean_units * cp_model.LinearExpr.sum(all_q_terms)
        + (min_units * n_slots) * z_var
        + (div_units * 100 * _SCORE_SCALE) * sum(y_vars)
    )
    model.maximize(objective_terms)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = cfg.max_time_seconds
    solver.parameters.num_search_workers = min(4, os.cpu_count() or 2)

    solutions: list[OptimizedDeckSet] = []
    final_status = "UNKNOWN"
    strict_overlap = _strict_max_shared_decks(n_slots)
    active_strict_lits: list[cp_model.IntVar] = []
    seen_any = False

    for rank in range(1, cfg.top_k + 1):
        status = cp_model.INFEASIBLE
        status_name = "INFEASIBLE"
        if cfg.diverse_alternatives and seen_any:
            max_shared_cards = (8 * n_slots) - (8 if n_slots >= 3 else 4)
            rank_lits = []
            for prev_idx, prev_sol in enumerate(solutions):
                lit = model.new_bool_var(f"strict_slot_div_{rank}_{prev_idx}")
                prev_deck_ids = [d.deck_id for d in prev_sol.decks]
                overlap_vars = [
                    var for did in prev_deck_ids for var in deck_id_to_vars.get(did, ())
                ]
                model.add(sum(overlap_vars) <= strict_overlap).only_enforce_if(lit)
                prev_cards = {cid for d in prev_sol.decks for cid in d.card_ids}
                card_overlap_terms = [
                    len(set(deck.card_ids) & prev_cards) * x_vars[s_idx][d_idx]
                    for s_idx, pool in enumerate(pruned_slots)
                    for d_idx, deck in enumerate(pool)
                    if set(deck.card_ids) & prev_cards
                ]
                if card_overlap_terms:
                    model.add(
                        cp_model.LinearExpr.sum(card_overlap_terms) <= max_shared_cards
                    ).only_enforce_if(lit)
                rank_lits.append(lit)
            model.clear_assumptions()
            for lit in (*active_strict_lits, *rank_lits):
                model.add_assumption(lit)
            status = solver.solve(model)
            status_name = solver.status_name(status)
            if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                active_strict_lits.extend(rank_lits)
            else:
                last_lit = rank_lits[-1]
                model.clear_assumptions()
                for lit in (*active_strict_lits, last_lit):
                    model.add_assumption(lit)
                status = solver.solve(model)
                status_name = solver.status_name(status)
                if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                    active_strict_lits.append(last_lit)
                else:
                    model.clear_assumptions()
                    for lit in active_strict_lits:
                        model.add_assumption(lit)
                    status = solver.solve(model)
                    status_name = solver.status_name(status)
                    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE) and active_strict_lits:
                        model.clear_assumptions()
                        active_strict_lits.clear()
                        status = solver.solve(model)
                        status_name = solver.status_name(status)
        else:
            model.clear_assumptions()
            status = solver.solve(model)
            status_name = solver.status_name(status)

        if rank == 1:
            final_status = status_name
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            break

        seen_any = True
        chosen_slot_pairs: list[tuple[int, DeckScoreBreakdown]] = []
        chosen_vars: list[cp_model.IntVar] = []
        for s_idx, slot_vars in enumerate(x_vars):
            for d_idx, var in enumerate(slot_vars):
                if solver.boolean_value(var):
                    chosen_slot_pairs.append((d_idx, pruned_slots[s_idx][d_idx]))
                    chosen_vars.append(var)
                    break

        chosen_decks = tuple(deck for _, deck in chosen_slot_pairs)
        unique_cards = {cid for deck in chosen_decks for cid in deck.card_ids}
        copy_urls = {
            deck.deck_id: build_deck_copy_url(
                deck.card_ids,
                deck.tower_troop_id,
                active_evolutions=deck.active_evolutions,
                active_heroes=deck.active_heroes,
            )
            for deck in chosen_decks
        }
        obj_score = round(float(solver.objective_value) / float(one_set_pt), 4)
        solutions.append(
            OptimizedDeckSet(
                rank=rank,
                decks=chosen_decks,
                set_score=score_deck_set(chosen_decks),
                copy_urls=copy_urls,
                unique_card_count=len(unique_cards),
                objective_score=obj_score,
            )
        )

        if rank < cfg.top_k:
            model.add(sum(chosen_vars) <= n_slots - 1)

    solutions.sort(
        key=lambda s: (
            s.objective_score if s.objective_score is not None else s.set_score.total_score,
            s.set_score.total_score,
        ),
        reverse=True,
    )
    re_ranked = [
        sol.model_copy(update={"rank": rank})
        for rank, sol in enumerate(solutions, start=1)
    ]
    return re_ranked, final_status


def _filter_breakdowns_by_min_owned_level(
    breakdowns: Sequence[DeckScoreBreakdown],
    profile: PlayerProfile,
    min_owned_card_level: int | None,
) -> list[DeckScoreBreakdown]:
    if min_owned_card_level is None:
        return list(breakdowns)
    levels = {
        card.id: card.normalized_level
        for card in profile.cards
        if card.normalized_level is not None
    }
    return [
        deck
        for deck in breakdowns
        if all((levels.get(cid) or 0) >= min_owned_card_level for cid in deck.card_ids)
    ]


def optimize_deck_sets(
    decks: Sequence[MetaDeck],
    profile: PlayerProfile,
    playstyle: PlayerPlaystyle | None = None,
    *,
    config: OptimizerConfig | None = None,
    synergy_scorer: SynergyScorer | None = None,
    elixir_overrides: Mapping[int, int] | None = None,
) -> OptimizationResult:
    """Gate, score, and optimize Top-K disjoint deck sets for ``profile``."""
    cfg = config if config is not None else OptimizerConfig()
    resolved_playstyle = (
        playstyle if playstyle is not None else profile_playstyle(profile, [])
    )
    if cfg.slot_min_card_levels is not None:
        unique_levels = list(dict.fromkeys(cfg.slot_min_card_levels))
        scored_by_level: dict[int | None, list[DeckScoreBreakdown]] = {}
        rejected_union: dict[str, FeasibilityResult] = {}
        for lvl in unique_levels:
            sc_lvl, rej_lvl = evaluate_corpus(
                decks,
                profile,
                resolved_playstyle,
                mode=cfg.mode,
                synergy_scorer=synergy_scorer,
                elixir_overrides=elixir_overrides,
                personalization_strength=cfg.personalization_strength,
                min_card_level=lvl,
            )
            scored_by_level[lvl] = _filter_breakdowns_by_min_owned_level(
                sc_lvl, profile, cfg.min_owned_card_level
            )
            rejected_union.update(rej_lvl)
        slot_lists = [scored_by_level[lvl] for lvl in cfg.slot_min_card_levels]
        solutions, status = solve_slot_assigned_from_breakdowns(slot_lists, config=cfg)
        feasible_count = min((len(s) for s in slot_lists), default=0)
        return OptimizationResult(
            solutions=tuple(solutions),
            status=status,
            candidate_count=len(decks),
            feasible_count=feasible_count,
            rejected_decks=rejected_union,
        )

    scored, rejected = evaluate_corpus(
        decks,
        profile,
        resolved_playstyle,
        mode=cfg.mode,
        synergy_scorer=synergy_scorer,
        elixir_overrides=elixir_overrides,
        personalization_strength=cfg.personalization_strength,
        min_card_level=cfg.min_card_level,
    )
    scored = _filter_breakdowns_by_min_owned_level(scored, profile, cfg.min_owned_card_level)
    solutions, status = solve_from_breakdowns(scored, config=cfg)
    return OptimizationResult(
        solutions=tuple(solutions),
        status=status,
        candidate_count=len(decks),
        feasible_count=len(scored),
        rejected_decks=rejected,
    )


__all__ = [
    "DEFAULT_SEED_CORPUS_PATH",
    "FORMAT_DEFAULT_NUM_DECKS",
    "DeckPoolMode",
    "GameFormat",
    "OptimizationResult",
    "OptimizedDeckSet",
    "OptimizerConfig",
    "build_deck_copy_url",
    "disambiguate_deck_names",
    "humanize_deck_name",
    "load_seed_meta_decks",
    "optimize_deck_sets",
    "order_deck_slots",
    "solve_from_breakdowns",
    "solve_slot_assigned_from_breakdowns",
]

"""Hard feasibility gates and 5-pillar player-deck evaluation metric."""

from __future__ import annotations

import bisect
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from typing import Any, Final, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cr_agent.domain.cards import (
    CardRole,
    DeckArchetype,
    classify_deck_archetype,
    deck_average_elixir,
    get_card_metadata,
)
from cr_agent.domain.interactions import (
    BREAKPOINT_DECAY_RATE,
    BreakpointReport,
    analyze_deck_breakpoints,
)
from cr_agent.domain.synergy import (
    SynergyReport,
    analyze_deck_synergy,
    compute_tower_troop_synergy,
)
from cr_agent.models.clash import CardRarity, PlayerCard, PlayerProfile, TowerTroop
from cr_agent.profiler.playstyle import (
    MIN_STD_ELIXIR,
    PlayerPlaystyle,
    compute_debiased_mastery,
    compute_skill_transfer,
)

DEFAULT_TOWER_TROOP_ID: Final[int] = 159000000  # Tower Princess
DEFAULT_EMPIRICAL_BAYES_PRIOR_MATCHES: Final[float] = 150.0
DEFAULT_EMPIRICAL_BAYES_PRIOR_WINRATE: Final[float] = 0.50
DEFAULT_LEVEL_DECAY_LAMBDA: Final[float] = 0.35
PROVENANCE_BAYES_PRIOR_MATCHES: Final[float] = 300.0
PROVEN_MIN_MATCHES: Final[int] = 40
PROVEN_MIN_UNIQUE_PLAYERS: Final[int] = 8
PROVEN_MAX_TOP_PLAYER_SHARE: Final[float] = 0.35
EXPERIMENTAL_MAX_UNIQUE_PLAYERS: Final[int] = 2
EXPERIMENTAL_MIN_TOP_PLAYER_SHARE: Final[float] = 0.65
_SYNTH_META_CAP: Final[float] = 0.62
_SWAP_META_SHRINK_FACTOR: Final[float] = 0.80

AdoptionTier = Literal["proven", "emerging", "experimental", "unknown"]
_SWAP_SYNERGY_PENALTY: Final[float] = 0.10
_FATAL_SMALL_SPELL_EXTRA_DECAY: Final[float] = 0.16
_FATAL_SMALL_SPELL_TARGET_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<!Spear )\b(?:Goblin Barrel|Goblins|Goblin Gang|Princess|Dart Goblin)\b"
)

_SUB_MIN_ELIXIR: Final[float] = 2.4
_SUB_MAX_ELIXIR: Final[float] = 4.6
_ALT_FORM_CREDIT: Final[float] = 0.75


class ScoringMode(StrEnum):
    """Named weight presets for scoring candidate decks."""

    BALANCED = "balanced"
    GENERAL = "general"
    HIGH_LADDER = "high_ladder"
    LADDER_PUSH = "ladder_push"
    LEVEL_CAPPED = "level_capped"


class WeightPreset(BaseModel):
    """Normalized pillar weights summing to 1.0."""

    model_config = ConfigDict(frozen=True)

    meta: float = Field(ge=0.0, le=1.0)
    level: float = Field(ge=0.0, le=1.0)
    evo_tower: float = Field(ge=0.0, le=1.0)
    affinity: float = Field(ge=0.0, le=1.0)
    synergy: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_sum(self) -> WeightPreset:
        total = self.meta + self.level + self.evo_tower + self.affinity + self.synergy
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(f"WeightPreset weights must sum to 1.0, got {total:.6f}")
        return self


WEIGHT_PRESETS: Final[dict[ScoringMode, WeightPreset]] = {
    ScoringMode.BALANCED: WeightPreset(
        meta=0.30,
        level=0.30,
        evo_tower=0.15,
        affinity=0.15,
        synergy=0.10,
    ),
    ScoringMode.GENERAL: WeightPreset(
        meta=0.35,
        level=0.35,
        evo_tower=0.20,
        affinity=0.00,
        synergy=0.10,
    ),
    ScoringMode.HIGH_LADDER: WeightPreset(
        meta=0.40,
        level=0.20,
        evo_tower=0.20,
        affinity=0.00,
        synergy=0.20,
    ),
    ScoringMode.LADDER_PUSH: WeightPreset(
        meta=0.25,
        level=0.40,
        evo_tower=0.15,
        affinity=0.10,
        synergy=0.10,
    ),
    ScoringMode.LEVEL_CAPPED: WeightPreset(
        meta=0.45,
        level=0.00,
        evo_tower=0.25,
        affinity=0.00,
        synergy=0.30,
    ),
}

# Balanced Clan War / Duel preset so Decks 3 and 4 stay competitive on both levels and meta.
WAR_BALANCED_PRESET: Final[WeightPreset] = WeightPreset(
    meta=0.25,
    level=0.40,
    evo_tower=0.15,
    affinity=0.00,
    synergy=0.20,
)

# Max-level-first Clan War / Duel preset prioritizing the player's highest-level cards.
WAR_LEVEL_SAFE_PRESET: Final[WeightPreset] = WeightPreset(
    meta=0.12,
    level=0.60,
    evo_tower=0.13,
    affinity=0.00,
    synergy=0.15,
)


class MetaDeck(BaseModel):
    """Candidate meta deck (or controlled role-equivalent substitution variant)."""

    model_config = ConfigDict(frozen=True)

    deck_id: str
    name: str
    card_ids: tuple[int, ...]
    tower_troop_id: int = DEFAULT_TOWER_TROOP_ID
    wins: int = Field(ge=0)
    matches: int = Field(ge=0)
    archetype: DeckArchetype | None = None
    is_substituted: bool = False
    is_synthesized: bool = False
    substitutions_count: int = Field(default=0, ge=0)
    required_evo_card_ids: tuple[int, ...] = ()
    required_hero_card_ids: tuple[int, ...] = ()
    unique_players: int | None = Field(default=None, ge=0)
    top_player_share: float | None = Field(default=None, ge=0.0, le=1.0)
    war_matches: int | None = Field(default=None, ge=0)
    mode_breakdown: dict[str, int] = Field(default_factory=dict)
    adoption_tier: AdoptionTier | None = None

    @property
    def resolved_archetype(self) -> DeckArchetype:
        """Return explicit archetype or classify dynamically from ``card_ids``."""
        if self.archetype is not None:
            return self.archetype
        return classify_deck_archetype(self.card_ids)

    @property
    def resolved_adoption_tier(self) -> AdoptionTier:
        """Return explicit adoption tier or classify from provenance metrics."""
        if self.adoption_tier is not None:
            return self.adoption_tier
        return classify_adoption_tier(
            matches=self.matches,
            unique_players=self.unique_players,
            top_player_share=self.top_player_share,
        )


def classify_adoption_tier(
    *,
    matches: int,
    unique_players: int | None,
    top_player_share: float | None,
) -> AdoptionTier:
    """Classify a deck core into ``proven``, ``emerging``, ``experimental``, or ``unknown``."""
    if unique_players is None or top_player_share is None:
        return "unknown"
    if (
        unique_players <= EXPERIMENTAL_MAX_UNIQUE_PLAYERS
        or top_player_share >= EXPERIMENTAL_MIN_TOP_PLAYER_SHARE
        or (unique_players <= 3 and matches < PROVEN_MIN_MATCHES)
    ):
        return "experimental"
    if (
        unique_players >= PROVEN_MIN_UNIQUE_PLAYERS
        and top_player_share <= PROVEN_MAX_TOP_PLAYER_SHARE
        and matches >= PROVEN_MIN_MATCHES
    ):
        return "proven"
    return "emerging"


def _optional_nonneg_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return max(0, parsed)


def _optional_unit_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return max(0.0, min(1.0, parsed))


def _parse_mode_breakdown(value: Any) -> dict[str, int]:
    if value is None:
        return {}
    if isinstance(value, float) and math.isnan(value):
        return {}
    raw: Any = value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return {}
        try:
            raw = json.loads(stripped)
        except json.JSONDecodeError:
            return {}
    if not isinstance(raw, Mapping):
        return {}
    parsed: dict[str, int] = {}
    for key, count in raw.items():
        clean_count = _optional_nonneg_int(count)
        if clean_count is not None:
            parsed[str(key)] = clean_count
    return parsed


def _parse_adoption_tier(value: Any) -> AdoptionTier | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip().lower()
    if text == "proven":
        return "proven"
    if text == "emerging":
        return "emerging"
    if text == "experimental":
        return "experimental"
    if text == "unknown":
        return "unknown"
    return None


def meta_deck_from_record(
    row: Mapping[str, Any],
    *,
    name_fn: Callable[[Sequence[int], str, str], str] | None = None,
) -> MetaDeck:
    """Build a ``MetaDeck`` from a Parquet row dict with backwards-compatible defaults."""
    deck_id = str(row["deck_id"])
    archetype = str(row.get("archetype") or "hybrid")
    card_ids = tuple(int(c) for c in row["card_ids"])
    raw_name = row.get("name")
    if raw_name is not None and not (isinstance(raw_name, float) and math.isnan(raw_name)):
        name = str(raw_name)
    elif name_fn is not None:
        name = name_fn(card_ids, archetype, deck_id)
    else:
        name = f"{archetype.replace('_', ' ').title()} ({deck_id[-6:]})"

    matches = int(row["matches"])
    unique_players = _optional_nonneg_int(row.get("unique_players"))
    top_player_share = _optional_unit_float(row.get("top_player_share"))
    war_matches = _optional_nonneg_int(row.get("war_matches"))
    mode_breakdown = _parse_mode_breakdown(row.get("mode_breakdown"))
    raw_tier = _parse_adoption_tier(row.get("adoption_tier"))
    adoption_tier = (
        raw_tier
        if raw_tier is not None
        else (
            classify_adoption_tier(
                matches=matches,
                unique_players=unique_players,
                top_player_share=top_player_share,
            )
            if (unique_players is not None or top_player_share is not None)
            else None
        )
    )
    return MetaDeck(
        deck_id=deck_id,
        name=name,
        card_ids=card_ids,
        tower_troop_id=int(row["tower_troop_id"]),
        wins=int(row["wins"]),
        matches=matches,
        archetype=None,
        required_evo_card_ids=tuple(int(c) for c in row.get("required_evo_card_ids", ())),
        required_hero_card_ids=tuple(int(c) for c in row.get("required_hero_card_ids", ())),
        unique_players=unique_players,
        top_player_share=top_player_share,
        war_matches=war_matches,
        mode_breakdown=mode_breakdown,
        adoption_tier=adoption_tier,
    )


class SynergyScorer(Protocol):
    """Pluggable synergy scoring interface (Phase 3 ML Synergy Net drop-in)."""

    def score(self, deck: MetaDeck) -> float:
        """Return synergy score in ``[0.0, 1.0]`` for ``deck``."""


@runtime_checkable
class _BatchSynergyScorer(Protocol):
    def score_batch(self, decks: Sequence[MetaDeck]) -> list[float]:
        """Return vectorized synergy scores in ``[0.0, 1.0]`` for ``decks``."""


class DefaultSynergyScorer:
    """Rule-based synergy baseline returning ``1.0`` (swap penalty applied in ``evaluate_deck``)."""

    def __init__(self, penalty_per_swap: float = 0.0) -> None:
        if not (0.0 <= penalty_per_swap <= 1.0):
            raise ValueError(f"penalty_per_swap must be in [0, 1], got {penalty_per_swap}")
        self._penalty_per_swap = penalty_per_swap

    def score(self, deck: MetaDeck) -> float:
        """Return ``1.0`` by default; optional ``penalty_per_swap`` supports legacy callers."""
        if self._penalty_per_swap == 0.0 or (
            not deck.is_substituted and deck.substitutions_count == 0
        ):
            return 1.0
        swaps = max(1, deck.substitutions_count)
        return max(0.0, 1.0 - self._penalty_per_swap * swaps)


class FeasibilityResult(BaseModel):
    """Outcome of hard feasibility gating for a candidate deck."""

    model_config = ConfigDict(frozen=True)

    feasible: bool
    reasons: tuple[str, ...] = ()


class DeckScoreBreakdown(BaseModel):
    """Full 5-pillar explanation of a single deck's score for a player."""

    model_config = ConfigDict(frozen=True)

    deck_id: str
    name: str
    archetype: DeckArchetype
    card_ids: tuple[int, ...]
    tower_troop_id: int
    avg_elixir: float
    meta_score: float = Field(ge=0.0, le=1.0)
    level_score: float = Field(ge=0.0, le=1.0)
    evo_tower_score: float = Field(ge=0.0, le=1.0)
    affinity_score: float = Field(ge=0.0, le=1.0)
    synergy_score: float = Field(ge=0.0, le=1.0)
    total_score: float = Field(ge=0.0, le=100.0)
    smoothed_win_rate: float = Field(ge=0.0, le=1.0)
    weighted_deficit: float = Field(ge=0.0)
    level_deficits: dict[int, float] = Field(default_factory=dict)
    active_evolutions: tuple[int, ...] = ()
    active_heroes: tuple[int, ...] = ()
    missing_evolutions: tuple[int, ...] = ()
    missing_heroes: tuple[int, ...] = ()
    is_substituted: bool = False
    is_synthesized: bool = False
    source_label: str = "meta"
    matches: int = Field(default=0, ge=0)
    unique_players: int | None = Field(default=None, ge=0)
    top_player_share: float | None = Field(default=None, ge=0.0, le=1.0)
    war_matches: int | None = Field(default=None, ge=0)
    adoption_tier: AdoptionTier | None = None
    breakpoint_report: BreakpointReport | None = None
    synergy_report: SynergyReport | None = None


class DeckSetScore(BaseModel):
    """Aggregate score breakdown for a 4-deck set ``Q_set(D | P)``."""

    model_config = ConfigDict(frozen=True)

    mean_score: float = Field(ge=0.0, le=100.0)
    min_score: float = Field(ge=0.0, le=100.0)
    archetype_diversity: float = Field(ge=0.0, le=1.0)
    total_score: float = Field(ge=0.0, le=100.0)


def empirical_bayes_win_rate(
    wins: int,
    matches: int,
    *,
    prior_matches: float = DEFAULT_EMPIRICAL_BAYES_PRIOR_MATCHES,
    prior_winrate: float = DEFAULT_EMPIRICAL_BAYES_PRIOR_WINRATE,
) -> float:
    """Compute Empirical Bayes smoothed win rate ``(W + m*p0) / (N + m)``."""
    return (wins + prior_matches * prior_winrate) / (matches + prior_matches)


def _rank_against_sorted_ref(
    value: float,
    sorted_ref: Sequence[float],
    *,
    is_member: bool,
) -> float:
    n_ref = len(sorted_ref)
    if n_ref <= 1:
        return 0.5
    tol = 1e-12
    below = bisect.bisect_left(sorted_ref, value - tol)
    above = bisect.bisect_right(sorted_ref, value + tol)
    equal = max(0, above - below)
    if is_member or equal > 0:
        return max(0.0, min(1.0, (below + 0.5 * max(0, equal - 1)) / float(n_ref - 1)))
    return max(0.0, min(1.0, (below + 0.5 * equal) / float(n_ref)))


def _effective_meta_matches(deck: MetaDeck) -> float:
    """Discount sample count by single-player concentration to stop one-trick inflation."""
    if deck.matches <= 0:
        return 0.0
    if deck.unique_players is not None and deck.unique_players <= 1:
        return min(float(deck.matches), 1.0)
    if deck.top_player_share is not None:
        return float(deck.matches) * max(0.05, 1.0 - float(deck.top_player_share))
    return float(deck.matches)


def _provenance_shrunk_win_rate(deck: MetaDeck) -> float:
    if deck.matches <= 0:
        return DEFAULT_EMPIRICAL_BAYES_PRIOR_WINRATE
    eff_n = _effective_meta_matches(deck)
    raw_wr = deck.wins / deck.matches
    prior_wins = PROVENANCE_BAYES_PRIOR_MATCHES * DEFAULT_EMPIRICAL_BAYES_PRIOR_WINRATE
    return (eff_n * raw_wr + prior_wins) / (eff_n + PROVENANCE_BAYES_PRIOR_MATCHES)


def compute_corpus_percentiles(decks: Sequence[MetaDeck]) -> dict[str, float]:
    """Map each ``deck_id`` to a popularity- and breadth-stabilized meta score.

    When provenance metrics (``unique_players`` / ``top_player_share``) are present:
    - Anchors reference distributions strictly to non-experimental real decks.
    - Discounts single-player concentration via effective sample size and applies
      stronger Empirical Bayes shrinkage (``m = 300``).
    - Blends rank percentiles with an absolute shrunk win-rate term and player-breadth
      score to prevent tail-of-corpus rank-percentile flattening.
    - Caps ``emerging`` and ``experimental`` tiers so low-adoption brews cannot
      masquerade as proven top meta decks.

    When provenance columns are absent (legacy corpora), preserves the exact
    ``0.65 * pct_rank(eb_win_rate_m150) + 0.35 * pct_rank(log1p(matches))`` formula.
    """
    if not decks:
        return {}
    if len(decks) == 1:
        return {decks[0].deck_id: 0.5}

    base_decks = [
        d
        for d in decks
        if not d.is_substituted and not d.is_synthesized and d.substitutions_count == 0
    ]
    real_pool = base_decks if len(base_decks) >= 2 else list(decks)
    has_provenance = any(d.unique_players is not None for d in real_pool)

    if not has_provenance:
        ref_ids = {d.deck_id for d in real_pool}
        sorted_ref_rates = sorted(
            empirical_bayes_win_rate(d.wins, d.matches) for d in real_pool
        )
        sorted_ref_log_matches = sorted(math.log1p(d.matches) for d in real_pool)

        percentiles: dict[str, float] = {}
        for deck in decks:
            rate = empirical_bayes_win_rate(deck.wins, deck.matches)
            log_m = math.log1p(deck.matches)
            is_member = deck.deck_id in ref_ids
            rate_pct = _rank_against_sorted_ref(rate, sorted_ref_rates, is_member=is_member)
            pop_pct = _rank_against_sorted_ref(log_m, sorted_ref_log_matches, is_member=is_member)
            percentiles[deck.deck_id] = 0.65 * rate_pct + 0.35 * pop_pct
        return percentiles

    # Provenance-aware ranking: anchor reference strictly to non-experimental real decks.
    non_exp_ref = [d for d in real_pool if d.resolved_adoption_tier != "experimental"]
    ref_decks = non_exp_ref if len(non_exp_ref) >= 2 else real_pool
    ref_ids = {d.deck_id for d in ref_decks}

    sorted_ref_rates = sorted(_provenance_shrunk_win_rate(d) for d in ref_decks)
    sorted_ref_logs = sorted(math.log1p(_effective_meta_matches(d)) for d in ref_decks)

    log_player_scale = math.log1p(40.0)
    scores: dict[str, float] = {}
    for deck in decks:
        shrunk_wr = _provenance_shrunk_win_rate(deck)
        eff_n = _effective_meta_matches(deck)
        is_member = deck.deck_id in ref_ids
        rate_pct = _rank_against_sorted_ref(shrunk_wr, sorted_ref_rates, is_member=is_member)
        # Absolute shrunk WR signal prevents tail-of-corpus rank stretching on tiny diffs.
        rate_abs = max(0.0, min(1.0, 0.50 + (shrunk_wr - 0.50) * 10.0))
        pop_pct = _rank_against_sorted_ref(math.log1p(eff_n), sorted_ref_logs, is_member=is_member)
        if deck.unique_players is not None:
            top_share = deck.top_player_share if deck.top_player_share is not None else 0.5
            breadth = min(1.0, math.log1p(deck.unique_players) / log_player_scale) * (
                1.0 - 0.5 * top_share
            )
        else:
            breadth = 0.5 * pop_pct

        base_m = 0.30 * rate_pct + 0.20 * rate_abs + 0.25 * pop_pct + 0.25 * breadth
        tier = deck.resolved_adoption_tier
        if tier == "proven":
            final_m = base_m
        elif tier == "emerging":
            final_m = min(0.78, base_m * 0.92)
        elif tier == "experimental":
            final_m = min(0.45, base_m * 0.55)
        else:
            final_m = min(0.65, base_m * 0.85)
        scores[deck.deck_id] = max(0.0, min(1.0, final_m))
    return scores


def _card_map(profile: PlayerProfile) -> dict[int, PlayerCard]:
    return {card.id: card for card in profile.cards}


def _support_map(profile: PlayerProfile) -> dict[int, TowerTroop]:
    return {troop.id: troop for troop in profile.support_cards}


def _elixir_lookup(
    profile: PlayerProfile,
    elixir_overrides: Mapping[int, int] | None,
) -> dict[int, int]:
    merged = {
        card.id: card.elixir_cost
        for card in profile.cards
        if card.elixir_cost is not None
    }
    if elixir_overrides is not None:
        merged.update(elixir_overrides)
    return merged


def get_form_slot_limits(trophies: int | None) -> tuple[int, int, int]:
    """Return 2026 Clash Royale ``(max_evos, max_heroes_champs, max_total)`` slot limits."""
    if trophies is None or trophies >= 3000:
        return (2, 2, 3)  # Arena 10+: 1 Evo + 1 Hero/Champion + 1 Wild slot
    if trophies >= 1300:
        return (1, 1, 2)  # Arena 5-9: 1 Evo + 1 Hero/Champion slot
    if trophies >= 600:
        return (1, 0, 1)  # Arena 3-4: 1 Evo slot
    return (0, 0, 0)  # Arena 1-2: no special form slots


def _cap_active_forms(
    active_evos_raw: Sequence[int],
    active_heroes_raw: Sequence[int],
    champion_ids: set[int],
    limits: tuple[int, int, int],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Prioritize and cap active Evo/Hero forms to legal 2026 slot limits.

    2026 slot semantics (Arena 10+: 1 Evo + 1 Hero/Champ + 1 Wild = 3 total):
    - Each base Champion occupies 1 Hero/Champion slot (``rem_hc`` and ``rem_total``).
    - A Champion Evolution (e.g., Evolved Archer Queen) additionally consumes 1 Evo slot
      (``rem_evo`` and ``rem_total``), so one Evolved Champion occupies its 2 true slots
      (Evo + Hero/Champ) without consuming an extra slot for duplicate entries.
    - Non-Champion Evolutions consume 1 Evo slot; Heroes consume 1 Hero/Champion slot.
    """
    max_evos, max_hc, max_total = limits
    rem_evo = max_evos
    rem_hc = max_hc
    rem_total = max_total

    # Base Champions occupy Hero/Champion slots first.
    champ_count = len(champion_ids)
    rem_hc = max(0, rem_hc - champ_count)
    rem_total = max(0, rem_total - champ_count)

    kept_evos: list[int] = []
    kept_heroes: list[int] = []
    placed_evos: set[int] = set()
    placed_heroes: set[int] = set()

    # Champion Evolutions consume an Evo slot (Champion already reserved its Hero/Champ slot).
    for cid in active_evos_raw:
        if cid in champion_ids and cid not in placed_evos and rem_evo >= 1 and rem_total >= 1:
            kept_evos.append(cid)
            placed_evos.add(cid)
            rem_evo -= 1
            rem_total -= 1

    # Remaining non-Champion Evolutions consume 1 Evo slot.
    for cid in active_evos_raw:
        if cid not in placed_evos and rem_evo >= 1 and rem_total >= 1:
            kept_evos.append(cid)
            placed_evos.add(cid)
            rem_evo -= 1
            rem_total -= 1

    # Active Heroes consume 1 Hero/Champion slot (deduplicated; skip base Champions).
    for cid in active_heroes_raw:
        if cid in champion_ids or cid in placed_heroes:
            continue
        if rem_hc >= 1 and rem_total >= 1:
            kept_heroes.append(cid)
            placed_heroes.add(cid)
            rem_hc -= 1
            rem_total -= 1

    return tuple(kept_evos), tuple(kept_heroes)


def _allocate_deck_forms(
    card_ids: Sequence[int],
    exact_evos: tuple[int, ...],
    exact_heroes: tuple[int, ...],
    champion_ids: set[int],
    cards_by_id: Mapping[int, PlayerCard],
    limits: tuple[int, int, int],
) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Fill remaining open Arena form slots with alternative owned Evos/Heroes in ``card_ids``.

    Prefers Evolutions first, then Heroes, sorted by higher normalized card level
    (deterministic tie-break by ascending card ID). Returns
    ``(active_evos, active_heroes, alt_count)``.
    """
    max_evos, max_hc, max_total = limits
    champ_count = len(champion_ids)
    rem_evo = max(0, max_evos - len(exact_evos))
    rem_hc = max(0, max_hc - champ_count - len(exact_heroes))
    rem_total = max(0, max_total - champ_count - len(exact_evos) - len(exact_heroes))

    slotted: set[int] = set(exact_evos) | set(exact_heroes)
    alt_evos: list[int] = []
    alt_heroes: list[int] = []

    if rem_evo > 0 and rem_total > 0:
        evo_candidates = sorted(
            (
                cid
                for cid in dict.fromkeys(card_ids)
                if cid not in slotted and cards_by_id[cid].has_evolution
            ),
            key=lambda cid: (-(cards_by_id[cid].normalized_level or 0), cid),
        )
        for cid in evo_candidates:
            if rem_evo <= 0 or rem_total <= 0:
                break
            alt_evos.append(cid)
            slotted.add(cid)
            rem_evo -= 1
            rem_total -= 1

    if rem_hc > 0 and rem_total > 0:
        hero_candidates = sorted(
            (
                cid
                for cid in dict.fromkeys(card_ids)
                if cid not in slotted and cid not in champion_ids and cards_by_id[cid].has_hero
            ),
            key=lambda cid: (-(cards_by_id[cid].normalized_level or 0), cid),
        )
        for cid in hero_candidates:
            if rem_hc <= 0 or rem_total <= 0:
                break
            alt_heroes.append(cid)
            slotted.add(cid)
            rem_hc -= 1
            rem_total -= 1

    return (*exact_evos, *alt_evos), (*exact_heroes, *alt_heroes), len(alt_evos) + len(alt_heroes)


def check_deck_feasibility(
    deck: MetaDeck,
    profile: PlayerProfile,
    *,
    elixir_overrides: Mapping[int, int] | None = None,
) -> FeasibilityResult:
    """Apply fail-closed hard feasibility gates before scoring ``deck``."""
    reasons: list[str] = []
    cards_by_id = _card_map(profile)
    supports_by_id = _support_map(profile)

    if len(deck.card_ids) != 8:
        reasons.append(f"Expected 8 cards, got {len(deck.card_ids)}")
    elif len(set(deck.card_ids)) != 8:
        reasons.append("Deck contains duplicate card IDs")

    usable_tower_troops = [
        troop for troop in supports_by_id.values() if troop.normalized_level is not None
    ]
    if not supports_by_id:
        reasons.append("No tower troop is unlocked")
    elif not usable_tower_troops:
        reasons.append("No unlocked tower troop has rarity for level normalization")

    champion_count = 0
    for card_id in deck.card_ids:
        owned = cards_by_id.get(card_id)
        if owned is None:
            reasons.append(f"Card {card_id} is not unlocked")
            continue
        if owned.normalized_level is None:
            reasons.append(f"Card {card_id} is missing rarity for level normalization")
        meta = get_card_metadata(card_id)
        if meta.is_champion or owned.rarity is CardRarity.CHAMPION:
            champion_count += 1

    _, max_hc, _ = get_form_slot_limits(profile.trophies)
    if champion_count > max_hc:
        reasons.append(
            f"Deck contains {champion_count} Champions "
            f"(max {max_hc} allowed for {profile.trophies} trophies)"
        )

    if deck.is_substituted or deck.is_synthesized or deck.substitutions_count > 0:
        metas = [get_card_metadata(cid) for cid in deck.card_ids]
        win_cons = sum(1 for m in metas if m.is_win_condition)
        spells = sum(1 for m in metas if m.is_spell)
        air_defenses = sum(1 for m in metas if m.is_air_defense)
        avg_elixir = deck_average_elixir(
            deck.card_ids,
            elixir_overrides=_elixir_lookup(profile, elixir_overrides),
        )
        if win_cons < 1:
            reasons.append("Substituted deck must contain at least 1 win condition")
        if spells < 1:
            reasons.append("Substituted deck must contain at least 1 spell")
        if air_defenses < 2:
            reasons.append(
                f"Substituted deck must contain at least 2 air defenses, got {air_defenses}"
            )
        if not (_SUB_MIN_ELIXIR <= avg_elixir <= _SUB_MAX_ELIXIR):
            reasons.append(
                f"Substituted deck average elixir {avg_elixir:.2f} outside "
                f"[{_SUB_MIN_ELIXIR}, {_SUB_MAX_ELIXIR}]"
            )

    return FeasibilityResult(feasible=not reasons, reasons=tuple(reasons))


def _compute_archetype_similarity(
    archetype: DeckArchetype,
    affinity: Mapping[DeckArchetype, float],
) -> float:
    values = [max(0.0, affinity.get(arch, 0.0)) for arch in DeckArchetype]
    norm = math.sqrt(sum(v * v for v in values))
    if norm <= 0.0:
        return 0.0
    return max(0.0, affinity.get(archetype, 0.0)) / norm


def _resolve_weights(mode: ScoringMode | WeightPreset) -> WeightPreset:
    if isinstance(mode, WeightPreset):
        return mode
    return WEIGHT_PRESETS[mode]


def _apply_personalization_weights(
    base: WeightPreset,
    personalization_strength: float,
) -> tuple[WeightPreset, float, float]:
    """Shift weight into ``A`` smoothly and return ``(weights, skill_w, mastery_w)``.

    - ``0.0``: unchanged base weights (caller uses original affinity formula).
    - ``0.5``: shift ``+0.15`` into ``A``; ``A = 0.65 * skill_transfer + 0.35 * mastery``.
    - ``1.0``: shift ``+0.25`` into ``A``; ``A = 0.40 * skill_transfer + 0.60 * mastery``.
    """
    strength = max(0.0, min(1.0, personalization_strength))
    if strength <= 0.0:
        return base, 0.0, 0.0

    if strength <= 0.5:
        t = strength / 0.5
        delta_a = 0.15 * t
        skill_w = 0.65
        mastery_w = 0.35
    else:
        t = (strength - 0.5) / 0.5
        delta_a = 0.15 + 0.10 * t
        skill_w = 0.65 - 0.25 * t
        mastery_w = 0.35 + 0.25 * t

    target_a = min(1.0, base.affinity + delta_a)
    base_rest = 1.0 - base.affinity
    scale = (1.0 - target_a) / base_rest if base_rest > 1e-9 else 0.0
    adjusted = WeightPreset(
        meta=base.meta * scale,
        level=base.level * scale,
        evo_tower=base.evo_tower * scale,
        affinity=target_a,
        synergy=base.synergy * scale,
    )
    return adjusted, skill_w, mastery_w


def evaluate_deck(
    deck: MetaDeck,
    profile: PlayerProfile,
    playstyle: PlayerPlaystyle,
    *,
    meta_percentile: float | None = None,
    mode: ScoringMode | WeightPreset = ScoringMode.BALANCED,
    synergy_scorer: SynergyScorer | None = None,
    level_decay_lambda: float = DEFAULT_LEVEL_DECAY_LAMBDA,
    elixir_overrides: Mapping[int, int] | None = None,
    personalization_strength: float = 0.0,
    min_card_level: int | None = None,
    _precomputed_synergy: float | None = None,
    _precomputed_synth_meta: float | None = None,
) -> DeckScoreBreakdown:
    """Evaluate a feasible deck across all 5 scoring pillars."""
    if min_card_level is not None and not (1 <= min_card_level <= 16):
        raise ValueError(f"min_card_level must be in [1, 16], got {min_card_level}")

    feasibility = check_deck_feasibility(deck, profile, elixir_overrides=elixir_overrides)
    if not feasibility.feasible:
        joined = "; ".join(feasibility.reasons)
        raise ValueError(f"Deck {deck.deck_id!r} failed feasibility gates: {joined}")

    if not (0.0 <= personalization_strength <= 1.0):
        raise ValueError(
            f"personalization_strength must be in [0, 1], got {personalization_strength}"
        )

    base_weights = _resolve_weights(mode)
    weights, skill_w, mastery_w = _apply_personalization_weights(
        base_weights,
        personalization_strength,
    )
    scorer: SynergyScorer = synergy_scorer if synergy_scorer is not None else DefaultSynergyScorer()
    cards_by_id = _card_map(profile)
    supports_by_id = _support_map(profile)
    merged_elixir = _elixir_lookup(profile, elixir_overrides)

    archetype = deck.resolved_archetype
    avg_elixir = deck_average_elixir(deck.card_ids, elixir_overrides=merged_elixir)

    # M(d): Empirical Bayes smoothed win rate normalized via popularity-stabilized percentile.
    # Synthesized decks use fair ML matchup strength (when available) instead of shrinking a
    # parent deck's win rate blindly.
    num_swaps = (
        deck.substitutions_count
        if deck.substitutions_count > 0
        else (1 if deck.is_substituted else 0)
    )
    smoothed_wr = (
        _provenance_shrunk_win_rate(deck)
        if (deck.unique_players is not None or deck.top_player_share is not None)
        else empirical_bayes_win_rate(deck.wins, deck.matches)
    )
    if deck.is_synthesized:
        if _precomputed_synth_meta is not None:
            meta_score = max(0.0, min(1.0, _precomputed_synth_meta))
        elif meta_percentile is not None:
            meta_score = max(0.0, min(1.0, meta_percentile))
        else:
            meta_score = 0.50
    else:
        meta_score = (
            max(0.0, min(1.0, meta_percentile))
            if meta_percentile is not None
            else smoothed_wr
        )
        if num_swaps > 0:
            meta_score = 0.50 + (meta_score - 0.50) * (_SWAP_META_SHRINK_FACTOR**num_swaps)
            meta_score = max(0.0, min(1.0, meta_score))

    # L(d, P): Role-weighted convex level deficit decay + fatal breakpoint decay.
    total_sensitivity = 0.0
    weighted_deficit_sum = 0.0
    level_deficits: dict[int, float] = {}
    player_card_levels: dict[int, int] = {}
    for card_id in deck.card_ids:
        owned = cards_by_id[card_id]
        norm_level = owned.normalized_level
        if norm_level is None:
            raise ValueError(f"Card {card_id} missing normalized level")
        effective_level = (
            max(norm_level, min_card_level) if min_card_level is not None else norm_level
        )
        player_card_levels[card_id] = effective_level
        sensitivity = get_card_metadata(card_id).level_sensitivity
        delta = max(0.0, playstyle.target_level - float(effective_level))
        if delta > 0.0:
            level_deficits[card_id] = round(delta, 4)
        total_sensitivity += sensitivity
        weighted_deficit_sum += sensitivity * (delta**1.5)

    # Select the player's best legal owned Tower Troop using readiness * synergy + meta bonus.
    best_tt_id = deck.tower_troop_id
    best_tt_level = 0
    best_tt_fit = -1.0
    best_tt_key: tuple[float, int, int, int] = (-1.0, -1, -1, 0)
    for tt_id, tt_obj in supports_by_id.items():
        tt_norm = tt_obj.normalized_level
        if tt_norm is None:
            continue
        effective_tt = (
            max(tt_norm, min_card_level) if min_card_level is not None else tt_norm
        )
        if weights.level == 0.0:
            tt_readiness = 1.0
        else:
            tt_delta = max(0.0, playstyle.target_level - float(effective_tt))
            tt_readiness = math.exp(-level_decay_lambda * (tt_delta**1.5))
        tt_synergy = compute_tower_troop_synergy(
            tt_id,
            deck.card_ids,
            archetype,
            elixir_overrides=merged_elixir,
        )
        meta_bonus = 0.02 if tt_id == deck.tower_troop_id else 0.0
        tt_fit = min(1.0, tt_readiness * tt_synergy + meta_bonus)
        candidate_key = (tt_fit, 1 if tt_id == deck.tower_troop_id else 0, effective_tt, -tt_id)
        if candidate_key > best_tt_key:
            best_tt_key = candidate_key
            best_tt_fit = tt_fit
            best_tt_id = tt_id
            best_tt_level = effective_tt

    if best_tt_fit < 0.0:
        raise ValueError(f"Deck {deck.deck_id!r} has no unlocked Tower Troop with normalized level")

    weighted_deficit = weighted_deficit_sum / total_sensitivity if total_sensitivity > 0.0 else 0.0
    level_score = math.exp(-level_decay_lambda * weighted_deficit)
    if weights.level == 0.0:
        breakpoint_report = BreakpointReport()
    else:
        breakpoint_report = analyze_deck_breakpoints(
            (*deck.card_ids, best_tt_id),
            {**player_card_levels, best_tt_id: best_tt_level},
            playstyle.target_level,
        )
        if weights.level > 0.0 and breakpoint_report.total_penalty > 0.0:
            level_score *= math.exp(-BREAKPOINT_DECAY_RATE * breakpoint_report.total_penalty)
            # Small spells missing key bait/swarm kills (e.g. Barb Barrel Lv15 vs Goblin Barrel
            # Lv16) lose entire matchups, so apply an extra fatal-spell decay.
            has_fatal_small_spell_miss = any(
                alert.severity == "critical"
                and CardRole.SMALL_SPELL in get_card_metadata(alert.card_id).roles
                and _FATAL_SMALL_SPELL_TARGET_RE.search(alert.summary) is not None
                for alert in breakpoint_report.alerts
            )
            if has_fatal_small_spell_miss:
                level_score *= math.exp(-_FATAL_SMALL_SPELL_EXTRA_DECAY)

    # Steep win-condition floor penalty so an unplayable -3+ WC isn't masked by maxed support.
    # Also penalize even a single severely under-leveled (-3+) non-WC card (e.g. Ghost Lv13).
    if weights.level > 0.0:
        worst_wincon_deficit = max(
            (
                max(0.0, playstyle.target_level - float(player_card_levels[cid]))
                for cid in deck.card_ids
                if CardRole.WIN_CONDITION in get_card_metadata(cid).roles
            ),
            default=0.0,
        )
        if worst_wincon_deficit >= 3.0:
            level_score *= math.exp(-0.28 * ((worst_wincon_deficit - 2.0) ** 1.5))

        severe_support_excess = sum(
            (max(0.0, playstyle.target_level - float(player_card_levels[cid]) - 2.0)) ** 1.5
            for cid in deck.card_ids
            if CardRole.WIN_CONDITION not in get_card_metadata(cid).roles
            and (playstyle.target_level - float(player_card_levels[cid])) >= 3.0
        )
        if severe_support_excess > 0.0:
            level_score *= math.exp(-0.18 * severe_support_excess)

    # E(d, P): 0.70 * evo/hero match ratio + 0.30 * tower troop level readiness.
    deck_card_set = set(deck.card_ids)
    champ_ids = {
        cid
        for cid in deck.card_ids
        if get_card_metadata(cid).is_champion or cards_by_id[cid].rarity is CardRarity.CHAMPION
    }
    req_evos = tuple(
        dict.fromkeys(cid for cid in deck.required_evo_card_ids if cid in deck_card_set)
    )
    req_heroes = tuple(
        dict.fromkeys(
            cid
            for cid in deck.required_hero_card_ids
            if cid in deck_card_set and cid not in champ_ids
        )
    )

    raw_active_evos = tuple(cid for cid in req_evos if cards_by_id[cid].has_evolution)
    raw_active_heroes = tuple(cid for cid in req_heroes if cards_by_id[cid].has_hero)
    slot_limits = get_form_slot_limits(profile.trophies)
    # Step A: Exact required meta Evolutions & Heroes (1.0 credit each).
    exact_evos, exact_heroes = _cap_active_forms(
        raw_active_evos,
        raw_active_heroes,
        champ_ids,
        slot_limits,
    )
    # Step B: Fill remaining open form slots with alternative owned forms in deck (0.75 credit).
    active_evos, active_heroes, alt_form_count = _allocate_deck_forms(
        deck.card_ids,
        exact_evos,
        exact_heroes,
        champ_ids,
        cards_by_id,
        slot_limits,
    )
    missing_evos = tuple(cid for cid in req_evos if cid not in exact_evos)
    missing_heroes = tuple(cid for cid in req_heroes if cid not in exact_heroes)

    max_evos, max_hc, max_total = slot_limits
    available_hc_slots = max(0, max_hc - len(champ_ids))
    available_total_slots = max(0, max_total - len(champ_ids))
    capped_req_evos = min(len(req_evos), max_evos)
    capped_req_heroes = min(len(req_heroes), available_hc_slots)
    total_required_forms = min(capped_req_evos + capped_req_heroes, available_total_slots)
    if total_required_forms == 0:
        meta_form_match = 1.0
    else:
        exact_form_count = len(exact_evos) + len(exact_heroes)
        meta_form_match = max(
            0.0,
            min(
                1.0,
                (1.0 * exact_form_count + _ALT_FORM_CREDIT * alt_form_count)
                / total_required_forms,
            ),
        )

    # True Arena slot utilization (stops fake 1.0 when Evo or Hero/Champion slots sit empty).
    active_evo_count = len(active_evos)
    active_hc_count = len(active_heroes) + len(champ_ids)
    occupied_slots = min(max_total, active_evo_count + active_hc_count)
    if max_total <= 0:
        evo_match_ratio = 1.0
    else:
        slot_fill_ratio = occupied_slots / max_total
        player_has_any_evo = any(c.has_evolution for c in profile.cards)
        player_has_any_hc = any(
            c.has_hero
            or get_card_metadata(c.id).is_champion
            or c.rarity is CardRarity.CHAMPION
            for c in profile.cards
        )
        balance_penalty = 0.0
        if max_evos >= 1 and active_evo_count == 0 and player_has_any_evo:
            balance_penalty += 0.08
        if max_hc >= 1 and active_hc_count == 0 and player_has_any_hc:
            balance_penalty += 0.06
        effective_slot_fill = max(0.0, min(1.0, slot_fill_ratio - balance_penalty))
        if deck.is_synthesized:
            evo_match_ratio = effective_slot_fill
        else:
            evo_match_ratio = 0.55 * meta_form_match + 0.45 * effective_slot_fill

    evo_tower_score = 0.70 * evo_match_ratio + 0.30 * best_tt_fit

    # A(d, P): Classic battlelog affinity when personalization_strength == 0.0,
    # or zero-propensity skill transfer + debiased mastery when opted in.
    if personalization_strength <= 0.0:
        archetype_sim = _compute_archetype_similarity(archetype, playstyle.archetype_affinity)
        sigma = max(playstyle.std_elixir, MIN_STD_ELIXIR)
        elixir_fit = math.exp(-0.5 * (((avg_elixir - playstyle.mean_elixir) / sigma) ** 2))
        comfort_overlap = len(deck_card_set & playstyle.comfort_card_ids) / 8.0
        affinity_score = 0.50 * archetype_sim + 0.30 * elixir_fit + 0.20 * comfort_overlap
    else:
        skill_score = compute_skill_transfer(deck.card_ids, playstyle)
        mastery_score = compute_debiased_mastery(deck.card_ids, playstyle)
        affinity_score = skill_w * skill_score + mastery_w * mastery_score

    # S(d): Blend domain synergy graph with pluggable scorer while preserving zero-gate.
    synergy_report = analyze_deck_synergy(
        deck.card_ids,
        archetype,
        is_substituted=deck.is_substituted or deck.substitutions_count > 0,
        elixir_overrides=merged_elixir,
    )
    raw_synergy = max(
        0.0,
        min(
            1.0,
            _precomputed_synergy if _precomputed_synergy is not None else scorer.score(deck),
        ),
    )
    if isinstance(scorer, DefaultSynergyScorer):
        synergy_score = (
            synergy_report.domain_synergy_score
            if deck.is_synthesized
            else 0.50 * raw_synergy + 0.50 * synergy_report.domain_synergy_score
        )
    elif raw_synergy < 0.05:
        synergy_score = raw_synergy
    else:
        ml_w = 0.70 if deck.is_synthesized else 0.75
        dom_w = 1.0 - ml_w
        synergy_score = ml_w * raw_synergy + dom_w * synergy_report.domain_synergy_score
        # Surface severe structural defects directly so ML cannot mask broken/heavy decks.
        for msg in synergy_report.anti_synergies:
            if msg.startswith(("Deck lacks a win condition", "Deck has no spells")):
                synergy_score -= 0.20
            elif msg.startswith(
                (
                    "Deck lacks a tank killer, reset, or defensive building",
                    "Heavy deck lacks reset or defensive building",
                    "Heavy elixir curve",
                    "High starting-hand brick risk",
                )
            ):
                synergy_score -= 0.08
    if num_swaps > 0 and not deck.is_synthesized:
        synergy_score -= _SWAP_SYNERGY_PENALTY * num_swaps
    synergy_score = max(0.0, min(1.0, synergy_score))

    total_score = 100.0 * (
        weights.meta * meta_score
        + weights.level * level_score
        + weights.evo_tower * evo_tower_score
        + weights.affinity * affinity_score
        + weights.synergy * synergy_score
    )
    total_score = max(0.0, min(100.0, total_score))

    source_label = (
        "custom"
        if deck.is_synthesized
        else ("1-swap" if (deck.is_substituted or deck.substitutions_count > 0) else "meta")
    )
    return DeckScoreBreakdown(
        deck_id=deck.deck_id,
        name=deck.name,
        archetype=archetype,
        card_ids=deck.card_ids,
        tower_troop_id=best_tt_id,
        avg_elixir=round(avg_elixir, 2),
        meta_score=meta_score,
        level_score=level_score,
        evo_tower_score=evo_tower_score,
        affinity_score=affinity_score,
        synergy_score=synergy_score,
        total_score=total_score,
        smoothed_win_rate=smoothed_wr,
        weighted_deficit=weighted_deficit,
        level_deficits=level_deficits,
        active_evolutions=active_evos,
        active_heroes=active_heroes,
        missing_evolutions=missing_evos,
        missing_heroes=missing_heroes,
        is_substituted=deck.is_substituted,
        is_synthesized=deck.is_synthesized,
        source_label=source_label,
        matches=deck.matches,
        unique_players=deck.unique_players,
        top_player_share=deck.top_player_share,
        war_matches=deck.war_matches,
        adoption_tier=deck.resolved_adoption_tier if not deck.is_synthesized else None,
        breakpoint_report=breakpoint_report,
        synergy_report=synergy_report,
    )


def evaluate_corpus(
    decks: Sequence[MetaDeck],
    profile: PlayerProfile,
    playstyle: PlayerPlaystyle,
    *,
    mode: ScoringMode | WeightPreset = ScoringMode.BALANCED,
    synergy_scorer: SynergyScorer | None = None,
    level_decay_lambda: float = DEFAULT_LEVEL_DECAY_LAMBDA,
    elixir_overrides: Mapping[int, int] | None = None,
    personalization_strength: float = 0.0,
    min_card_level: int | None = None,
) -> tuple[list[DeckScoreBreakdown], dict[str, FeasibilityResult]]:
    """Gate and score all candidate decks in ``decks`` against corpus win-rate percentiles."""
    percentiles = compute_corpus_percentiles(decks)
    scored: list[DeckScoreBreakdown] = []
    rejected: dict[str, FeasibilityResult] = {}

    feasible_decks: list[MetaDeck] = []
    for deck in decks:
        result = check_deck_feasibility(deck, profile, elixir_overrides=elixir_overrides)
        if not result.feasible:
            rejected[deck.deck_id] = result
            continue
        feasible_decks.append(deck)

    batched_scores: list[float] | None = None
    if feasible_decks and isinstance(synergy_scorer, _BatchSynergyScorer):
        batched_scores = synergy_scorer.score_batch(feasible_decks)

    # Fair Model A-based meta percentile for synthesized decks (no blind parent-WR shrink).
    synth_meta_scores: dict[int, float] = {}
    has_synth = any(d.is_synthesized for d in feasible_decks)
    if has_synth and batched_scores is not None:
        matchup_model = getattr(synergy_scorer, "matchup_model", None)
        validity_gate = getattr(synergy_scorer, "validity_gate", None)
        real_indices = [
            i for i, d in enumerate(feasible_decks) if not d.is_synthesized and not d.is_substituted
        ]
        synth_indices = [i for i, d in enumerate(feasible_decks) if d.is_synthesized]
        if (
            matchup_model is not None
            and hasattr(matchup_model, "score_batch")
            and len(real_indices) >= 2
        ):
            all_real_m = sorted(
                float(x)
                for x in matchup_model.score_batch([feasible_decks[i] for i in real_indices])
            )
            synth_m = [
                float(x)
                for x in matchup_model.score_batch([feasible_decks[i] for i in synth_indices])
            ]
            synth_v = (
                [
                    float(x)
                    for x in validity_gate.predict_proba_decks(
                        [feasible_decks[i] for i in synth_indices]
                    )
                ]
                if validity_gate is not None and hasattr(validity_gate, "predict_proba_decks")
                else [1.0] * len(synth_indices)
            )
            for idx_pos, feat_i in enumerate(synth_indices):
                m_pct = _rank_against_sorted_ref(synth_m[idx_pos], all_real_m, is_member=False)
                v_prob = synth_v[idx_pos]
                # Full Model A percentile when validity >= 0.70; smoothly damped below 0.70.
                v_gate = min(1.0, v_prob / 0.70) if v_prob < 0.70 else 1.0
                # Cap conservatively at 0.62 so unproven synthesized decks never outscore
                # proven, well-leveled War/meta staples purely from noisy Model A variance.
                synth_meta_scores[feat_i] = min(_SYNTH_META_CAP, m_pct * v_gate)
        else:
            for feat_i in synth_indices:
                synth_meta_scores[feat_i] = 0.50

    for idx, deck in enumerate(feasible_decks):
        precomputed = batched_scores[idx] if batched_scores is not None else None
        precomputed_synth_meta = synth_meta_scores.get(idx)
        scored.append(
            evaluate_deck(
                deck,
                profile,
                playstyle,
                meta_percentile=percentiles[deck.deck_id],
                mode=mode,
                synergy_scorer=synergy_scorer,
                level_decay_lambda=level_decay_lambda,
                elixir_overrides=elixir_overrides,
                personalization_strength=personalization_strength,
                min_card_level=min_card_level,
                _precomputed_synergy=precomputed,
                _precomputed_synth_meta=precomputed_synth_meta,
            )
        )
    return scored, rejected


def score_deck_set(breakdowns: Sequence[DeckScoreBreakdown]) -> DeckSetScore:
    """Compute ``Q_set(D | P) = 0.70 * mean(Q_i) + 0.20 * min(Q_i) + 0.10 * diversity(D)``."""
    if not breakdowns:
        raise ValueError("Cannot score an empty deck set")
    scores = [b.total_score for b in breakdowns]
    mean_score = sum(scores) / len(scores)
    min_score = min(scores)
    unique_archetypes = len({b.archetype for b in breakdowns})
    diversity = unique_archetypes / len(breakdowns)
    total = 0.70 * mean_score + 0.20 * min_score + 0.10 * (100.0 * diversity)
    return DeckSetScore(
        mean_score=mean_score,
        min_score=min_score,
        archetype_diversity=diversity,
        total_score=max(0.0, min(100.0, total)),
    )


__all__ = [
    "DEFAULT_EMPIRICAL_BAYES_PRIOR_MATCHES",
    "DEFAULT_EMPIRICAL_BAYES_PRIOR_WINRATE",
    "DEFAULT_LEVEL_DECAY_LAMBDA",
    "DEFAULT_TOWER_TROOP_ID",
    "EXPERIMENTAL_MAX_UNIQUE_PLAYERS",
    "EXPERIMENTAL_MIN_TOP_PLAYER_SHARE",
    "PROVENANCE_BAYES_PRIOR_MATCHES",
    "PROVEN_MAX_TOP_PLAYER_SHARE",
    "PROVEN_MIN_MATCHES",
    "PROVEN_MIN_UNIQUE_PLAYERS",
    "WAR_BALANCED_PRESET",
    "WAR_LEVEL_SAFE_PRESET",
    "WEIGHT_PRESETS",
    "AdoptionTier",
    "DeckScoreBreakdown",
    "DeckSetScore",
    "DefaultSynergyScorer",
    "FeasibilityResult",
    "MetaDeck",
    "ScoringMode",
    "SynergyScorer",
    "WeightPreset",
    "check_deck_feasibility",
    "classify_adoption_tier",
    "compute_corpus_percentiles",
    "empirical_bayes_win_rate",
    "evaluate_corpus",
    "evaluate_deck",
    "get_form_slot_limits",
    "meta_deck_from_record",
    "score_deck_set",
]

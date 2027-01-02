"""Tool-calling AI Deck Strategist Agent with deterministic offline fallback."""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any, Final

import httpx
from pydantic import BaseModel, ConfigDict, Field

from cr_agent.api.client import ClashRoyaleClient, ClashRoyaleSettings
from cr_agent.domain.cards import CARD_REGISTRY, DeckArchetype, get_card_metadata
from cr_agent.models.clash import BattleLogEntry, PlayerProfile
from cr_agent.optimizer.advisor import UpgradeRoadmap, compute_upgrade_roadmap
from cr_agent.optimizer.candidates import expand_corpus_with_safe_variants
from cr_agent.optimizer.solver import (
    DeckPoolMode,
    GameFormat,
    OptimizationResult,
    OptimizerConfig,
    optimize_deck_sets,
)
from cr_agent.profiler.loss_diagnosis import LossDiagnosisReport, diagnose_recent_losses
from cr_agent.profiler.playstyle import PlayerPlaystyle, profile_playstyle
from cr_agent.scoring.evaluator import MetaDeck, ScoringMode, SynergyScorer, WeightPreset

# Sort longest card name first so "Royal Giant" matches before "Giant".
_CARDS_BY_NAME_DESC: Final[tuple[tuple[str, int], ...]] = tuple(
    sorted(
        ((meta.name.lower(), meta.id) for meta in CARD_REGISTRY.values()),
        key=lambda item: len(item[0]),
        reverse=True,
    )
)

_ARCHETYPE_SYNONYMS: Final[dict[str, DeckArchetype]] = {
    "cycle": DeckArchetype.CYCLE,
    "beatdown": DeckArchetype.BEATDOWN,
    "bait": DeckArchetype.BAIT,
    "log bait": DeckArchetype.BAIT,
    "bridge spam": DeckArchetype.BRIDGE_SPAM,
    "bridgespam": DeckArchetype.BRIDGE_SPAM,
    "siege": DeckArchetype.SIEGE,
    "x-bow": DeckArchetype.SIEGE,
    "xbow": DeckArchetype.SIEGE,
    "control": DeckArchetype.CONTROL,
    "graveyard": DeckArchetype.GRAVEYARD,
    "splashyard": DeckArchetype.GRAVEYARD,
    "hybrid": DeckArchetype.HYBRID,
}
_CARD_ALIASES: Final[tuple[tuple[str, int], ...]] = (
    ("hog", 26000021),  # Hog Rider
    ("log", 28000011),  # The Log
    ("mk", 26000055),  # Mega Knight
    ("rg", 26000024),  # Royal Giant
    ("e-giant", 26000085),  # Electro Giant
    ("egiant", 26000085),  # Electro Giant
    ("e-wiz", 26000042),  # Electro Wizard
    ("ewiz", 26000042),  # Electro Wizard
    ("e-drag", 26000063),  # Electro Dragon
    ("edrag", 26000063),  # Electro Dragon
    ("barb barrel", 28000015),  # Barbarian Barrel
    ("gob barrel", 28000004),  # Goblin Barrel
    ("gob gang", 26000041),  # Goblin Gang
    ("gob drill", 27000013),  # Goblin Drill
    ("mini pekka", 26000018),  # Mini P.E.K.K.A
    ("ice wiz", 26000023),  # Ice Wizard
    ("snowball", 28000017),  # Giant Snowball
    ("piggies", 26000059),  # Royal Hogs
    ("pekka", 26000004),  # P.E.K.K.A
    ("xbow", 27000008),  # X-Bow
)
_ALL_CARD_PATTERNS_DESC: Final[tuple[tuple[str, int], ...]] = tuple(
    sorted(
        {*_CARDS_BY_NAME_DESC, *_CARD_ALIASES},
        key=lambda item: len(item[0]),
        reverse=True,
    )
)

_BAN_VERBS: Final[tuple[str, ...]] = (
    "no ",
    "ban ",
    "exclude ",
    "without ",
    "avoid ",
    "skip ",
    "drop ",
    "don't use ",
    "dont use ",
    "do not use ",
    "never use ",
    "can't use ",
    "cant use ",
    "cannot use ",
    "don't include ",
    "dont include ",
    "do not include ",
    "don't want ",
    "dont want ",
    "do not want ",
    "hate ",
    "sick of ",
    "tired of ",
)
_INCLUDE_VERBS: Final[tuple[str, ...]] = (
    "must include ",
    "include ",
    "force ",
    "keep ",
    "with ",
    "require ",
    "use ",
)
_NEGATION_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\bdon['\u2019]?t|\bdo\s+not|\bnever|\bcannot|\bcan['\u2019]?t|\bcant|\bnot|\bno|\bwithout)\s+$"
)
_ITEM_QUALIFIER_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:(?:evo|evolved|hero|heroic|the|a|an|my)\s+)+"
)

_TOOL_DECLARATIONS: Final[list[dict[str, Any]]] = [
    {
        "name": "fetch_and_profile_player",
        "description": "Fetch a player profile and battlelog by Clash Royale tag.",
        "parameters": {
            "type": "object",
            "properties": {"tag": {"type": "string"}},
            "required": ["tag"],
        },
    },
    {
        "name": "recommend_four_decks",
        "description": (
            "Run the disjoint CP-SAT optimizer for Ladder (1 deck), "
            "Seasonal Arena (2 decks), or Clan War (4 decks)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "game_format": {
                    "type": "string",
                    "enum": ["ladder", "seasonal_arena", "clan_war"],
                },
                "num_decks": {"type": "integer"},
                "mode": {
                    "type": "string",
                    "enum": ["high_ladder", "general", "balanced", "ladder_push", "level_capped"],
                },
                "must_include": {"type": "array", "items": {"type": "integer"}},
                "excluded_cards": {"type": "array", "items": {"type": "integer"}},
                "excluded_archetypes": {"type": "array", "items": {"type": "string"}},
                "expand_variants": {"type": "boolean"},
                "top_k": {"type": "integer"},
            },
        },
    },
    {
        "name": "compute_upgrade_roadmap",
        "description": (
            "Compute overall mode-independent card upgrade and Evo/Hero unlock recommendations "
            "to improve deck versatility and unlock stronger meta decks."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "top_n": {"type": "integer"},
            },
        },
    },
    {
        "name": "diagnose_losses",
        "description": (
            "Diagnose recent standard 1v1 losses: nemesis archetypes, threat cards, "
            "and elixir leaked on wins vs. losses."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
]


class ParsedIntent(BaseModel):
    """Structured intent and constraints parsed from natural language."""

    model_config = ConfigDict(frozen=True)

    mode: ScoringMode = ScoringMode.GENERAL
    game_format: GameFormat = GameFormat.CLAN_WAR
    must_include_cards: frozenset[int] = frozenset()
    excluded_cards: frozenset[int] = frozenset()
    excluded_archetypes: frozenset[DeckArchetype] = frozenset()
    expand_variants: bool = False
    top_k: int = 1
    wants_roadmap: bool = False
    wants_loss_diagnosis: bool = False
    player_tag: str | None = None


class CoachResponse(BaseModel):
    """Grounded response returned by ``DeckCoachAgent``."""

    model_config = ConfigDict(frozen=True)

    reply: str
    mode_used: ScoringMode
    constraints_applied: dict[str, Any] = Field(default_factory=dict)
    recommendation: OptimizationResult | None = None
    roadmap: UpgradeRoadmap | None = None
    loss_diagnosis: LossDiagnosisReport | None = None
    provider_used: str
    tool_calls: tuple[str, ...] = ()


_MULTIWORD_ARCHETYPE_SYNONYMS: Final[tuple[str, ...]] = tuple(
    sorted(
        (syn for syn in _ARCHETYPE_SYNONYMS if " " in syn or "-" in syn),
        key=len,
        reverse=True,
    )
)


def _extract_clause_cards(
    text: str,
    verbs: tuple[str, ...],
    *,
    skip_negated: bool = False,
) -> set[int]:
    """Extract one or more card IDs following ``verbs`` (e.g., 'ban giant and hog')."""
    matched_ids: set[int] = set()
    clause_break_re = re.compile(
        r"[.;\n]|(?:\b(?:must include|include|force|keep|with|require|use|"
        r"no|ban|exclude|without|avoid|skip|drop|hate|show|give|build|recommend)\b)"
    )
    verb_pattern = "|".join(
        re.escape(v.strip())
        for v in sorted(verbs, key=lambda s: len(s.strip()), reverse=True)
    )
    for match in re.finditer(rf"\b(?:{verb_pattern})\s+", text):
        if skip_negated and _NEGATION_PREFIX_RE.search(text[: match.start()]):
            continue
        rest = text[match.end() :]
        boundary = clause_break_re.search(rest)
        clause = rest[: boundary.start()] if boundary is not None else rest
        for raw_item in re.split(r",|&|\band\b|\bor\b", clause):
            item = raw_item.strip()
            if not item:
                continue
            # Strip multi-word archetype phrases (e.g. "log bait") so "log" isn't banned as The Log.
            for syn in _MULTIWORD_ARCHETYPE_SYNONYMS:
                item = re.sub(rf"\b{re.escape(syn)}\b", "", item).strip()
            item = _ITEM_QUALIFIER_RE.sub("", item).strip()
            if not item:
                continue
            for card_name, card_id in _ALL_CARD_PATTERNS_DESC:
                if item.startswith(card_name):
                    end_pos = len(card_name)
                    if end_pos == len(item) or not item[end_pos].isalnum():
                        matched_ids.add(card_id)
                        break
    return matched_ids


def parse_constraints_from_message(
    message: str,
    *,
    default_mode: ScoringMode = ScoringMode.GENERAL,
    default_format: GameFormat = GameFormat.CLAN_WAR,
) -> ParsedIntent:
    """Deterministically extract format, scoring mode, constraints, and intents."""
    lowered = f" {message.strip().lower()} "

    mode = default_mode
    if any(tok in lowered for tok in ("level capped", "level_capped", "tournament", "challenge")):
        mode = ScoringMode.LEVEL_CAPPED
    elif any(tok in lowered for tok in ("high ladder", "high_ladder", "pure meta")):
        mode = ScoringMode.HIGH_LADDER
    elif any(tok in lowered for tok in ("ladder push", "ladder_push", "push")):
        mode = ScoringMode.LADDER_PUSH
    elif any(tok in lowered for tok in ("balanced", "personal")):
        mode = ScoringMode.BALANCED
    elif any(tok in lowered for tok in ("general", "unbiased")):
        mode = ScoringMode.GENERAL

    game_format = default_format
    if any(tok in lowered for tok in ("seasonal", "arena 2", "arena2", "2 decks", "two decks")):
        game_format = GameFormat.SEASONAL_ARENA
    elif any(
        tok in lowered
        for tok in ("war", "duel", "crown series", "4 decks", "four decks")
    ):
        game_format = GameFormat.CLAN_WAR
    elif any(tok in lowered for tok in ("ladder", "ranked", "1 deck", "one deck", "single deck")):
        game_format = GameFormat.LADDER

    excluded_archetypes: set[DeckArchetype] = set()
    ban_verb_pattern = "|".join(re.escape(v.strip()) for v in _BAN_VERBS)
    for match in re.finditer(rf"\b(?:{ban_verb_pattern})\s+([^.;\n]+)", lowered):
        clause = match.group(1)
        for synonym, archetype in _ARCHETYPE_SYNONYMS.items():
            if re.search(rf"\b{re.escape(synonym)}\b", clause):
                excluded_archetypes.add(archetype)

    excluded_cards = _extract_clause_cards(lowered, _BAN_VERBS)
    must_include_cards = (
        _extract_clause_cards(lowered, _INCLUDE_VERBS, skip_negated=True) - excluded_cards
    )

    expand_variants = any(
        tok in lowered for tok in ("variant", "swap", "substitute", "flex")
    )
    wants_roadmap = any(
        tok in lowered
        for tok in (
            "upgrade",
            "unlock",
            "roadmap",
            "roi",
            "invest",
            "level up",
            "which evo",
            "next evo",
            "best evo",
            "what to upgrade",
            "should i unlock",
        )
    )
    wants_loss_diagnosis = any(
        tok in lowered
        for tok in (
            "why am i losing",
            "losing lately",
            "recent losses",
            "fix my recent losses",
            "fix my losses",
            "loss diagnosis",
            "nemesis",
            "losing streak",
            "keep losing",
            "what beats me",
        )
    )

    top_k = 3
    top_match = re.search(r"\btop\s+(\d+)\b", lowered)
    if top_match:
        top_k = max(1, min(5, int(top_match.group(1))))

    tag_match = re.search(r"#([0-9a-zA-Z]{3,})", message)
    player_tag = f"#{tag_match.group(1).upper()}" if tag_match else None

    return ParsedIntent(
        mode=mode,
        game_format=game_format,
        must_include_cards=frozenset(must_include_cards),
        excluded_cards=frozenset(excluded_cards),
        excluded_archetypes=frozenset(excluded_archetypes),
        expand_variants=expand_variants,
        top_k=top_k,
        wants_roadmap=wants_roadmap,
        wants_loss_diagnosis=wants_loss_diagnosis,
        player_tag=player_tag,
    )


class CoachTools:
    """Deterministic tool surface callable by either an LLM or offline parser."""

    def __init__(
        self,
        profile: PlayerProfile,
        playstyle: PlayerPlaystyle,
        meta_decks: Sequence[MetaDeck],
        *,
        battles: Sequence[BattleLogEntry] = (),
        synergy_scorer: SynergyScorer | None = None,
        personalization_strength: float = 0.0,
        min_card_level: int | None = None,
        min_owned_card_level: int | None = None,
        slot_min_card_levels: tuple[int | None, ...] | None = None,
        scoring_mode_override: WeightPreset | None = None,
        base_excluded_cards: frozenset[int] = frozenset(),
        base_must_include_cards: frozenset[int] = frozenset(),
        base_excluded_archetypes: frozenset[DeckArchetype] = frozenset(),
        default_expand_variants: bool = False,
        deck_pool_mode: DeckPoolMode | None = None,
        deck_pool_mode_by_format: Mapping[GameFormat, DeckPoolMode] | None = None,
    ) -> None:
        self.profile = profile
        self.playstyle = playstyle
        self.meta_decks = list(meta_decks)
        self.battles = list(battles)
        self.synergy_scorer = synergy_scorer
        self.personalization_strength = personalization_strength
        self.min_card_level = min_card_level
        self.min_owned_card_level = min_owned_card_level
        self.slot_min_card_levels = slot_min_card_levels
        self.scoring_mode_override = scoring_mode_override
        self.base_excluded_cards = base_excluded_cards
        self.base_must_include_cards = base_must_include_cards
        self.base_excluded_archetypes = base_excluded_archetypes
        self.default_expand_variants = default_expand_variants
        self.deck_pool_mode = deck_pool_mode
        self.deck_pool_mode_by_format = (
            dict(deck_pool_mode_by_format) if deck_pool_mode_by_format is not None else None
        )

    def fetch_and_profile_player(self, tag: str) -> tuple[PlayerProfile, PlayerPlaystyle]:
        """Fetch live player profile and battlelog via Clash Royale API and re-profile."""

        async def _fetch() -> tuple[PlayerProfile, list[BattleLogEntry], PlayerPlaystyle]:
            settings = ClashRoyaleSettings()
            async with ClashRoyaleClient(settings) as client:
                fetched_profile = await client.get_player(tag)
                fetched_log = await client.get_battlelog(tag)
                return fetched_profile, fetched_log, profile_playstyle(fetched_profile, fetched_log)

        fetched_profile, fetched_log, fetched_playstyle = asyncio.run(_fetch())
        self.profile = fetched_profile
        self.battles = fetched_log
        self.playstyle = fetched_playstyle
        return fetched_profile, fetched_playstyle

    def diagnose_losses(self) -> LossDiagnosisReport:
        """Diagnose recent standard 1v1 losses from the player's battlelog."""
        return diagnose_recent_losses(self.profile, self.battles)

    def recommend_four_decks(
        self,
        *,
        mode: ScoringMode = ScoringMode.GENERAL,
        game_format: GameFormat = GameFormat.CLAN_WAR,
        num_decks: int | None = None,
        must_include: Sequence[int] = (),
        excluded_cards: Sequence[int] = (),
        excluded_archetypes: Sequence[DeckArchetype] = (),
        expand_variants: bool = False,
        top_k: int = 1,
    ) -> OptimizationResult:
        """Run CP-SAT disjoint deck optimization for the requested format."""
        use_variants = expand_variants or self.default_expand_variants
        candidates = (
            expand_corpus_with_safe_variants(
                self.meta_decks,
                self.profile,
                target_level=self.playstyle.target_level,
                min_card_level=self.min_card_level,
            )
            if use_variants
            else self.meta_decks
        )
        effective_mode: ScoringMode | WeightPreset = (
            self.scoring_mode_override
            if (
                self.scoring_mode_override is not None
                and game_format is GameFormat.CLAN_WAR
                and mode is not ScoringMode.LEVEL_CAPPED
            )
            else mode
        )
        resolved_slots = (
            self.slot_min_card_levels
            if (
                self.slot_min_card_levels is not None
                and game_format is GameFormat.SEASONAL_ARENA
                and (num_decks is None or num_decks == len(self.slot_min_card_levels))
            )
            else None
        )
        all_excluded = self.base_excluded_cards | frozenset(int(c) for c in excluded_cards)
        all_must = self.base_must_include_cards | frozenset(int(c) for c in must_include)
        all_excl_arch = self.base_excluded_archetypes | frozenset(excluded_archetypes)
        if self.deck_pool_mode_by_format and game_format in self.deck_pool_mode_by_format:
            resolved_pool_mode = self.deck_pool_mode_by_format[game_format]
        elif self.deck_pool_mode is not None:
            resolved_pool_mode = self.deck_pool_mode
        else:
            resolved_pool_mode = (
                DeckPoolMode.PROVEN
                if game_format is GameFormat.CLAN_WAR
                else DeckPoolMode.BALANCED
            )
        return optimize_deck_sets(
            candidates,
            self.profile,
            self.playstyle,
            config=OptimizerConfig(
                game_format=game_format,
                num_decks=num_decks,
                mode=effective_mode,
                deck_pool_mode=resolved_pool_mode,
                personalization_strength=self.personalization_strength,
                min_card_level=self.min_card_level,
                min_owned_card_level=self.min_owned_card_level,
                slot_min_card_levels=resolved_slots,
                must_include_cards=all_must,
                excluded_cards=all_excluded,
                excluded_archetypes=all_excl_arch,
                top_k=max(1, top_k),
            ),
            synergy_scorer=self.synergy_scorer,
        )

    def compute_upgrade_roadmap(
        self,
        *,
        top_n: int = 5,
    ) -> UpgradeRoadmap:
        """Compute overall mode-independent card upgrade and Evo/Hero unlock guidance."""
        return compute_upgrade_roadmap(
            self.meta_decks,
            self.profile,
            self.playstyle,
            top_n=top_n,
        )


def _format_offline_reply(
    intent: ParsedIntent,
    result: OptimizationResult | None,
    roadmap: UpgradeRoadmap | None,
    loss_diagnosis: LossDiagnosisReport | None = None,
) -> str:
    parts: list[str] = [
        f"Format: `{intent.game_format.value}` · Mode: `{intent.mode.value}`"
    ]
    if loss_diagnosis is not None:
        parts.append("\nRecent 1v1 Loss Diagnosis:")
        for bullet in loss_diagnosis.summary_bullets:
            parts.append(f"- {bullet}")
    if intent.must_include_cards:
        names = ", ".join(get_card_metadata(c).name for c in sorted(intent.must_include_cards))
        parts.append(f"Must include: {names}.")
    if intent.excluded_cards:
        names = ", ".join(get_card_metadata(c).name for c in sorted(intent.excluded_cards))
        parts.append(f"Excluded cards: {names}.")
    if intent.excluded_archetypes:
        sorted_archs = sorted(intent.excluded_archetypes, key=lambda x: x.value)
        names = ", ".join(a.value for a in sorted_archs)
        parts.append(f"Excluded archetypes: {names}.")

    if result is not None and result.solutions:
        best = result.solutions[0]
        n_decks = len(best.decks)
        if n_decks == 1:
            parts.append(
                f"\nTop Ladder deck ({result.status}, {best.unique_card_count} cards): "
                f"**Q = {best.set_score.total_score:.2f}**."
            )
        else:
            parts.append(
                f"\nTop {n_decks}-deck set ({result.status}, {best.unique_card_count} "
                f"unique cards): **Q_set = {best.set_score.total_score:.2f}** "
                f"(mean={best.set_score.mean_score:.2f}, min={best.set_score.min_score:.2f}, "
                f"diversity={best.set_score.archetype_diversity:.2f})."
            )
        for idx, deck in enumerate(best.decks, start=1):
            parts.append(
                f"{idx}. **{deck.name}** [{deck.archetype.value}] — Q={deck.total_score:.2f} "
                f"(M={deck.meta_score:.2f}, L={deck.level_score:.2f}, "
                f"E={deck.evo_tower_score:.2f}, A={deck.affinity_score:.2f}, "
                f"S={deck.synergy_score:.2f})"
            )
            if deck.breakpoint_report is not None and deck.breakpoint_report.critical_count > 0:
                bp_text = "; ".join(
                    alert.summary for alert in deck.breakpoint_report.alerts[:2]
                )
                parts.append(f"   - Critical breakpoints: {bp_text}")
            if deck.synergy_report is not None and deck.synergy_report.motifs:
                syn_text = ", ".join(deck.synergy_report.motifs[:3])
                parts.append(
                    f"   - Synergies: {syn_text} "
                    f"({len(deck.synergy_report.checks_passed)}/7 checks)"
                )
    elif result is not None:
        parts.append(
            "\nNo feasible disjoint deck set matched those constraints. "
            "Try loosening exclusions or enabling safe 1-card variants."
        )

    if roadmap is not None:
        if roadmap.card_upgrades:
            parts.append(
                f"\nOverall Upgrade Priorities (playable meta decks: "
                f"{roadmap.playable_deck_count}/{roadmap.total_meta_decks}):"
            )
            for upg in roadmap.card_upgrades:
                unlock_note = (
                    f", unlocks {upg.newly_playable_decks} playable"
                    if upg.newly_playable_decks > 0
                    else ""
                )
                parts.append(
                    f"- **{upg.card_name}** Lv{upg.current_level}→Lv{upg.target_level}: "
                    f"{upg.overall_score:.0f}/100 ({upg.meta_deck_usage_count} decks, "
                    f"{upg.archetype_count}/8 archs{unlock_note})"
                )
        if roadmap.form_unlocks:
            parts.append("\nTop Evolution/Hero Unlocks:")
            for form in roadmap.form_unlocks:
                parts.append(
                    f"- **{form.card_name}** ({form.form.upper()}): "
                    f"{form.overall_score:.0f}/100 ({form.meta_deck_usage_count} decks, "
                    f"{form.archetype_count}/8 archs)"
                )
    return "\n".join(parts)


class DeckCoachAgent:
    """Orchestrates deterministic tools with optional Gemini or OpenAI-compatible LLMs."""

    def __init__(
        self,
        tools: CoachTools,
        *,
        force_offline: bool = False,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.tools = tools
        self.force_offline = force_offline
        self._http_client = http_client

    def _detect_provider(self) -> str:
        if self.force_offline:
            return "offline_deterministic"
        if os.environ.get("GEMINI_API_KEY", "").strip():
            return "gemini"
        if os.environ.get("OPENAI_API_KEY", "").strip():
            return "openai_compatible"
        return "offline_deterministic"

    def _post_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> dict[str, Any]:
        if self._http_client is not None:
            resp = self._http_client.post(url, json=payload, headers=headers, timeout=20.0)
            resp.raise_for_status()
            return dict(resp.json())
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            return dict(resp.json())

    def _execute_tool(
        self,
        name: str,
        args: dict[str, Any],
        fallback_mode: ScoringMode,
        fallback_format: GameFormat = GameFormat.CLAN_WAR,
    ) -> tuple[
        OptimizationResult | None,
        UpgradeRoadmap | None,
        LossDiagnosisReport | None,
        dict[str, Any],
    ]:
        if name == "fetch_and_profile_player":
            tag = str(args.get("tag", ""))
            prof, ps = self.tools.fetch_and_profile_player(tag)
            return None, None, None, {"tag": prof.tag, "target_level": ps.target_level}
        if name == "recommend_four_decks":
            raw_mode = str(args.get("mode", fallback_mode.value))
            try:
                mode = ScoringMode(raw_mode)
            except ValueError:
                mode = fallback_mode
            raw_fmt = str(args.get("game_format", fallback_format.value))
            try:
                game_fmt = GameFormat(raw_fmt)
            except ValueError:
                game_fmt = fallback_format
            raw_num = args.get("num_decks")
            num_decks: int | None = None
            if raw_num is not None:
                try:
                    parsed_n = int(raw_num)
                    if 1 <= parsed_n <= 4:
                        num_decks = parsed_n
                except (TypeError, ValueError):
                    num_decks = None
            excl_arch: list[DeckArchetype] = []
            for a in args.get("excluded_archetypes", ()):
                try:
                    excl_arch.append(DeckArchetype(str(a)))
                except ValueError:
                    continue
            must_ids: list[int] = []
            for c in args.get("must_include", ()):
                try:
                    must_ids.append(int(c))
                except (TypeError, ValueError):
                    continue
            excl_ids: list[int] = []
            for c in args.get("excluded_cards", ()):
                try:
                    excl_ids.append(int(c))
                except (TypeError, ValueError):
                    continue
            try:
                top_k = max(1, min(5, int(args.get("top_k", 1))))
            except (TypeError, ValueError):
                top_k = 1
            res = self.tools.recommend_four_decks(
                mode=mode,
                game_format=game_fmt,
                num_decks=num_decks,
                must_include=must_ids,
                excluded_cards=excl_ids,
                excluded_archetypes=excl_arch,
                expand_variants=bool(args.get("expand_variants", False)),
                top_k=top_k,
            )
            best = res.solutions[0] if res.solutions else None
            summary = {
                "status": res.status,
                "game_format": game_fmt.value,
                "q_set": best.set_score.total_score if best else None,
                "decks": [d.name for d in best.decks] if best else [],
                "critical_breakpoints": (
                    [
                        {"deck": d.name, "alerts": [a.summary for a in d.breakpoint_report.alerts]}
                        for d in best.decks
                        if (
                            d.breakpoint_report is not None
                            and d.breakpoint_report.critical_count > 0
                        )
                    ]
                    if best
                    else []
                ),
                "synergy_motifs": (
                    {
                        d.name: list(d.synergy_report.motifs)
                        for d in best.decks
                        if d.synergy_report is not None and d.synergy_report.motifs
                    }
                    if best
                    else {}
                ),
            }
            return res, None, None, summary
        if name == "compute_upgrade_roadmap":
            top_n = int(args.get("top_n", 5))
            roadmap = self.tools.compute_upgrade_roadmap(top_n=top_n)
            roadmap_summary: dict[str, Any] = {
                "playable_deck_count": roadmap.playable_deck_count,
                "total_meta_decks": roadmap.total_meta_decks,
                "top_upgrades": [
                    {
                        "card": u.card_name,
                        "score": u.overall_score,
                        "meta_decks": u.meta_deck_usage_count,
                        "archetypes": u.archetype_count,
                        "newly_playable_decks": u.newly_playable_decks,
                    }
                    for u in roadmap.card_upgrades
                ],
                "top_unlocks": [
                    {
                        "card": f.card_name,
                        "form": f.form,
                        "score": f.overall_score,
                        "meta_decks": f.meta_deck_usage_count,
                        "archetypes": f.archetype_count,
                    }
                    for f in roadmap.form_unlocks
                ],
            }
            return None, roadmap, None, roadmap_summary
        if name == "diagnose_losses":
            diag = self.tools.diagnose_losses()
            return (
                None,
                None,
                diag,
                {
                    "total_standard_games": diag.total_standard_games,
                    "total_losses": diag.total_losses,
                    "avg_elixir_leaked_wins": diag.avg_elixir_leaked_wins,
                    "avg_elixir_leaked_losses": diag.avg_elixir_leaked_losses,
                    "summary_bullets": list(diag.summary_bullets),
                },
            )
        return None, None, None, {"error": f"Unknown tool: {name}"}

    def _run_openai_compatible(
        self,
        message: str,
        default_mode: ScoringMode,
        default_format: GameFormat = GameFormat.CLAN_WAR,
    ) -> CoachResponse | None:
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a Clash Royale deck strategist. Always call the provided tools "
                        "and ground all numbers strictly in tool outputs."
                    ),
                },
                {"role": "user", "content": message},
            ],
            "tools": [{"type": "function", "function": decl} for decl in _TOOL_DECLARATIONS],
        }
        headers = {"Authorization": f"Bearer {api_key}"}
        data = self._post_json(f"{base_url}/chat/completions", payload, headers)
        choices = data.get("choices") or []
        if not choices:
            return None
        msg = choices[0].get("message") or {}
        raw_calls = msg.get("tool_calls") or []
        called_names: list[str] = []
        rec: OptimizationResult | None = None
        roadmap: UpgradeRoadmap | None = None
        loss_diag: LossDiagnosisReport | None = None
        tool_messages: list[dict[str, Any]] = []
        for call in raw_calls:
            fn = call.get("function") or {}
            fn_name = str(fn.get("name", ""))
            fn_args = json.loads(fn.get("arguments") or "{}")
            r_opt, r_map, r_diag, summary = self._execute_tool(
                fn_name, fn_args, default_mode, default_format
            )
            called_names.append(fn_name)
            if r_opt is not None:
                rec = r_opt
            if r_map is not None:
                roadmap = r_map
            if r_diag is not None:
                loss_diag = r_diag
            tool_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(call.get("id", fn_name)),
                    "content": json.dumps(summary),
                }
            )
        reply_text = str(msg.get("content") or "").strip()
        if raw_calls and not reply_text:
            try:
                followup_payload: dict[str, Any] = {
                    "model": model,
                    "messages": [*payload["messages"], msg, *tool_messages],
                }
                followup_data = self._post_json(
                    f"{base_url}/chat/completions",
                    followup_payload,
                    headers,
                )
                f_choices = followup_data.get("choices") or []
                if f_choices:
                    f_msg = f_choices[0].get("message") or {}
                    reply_text = str(f_msg.get("content") or "").strip()
            except (httpx.HTTPError, ValueError, KeyError):
                reply_text = ""
        if not reply_text:
            reply_text = _format_offline_reply(
                parse_constraints_from_message(
                    message,
                    default_mode=default_mode,
                    default_format=default_format,
                ),
                rec,
                roadmap,
                loss_diag,
            )
        return CoachResponse(
            reply=reply_text,
            mode_used=default_mode,
            recommendation=rec,
            roadmap=roadmap,
            loss_diagnosis=loss_diag,
            provider_used="openai_compatible",
            tool_calls=tuple(called_names),
        )

    def _run_gemini(
        self,
        message: str,
        default_mode: ScoringMode,
        default_format: GameFormat = GameFormat.CLAN_WAR,
    ) -> CoachResponse | None:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        headers = {"x-goog-api-key": api_key}
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": message}]}],
            "tools": [{"functionDeclarations": _TOOL_DECLARATIONS}],
        }
        data = self._post_json(url, payload, headers)
        candidates = data.get("candidates") or []
        if not candidates:
            return None
        parts = (candidates[0].get("content") or {}).get("parts") or []
        called_names: list[str] = []
        text_chunks: list[str] = []
        function_responses: list[dict[str, Any]] = []
        rec: OptimizationResult | None = None
        roadmap: UpgradeRoadmap | None = None
        loss_diag: LossDiagnosisReport | None = None
        for part in parts:
            if "text" in part:
                text_chunks.append(str(part["text"]))
            fn_call = part.get("functionCall")
            if isinstance(fn_call, dict):
                fn_name = str(fn_call.get("name", ""))
                fn_args = dict(fn_call.get("args") or {})
                r_opt, r_map, r_diag, summary = self._execute_tool(
                    fn_name, fn_args, default_mode, default_format
                )
                called_names.append(fn_name)
                if r_opt is not None:
                    rec = r_opt
                if r_map is not None:
                    roadmap = r_map
                if r_diag is not None:
                    loss_diag = r_diag
                function_responses.append(
                    {
                        "functionResponse": {
                            "name": fn_name,
                            "response": summary,
                        }
                    }
                )
        reply_text = "\n".join(text_chunks).strip()
        if function_responses and not reply_text:
            try:
                followup_payload = {
                    "contents": [
                        *payload["contents"],
                        {"role": "model", "parts": parts},
                        {"role": "user", "parts": function_responses},
                    ],
                }
                followup_data = self._post_json(url, followup_payload, headers)
                f_cands = followup_data.get("candidates") or []
                if f_cands:
                    f_parts = (f_cands[0].get("content") or {}).get("parts") or []
                    reply_text = "\n".join(
                        str(fp["text"]) for fp in f_parts if "text" in fp
                    ).strip()
            except (httpx.HTTPError, ValueError, KeyError):
                reply_text = ""
        if not reply_text:
            reply_text = _format_offline_reply(
                parse_constraints_from_message(
                    message,
                    default_mode=default_mode,
                    default_format=default_format,
                ),
                rec,
                roadmap,
                loss_diag,
            )
        return CoachResponse(
            reply=reply_text,
            mode_used=default_mode,
            recommendation=rec,
            roadmap=roadmap,
            loss_diagnosis=loss_diag,
            provider_used="gemini",
            tool_calls=tuple(called_names),
        )

    def chat(
        self,
        message: str,
        *,
        default_mode: ScoringMode = ScoringMode.GENERAL,
        default_format: GameFormat = GameFormat.CLAN_WAR,
    ) -> CoachResponse:
        """Process a user message via LLM tool calling or deterministic offline fallback."""
        provider = self._detect_provider()
        if provider == "gemini":
            try:
                resp = self._run_gemini(message, default_mode, default_format)
                if resp is not None:
                    return resp
            except (httpx.HTTPError, ValueError, KeyError):
                pass
        elif provider == "openai_compatible":
            try:
                resp = self._run_openai_compatible(message, default_mode, default_format)
                if resp is not None:
                    return resp
            except (httpx.HTTPError, ValueError, KeyError):
                pass

        intent = parse_constraints_from_message(
            message,
            default_mode=default_mode,
            default_format=default_format,
        )
        called: list[str] = ["recommend_four_decks"]
        rec = self.tools.recommend_four_decks(
            mode=intent.mode,
            game_format=intent.game_format,
            must_include=sorted(intent.must_include_cards),
            excluded_cards=sorted(intent.excluded_cards),
            excluded_archetypes=sorted(intent.excluded_archetypes, key=lambda a: a.value),
            expand_variants=intent.expand_variants,
            top_k=intent.top_k,
        )
        roadmap: UpgradeRoadmap | None = None
        if intent.wants_roadmap:
            called.append("compute_upgrade_roadmap")
            roadmap = self.tools.compute_upgrade_roadmap(top_n=5)
        loss_diagnosis: LossDiagnosisReport | None = None
        if intent.wants_loss_diagnosis:
            called.append("diagnose_losses")
            loss_diagnosis = self.tools.diagnose_losses()

        reply = _format_offline_reply(intent, rec, roadmap, loss_diagnosis)
        return CoachResponse(
            reply=reply,
            mode_used=intent.mode,
            constraints_applied={
                "game_format": intent.game_format.value,
                "must_include": sorted(intent.must_include_cards),
                "excluded_cards": sorted(intent.excluded_cards),
                "excluded_archetypes": [a.value for a in sorted(intent.excluded_archetypes)],
                "expand_variants": intent.expand_variants,
                "top_k": intent.top_k,
            },
            recommendation=rec,
            roadmap=roadmap,
            loss_diagnosis=loss_diagnosis,
            provider_used="offline_deterministic",
            tool_calls=tuple(called),
        )


__all__ = [
    "CoachResponse",
    "CoachTools",
    "DeckCoachAgent",
    "ParsedIntent",
    "parse_constraints_from_message",
]

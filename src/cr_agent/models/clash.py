"""Strict Pydantic v2 domain schemas for Clash Royale API payloads."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, field_validator

UNIFIED_MAX_LEVEL: Final[int] = 16

# Clash Royale API encodes unlocked/supported card forms as a bitmask on
# evolutionLevel and maxEvolutionLevel (not a sequential tier number):
#   bit 0 (1) = Card Evolution, bit 1 (2) = Hero variant, 3 = both.
EVOLUTION_BIT: Final[int] = 1
HERO_BIT: Final[int] = 2

_BATTLE_TIME_FORMAT: Final[str] = "%Y%m%dT%H%M%S.%fZ"


class CardRarity(StrEnum):
    """Canonical Clash Royale card rarities (lowercase wire format)."""

    COMMON = "common"
    RARE = "rare"
    EPIC = "epic"
    LEGENDARY = "legendary"
    CHAMPION = "champion"


RARITY_LEVEL_OFFSETS: Final[dict[CardRarity, int]] = {
    CardRarity.COMMON: 0,  # API 1..16 -> in-game 1..16
    CardRarity.RARE: 2,  # API 1..14 -> in-game 3..16
    CardRarity.EPIC: 5,  # API 1..11 -> in-game 6..16
    CardRarity.LEGENDARY: 8,  # API 1..8 -> in-game 9..16
    CardRarity.CHAMPION: 10,  # API 1..6 -> in-game 11..16
}


def normalize_card_level(level: int, max_level: int, rarity: str) -> int:
    """Map Clash Royale's API rarity-offset card level onto the 1-16 scale.

    Supports payloads from the Level 14, Level 15 (where ``maxLevel`` lagged
    one behind Elite ``level``), and Level 16 API eras:
    - common:    offset +0  (API max 16 -> in-game 1..16)
    - rare:      offset +2  (API max 14 -> in-game 3..16)
    - epic:      offset +5  (API max 11 -> in-game 6..16)
    - legendary: offset +8  (API max  8 -> in-game 9..16)
    - champion:  offset +10 (API max  6 -> in-game 11..16)
    """
    rarity_key = rarity.strip().lower()
    try:
        card_rarity = CardRarity(rarity_key)
    except ValueError as exc:
        supported = ", ".join(r.value for r in CardRarity)
        raise ValueError(
            f"Unsupported card rarity {rarity!r}; expected one of: {supported}"
        ) from exc

    if isinstance(level, bool) or isinstance(max_level, bool):
        raise ValueError("level and max_level must be integers, not booleans")
    if level < 1:
        raise ValueError(f"level must be >= 1, got {level}")
    if max_level < 1:
        raise ValueError(f"max_level must be >= 1, got {max_level}")

    offset = RARITY_LEVEL_OFFSETS[card_rarity]
    max_api_level = UNIFIED_MAX_LEVEL - offset
    if max_level > max_api_level:
        raise ValueError(
            f"max_level {max_level} exceeds maximum API level {max_api_level} "
            f"for rarity {card_rarity.value!r}"
        )
    # Allow max_level + 1 to accommodate Level 15 Elite cards when API maxLevel lags by 1.
    if level > max_level + 1:
        raise ValueError(
            f"level {level} exceeds max_level {max_level} (with +1 Elite tolerance)"
        )

    normalized = level + offset
    if normalized > UNIFIED_MAX_LEVEL:
        raise ValueError(
            f"Normalized level {normalized} for rarity {card_rarity.value!r} "
            f"(level={level}, offset={offset}) exceeds {UNIFIED_MAX_LEVEL}"
        )
    return normalized


def _has_form_bit(value: int | None, bit: int) -> bool:
    return value is not None and (value & bit) != 0


def _coerce_rarity(value: object) -> object:
    if isinstance(value, str):
        return value.strip().lower()
    return value


class ClashBaseModel(BaseModel):
    """Base model accepting camelCase API aliases and ignoring unknown fields."""

    model_config = ConfigDict(
        populate_by_name=True,
        extra="ignore",
        str_strip_whitespace=True,
    )


class IconUrls(ClashBaseModel):
    """Card artwork URLs."""

    medium: str | None = None
    evolution_medium: str | None = Field(default=None, alias="evolutionMedium")
    hero_medium: str | None = Field(default=None, alias="heroMedium")


class ClanSummary(ClashBaseModel):
    """Compact clan metadata embedded in player and battle payloads."""

    tag: str
    name: str
    badge_id: int | None = Field(default=None, alias="badgeId")


class ArenaSummary(ClashBaseModel):
    """Arena identifier and name."""

    id: int
    name: str


class GameMode(ClashBaseModel):
    """Battle game mode metadata."""

    id: int | None = None
    name: str | None = None


class PathOfLegendResult(ClashBaseModel):
    """Path of Legends / Ranked season snapshot."""

    league_number: int | None = Field(default=None, alias="leagueNumber")
    trophies: int | None = None
    rank: int | None = None


class PlayerBadge(ClashBaseModel):
    """Achievement or Card Mastery badge returned on ``PlayerProfile.badges``."""

    name: str
    level: int = Field(default=0, ge=0)
    max_level: int | None = Field(default=None, alias="maxLevel", ge=0)
    progress: int = Field(default=0, ge=0)
    target: int | None = Field(default=None, ge=0)


class CardReference(ClashBaseModel):
    """Minimal card reference (e.g., ``currentFavouriteCard``)."""

    id: int
    name: str
    max_level: int | None = Field(default=None, alias="maxLevel", ge=1)
    rarity: CardRarity | None = None
    elixir_cost: int | None = Field(default=None, alias="elixirCost", ge=0)
    icon_urls: IconUrls | None = Field(default=None, alias="iconUrls")

    @field_validator("rarity", mode="before")
    @classmethod
    def _normalize_rarity(cls, value: object) -> object:
        return _coerce_rarity(value)


class CardCatalogItem(ClashBaseModel):
    """Card or Tower Troop entry returned by ``GET /cards``."""

    id: int
    name: str
    max_level: int = Field(alias="maxLevel", ge=1)
    rarity: CardRarity
    elixir_cost: int | None = Field(default=None, alias="elixirCost", ge=0)
    max_evolution_level: int | None = Field(default=None, alias="maxEvolutionLevel", ge=0)
    icon_urls: IconUrls | None = Field(default=None, alias="iconUrls")

    @field_validator("rarity", mode="before")
    @classmethod
    def _normalize_rarity(cls, value: object) -> object:
        return _coerce_rarity(value)

    @property
    def supports_evolution(self) -> bool:
        """True if this card has an Evolution form (bit 0 of ``maxEvolutionLevel``)."""
        return _has_form_bit(self.max_evolution_level, EVOLUTION_BIT)

    @property
    def supports_hero(self) -> bool:
        """True if this card has a Hero form (bit 1 of ``maxEvolutionLevel``)."""
        return _has_form_bit(self.max_evolution_level, HERO_BIT)


class CardCatalogResponse(ClashBaseModel):
    """Top-level response from ``GET /cards``."""

    items: list[CardCatalogItem] = Field(default_factory=list)
    support_items: list[CardCatalogItem] = Field(default_factory=list, alias="supportItems")


class PlayerCard(ClashBaseModel):
    """Card owned by a player or used inside a battle deck."""

    id: int
    name: str
    level: int = Field(ge=1)
    max_level: int = Field(alias="maxLevel", ge=1)
    rarity: CardRarity | None = None
    count: int | None = Field(default=None, ge=0)
    elixir_cost: int | None = Field(default=None, alias="elixirCost", ge=0)
    star_level: int | None = Field(default=None, alias="starLevel", ge=0)
    evolution_level: int | None = Field(default=None, alias="evolutionLevel", ge=0)
    max_evolution_level: int | None = Field(default=None, alias="maxEvolutionLevel", ge=0)
    icon_urls: IconUrls | None = Field(default=None, alias="iconUrls")

    @field_validator("rarity", mode="before")
    @classmethod
    def _normalize_rarity(cls, value: object) -> object:
        return _coerce_rarity(value)

    @property
    def has_evolution(self) -> bool:
        """True if the player owns this card's Evolution (bit 0 of ``evolutionLevel``)."""
        return _has_form_bit(self.evolution_level, EVOLUTION_BIT)

    @property
    def has_hero(self) -> bool:
        """True if the player owns this card's Hero form (bit 1 of ``evolutionLevel``)."""
        return _has_form_bit(self.evolution_level, HERO_BIT)

    @property
    def supports_evolution(self) -> bool:
        """True if this card supports an Evolution (bit 0 of ``maxEvolutionLevel``)."""
        return _has_form_bit(self.max_evolution_level, EVOLUTION_BIT)

    @property
    def supports_hero(self) -> bool:
        """True if this card supports a Hero form (bit 1 of ``maxEvolutionLevel``)."""
        return _has_form_bit(self.max_evolution_level, HERO_BIT)

    @property
    def normalized_level(self) -> int | None:
        """Unified 1-16 level when ``rarity`` is present on this card payload."""
        if self.rarity is None:
            return None
        return normalize_card_level(self.level, self.max_level, self.rarity.value)

    def get_normalized_level(self, rarity: str | CardRarity | None = None) -> int:
        """Return unified 1-16 level using ``rarity`` override or ``self.rarity``."""
        resolved = rarity if rarity is not None else self.rarity
        if resolved is None:
            raise ValueError(
                f"Cannot normalize level for card {self.name!r} (id={self.id}) without rarity"
            )
        rarity_str = resolved.value if isinstance(resolved, CardRarity) else resolved
        return normalize_card_level(self.level, self.max_level, rarity_str)


class TowerTroop(PlayerCard):
    """Tower Troop (support card) owned by a player or used in battle."""


class BattleParticipant(ClashBaseModel):
    """Single participant entry inside ``team`` or ``opponent``."""

    tag: str
    name: str
    starting_trophies: int | None = Field(default=None, alias="startingTrophies")
    trophy_change: int | None = Field(default=None, alias="trophyChange")
    crowns: int = Field(ge=0)
    king_tower_hit_points: int | None = Field(default=None, alias="kingTowerHitPoints", ge=0)
    princess_towers_hit_points: list[int] = Field(
        default_factory=list,
        alias="princessTowersHitPoints",
    )
    clan: ClanSummary | None = None
    cards: list[PlayerCard] = Field(default_factory=list)
    support_cards: list[TowerTroop] = Field(default_factory=list, alias="supportCards")
    global_rank: int | None = Field(default=None, alias="globalRank")
    elixir_leaked: float | None = Field(default=None, alias="elixirLeaked", ge=0)

    @field_validator("princess_towers_hit_points", mode="before")
    @classmethod
    def _coerce_null_tower_hp_list(cls, value: object) -> object:
        return [] if value is None else value


class BattleLogEntry(ClashBaseModel):
    """Single battle entry returned by ``GET /players/{tag}/battlelog``."""

    type: str
    battle_time: str = Field(alias="battleTime")
    is_ladder_tournament: bool = Field(default=False, alias="isLadderTournament")
    arena: ArenaSummary | None = None
    game_mode: GameMode | None = Field(default=None, alias="gameMode")
    deck_selection: str | None = Field(default=None, alias="deckSelection")
    team: list[BattleParticipant] = Field(default_factory=list)
    opponent: list[BattleParticipant] = Field(default_factory=list)
    is_hosted_match: bool | None = Field(default=None, alias="isHostedMatch")
    league_number: int | None = Field(default=None, alias="leagueNumber")
    modifiers: list[Any] | None = None

    @property
    def battle_datetime(self) -> datetime:
        """Parse Clash Royale's compact UTC timestamp into an aware ``datetime``."""
        return datetime.strptime(self.battle_time, _BATTLE_TIME_FORMAT).replace(tzinfo=UTC)


class PlayerProfile(ClashBaseModel):
    """Player profile returned by ``GET /players/{tag}``."""

    tag: str
    name: str
    exp_level: int = Field(alias="expLevel", ge=1)
    king_tower_level: int | None = Field(default=None, alias="kingTowerLevel", ge=1)
    collection_level: int | None = Field(default=None, alias="collectionLevel", ge=0)
    trophies: int = Field(ge=0)
    best_trophies: int = Field(alias="bestTrophies", ge=0)
    wins: int = Field(ge=0)
    losses: int = Field(ge=0)
    battle_count: int = Field(alias="battleCount", ge=0)
    three_crown_wins: int = Field(default=0, alias="threeCrownWins", ge=0)
    clan: ClanSummary | None = None
    arena: ArenaSummary | None = None
    cards: list[PlayerCard] = Field(default_factory=list)
    support_cards: list[TowerTroop] = Field(default_factory=list, alias="supportCards")
    current_deck: list[PlayerCard] = Field(default_factory=list, alias="currentDeck")
    current_deck_support_cards: list[TowerTroop] = Field(
        default_factory=list,
        alias="currentDeckSupportCards",
    )
    current_favourite_card: CardReference | None = Field(
        default=None,
        alias="currentFavouriteCard",
    )
    current_path_of_legend_season_result: PathOfLegendResult | None = Field(
        default=None,
        alias="currentPathOfLegendSeasonResult",
    )
    best_path_of_legend_season_result: PathOfLegendResult | None = Field(
        default=None,
        alias="bestPathOfLegendSeasonResult",
    )
    badges: list[PlayerBadge] = Field(default_factory=list)

    @property
    def owned_evolutions(self) -> list[PlayerCard]:
        """All cards in the player's collection with an unlocked Evolution."""
        return [card for card in self.cards if card.has_evolution]

    @property
    def owned_heroes(self) -> list[PlayerCard]:
        """All cards in the player's collection with an unlocked Hero variant."""
        return [card for card in self.cards if card.has_hero]


class LeaderboardInfo(ClashBaseModel):
    """Metadata for an available leaderboard returned by ``GET /leaderboards``."""

    id: int
    name: str


class LeaderboardListResponse(ClashBaseModel):
    """Top-level response from ``GET /leaderboards``."""

    items: list[LeaderboardInfo] = Field(default_factory=list)


class LeaderboardPlayer(ClashBaseModel):
    """Ranked player entry returned by ``GET /leaderboard/{leaderboardId}``."""

    tag: str
    name: str
    rank: int = Field(ge=1)
    score: int | None = None
    trophies: int | None = None
    elo_rating: int | None = Field(default=None, alias="eloRating")
    exp_level: int | None = Field(default=None, alias="expLevel", ge=1)
    clan: ClanSummary | None = None


class LeaderboardPlayersResponse(ClashBaseModel):
    """Top-level response from ``GET /leaderboard/{leaderboardId}``."""

    items: list[LeaderboardPlayer] = Field(default_factory=list)


__all__ = [
    "EVOLUTION_BIT",
    "HERO_BIT",
    "RARITY_LEVEL_OFFSETS",
    "UNIFIED_MAX_LEVEL",
    "ArenaSummary",
    "BattleLogEntry",
    "BattleParticipant",
    "CardCatalogItem",
    "CardCatalogResponse",
    "CardRarity",
    "CardReference",
    "ClanSummary",
    "GameMode",
    "IconUrls",
    "LeaderboardInfo",
    "LeaderboardListResponse",
    "LeaderboardPlayer",
    "LeaderboardPlayersResponse",
    "PathOfLegendResult",
    "PlayerCard",
    "PlayerProfile",
    "TowerTroop",
    "normalize_card_level",
]

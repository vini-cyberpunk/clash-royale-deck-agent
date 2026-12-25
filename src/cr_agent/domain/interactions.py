"""Fatal Clash Royale level-interaction breakpoint engine."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from cr_agent.domain.cards import get_card_metadata

# Fireball +1 one-shot victims (deficit >= 1).
FIREBALL_ONE_SHOT_VICTIMS: Final[frozenset[int]] = frozenset({
    26000014,  # Musketeer
    26000042,  # Electro Wizard
    26000017,  # Wizard
    26000023,  # Ice Wizard
    26000028,  # Three Musketeers
    26000007,  # Witch
    26000048,  # Night Witch
    26000083,  # Mother Witch
    26000062,  # Magic Archer
    26000057,  # Flying Machine
    26000052,  # Zappies
})

# Zap / Giant Snowball +1 one-shot victims (deficit >= 1).
ZAP_ONE_SHOT_VICTIMS: Final[frozenset[int]] = frozenset({
    28000004,  # Goblin Barrel
    26000041,  # Goblin Gang
    26000002,  # Goblins
    26000019,  # Spear Goblins
})

# Offensive spell kill-threshold misses when spell is >= 1 level below target.
SPELL_THRESHOLD_MISSES: Final[dict[int, str]] = {
    28000011: "fails to kill Lv{target} Princess / Dart Goblin",  # The Log
    28000000: (
        "fails to kill Lv{target} Mother Witch / Flying Machine / Zappies / Magic Archer"
    ),  # Fireball
    28000001: "fails to kill Lv{target} Firecracker / Archers / Guards shields",  # Arrows
    28000008: "fails to clear Lv{target} Bats / Skeletons / Spear Goblins",  # Zap
    28000017: "fails to clear Lv{target} Bats / Skeletons / Spear Goblins",  # Giant Snowball
}

BREAKPOINT_DECAY_RATE: Final[float] = 0.08


class BreakpointAlert(BaseModel):
    """Single level-flip interaction alert for an under-leveled card."""

    model_config = ConfigDict(frozen=True)

    card_id: int
    card_name: str
    player_level: int
    target_level: int
    severity: Literal["critical", "warning"]
    summary: str
    penalty: float = Field(ge=0.0)


class BreakpointReport(BaseModel):
    """Aggregated fatal level-breakpoint report for an 8-card deck."""

    model_config = ConfigDict(frozen=True)

    alerts: tuple[BreakpointAlert, ...] = ()
    total_penalty: float = Field(default=0.0, ge=0.0)
    critical_count: int = Field(default=0, ge=0)


def _alert_penalty(deficit: float) -> float:
    return min(2.0, 1.0 + 0.5 * max(0.0, deficit - 1.0))


def analyze_deck_breakpoints(
    card_ids: Sequence[int],
    player_levels: Mapping[int, int],
    target_level: float,
) -> BreakpointReport:
    """Detect fatal ``-1+`` Clash Royale spell/troop level-flip interactions."""
    alerts: list[BreakpointAlert] = []
    seen_ids: set[int] = set()

    for raw_cid in card_ids:
        card_id = int(raw_cid)
        if card_id in seen_ids:
            continue
        seen_ids.add(card_id)

        player_lvl = player_levels.get(card_id)
        if player_lvl is None:
            continue
        deficit = target_level - float(player_lvl)
        if deficit < 1.0 - 1e-9:
            continue

        target_int = max(player_lvl + 1, round(target_level))
        card_name = get_card_metadata(card_id).name
        penalty = _alert_penalty(deficit)

        if card_id in FIREBALL_ONE_SHOT_VICTIMS:
            alerts.append(
                BreakpointAlert(
                    card_id=card_id,
                    card_name=card_name,
                    player_level=player_lvl,
                    target_level=target_int,
                    severity="critical",
                    summary=f"{card_name} Lv{player_lvl} dies to Lv{target_int} Fireball",
                    penalty=penalty,
                )
            )
        elif card_id in ZAP_ONE_SHOT_VICTIMS:
            alerts.append(
                BreakpointAlert(
                    card_id=card_id,
                    card_name=card_name,
                    player_level=player_lvl,
                    target_level=target_int,
                    severity="critical",
                    summary=(
                        f"{card_name} Lv{player_lvl} gets one-shot by Lv{target_int} Zap/Snowball"
                    ),
                    penalty=penalty,
                )
            )
        elif card_id in SPELL_THRESHOLD_MISSES:
            # Lv15 Arrows (537 dmg) still kills Lv16 Barrel/Firecracker/Archers/Princess.
            if card_id == 28000001 and deficit < 2.0 - 1e-9:
                continue
            detail = SPELL_THRESHOLD_MISSES[card_id].format(target=target_int)
            alerts.append(
                BreakpointAlert(
                    card_id=card_id,
                    card_name=card_name,
                    player_level=player_lvl,
                    target_level=target_int,
                    severity="critical",
                    summary=f"{card_name} Lv{player_lvl} {detail}",
                    penalty=penalty,
                )
            )

    total_penalty = sum(alert.penalty for alert in alerts)
    critical_count = sum(1 for alert in alerts if alert.severity == "critical")
    return BreakpointReport(
        alerts=tuple(alerts),
        total_penalty=round(total_penalty, 4),
        critical_count=critical_count,
    )


__all__ = [
    "BREAKPOINT_DECAY_RATE",
    "FIREBALL_ONE_SHOT_VICTIMS",
    "SPELL_THRESHOLD_MISSES",
    "ZAP_ONE_SHOT_VICTIMS",
    "BreakpointAlert",
    "BreakpointReport",
    "analyze_deck_breakpoints",
]

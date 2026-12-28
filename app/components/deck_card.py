"""Clean, player-first deck card and opponent dossier renderers."""

from __future__ import annotations

import html

import streamlit as st

from components.data import resolve_image_url
from cr_agent.domain.cards import TOWER_TROOP_NAMES, get_card_metadata
from cr_agent.ml.matchups import MatchupReport
from cr_agent.optimizer.scout import OpponentDossier, format_scouted_deck_label
from cr_agent.optimizer.solver import order_deck_slots
from cr_agent.scoring.evaluator import DeckScoreBreakdown, ScoringMode


def _plain_status_line(
    deck: DeckScoreBreakdown,
    target_level: int,
) -> tuple[str, str]:
    """Return ``(css_class, plain_english_text)`` summarizing deck readiness."""
    bp_report = deck.breakpoint_report
    if bp_report is not None and bp_report.critical_count > 0:
        bp_cards = list(
            dict.fromkeys(f"{a.card_name} Lv{a.player_level}" for a in bp_report.alerts)
        )
        preview = ", ".join(bp_cards[:2])
        if len(bp_cards) > 2:
            preview += f" +{len(bp_cards) - 2} more"
        return "bad", f"⚠️ Upgrade first (vs Lv{target_level}): {preview}"

    syn_report = deck.synergy_report
    if syn_report is not None and syn_report.anti_synergies:
        top_anti = syn_report.anti_synergies[0]
        lowered = top_anti.lower()
        if "small spell" in lowered:
            note = "No small spell — play carefully vs swarm/bait"
        elif "heavy elixir" in lowered:
            note = "Heavy cycle — weak vs fast bait"
        elif "reset or defensive building" in lowered:
            note = "No reset card or building"
        elif "tank killer" in lowered:
            note = "Light tank defense"
        elif "brick risk" in lowered:
            note = f"{syn_report.brick_probability * 100:.0f}% heavy starting-hand risk"
        elif "air defense" in lowered:
            note = "Light air defense"
        elif "win condition" in lowered:
            note = "No primary tower threat"
        else:
            note = top_anti
        return "warn", f"⚡ {note}"

    return "ok", "✅ Ready to play — no key level misses"


def _synergy_label(score: float) -> str:
    if score >= 0.62:
        return "Strong"
    if score >= 0.48:
        return "Solid"
    if score >= 0.36:
        return "Decent"
    return "Risky"


def render_deck_card_html(
    deck: DeckScoreBreakdown,
    ordered_ids: tuple[int, ...],
    player_levels: dict[int, int],
    tower_levels: dict[int, int],
    icon_map: dict[int, dict[str, str]],
    *,
    target_level: int = 16,
    slot_label: str | None = None,
    boost_min_level: int | None = None,
    est_meta_wr: float | None = None,
) -> str:
    safe_name = html.escape(deck.name)
    safe_arch = html.escape(deck.archetype.value.replace("_", " "))
    tower_name = TOWER_TROOP_NAMES.get(deck.tower_troop_id, f"Tower {deck.tower_troop_id}")
    if deck.tower_troop_id in tower_levels:
        tower_name = f"{tower_name} Lv{tower_levels[deck.tower_troop_id]}"
    safe_tower = html.escape(tower_name)
    tower_url = resolve_image_url(icon_map.get(deck.tower_troop_id, {}).get("medium"), None)
    tower_img = (
        f'<img class="cr-tower-icon" src="{html.escape(tower_url)}" alt="{safe_tower}" />'
        if tower_url
        else ""
    )

    wr_html = ""
    if est_meta_wr is not None:
        wr_pct = round(est_meta_wr * 100)
        wr_cls = "ok" if wr_pct >= 50 else ("warn" if wr_pct >= 42 else "bad")
        wr_html = f'<span class="cr-wr-pill {wr_cls}">Est. {wr_pct}% vs meta</span>'

    status_cls, status_text = _plain_status_line(deck, target_level)

    tiles_html: list[str] = []
    for slot_idx, cid in enumerate(ordered_ids):
        meta = get_card_metadata(cid)
        safe_card = html.escape(meta.name)
        urls = icon_map.get(cid, {})
        is_evo = cid in deck.active_evolutions
        is_hero = cid in deck.active_heroes
        is_champ = meta.is_champion

        tile_cls = "cr-card-tile"
        pill_html = ""
        base_url = urls.get("medium") or None
        img_url: str | None = base_url
        if slot_idx == 0 and is_evo:
            tile_cls += " evo"
            pill_html = '<span class="cr-form-pill evo">EVO</span>'
            img_url = urls.get("evo") or base_url
        elif slot_idx == 1 and is_hero:
            tile_cls += " hero"
            pill_html = '<span class="cr-form-pill hero">HERO</span>'
            img_url = urls.get("hero") or base_url
        elif slot_idx == 1 and is_champ:
            tile_cls += " hero"
            pill_html = '<span class="cr-form-pill hero">CHAMP</span>'
        elif slot_idx == 2 and is_evo:
            tile_cls += " evo"
            pill_html = '<span class="cr-form-pill evo">WILD</span>'
            img_url = urls.get("evo") or base_url
        elif slot_idx == 2 and is_hero:
            tile_cls += " hero"
            pill_html = '<span class="cr-form-pill hero">WILD</span>'
            img_url = urls.get("hero") or base_url
        elif slot_idx == 2 and is_champ:
            tile_cls += " hero"
            pill_html = '<span class="cr-form-pill hero">WILD</span>'

        resolved_img = resolve_image_url(img_url, base_url)
        if resolved_img:
            media_html = (
                f'<img class="cr-card-img" loading="lazy" '
                f'src="{html.escape(resolved_img)}" alt="{safe_card}" />'
            )
        else:
            initials = html.escape(meta.name[:2].upper())
            media_html = f'<div class="cr-card-fallback">{initials}</div>'

        lv_cls = "cr-lv-badge"
        if cid in player_levels:
            real_lv = player_levels[cid]
            if boost_min_level is not None and real_lv < boost_min_level:
                lv_text = f"Lv {boost_min_level}↑"
            else:
                lv_text = f"Lv {real_lv}"
                if real_lv <= target_level - 2:
                    lv_cls += " low"
        else:
            lv_text = "Lv ?"
        tiles_html.append(
            f'<div class="{tile_cls}">'
            f"{pill_html}"
            f"{media_html}"
            f'<div class="{lv_cls}">{html.escape(lv_text)}</div>'
            f'<div class="cr-card-caption">{safe_card}</div>'
            "</div>"
        )

    slot_label_html = (
        f'<div class="cr-slot-label">{html.escape(slot_label)}</div>' if slot_label else ""
    )

    return (
        '<div class="cr-deck-box">'
        f"{slot_label_html}"
        '<div class="cr-deck-head">'
        f'<div class="cr-deck-name">{safe_name}'
        f'<span class="cr-arch-pill">{safe_arch}</span></div>'
        f'<div class="cr-q-badge">{deck.total_score:.0f}/100</div>'
        "</div>"
        f'<div class="cr-deck-meta">'
        f"<span>💧 {deck.avg_elixir:.2f}</span>"
        f"<span>{tower_img}{safe_tower}</span>"
        f"{wr_html}"
        "</div>"
        f'<div class="cr-status-line {status_cls}">{html.escape(status_text)}</div>'
        f'<div class="cr-card-grid">{"".join(tiles_html)}</div>'
        "</div>"
    )


def render_deck_details_expander(
    deck: DeckScoreBreakdown,
    matchup_report: MatchupReport | None,
    mode: ScoringMode,
    personalization_strength: float = 0.0,
) -> None:
    with st.expander("Details & Matchups", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Meta Rank", f"{round(deck.meta_score * 100)}%")
        c2.metric("Card Levels", f"{round(deck.level_score * 100)}%")
        c3.metric("Evos & Tower", f"{round(deck.evo_tower_score * 100)}%")
        c4.metric("Synergy", _synergy_label(deck.synergy_score))

        if (
            mode not in (ScoringMode.GENERAL, ScoringMode.HIGH_LADDER)
            or personalization_strength > 0.0
        ):
            st.caption(f"Playstyle fit: **{round(deck.affinity_score * 100)}%**")

        bp = deck.breakpoint_report
        if bp is not None and bp.alerts:
            st.markdown("**Key Level Interactions**")
            for alert in bp.alerts:
                st.markdown(f"- {alert.summary}")

        syn = deck.synergy_report
        if syn is not None:
            st.caption(
                f"4-card cycle: **{syn.four_card_cycle_cost:.1f} elixir** · "
                f"Heavy-hand risk: **{syn.brick_probability * 100:.0f}%** · "
                f"Deck checks: **{len(syn.checks_passed)}/7**"
            )
            if syn.motifs:
                st.markdown("Strengths: " + " · ".join(f"`{m}`" for m in syn.motifs))
            if syn.anti_synergies:
                for anti in syn.anti_synergies:
                    st.warning(anti)

        if matchup_report is not None and matchup_report.archetype_matchups:
            best_str = ", ".join(
                f"{m.archetype.value.replace('_', ' ').title()} ({m.win_probability:.0%})"
                for m in matchup_report.best_matchups
            )
            worst_str = ", ".join(
                f"{m.archetype.value.replace('_', ' ').title()} ({m.win_probability:.0%})"
                for m in matchup_report.hardest_counters
            )
            st.markdown(f"**Good vs:** {best_str}")
            st.markdown(f"**Tough vs:** {worst_str}")


def render_single_deck_tile(
    deck: DeckScoreBreakdown,
    copy_url: str,
    player_levels: dict[int, int],
    tower_levels: dict[int, int],
    icon_map: dict[int, dict[str, str]],
    mode: ScoringMode,
    *,
    target_level: int = 16,
    slot_label: str | None = None,
    matchup_report: MatchupReport | None = None,
    personalization_strength: float = 0.0,
    boost_min_level: int | None = None,
    est_meta_wr: float | None = None,
) -> None:
    ordered_ids = order_deck_slots(
        deck.card_ids,
        active_evolutions=deck.active_evolutions,
        active_heroes=deck.active_heroes,
        champion_ids=[cid for cid in deck.card_ids if get_card_metadata(cid).is_champion],
    )
    st.markdown(
        render_deck_card_html(
            deck,
            ordered_ids,
            player_levels,
            tower_levels,
            icon_map,
            target_level=target_level,
            slot_label=slot_label,
            boost_min_level=boost_min_level,
            est_meta_wr=est_meta_wr,
        ),
        unsafe_allow_html=True,
    )
    st.link_button("Copy Deck to Clash Royale", copy_url, width="stretch")
    render_deck_details_expander(deck, matchup_report, mode, personalization_strength)


def render_opponent_dossier_html(dossier: OpponentDossier) -> str:
    safe_name = html.escape(dossier.name)
    safe_tag = html.escape(dossier.tag)
    tower_label = (
        TOWER_TROOP_NAMES.get(
            dossier.preferred_tower_troop_id, f"Tower {dossier.preferred_tower_troop_id}"
        )
        if dossier.preferred_tower_troop_id is not None
        else "Unknown"
    )
    sig_names = ", ".join(get_card_metadata(cid).name for cid in dossier.signature_cards)
    sig_html = (
        f'<div class="cr-deck-meta"><span>Key cards: {html.escape(sig_names)}</span></div>'
        if sig_names
        else ""
    )

    deck_rows: list[str] = []
    for idx, deck in enumerate(dossier.top_decks):
        label = html.escape(format_scouted_deck_label(deck, idx))
        cards_text = html.escape(", ".join(deck.card_names))
        wr = (deck.wins / deck.games_seen) * 100.0 if deck.games_seen else 0.0
        t_name = html.escape(TOWER_TROOP_NAMES.get(deck.tower_troop_id, "Tower Princess"))
        deck_rows.append(
            '<div class="cr-dossier-deck">'
            f"<strong>{label}</strong> · {deck.games_seen}g ({wr:.0f}% W) · {t_name}"
            f"<br /><span>{cards_text}</span>"
            "</div>"
        )
    if not deck_rows:
        deck_rows.append(
            '<div class="cr-dossier-deck">No recent standard 1v1 or current deck found.</div>'
        )

    return (
        '<div class="cr-dossier-box">'
        '<div class="cr-dossier-head">'
        f'<div class="cr-dossier-name">🎯 {safe_name} ({safe_tag})</div>'
        f'<div class="cr-kpi-chip">🏆 {dossier.trophies:,} · {html.escape(tower_label)}</div>'
        "</div>"
        f"{sig_html}"
        f'{"".join(deck_rows)}'
        "</div>"
    )

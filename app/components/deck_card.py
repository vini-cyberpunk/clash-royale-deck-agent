"""Clean, player-first deck card and opponent dossier renderers."""

from __future__ import annotations

import html
from typing import TYPE_CHECKING

import streamlit as st

from components.data import prefetch_image_urls, resolve_image_url
from cr_agent.domain.cards import TOWER_TROOP_NAMES, get_card_metadata
from cr_agent.scoring.evaluator import DeckScoreBreakdown, ScoringMode

if TYPE_CHECKING:
    from cr_agent.ml.matchups import MatchupReport
    from cr_agent.optimizer.scout import CounterLineupResult, OpponentDossier, ScoutedDeck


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


def _format_provenance_signal(
    deck: DeckScoreBreakdown,
    *,
    is_war_context: bool = False,
) -> tuple[str, str, str | None]:
    """Return ``(pill_css_cls, pill_label, detail_line_or_none)`` for trust signals."""
    war_suffix = (
        f" · {deck.war_matches} war"
        if deck.war_matches is not None and deck.war_matches > 0
        else ""
    )
    if deck.source_label == "custom":
        label = "Custom Fallback" if is_war_context else "Custom Built"
        return "custom", label, "Synthesized collection-gap deck (no direct match history)"

    if deck.source_label == "1-swap":
        if deck.unique_players is not None and deck.matches > 0:
            detail = (
                f"Safe 1-Swap from {deck.unique_players} players · "
                f"{deck.matches:,} matches{war_suffix}"
            )
        elif deck.matches > 0:
            detail = f"Safe 1-Swap · {deck.matches:,} matches{war_suffix}"
        else:
            detail = None
        return "swap", "Safe 1-Swap", detail

    tier = deck.adoption_tier
    if tier == "proven" and deck.unique_players is not None:
        return (
            "proven",
            f"Proven Meta · {deck.unique_players} players · {deck.matches:,} matches{war_suffix}",
            None,
        )
    if tier == "emerging" and deck.unique_players is not None:
        return (
            "emerging",
            f"Emerging · {deck.unique_players} players · {deck.matches:,} matches{war_suffix}",
            None,
        )
    if tier == "experimental" and deck.unique_players is not None:
        return (
            "experimental",
            f"Experimental · {deck.unique_players} players · {deck.matches:,} matches{war_suffix}",
            None,
        )
    if deck.matches > 0:
        if deck.matches >= 40:
            return "proven", f"Proven Meta · {deck.matches:,} matches{war_suffix}", None
        return "emerging", f"Low Sample · {deck.matches:,} matches{war_suffix}", None
    return "meta", "Meta", None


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
    display_fixed_level: int | None = None,
    est_meta_wr: float | None = None,
    is_war_context: bool = False,
) -> str:
    safe_name = html.escape(deck.name)
    safe_arch = html.escape(deck.archetype.value.replace("_", " "))
    tower_name = TOWER_TROOP_NAMES.get(deck.tower_troop_id, f"Tower {deck.tower_troop_id}")
    if display_fixed_level is not None:
        tower_name = f"{tower_name} Lv{display_fixed_level}"
    elif deck.tower_troop_id in tower_levels:
        real_tt_lv = tower_levels[deck.tower_troop_id]
        if boost_min_level is not None and real_tt_lv < boost_min_level:
            tower_name = f"{tower_name} Lv {boost_min_level}↑"
        else:
            tower_name = f"{tower_name} Lv{real_tt_lv}"
    safe_tower = html.escape(tower_name)
    tower_url = resolve_image_url(icon_map.get(deck.tower_troop_id, {}).get("medium"), None)
    tower_img = (
        f'<img class="cr-tower-icon" src="{html.escape(tower_url)}" alt="{safe_tower}" />'
        if tower_url
        else ""
    )

    wr_html = ""
    show_wr_pill = est_meta_wr is not None and not (
        deck.level_score >= 0.90
        and deck.meta_score >= 0.70
        and deck.source_label == "meta"
        and est_meta_wr < 0.47
    )
    if show_wr_pill and est_meta_wr is not None:
        wr_pct = round(est_meta_wr * 100)
        wr_cls = "ok" if wr_pct >= 50 else ("warn" if wr_pct >= 42 else "bad")
        wr_html = f'<span class="cr-wr-pill {wr_cls}">Est. {wr_pct}% vs meta</span>'

    status_cls, status_text = _plain_status_line(deck, target_level)

    probe_pairs: list[tuple[str | None, str | None]] = [
        (icon_map.get(deck.tower_troop_id, {}).get("medium"), None)
    ]
    for slot_idx, cid in enumerate(ordered_ids):
        urls = icon_map.get(cid, {})
        base_url = urls.get("medium") or None
        img_url = base_url
        if slot_idx == 0 and cid in deck.active_evolutions:
            img_url = urls.get("evo") or base_url
        elif slot_idx == 1 and cid in deck.active_heroes:
            img_url = urls.get("hero") or base_url
        elif slot_idx == 2 and cid in deck.active_evolutions:
            img_url = urls.get("evo") or base_url
        elif slot_idx == 2 and cid in deck.active_heroes:
            img_url = urls.get("hero") or base_url
        probe_pairs.append((img_url, base_url))
    prefetch_image_urls(probe_pairs)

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
        tile_img_url: str | None = base_url
        if slot_idx == 0 and is_evo:
            tile_cls += " evo"
            pill_html = '<span class="cr-form-pill evo">EVO</span>'
            tile_img_url = urls.get("evo") or base_url
        elif slot_idx == 1 and is_hero:
            tile_cls += " hero"
            pill_html = '<span class="cr-form-pill hero">HERO</span>'
            tile_img_url = urls.get("hero") or base_url
        elif slot_idx == 1 and is_champ:
            tile_cls += " hero"
            pill_html = '<span class="cr-form-pill hero">CHAMP</span>'
        elif slot_idx == 2 and is_evo:
            tile_cls += " evo"
            pill_html = '<span class="cr-form-pill evo">WILD</span>'
            tile_img_url = urls.get("evo") or base_url
        elif slot_idx == 2 and is_hero:
            tile_cls += " hero"
            pill_html = '<span class="cr-form-pill hero">WILD</span>'
            tile_img_url = urls.get("hero") or base_url
        elif slot_idx == 2 and is_champ:
            tile_cls += " hero"
            pill_html = '<span class="cr-form-pill hero">WILD</span>'

        resolved_img = resolve_image_url(tile_img_url, base_url)
        if resolved_img:
            media_html = (
                f'<img class="cr-card-img" loading="lazy" '
                f'src="{html.escape(resolved_img)}" alt="{safe_card}" />'
            )
        else:
            initials = html.escape(meta.name[:2].upper())
            media_html = f'<div class="cr-card-fallback">{initials}</div>'

        lv_cls = "cr-lv-badge"
        if display_fixed_level is not None:
            lv_text = f"Lv {display_fixed_level}"
        elif cid in player_levels:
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
    src_cls, src_label, prov_detail = _format_provenance_signal(
        deck,
        is_war_context=is_war_context,
    )
    source_pill_html = (
        f'<span class="cr-src-pill {src_cls}">{html.escape(src_label)}</span>'
    )
    prov_line_html = (
        f'<div class="cr-prov-line">{html.escape(prov_detail)}</div>'
        if prov_detail
        else ""
    )

    return (
        '<div class="cr-deck-box">'
        f"{slot_label_html}"
        '<div class="cr-deck-head">'
        f'<div class="cr-deck-name">{safe_name}'
        f'<span class="cr-arch-pill">{safe_arch}</span>{source_pill_html}</div>'
        f'<div class="cr-q-badge">{deck.total_score:.0f}/100</div>'
        "</div>"
        f'<div class="cr-deck-meta">'
        f"<span>💧 {deck.avg_elixir:.2f}</span>"
        f"<span>{tower_img}{safe_tower}</span>"
        f"{wr_html}"
        "</div>"
        f"{prov_line_html}"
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

        if deck.matches > 0 or deck.unique_players is not None:
            prov_bits = [f"Matches: **{deck.matches:,}**"]
            if deck.unique_players is not None:
                prov_bits.append(f"Players: **{deck.unique_players}**")
            if deck.top_player_share is not None:
                prov_bits.append(f"Top player share: **{deck.top_player_share:.0%}**")
            if deck.war_matches is not None and deck.war_matches > 0:
                prov_bits.append(f"War matches: **{deck.war_matches}**")
            if deck.adoption_tier is not None and deck.adoption_tier != "unknown":
                prov_bits.append(f"Tier: **{deck.adoption_tier.title()}**")
            st.caption(" · ".join(prov_bits))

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
    display_fixed_level: int | None = None,
    est_meta_wr: float | None = None,
    is_war_context: bool = False,
) -> None:
    from cr_agent.optimizer.solver import order_deck_slots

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
            display_fixed_level=display_fixed_level,
            est_meta_wr=est_meta_wr,
            is_war_context=is_war_context,
        ),
        unsafe_allow_html=True,
    )
    st.link_button("Copy Deck to Clash Royale", copy_url, width="stretch")
    render_deck_details_expander(deck, matchup_report, mode, personalization_strength)


def _format_form_tags(deck: ScoutedDeck) -> str:
    tags: list[str] = []
    if deck.active_evolutions:
        evo_names = ", ".join(get_card_metadata(c).name for c in deck.active_evolutions)
        tags.append(f"Evo: {evo_names}")
    if deck.active_heroes:
        hero_names = ", ".join(get_card_metadata(c).name for c in deck.active_heroes)
        tags.append(f"Hero: {hero_names}")
    return " · ".join(tags)


def render_opponent_dossier_html(
    dossier: OpponentDossier,
    *,
    highlight_index: int | None = None,
) -> str:
    from cr_agent.optimizer.scout import format_scouted_deck_label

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
        form_info = _format_form_tags(deck)
        form_html = f" · <em>{html.escape(form_info)}</em>" if form_info else ""
        cls = "cr-dossier-deck targeted" if highlight_index == idx else "cr-dossier-deck"
        target_pill = " · 🎯 TARGET" if highlight_index == idx else ""
        deck_rows.append(
            f'<div class="{cls}">'
            f"<strong>{label}</strong>{target_pill} · "
            f"{deck.games_seen}g ({wr:.0f}% W) · {t_name}{form_html}"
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


def render_target_deck_html(
    deck: ScoutedDeck,
    icon_map: dict[int, dict[str, str]],
    *,
    label: str = "Target Deck",
    display_level: int | None = None,
) -> str:
    """Render a compact visual preview of an opponent's single target deck."""
    from cr_agent.optimizer.scout import format_scouted_deck_label
    from cr_agent.optimizer.solver import order_deck_slots

    ordered_ids = order_deck_slots(
        deck.card_ids,
        active_evolutions=deck.active_evolutions,
        active_heroes=deck.active_heroes,
        champion_ids=[cid for cid in deck.card_ids if get_card_metadata(cid).is_champion],
    )
    tower_name = TOWER_TROOP_NAMES.get(deck.tower_troop_id, f"Tower {deck.tower_troop_id}")
    if display_level is not None:
        tower_name = f"{tower_name} Lv{display_level}"
    safe_arch = html.escape(deck.archetype.value.replace("_", " "))
    safe_title = html.escape(format_scouted_deck_label(deck, 0).removeprefix("#1 "))
    tiles: list[str] = []
    for slot_idx, cid in enumerate(ordered_ids):
        meta = get_card_metadata(cid)
        safe_card = html.escape(meta.name)
        urls = icon_map.get(cid, {})
        is_evo = cid in deck.active_evolutions
        is_hero = cid in deck.active_heroes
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
        elif slot_idx == 1 and meta.is_champion:
            tile_cls += " hero"
            pill_html = '<span class="cr-form-pill hero">CHAMP</span>'
        elif slot_idx == 2 and is_evo:
            tile_cls += " evo"
            pill_html = '<span class="cr-form-pill evo">WILD</span>'
            img_url = urls.get("evo") or base_url
        elif slot_idx == 2 and (is_hero or meta.is_champion):
            tile_cls += " hero"
            pill_html = '<span class="cr-form-pill hero">WILD</span>'
            if is_hero:
                img_url = urls.get("hero") or base_url
        resolved_img = resolve_image_url(img_url, base_url)
        if resolved_img:
            media_html = (
                f'<img class="cr-card-img" loading="lazy" '
                f'src="{html.escape(resolved_img)}" alt="{safe_card}" />'
            )
        else:
            media_html = f'<div class="cr-card-fallback">{html.escape(meta.name[:2].upper())}</div>'
        lv_html = (
            f'<div class="cr-lv-badge">Lv {display_level}</div>'
            if display_level is not None
            else ""
        )
        tiles.append(
            f'<div class="{tile_cls}">{pill_html}{media_html}{lv_html}'
            f'<div class="cr-card-caption">{safe_card}</div></div>'
        )
    return (
        '<div class="cr-dossier-box">'
        f'<div class="cr-slot-label">{html.escape(label)}</div>'
        '<div class="cr-deck-head">'
        f'<div class="cr-deck-name">{safe_title}<span class="cr-arch-pill">{safe_arch}</span></div>'
        f'<div class="cr-kpi-chip">{html.escape(tower_name)}</div>'
        "</div>"
        f'<div class="cr-card-grid">{"".join(tiles)}</div>'
        "</div>"
    )


def render_duel_assignment_html(counter_result: CounterLineupResult) -> str:
    """Render optimal 1-to-1 Duel pairing plan plus a color-coded matchup matrix."""
    from cr_agent.optimizer.scout import format_scouted_deck_label

    if not counter_result.assignments:
        return ""
    opp_labels = [
        format_scouted_deck_label(opp, idx)
        for idx, opp in enumerate(counter_result.dossier.top_decks)
    ]
    rows_html: list[str] = []
    for p in counter_result.assignments:
        pill_cls = "good" if p.win_prob >= 0.54 else ("even" if p.win_prob >= 0.48 else "bad")
        rows_html.append(
            '<div class="cr-pairing-row">'
            f"<span><strong>Duel Deck #{p.your_deck_index + 1}</strong> "
            f"({html.escape(p.your_deck_name)})"
            '<span class="cr-pairing-arrow">→</span>'
            f"vs <strong>{html.escape(p.opponent_deck_label)}</strong></span>"
            f'<span class="cr-counter-pill {pill_cls}" style="margin:0;">'
            f"{p.win_prob:.0%} Est.</span>"
            "</div>"
        )

    matrix_html = ""
    if opp_labels and counter_result.decks:
        header_cells = "".join(
            f"<th>{html.escape(lbl)}</th>" for lbl in opp_labels
        )
        body_rows: list[str] = []
        for idx, c_deck in enumerate(counter_result.decks):
            cells: list[str] = []
            for opp_j, opp_lbl in enumerate(opp_labels):
                wp = c_deck.per_opponent_deck_probs.get(opp_lbl)
                if wp is None:
                    cells.append("<td>—</td>")
                    continue
                cls = "good" if wp >= 0.54 else ("even" if wp >= 0.48 else "bad")
                if c_deck.assigned_opponent_index == opp_j:
                    cls += " assigned"
                    mark = " ★"
                else:
                    mark = ""
                cells.append(f'<td class="cr-matrix-cell {cls}">{wp:.0%}{mark}</td>')
            row_title = html.escape(f"#{idx + 1} {c_deck.breakdown.name}")
            body_rows.append(
                f'<tr><th class="row-head">{row_title}</th>{"".join(cells)}</tr>'
            )
        matrix_html = (
            '<div class="cr-matrix-wrap">'
            '<table class="cr-matrix-table">'
            f"<thead><tr><th>Your Deck \\ Opp Deck</th>{header_cells}</tr></thead>"
            f"<tbody>{''.join(body_rows)}</tbody>"
            "</table></div>"
        )

    return (
        '<div class="cr-pairing-box">'
        '<div class="cr-pairing-title">'
        "🎯 Recommended Duel Matchups (Who Plays Whom · ★ Best Pair)</div>"
        f'{"".join(rows_html)}'
        f"{matrix_html}"
        "</div>"
    )

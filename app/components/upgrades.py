"""Clean, scannable Upgrade, F2P Staple, and Evo/Hero Unlock renderers."""

from __future__ import annotations

import html

import streamlit as st

from components.data import resolve_image_url
from cr_agent.models.clash import CardRarity
from cr_agent.optimizer.advisor import CardUpgradeROI, FormUnlockROI, UpgradeRoadmap

_RARITY_LABELS: dict[str, CardRarity] = {
    "Common": CardRarity.COMMON,
    "Rare": CardRarity.RARE,
    "Epic": CardRarity.EPIC,
    "Legendary": CardRarity.LEGENDARY,
    "Champion": CardRarity.CHAMPION,
}


def render_roi_card_html(
    roi: CardUpgradeROI,
    rank: int,
    icon_map: dict[int, dict[str, str]],
    *,
    f2p_mode: bool = False,
) -> str:
    safe_name = html.escape(roi.card_name)
    rarity_cls = html.escape(roi.rarity.value)
    img_url = resolve_image_url(icon_map.get(roi.card_id, {}).get("medium"), None)
    if img_url:
        art_html = f'<img loading="lazy" src="{html.escape(img_url)}" alt="{safe_name}" />'
    else:
        art_html = f'<div class="cr-card-fallback">{html.escape(roi.card_name[:2].upper())}</div>'

    if f2p_mode:
        delta_cls = "cr-roi-delta" if roi.f2p_value_score >= 55.0 else "cr-roi-delta neutral"
        delta_label = f"{roi.f2p_value_score:.0f}/100 Value"
    elif roi.delta_q_set > 0.0:
        delta_cls = "cr-roi-delta"
        delta_label = f"+{roi.delta_q_set:.2f} pts"
    else:
        delta_cls = "cr-roi-delta neutral"
        delta_label = "Meta staple"

    progress_html = ""
    if roi.copies_needed_next > 0:
        pct = min(100, round(100.0 * roi.owned_copies / roi.copies_needed_next))
        fill_cls = (
            "cr-roi-progress-fill ready"
            if roi.copies_short_next == 0
            else "cr-roi-progress-fill"
        )
        next_lv = roi.current_level + 1
        short_text = (
            "✅ Ready" if roi.copies_short_next == 0 else f"{roi.copies_short_next:,} short"
        )
        gold_note = f"{roi.gold_next:,} Gold"
        if roi.target_level > next_lv and roi.gold_target > roi.gold_next:
            gold_note += f" (Lv{roi.target_level}: {roi.gold_target:,})"
        progress_html = (
            '<div class="cr-roi-progress-label">'
            f"<span>Lv{next_lv}: <strong>{roi.owned_copies:,}/{roi.copies_needed_next:,}</strong> "
            f"({html.escape(short_text)})</span>"
            f"<span>🪙 {html.escape(gold_note)}</span>"
            "</div>"
            '<div class="cr-roi-progress-track">'
            f'<div class="{fill_cls}" style="width: {pct}%;"></div>'
            "</div>"
        )

    sub_parts: list[str] = []
    if f2p_mode:
        if roi.f2p_tier_label:
            sub_parts.append(roi.f2p_tier_label)
        sub_parts.append(f"{roi.archetype_count}/8 archetypes")
        sub_parts.append(f"{roi.meta_deck_usage_count} meta decks")
        if roi.delta_q_set > 0.0:
            sub_parts.append(f"also +{roi.delta_q_set:.2f} pts for active lineup")
    else:
        if roi.affected_decks:
            sub_parts.append("Boosts: " + ", ".join(roi.affected_decks))
        else:
            sub_parts.append(
                f"Used in {roi.meta_deck_usage_count} meta decks "
                f"({roi.archetype_count}/8 archetypes)"
            )
    sub_html = f'<div class="cr-roi-sub">{html.escape(" · ".join(sub_parts))}</div>'

    bp_html = ""
    if roi.breakpoints_rescued:
        bp_html = (
            f'<div class="cr-roi-bp">Fixes: {html.escape(roi.breakpoints_rescued[0])}</div>'
        )

    return (
        f'<div class="cr-roi-card {rarity_cls}">'
        f'<div class="cr-roi-art">{art_html}</div>'
        '<div class="cr-roi-body">'
        '<div class="cr-roi-head">'
        f'<div class="cr-roi-title"><span class="cr-roi-rank">#{rank}</span>{safe_name}'
        f'<span class="cr-roi-lv">Lv{roi.current_level} → {roi.target_level}</span></div>'
        f'<div class="{delta_cls}">{html.escape(delta_label)}</div>'
        "</div>"
        f"{progress_html}"
        f"{sub_html}"
        f"{bp_html}"
        "</div></div>"
    )


def render_form_roi_card_html(
    roi: FormUnlockROI,
    rank: int,
    icon_map: dict[int, dict[str, str]],
) -> str:
    safe_name = html.escape(roi.card_name)
    urls = icon_map.get(roi.card_id, {})
    is_evo = roi.form == "evo"
    form_cls = "evo" if is_evo else "hero"
    form_badge = "EVO" if is_evo else "HERO"
    base_url = urls.get("medium") or None
    primary_url = (urls.get("evo") if is_evo else urls.get("hero")) or base_url
    img_url = resolve_image_url(primary_url, base_url)
    if img_url:
        art_html = (
            f'<span class="cr-form-pill {form_cls}">{form_badge}</span>'
            f'<img loading="lazy" src="{html.escape(img_url)}" alt="{safe_name}" />'
        )
    else:
        art_html = (
            f'<span class="cr-form-pill {form_cls}">{form_badge}</span>'
            f'<div class="cr-card-fallback">{html.escape(roi.card_name[:2].upper())}</div>'
        )

    if roi.delta_q_set > 0.0:
        badge_cls = "cr-roi-delta"
        badge_text = f"+{roi.delta_q_set:.2f} pts"
        sub_text = (
            "Boosts: " + ", ".join(roi.affected_decks)
            if roi.affected_decks
            else f"{roi.meta_deck_usage_count} meta decks"
        )
    else:
        badge_cls = "cr-roi-delta expand"
        badge_text = f"{roi.meta_deck_usage_count} decks"
        lv_part = f"Lv{roi.card_current_level}" if roi.card_current_level > 0 else "locked"
        sub_text = f"Unlocks popular meta decks ({lv_part})"

    return (
        f'<div class="cr-roi-card {form_cls}">'
        f'<div class="cr-roi-art">{art_html}</div>'
        '<div class="cr-roi-body">'
        '<div class="cr-roi-head">'
        f'<div class="cr-roi-title"><span class="cr-roi-rank">#{rank}</span>{safe_name}</div>'
        f'<div class="{badge_cls}">{html.escape(badge_text)}</div>'
        "</div>"
        f'<div class="cr-roi-sub">{html.escape(sub_text)}</div>'
        "</div></div>"
    )


def render_upgrades_view(
    roadmap: UpgradeRoadmap,
    icon_map: dict[int, dict[str, str]],
    *,
    is_single_deck: bool,
) -> None:
    baseline_label = "Active Deck Score" if is_single_deck else "Active Lineup Score"
    st.caption(
        f"{baseline_label}: **{roadmap.baseline_q_set:.0f}/100** · "
        f"Target **Lv {roadmap.target_level:.0f}** · "
        f"Simulated in **{roadmap.elapsed_seconds:.1f}s**"
    )

    st.markdown("#### 1. Upgrade First for Your Active Lineup")
    if roadmap.card_upgrades:
        for rank, upg in enumerate(roadmap.card_upgrades, start=1):
            st.markdown(render_roi_card_html(upg, rank, icon_map), unsafe_allow_html=True)
    else:
        st.success(
            "Your active lineup is already at top level for this format — "
            "invest in long-term staples below."
        )

    st.markdown("#### 2. Best Long-Term Investments (F2P Staples)")
    st.caption("Ranked by real meta match volume, archetype breadth, key interactions, and copies.")
    if roadmap.f2p_long_term:
        for rank, upg in enumerate(roadmap.f2p_long_term[:5], start=1):
            st.markdown(
                render_roi_card_html(upg, rank, icon_map, f2p_mode=True),
                unsafe_allow_html=True,
            )
    else:
        st.info(f"All tracked meta cards are already at Lv{roadmap.target_level:.0f}.")

    st.markdown("#### 3. Next Evolution & Hero to Unlock")
    c_evo, c_hero = st.columns(2)
    with c_evo:
        st.caption("**Evolution Shards**")
        if roadmap.evo_unlocks:
            for rank, form_roi in enumerate(roadmap.evo_unlocks[:3], start=1):
                st.markdown(
                    render_form_roi_card_html(form_roi, rank, icon_map),
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No unowned Evolutions needed.")
    with c_hero:
        st.caption("**Hero Coins**")
        if roadmap.hero_unlocks:
            for rank, form_roi in enumerate(roadmap.hero_unlocks[:3], start=1):
                st.markdown(
                    render_form_roi_card_html(form_roi, rank, icon_map),
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No unowned Heroes needed.")

    with st.expander("Browse by Rarity", expanded=False):
        rarity_label = st.selectbox(
            "Card Rarity",
            options=list(_RARITY_LABELS.keys()),
            key="roi_browse_rarity",
        )
        picks = roadmap.by_rarity.get(_RARITY_LABELS[str(rarity_label)], [])
        if picks:
            positive_picks = [p for p in picks if p.delta_q_set > 0.0]
            display_picks = positive_picks if positive_picks else picks[:3]
            if not positive_picks:
                st.caption(
                    f"No {rarity_label} upgrade immediately boosts your active lineup — "
                    "showing top meta staples instead."
                )
            for rank, upg in enumerate(display_picks, start=1):
                st.markdown(
                    render_roi_card_html(upg, rank, icon_map),
                    unsafe_allow_html=True,
                )
        else:
            st.info(
                f"All tracked {rarity_label} cards are already at Lv{roadmap.target_level:.0f}."
            )

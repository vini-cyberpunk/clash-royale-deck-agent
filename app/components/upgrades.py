"""Clean, mode-independent overall Upgrade and Evo/Hero Unlock renderers."""

from __future__ import annotations

import html
from typing import TYPE_CHECKING

import streamlit as st

from components.data import prefetch_image_urls, resolve_image_url

if TYPE_CHECKING:
    from cr_agent.optimizer.advisor import CardUpgradeROI, FormUnlockROI, UpgradeRoadmap
_UPGRADE_FILTER_OPTIONS: tuple[str, ...] = (
    "For My Decks",
    "Best Value",
    "My Playstyle",
    "All",
    "Ready Now",
    "Unlock Decks",
)


def _format_unlock_summary(roi: CardUpgradeROI, playable_floor: int) -> str | None:
    parts: list[str] = []
    if roi.newly_playable_decks > 0:
        noun = "deck" if roi.newly_playable_decks == 1 else "decks"
        at_text = (
            f"Lv{playable_floor}"
            if roi.newly_playable_next_step > 0
            else f"at Lv{playable_floor}"
        )
        parts.append(f"Unlocks {roi.newly_playable_decks} playable {noun} ({at_text})")
    if roi.newly_maxed_decks > 0:
        noun = "deck" if roi.newly_maxed_decks == 1 else "decks"
        prefix = "+" if parts else "Unlocks "
        parts.append(f"{prefix}{roi.newly_maxed_decks} maxed {noun} (Lv{roi.target_level})")
    return " · ".join(parts) if parts else None


def render_roi_card_html(
    roi: CardUpgradeROI,
    rank: int,
    icon_map: dict[int, dict[str, str]],
    *,
    playable_floor: int | None = None,
) -> str:
    safe_name = html.escape(roi.card_name)
    rarity_cls = html.escape(roi.rarity.value)
    img_url = resolve_image_url(icon_map.get(roi.card_id, {}).get("medium"), None)
    if img_url:
        art_html = f'<img loading="lazy" src="{html.escape(img_url)}" alt="{safe_name}" />'
    else:
        art_html = f'<div class="cr-card-fallback">{html.escape(roi.card_name[:2].upper())}</div>'

    score_val = roi.focus_score if roi.focus_score > 0.0 else roi.overall_score
    delta_cls = "cr-roi-delta" if score_val >= 60.0 else "cr-roi-delta neutral"
    delta_label = f"{score_val:.0f}/100"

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

    resolved_floor = playable_floor if playable_floor is not None else max(1, roi.target_level - 1)
    sub_parts: list[str] = []
    if roi.reason_note:
        sub_parts.append(roi.reason_note)
    elif roi.tier_label:
        sub_parts.append(roi.tier_label)
    if roi.meta_deck_usage_count > 0:
        sub_parts.append(
            f"{roi.meta_deck_usage_count} meta decks ({roi.archetype_count}/8 archetypes)"
        )
    unlock_summary = _format_unlock_summary(roi, resolved_floor)
    if unlock_summary:
        sub_parts.append(unlock_summary)
    if roi.redundancy_note:
        sub_parts.append(f"⚠️ {roi.redundancy_note}")
    sub_html = f'<div class="cr-roi-sub">{html.escape(" · ".join(sub_parts))}</div>'

    bp_html = ""
    if roi.breakpoints_next_step:
        bp_html = (
            f'<div class="cr-roi-bp">Next Lv fixes: '
            f"{html.escape(roi.breakpoints_next_step[0])}</div>"
        )
    elif roi.breakpoints_rescued:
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

    badge_cls = "cr-roi-delta" if roi.overall_score >= 60.0 else "cr-roi-delta expand"
    badge_text = f"{roi.overall_score:.0f}/100"
    sub_text = roi.reason_label or (
        f"{roi.meta_deck_usage_count} meta decks ({roi.archetype_count}/8 archetypes)"
    )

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
) -> None:
    st.caption(
        f"Playable meta decks: **{roadmap.playable_deck_count}/{roadmap.total_meta_decks}** "
        f"(all cards Lv{roadmap.playable_floor}+) · "
        f"**{roadmap.maxed_deck_count}** maxed · "
        f"Target **Lv {roadmap.target_level:.0f}** · "
        f"Computed in **{roadmap.elapsed_seconds:.2f}s**"
    )

    st.markdown("#### 1. Smart Upgrade Guide")
    st.caption(
        "Switch between upgrades for your active decks, best marginal Gold ROI (+1 level), "
        "your playstyle & mastery, or global meta staples."
    )
    selected_filter = st.pills(
        "Upgrade focus",
        options=list(_UPGRADE_FILTER_OPTIONS),
        default="For My Decks" if roadmap.active_deck_upgrades else "All",
        selection_mode="single",
        label_visibility="collapsed",
        key="upgrade_focus_filter",
    )
    active_filter = str(selected_filter) if selected_filter in _UPGRADE_FILTER_OPTIONS else "All"

    if active_filter == "For My Decks":
        displayed = roadmap.active_deck_upgrades
        empty_msg = (
            "Your active/recommended deck cards are already at target level! "
            "Try **Best Value** or **My Playstyle**."
        )
    elif active_filter == "Best Value":
        displayed = roadmap.best_value_upgrades
        empty_msg = "No upgradeable cards found for Gold ROI ranking."
    elif active_filter == "My Playstyle":
        displayed = roadmap.playstyle_upgrades
        empty_msg = "No playstyle-aligned upgrade candidates found."
    elif active_filter == "Ready Now":
        displayed = roadmap.ready_now_upgrades
        empty_msg = (
            "No tracked meta card has enough copies for its next level yet. "
            "Switch to **Best Value** or **All** to plan which cards to request or focus."
        )
    elif active_filter == "Unlock Decks":
        displayed = roadmap.deck_unlock_upgrades
        empty_msg = (
            f"No single card is blocking a Lv{roadmap.playable_floor}+ or "
            f"Lv{roadmap.target_level:.0f} deck yet — invest in **For My Decks** or "
            "**Best Value** first."
        )
    else:
        displayed = roadmap.card_upgrades
        empty_msg = f"All tracked meta cards are already at Lv{roadmap.target_level:.0f}."

    # Prefetch all card & form artwork concurrently before rendering HTML.
    probe_pairs: list[tuple[str | None, str | None]] = [
        (icon_map.get(upg.card_id, {}).get("medium"), None) for upg in displayed
    ]
    for f_roi in (*roadmap.evo_unlocks[:3], *roadmap.hero_unlocks[:3]):
        urls = icon_map.get(f_roi.card_id, {})
        base = urls.get("medium") or None
        prim = (urls.get("evo") if f_roi.form == "evo" else urls.get("hero")) or base
        probe_pairs.append((prim, base))
    prefetch_image_urls(probe_pairs)

    if displayed:
        for rank, upg in enumerate(displayed, start=1):
            st.markdown(
                render_roi_card_html(
                    upg,
                    rank,
                    icon_map,
                    playable_floor=roadmap.playable_floor,
                ),
                unsafe_allow_html=True,
            )
    else:
        st.info(empty_msg)

    st.markdown("#### 2. Next Evolution & Hero to Unlock")
    st.caption("Prioritizes versatile meta forms used in decks closest to your current levels.")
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
        from cr_agent.models.clash import CardRarity

        rarity_labels: dict[str, CardRarity] = {
            "Common": CardRarity.COMMON,
            "Rare": CardRarity.RARE,
            "Epic": CardRarity.EPIC,
            "Legendary": CardRarity.LEGENDARY,
            "Champion": CardRarity.CHAMPION,
        }
        rarity_label = st.selectbox(
            "Card Rarity",
            options=list(rarity_labels.keys()),
            key="roi_browse_rarity",
        )
        picks = roadmap.by_rarity.get(rarity_labels[str(rarity_label)], [])
        if picks:
            for rank, upg in enumerate(picks, start=1):
                st.markdown(
                    render_roi_card_html(
                        upg,
                        rank,
                        icon_map,
                        playable_floor=roadmap.playable_floor,
                    ),
                    unsafe_allow_html=True,
                )
        else:
            st.info(
                f"All tracked {rarity_label} cards are already at Lv{roadmap.target_level:.0f}."
            )

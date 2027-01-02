"""Minimalist dark royal theme CSS for the streamlined Streamlit interface."""

from __future__ import annotations

DARK_ROYAL_CSS = """
<style>
.stApp {
    background: radial-gradient(circle at 18% 0%, #15223e 0%, #0b1120 50%, #070b14 100%);
    color: #f1f5f9;
}
[data-testid="stHeader"] {
    background: rgba(11, 17, 32, 0.80);
}
.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2rem;
    max-width: 1120px;
}
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] label,
[data-testid="stWidgetLabel"] p,
[data-testid="stRadio"] label p,
[data-testid="stToggle"] label p,
[data-testid="stCheckbox"] label p,
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: #f1f5f9;
}
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p,
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p,
.stCaption {
    color: #cbd5e1;
}
[data-testid="stMetricValue"] {
    color: #f8fafc;
}
[data-testid="stForm"] {
    background: rgba(17, 28, 51, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 14px;
    padding: 0.7rem 0.85rem;
}
[data-testid="stSegmentedControl"] button,
[data-testid="stPills"] button {
    font-weight: 600;
}
button[data-testid="stBaseButton-pills"],
button[data-testid="stBaseButton-segmented_control"],
[data-testid="stPills"] button:not([data-testid="stBaseButton-pillsActive"]) {
    color: #e2e8f0;
    background: rgba(17, 28, 51, 0.85);
    border-color: rgba(148, 163, 184, 0.30);
}
button[data-testid="stBaseButton-pillsActive"],
[data-testid="stPills"] button[data-testid="stBaseButton-pillsActive"] {
    color: #0b1120;
    background: #f59e0b;
    border-color: #f59e0b;
}
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
    background-color: #111c33;
    color: #f1f5f9;
}
[data-testid="stTextInput"] input,
[data-testid="stChatInput"] textarea {
    color: #f1f5f9;
}
[data-testid="stTextInput"] input::placeholder,
[data-testid="stChatInput"] textarea::placeholder {
    color: #94a3b8;
}
.stMarkdown > div > p,
.stMarkdown > div > ul > li,
[data-testid="stAlertContainer"] p {
    color: #f1f5f9;
}
.cr-hero {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    padding: 0.4rem 0 0.55rem 0;
}
.cr-hero-title {
    margin: 0;
    font-size: 1.45rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #f8fafc;
}
.cr-hero-title span {
    color: #f59e0b;
}
.cr-freshness-pill {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.35);
    color: #a7f3d0;
    font-size: 0.74rem;
    font-weight: 600;
}
.cr-kpi-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin: 0.35rem 0 0.75rem 0;
}
.cr-kpi-chip {
    background: rgba(30, 41, 59, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 999px;
    padding: 0.25rem 0.7rem;
    font-size: 0.8rem;
    color: #e2e8f0;
    font-weight: 600;
}
.cr-kpi-chip strong {
    color: #fbbf24;
}
.cr-deck-box {
    background: linear-gradient(160deg, #131c31 0%, #0f172a 100%);
    border: 1px solid rgba(245, 158, 11, 0.24);
    border-radius: 14px;
    padding: 0.85rem;
    margin-bottom: 0.4rem;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.30);
}
.cr-deck-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.5rem;
    margin-bottom: 0.32rem;
}
.cr-slot-label {
    font-size: 0.68rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #fbbf24;
    margin-bottom: 0.16rem;
}
.cr-deck-name {
    font-size: 1rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.25;
}
.cr-arch-pill {
    display: inline-block;
    margin-left: 0.35rem;
    padding: 0.08rem 0.46rem;
    border-radius: 999px;
    font-size: 0.66rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    background: rgba(245, 158, 11, 0.16);
    color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.36);
}
.cr-src-pill {
    display: inline-block;
    margin-left: 0.3rem;
    padding: 0.08rem 0.44rem;
    border-radius: 999px;
    font-size: 0.6rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.cr-src-pill.custom {
    background: rgba(56, 189, 248, 0.18);
    color: #7dd3fc;
    border: 1px solid rgba(56, 189, 248, 0.45);
}
.cr-src-pill.swap {
    background: rgba(168, 85, 247, 0.18);
    color: #d8b4fe;
    border: 1px solid rgba(168, 85, 247, 0.42);
}
.cr-src-pill.meta {
    background: rgba(148, 163, 184, 0.14);
    color: #cbd5e1;
    border: 1px solid rgba(148, 163, 184, 0.28);
}
.cr-src-pill.proven {
    background: rgba(16, 185, 129, 0.16);
    color: #6ee7b7;
    border: 1px solid rgba(16, 185, 129, 0.38);
}
.cr-src-pill.emerging {
    background: rgba(245, 158, 11, 0.16);
    color: #fde68a;
    border: 1px solid rgba(245, 158, 11, 0.38);
}
.cr-src-pill.experimental {
    background: rgba(244, 63, 94, 0.16);
    color: #fda4af;
    border: 1px solid rgba(244, 63, 94, 0.42);
}
.cr-prov-line {
    font-size: 0.72rem;
    color: #94a3b8;
    margin-bottom: 0.32rem;
}
.cr-q-badge {
    background: linear-gradient(135deg, #f59e0b, #d97706);
    color: #0b1120;
    border-radius: 10px;
    padding: 0.22rem 0.55rem;
    font-size: 0.88rem;
    font-weight: 800;
    white-space: nowrap;
}
.cr-deck-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.55rem;
    font-size: 0.78rem;
    color: #cbd5e1;
    margin-bottom: 0.4rem;
}
.cr-tower-icon {
    width: 19px;
    height: 23px;
    object-fit: contain;
    vertical-align: middle;
    margin-right: 0.15rem;
}
.cr-status-line {
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.26rem 0.55rem;
    border-radius: 8px;
    margin-bottom: 0.5rem;
}
.cr-status-line.ok {
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.32);
    color: #a7f3d0;
}
.cr-status-line.warn {
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.35);
    color: #fde68a;
}
.cr-status-line.bad {
    background: rgba(244, 63, 94, 0.13);
    border: 1px solid rgba(244, 63, 94, 0.38);
    color: #fecdd3;
}
.cr-wr-pill {
    display: inline-block;
    padding: 0.08rem 0.48rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
}
.cr-wr-pill.ok {
    background: rgba(16, 185, 129, 0.16);
    color: #6ee7b7;
}
.cr-wr-pill.warn {
    background: rgba(245, 158, 11, 0.16);
    color: #fcd34d;
}
.cr-wr-pill.bad {
    background: rgba(244, 63, 94, 0.16);
    color: #fda4af;
}
.cr-card-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 7px;
}
.cr-card-tile {
    position: relative;
    background: rgba(30, 41, 59, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 10px;
    padding: 4px 3px 5px 3px;
    text-align: center;
    overflow: hidden;
}
.cr-card-tile.evo {
    border: 1.5px solid #a855f7;
    box-shadow: 0 0 10px rgba(168, 85, 247, 0.40);
    background: linear-gradient(180deg, rgba(88, 28, 135, 0.34), rgba(30, 41, 59, 0.86));
}
.cr-card-tile.hero {
    border: 1.5px solid #f59e0b;
    box-shadow: 0 0 10px rgba(245, 158, 11, 0.40);
    background: linear-gradient(180deg, rgba(120, 53, 15, 0.34), rgba(30, 41, 59, 0.86));
}
.cr-form-pill {
    position: absolute;
    top: 3px;
    left: 3px;
    font-size: 0.54rem;
    font-weight: 800;
    padding: 1px 4px;
    border-radius: 5px;
    letter-spacing: 0.03em;
    z-index: 2;
}
.cr-form-pill.evo { background: #9333ea; color: #faf5ff; }
.cr-form-pill.hero { background: #d97706; color: #0b1120; }
.cr-card-img {
    width: 100%;
    aspect-ratio: 4 / 5;
    object-fit: contain;
    display: block;
    margin: 0 auto;
}
.cr-card-fallback {
    width: 100%;
    aspect-ratio: 4 / 5;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.72rem;
    font-weight: 700;
    color: #cbd5e1;
    background: rgba(15, 23, 42, 0.6);
    border-radius: 6px;
}
.cr-lv-badge {
    display: inline-block;
    margin-top: 2px;
    padding: 1px 5px;
    border-radius: 5px;
    font-size: 0.62rem;
    font-weight: 800;
    background: rgba(15, 23, 42, 0.9);
    color: #f8fafc;
    border: 1px solid rgba(148, 163, 184, 0.25);
}
.cr-lv-badge.low {
    background: rgba(127, 29, 29, 0.85);
    border-color: rgba(248, 113, 113, 0.55);
    color: #fecaca;
}
.cr-card-caption {
    margin-top: 1px;
    font-size: 0.58rem;
    color: #cbd5e1;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.cr-roi-card {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    background: linear-gradient(160deg, #131c31 0%, #0f172a 100%);
    border: 1px solid rgba(148, 163, 184, 0.24);
    border-left: 4px solid #94a3b8;
    border-radius: 12px;
    padding: 0.7rem 0.85rem;
    margin-bottom: 0.55rem;
}
.cr-roi-card.common { border-left-color: #cbd5e1; }
.cr-roi-card.rare { border-left-color: #fb923c; }
.cr-roi-card.epic { border-left-color: #c084fc; }
.cr-roi-card.legendary { border-left-color: #38bdf8; }
.cr-roi-card.champion { border-left-color: #facc15; }
.cr-roi-card.evo { border-left-color: #a855f7; }
.cr-roi-card.hero { border-left-color: #f59e0b; }
.cr-roi-art {
    position: relative;
    width: 56px;
    height: 68px;
    flex-shrink: 0;
    border-radius: 9px;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.2);
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
}
.cr-roi-art img { width: 100%; height: 100%; object-fit: contain; }
.cr-roi-body { flex: 1; min-width: 0; }
.cr-roi-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.35rem;
    margin-bottom: 0.25rem;
}
.cr-roi-title { font-size: 0.95rem; font-weight: 700; color: #f8fafc; }
.cr-roi-rank { color: #94a3b8; font-size: 0.8rem; font-weight: 700; margin-right: 0.3rem; }
.cr-roi-lv {
    display: inline-block;
    margin-left: 0.38rem;
    padding: 0.08rem 0.44rem;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 700;
    background: rgba(30, 41, 59, 0.9);
    color: #e2e8f0;
}
.cr-roi-delta {
    background: linear-gradient(135deg, #10b981, #059669);
    color: #022c22;
    border-radius: 8px;
    padding: 0.16rem 0.5rem;
    font-size: 0.76rem;
    font-weight: 800;
    white-space: nowrap;
}
.cr-roi-delta.neutral { background: rgba(51, 65, 85, 0.9); color: #e2e8f0; }
.cr-roi-delta.expand {
    background: linear-gradient(135deg, #f59e0b, #d97706);
    color: #0b1120;
}
.cr-roi-progress-label {
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.25rem;
    font-size: 0.76rem;
    color: #cbd5e1;
    margin-bottom: 0.2rem;
}
.cr-roi-progress-track {
    width: 100%;
    height: 6px;
    border-radius: 999px;
    background: rgba(30, 41, 59, 0.95);
    overflow: hidden;
    margin-bottom: 0.3rem;
}
.cr-roi-progress-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #f59e0b, #fbbf24);
}
.cr-roi-progress-fill.ready {
    background: linear-gradient(90deg, #10b981, #34d399);
}
.cr-roi-sub {
    font-size: 0.74rem;
    color: #cbd5e1;
    line-height: 1.35;
}
.cr-roi-bp {
    margin-top: 0.28rem;
    font-size: 0.72rem;
    color: #fecaca;
    font-weight: 600;
}
.cr-dossier-box {
    background: linear-gradient(145deg, rgba(22, 32, 54, 0.94), rgba(15, 23, 42, 0.96));
    border: 1px solid rgba(56, 189, 248, 0.30);
    border-radius: 14px;
    padding: 0.8rem 0.95rem;
    margin: 0.45rem 0 0.75rem 0;
}
.cr-dossier-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-bottom: 0.35rem;
}
.cr-dossier-name { font-size: 1rem; font-weight: 800; color: #f8fafc; }
.cr-dossier-deck {
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 9px;
    padding: 0.45rem 0.6rem;
    margin-top: 0.38rem;
    font-size: 0.79rem;
    color: #cbd5e1;
}
.cr-counter-pill {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 800;
    margin-bottom: 0.3rem;
}
.cr-counter-pill.good {
    background: rgba(16, 185, 129, 0.18);
    border: 1px solid rgba(16, 185, 129, 0.50);
    color: #6ee7b7;
}
.cr-counter-pill.even {
    background: rgba(245, 158, 11, 0.18);
    border: 1px solid rgba(245, 158, 11, 0.48);
    color: #fcd34d;
}
.cr-counter-pill.bad {
    background: rgba(244, 63, 94, 0.18);
    border: 1px solid rgba(244, 63, 94, 0.48);
    color: #fda4af;
}
.cr-dossier-deck.targeted {
    border-color: rgba(245, 158, 11, 0.65);
    background: rgba(120, 53, 15, 0.22);
}
.cr-pairing-box {
    background: linear-gradient(155deg, rgba(19, 28, 49, 0.94), rgba(11, 17, 32, 0.96));
    border: 1px solid rgba(16, 185, 129, 0.32);
    border-radius: 14px;
    padding: 0.78rem 0.92rem;
    margin: 0.4rem 0 0.85rem 0;
}
.cr-pairing-title {
    font-size: 0.86rem;
    font-weight: 800;
    color: #f8fafc;
    margin-bottom: 0.45rem;
}
.cr-pairing-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.45rem;
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 9px;
    padding: 0.38rem 0.62rem;
    margin-bottom: 0.3rem;
    font-size: 0.78rem;
    color: #e2e8f0;
}
.cr-pairing-arrow {
    color: #fbbf24;
    font-weight: 800;
    margin: 0 0.3rem;
}
.cr-matrix-wrap {
    overflow-x: auto;
    margin-top: 0.55rem;
}
.cr-matrix-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.74rem;
}
.cr-matrix-table th,
.cr-matrix-table td {
    padding: 0.34rem 0.45rem;
    border: 1px solid rgba(148, 163, 184, 0.18);
    text-align: center;
    color: #e2e8f0;
}
.cr-matrix-table th {
    background: rgba(15, 23, 42, 0.92);
    color: #cbd5e1;
    font-weight: 700;
}
.cr-matrix-table th.row-head {
    text-align: left;
    white-space: nowrap;
}
.cr-matrix-cell.good { background: rgba(16, 185, 129, 0.16); color: #6ee7b7; }
.cr-matrix-cell.even { background: rgba(245, 158, 11, 0.14); color: #fcd34d; }
.cr-matrix-cell.bad { background: rgba(244, 63, 94, 0.16); color: #fda4af; }
.cr-matrix-cell.assigned {
    outline: 2px solid #fbbf24;
    outline-offset: -2px;
    font-weight: 800;
}
@media (max-width: 640px) {
    .cr-hero-title { font-size: 1.2rem; }
    .cr-card-grid { gap: 5px; }
    .cr-deck-box { padding: 0.65rem; }
    .cr-roi-card { flex-direction: column; align-items: flex-start; gap: 0.5rem; }
    .cr-roi-body { width: 100%; }
}
</style>
"""

"""
LoadScan — Container Load Optimizer
by Mattia Erigoni · mattiaerigoni.com
"""

import io
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import pandas as pd
import numpy as np

from packing_core import Container, Crate, pack_into_multiple_containers_fast

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LoadScan · Container Load Optimizer",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

:root {
  --bg:      #07101c;
  --bg2:     #0b1724;
  --bg3:     #0f1e2e;
  --ink:     #dde6f2;
  --ink2:    rgba(221,230,242,0.55);
  --ink3:    rgba(221,230,242,0.30);
  --sky:     #6aaee8;
  --sky2:    #3d85c8;
  --skydim:  rgba(106,174,232,0.10);
  --border:  rgba(106,174,232,0.10);
  --border2: rgba(106,174,232,0.22);
  --ok:      #3ecf8e;
  --warn:    #f5a623;
  --err:     #ff6b6b;
}

html, body, [data-testid="stAppViewContainer"],
[data-testid="stApp"] {
  background-color: var(--bg) !important;
  font-family: 'Plus Jakarta Sans', system-ui, sans-serif !important;
  color: var(--ink) !important;
}
[data-testid="stSidebar"] {
  background-color: var(--bg2) !important;
  border-right: 1px solid var(--border2) !important;
}
[data-testid="stSidebar"] * { color: var(--ink) !important; }

.ae-header {
  display: flex; align-items: center; gap: 14px;
  padding: 0 0 1.6rem 0; margin-bottom: 0.4rem;
}
.ae-dot {
  width: 12px; height: 12px; border-radius: 50%;
  background: linear-gradient(135deg, #6aaee8, #3d85c8);
  box-shadow: 0 0 18px rgba(106,174,232,0.6); flex-shrink: 0;
}
.ae-title {
  font-size: 2.1rem; font-weight: 700; letter-spacing: -0.03em;
  color: var(--ink); line-height: 1;
}
.ae-title span { color: var(--sky); font-style: italic; }
.ae-sub {
  font-size: 0.82rem; color: var(--ink3); letter-spacing: 0.04em;
  margin-top: 0.25rem; font-weight: 400;
}
.ae-badge {
  font-size: 0.62rem; letter-spacing: 0.12em; text-transform: uppercase;
  padding: 0.22rem 0.7rem; border: 1px solid var(--border2);
  border-radius: 999px; color: var(--sky); font-weight: 600;
  white-space: nowrap; align-self: flex-start; margin-top: 0.35rem;
}
.ae-divider {
  width: 100%; height: 1px;
  background: var(--border); margin: 1.4rem 0 1.8rem 0;
}
.ae-label {
  font-size: 0.68rem; letter-spacing: 0.16em; text-transform: uppercase;
  color: var(--sky); font-weight: 600; margin-bottom: 0.7rem;
}
.kpi-row { display: flex; gap: 12px; margin: 1.2rem 0 1.8rem 0; flex-wrap: wrap; }
.kpi-card {
  flex: 1; min-width: 120px;
  background: var(--bg3); border: 1px solid var(--border2);
  border-radius: 14px; padding: 1rem 1.2rem;
}
.kpi-val {
  font-size: 1.9rem; font-weight: 700; color: var(--sky);
  line-height: 1; letter-spacing: -0.03em;
  font-family: 'DM Mono', monospace;
}
.kpi-label {
  font-size: 0.68rem; letter-spacing: 0.1em; text-transform: uppercase;
  color: var(--ink3); margin-top: 0.3rem; font-weight: 500;
}
.kpi-card.ok   .kpi-val { color: var(--ok); }
.kpi-card.warn .kpi-val { color: var(--warn); }
.kpi-card.err  .kpi-val { color: var(--err); }

.alt-box {
  background: rgba(106,174,232,0.06); border: 1px solid var(--border2);
  border-radius: 12px; padding: 0.9rem 1.2rem; margin: 0.8rem 0;
  font-size: 0.82rem; color: var(--ink2);
}
.alt-box strong { color: var(--sky); }

.warn-box {
  background: rgba(245,166,35,0.08); border: 1px solid rgba(245,166,35,0.3);
  border-radius: 12px; padding: 0.9rem 1.2rem; margin: 0.8rem 0;
  font-size: 0.82rem; color: var(--warn);
}

.sb-section {
  font-size: 0.68rem; letter-spacing: 0.14em; text-transform: uppercase;
  color: var(--sky); font-weight: 600; margin: 1.2rem 0 0.6rem 0;
}
.sb-info {
  background: var(--skydim); border: 1px solid var(--border2);
  border-radius: 10px; padding: 0.6rem 0.9rem;
  font-size: 0.8rem; color: var(--ink2); margin-bottom: 0.6rem;
}
.sb-info strong { color: var(--sky); font-family: 'DM Mono', monospace; }

.sheet-title {
  font-size: 0.9rem; font-weight: 600; color: var(--ink);
  letter-spacing: 0.02em;
}
.sheet-eff {
  font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase;
  padding: 0.22rem 0.7rem; border: 1px solid var(--border2);
  border-radius: 999px; color: var(--sky); font-weight: 500;
  font-family: 'DM Mono', monospace;
}

[data-testid="stDataFrame"] {
  border: 1px solid var(--border2) !important;
  border-radius: 12px !important; overflow: hidden;
}
.stButton > button {
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-weight: 600 !important; letter-spacing: 0.05em !important;
  border-radius: 999px !important; transition: all 0.2s !important;
}
.stButton > button[kind="primary"] {
  background: var(--sky) !important;
  color: var(--bg) !important; border: none !important;
}
.stButton > button[kind="primary"]:hover {
  background: #8ac4ef !important; transform: translateY(-1px);
}
.stButton > button[kind="secondary"] {
  background: transparent !important;
  border: 1px solid var(--border2) !important;
  color: var(--ink2) !important;
}
.stNumberInput input, .stTextInput input, .stSelectbox select {
  background: var(--bg3) !important;
  border: 1px solid var(--border2) !important;
  border-radius: 10px !important; color: var(--ink) !important;
}
#MainMenu, footer, [data-testid="stToolbar"] { display: none !important; }
[data-testid="stDecoration"] { display: none !important; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="ae-header">
  <div class="ae-dot"></div>
  <div>
    <div class="ae-title">Load<span>Scan</span></div>
    <div class="ae-sub">Container Load Optimizer · BLF Skyline · Stacking Constraints</div>
  </div>
  <div class="ae-badge">Logistics</div>
</div>
<div class="ae-divider"></div>
""", unsafe_allow_html=True)

# ── Container presets ─────────────────────────────────────────────────────────
CONTAINER_PRESETS = {
    "40' Standard  — 12036 × 2340 × 2280 mm": Container(12036, 2340, 2280),
    "20' Standard  —  5900 × 2342 × 2280 mm": Container(5900,  2342, 2280),
    "40' High Cube — 12036 × 2340 × 2580 mm": Container(12036, 2340, 2580),
    "20' High Cube —  5900 × 2342 × 2580 mm": Container(5900,  2342, 2580),
    "TIR Trailer   — 13600 × 2400 × 2400 mm": Container(13600, 2400, 2400),
    "Custom":                                   None,
}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sb-section">Container Type</div>', unsafe_allow_html=True)

    preset = st.selectbox("Container preset", list(CONTAINER_PRESETS.keys()),
                          label_visibility="collapsed")

    if CONTAINER_PRESETS[preset] is not None:
        C = CONTAINER_PRESETS[preset]
        st.markdown(
            f'<div class="sb-info">L: <strong>{C.length}</strong> mm &nbsp;·&nbsp; '
            f'W: <strong>{C.width}</strong> mm &nbsp;·&nbsp; '
            f'H: <strong>{C.height}</strong> mm</div>',
            unsafe_allow_html=True
        )
    else:
        c1, c2, c3 = st.columns(3)
        cl = c1.number_input("L (mm)", 1000, 20000, 12036, 100, label_visibility="visible")
        cw = c2.number_input("W (mm)", 500,  5000,  2340,  50,  label_visibility="visible")
        ch = c3.number_input("H (mm)", 500,  5000,  2280,  50,  label_visibility="visible")
        C = Container(int(cl), int(cw), int(ch))

    st.markdown('<div class="sb-section">Options</div>', unsafe_allow_html=True)
    allow_stack = st.toggle("Allow stacking (L1)", value=True,
                            help="When enabled, crates marked as 'Stackable' can carry one crate on top")

    st.markdown('<div class="ae-divider"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.75rem; color:rgba(221,230,242,0.35); line-height:1.7;">
    Algorithm: BLF Skyline + Stacking<br>
    Rotation: automatic (L/W swap)<br>
    Stacking: 2 levels max<br><br>
    Built for healthcare infrastructure — optimizing 40' & 20' container loads for modular operating room systems.
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.72rem; color:rgba(106,174,232,0.5); margin-top:1rem;">
    by <a href="https://mattiaerigoni.com" style="color:#6aaee8;">Mattia Erigoni</a>
    </div>
    """, unsafe_allow_html=True)

# ── Crate input ───────────────────────────────────────────────────────────────
st.markdown('<div class="ae-label">Crate List</div>', unsafe_allow_html=True)
st.caption("All dimensions in **mm** · Stackable = another crate can be placed on top")

DEFAULT_CRATES = pd.DataFrame([
    {"Crate #": 1, "Label": "Wall panels A",  "L (mm)": 2400, "W (mm)": 1200, "H (mm)": 300, "Stackable": True},
    {"Crate #": 2, "Label": "Wall panels B",  "L (mm)": 2400, "W (mm)": 900,  "H (mm)": 300, "Stackable": True},
    {"Crate #": 3, "Label": "Door frames",    "L (mm)": 2200, "W (mm)": 600,  "H (mm)": 400, "Stackable": False},
    {"Crate #": 4, "Label": "HPL sheets",     "L (mm)": 3050, "W (mm)": 1300, "H (mm)": 250, "Stackable": True},
    {"Crate #": 5, "Label": "Steel profiles", "L (mm)": 3000, "W (mm)": 400,  "H (mm)": 400, "Stackable": False},
    {"Crate #": 6, "Label": "Accessories",    "L (mm)": 800,  "W (mm)": 600,  "H (mm)": 600, "Stackable": True},
    {"Crate #": 7, "Label": "Lead shields",   "L (mm)": 1200, "W (mm)": 800,  "H (mm)": 500, "Stackable": False},
    {"Crate #": 8, "Label": "Glass panels",   "L (mm)": 2000, "W (mm)": 1000, "H (mm)": 200, "Stackable": False},
])

edited = st.data_editor(
    DEFAULT_CRATES,
    num_rows="dynamic",
    use_container_width=True,
    column_config={
        "Crate #":   st.column_config.NumberColumn("Crate #", width="small", min_value=1, step=1),
        "Label":     st.column_config.TextColumn("Label", width="large"),
        "L (mm)":    st.column_config.NumberColumn("L (mm)", min_value=1, max_value=20000, step=10),
        "W (mm)":    st.column_config.NumberColumn("W (mm)", min_value=1, max_value=5000,  step=10),
        "H (mm)":    st.column_config.NumberColumn("H (mm)", min_value=1, max_value=5000,  step=10),
        "Stackable": st.column_config.CheckboxColumn("Stackable", width="small"),
    },
    hide_index=True,
)

st.markdown('<div style="margin-top:1rem;"></div>', unsafe_allow_html=True)
run = st.button("▶  Run Container Optimizer", type="primary", use_container_width=True)

# ── Run optimizer ─────────────────────────────────────────────────────────────
if run:
    if edited.empty:
        st.warning("Add at least one crate row."); st.stop()

    crates = []
    for _, row in edited.iterrows():
        try:
            crates.append(Crate(
                collo=int(row["Crate #"]),
                label=str(row["Label"]).strip(),
                L=int(row["L (mm)"]),
                W=int(row["W (mm)"]),
                H=int(row["H (mm)"]),
                can_stack_top=bool(row["Stackable"]) and allow_stack,
            ))
        except Exception:
            continue

    if not crates:
        st.error("No valid crates found."); st.stop()

    with st.spinner("Running BLF Skyline optimizer..."):
        try:
            containers_result, not_placed = pack_into_multiple_containers_fast(crates, C)
        except Exception as e:
            st.error(f"Optimizer error: {e}"); st.stop()

    # Persist
    st.session_state["containers_result"] = containers_result
    st.session_state["not_placed"]        = not_placed
    st.session_state["crates"]            = crates
    st.session_state["C"]                 = C
    st.session_state["preset_label"]      = preset
    st.session_state["cont_idx"]          = 0

# ── Show results ──────────────────────────────────────────────────────────────
if "containers_result" not in st.session_state:
    st.stop()

containers_result = st.session_state["containers_result"]
not_placed        = st.session_state["not_placed"]
crates            = st.session_state["crates"]
C                 = st.session_state["C"]
preset_label      = st.session_state["preset_label"]

n_cont     = len(containers_result)
n_placed   = sum(len(c["placed"]) for c in containers_result)
n_unplaced = len(not_placed)
floor_area = C.floor_area()
avg_eff    = (sum(c["eff_area"] for c in containers_result) / n_cont * 100) if n_cont else 0
total_crate_area = sum(
    p["length"] * p["width"]
    for c in containers_result for p in c["placed"] if p.get("z", 1) == 1
)

# ── KPIs ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="ae-divider"></div>', unsafe_allow_html=True)
st.markdown('<div class="ae-label">Optimization Results</div>', unsafe_allow_html=True)

eff_cls  = "ok"   if avg_eff >= 75 else "warn"
unpl_cls = "err"  if n_unplaced > 0 else "ok"

st.markdown(f"""
<div class="kpi-row">
  <div class="kpi-card">
    <div class="kpi-val">{n_cont}</div>
    <div class="kpi-label">Containers used</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">{n_placed}</div>
    <div class="kpi-label">Crates placed</div>
  </div>
  <div class="kpi-card {eff_cls}">
    <div class="kpi-val">{avg_eff:.1f}%</div>
    <div class="kpi-label">Avg floor efficiency</div>
  </div>
  <div class="kpi-card {unpl_cls}">
    <div class="kpi-val">{n_unplaced}</div>
    <div class="kpi-label">Unplaced crates</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">{C.length//1000}×{C.width//1000}×{C.height//1000}</div>
    <div class="kpi-label">Container (m)</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Alternative suggestion (last 40' → 20') ───────────────────────────────────
def _try_alt(containers_res, C_template, preset_lbl):
    """If last container in a 40' could fit in a 20', suggest it."""
    if "40'" not in preset_lbl or not containers_res:
        return None
    last = max(containers_res, key=lambda c: c.get("index", 0))
    unique = []
    seen = set()
    for p in last.get("placed", []):
        for cr_key in ["crate", ("stacked_on", "crate")]:
            if isinstance(cr_key, tuple):
                sob = p.get("stacked_on")
                cr = sob.get("crate") if sob else None
            else:
                cr = p.get("crate")
            if cr and id(cr) not in seen:
                seen.add(id(cr))
                unique.append(cr)
    if not unique:
        return None
    alts = []
    for key, small_C in [
        ("20' Standard", Container(5900, 2342, 2280)),
        ("20' High Cube", Container(5900, 2342, 2580)),
    ]:
        clones = [Crate(c.collo, c.label, c.L, c.W, c.H, c.can_stack_top) for c in unique]
        alt_res, alt_np = pack_into_multiple_containers_fast(clones, small_C)
        if alt_res and not alt_np and len(alt_res) == 1:
            alts.append((key, alt_res, small_C))
    return alts[0] if alts else None

alt = _try_alt(containers_result, C, preset_label)
if alt:
    alt_key, alt_res, alt_C = alt
    base_count = max(0, n_cont - 1)
    st.markdown(
        f'<div class="alt-box">💡 <strong>Alternative available:</strong> '
        f'the last container\'s crates fit in a single <strong>{alt_key}</strong> — '
        f'use <strong>{base_count}× {preset_label.split("—")[0].strip()} + 1× {alt_key}</strong> instead.</div>',
        unsafe_allow_html=True
    )

if n_unplaced > 0:
    labels = ", ".join(f"#{c.collo} {c.label}" for c in not_placed)
    st.markdown(
        f'<div class="warn-box">⚠ <strong>{n_unplaced} crate(s) could not be placed</strong> '
        f'(oversized or no space): {labels}</div>',
        unsafe_allow_html=True
    )

# ── Color palette ─────────────────────────────────────────────────────────────
all_labels = sorted({p["crate"].label for c in containers_result for p in c["placed"]})
PALETTE = [
    "#6aaee8","#3ecf8e","#f5a623","#9b8cff","#ff6b6b",
    "#36d6e7","#f7c948","#c084fc","#fb923c","#a3e635",
    "#38bdf8","#34d399","#fbbf24","#a78bfa","#f87171",
]
label_color = {lbl: PALETTE[i % len(PALETTE)] for i, lbl in enumerate(all_labels)}

# ── Draw container helper ─────────────────────────────────────────────────────
def draw_container(cont, C, dpi=130, thumb=False):
    SCALE = 0.00025 if thumb else 0.00038
    fig_w = max(4 if thumb else 9, C.length * SCALE)
    fig_h = max(2 if thumb else 3, C.width  * SCALE)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_facecolor("#0b1724")
    ax.set_facecolor("#07101c")

    if not thumb:
        step = max(500, (C.length // 10) // 500 * 500)
        for gx in range(0, C.length + 1, step):
            ax.axvline(gx, color="#1a2d44", lw=0.3, zorder=0)
        step_w = max(200, (C.width // 5) // 200 * 200)
        for gy in range(0, C.width + 1, step_w):
            ax.axhline(gy, color="#1a2d44", lw=0.3, zorder=0)

    # Container outline + waste fill
    ax.add_patch(mpatches.Rectangle(
        (0, 0), C.length, C.width,
        linewidth=0, facecolor="#0d1a28",
        hatch="///" if not thumb else "", edgecolor="#0f2035", zorder=1
    ))
    ax.add_patch(mpatches.FancyBboxPatch(
        (0, 0), C.length, C.width, boxstyle="square,pad=0",
        linewidth=1.5 if not thumb else 1.0,
        edgecolor="#6aaee8", facecolor="none", zorder=3
    ))

    for p in cont["placed"]:
        level  = 0 if p.get("z", 1) == 1 else 1
        cr     = p["crate"]
        hex_c  = label_color.get(cr.label, "#6aaee8")
        hx     = hex_c.lstrip("#")
        rgb    = tuple(int(hx[i:i+2], 16) / 255 for i in (0, 2, 4))
        alpha  = 0.82 if level == 0 else 0.42
        ls     = "-"  if level == 0 else "--"
        lw     = 0.7  if thumb else (1.0 if level == 0 else 0.8)

        ax.add_patch(mpatches.Rectangle(
            (p["x"], p["y"]), p["length"], p["width"],
            linewidth=lw, linestyle=ls,
            edgecolor="white" if level == 0 else "#88aacc",
            facecolor=(*rgb, alpha), zorder=4 if level == 0 else 5
        ))

        if not thumb:
            cx = p["x"] + p["length"] / 2
            cy = p["y"] + p["width"]  / 2
            tag_main = f"#{cr.collo}"
            tag_dims = f"{int(p['length'])}×{int(p['width'])} mm"
            tag_lbl  = cr.label[:18] + ("…" if len(cr.label) > 18 else "")
            if level == 1:
                tag_main += " ↑L1"
            fs_main = max(5, min(9, min(p["length"], p["width"]) / 400))
            fs_sub  = max(4, min(7, min(p["length"], p["width"]) / 600))
            if p["length"] > 300 and p["width"] > 150:
                ax.text(cx, cy + p["width"] * 0.12, tag_main,
                        ha="center", va="center", fontsize=fs_main,
                        color="white", fontweight="bold", fontfamily="monospace", zorder=6,
                        path_effects=[pe.withStroke(linewidth=1.5, foreground="#07101c")])
                ax.text(cx, cy - p["width"] * 0.10, tag_lbl,
                        ha="center", va="center", fontsize=fs_sub,
                        color="#aac0d8", fontfamily="monospace", zorder=6,
                        path_effects=[pe.withStroke(linewidth=1.2, foreground="#07101c")])
                ax.text(cx, cy - p["width"] * 0.28, tag_dims,
                        ha="center", va="center", fontsize=max(3.5, fs_sub - 1),
                        color="#6aaee8", fontfamily="monospace", zorder=6,
                        path_effects=[pe.withStroke(linewidth=1.0, foreground="#07101c")])
        elif p["length"] > 600 and p["width"] > 300:
            ax.text(p["x"] + p["length"] / 2, p["y"] + p["width"] / 2,
                    f"#{cr.collo}", ha="center", va="center",
                    fontsize=max(3, min(6, min(p["length"], p["width"]) / 500)),
                    color="white", fontweight="bold", fontfamily="monospace", zorder=6)

    ax.set_xlim(-50, C.length + 50)
    ax.set_ylim(-50, C.width  + 50)
    ax.set_aspect("equal")
    if not thumb:
        ax.tick_params(colors="#3d5a7a", labelsize=6.5, length=3)
        ax.set_xlabel("Length (mm)", color="#3d5a7a", fontsize=7, labelpad=4)
        ax.set_ylabel("Width (mm)",  color="#3d5a7a", fontsize=7, labelpad=4)
    else:
        ax.axis("off")
    for spine in ax.spines.values():
        spine.set_edgecolor("#1a2d44")
    fig.tight_layout(pad=0.3 if thumb else 0.5)
    return fig

# ── View mode ─────────────────────────────────────────────────────────────────
st.markdown('<div class="ae-divider"></div>', unsafe_allow_html=True)

hdr_col, btn_col = st.columns([3, 1])
with hdr_col:
    st.markdown('<div class="ae-label">Container Layouts</div>', unsafe_allow_html=True)
with btn_col:
    view_mode = st.radio(
        "view", ["⊞ Overview", "⬜ Single"],
        horizontal=True, label_visibility="collapsed",
        key="view_mode"
    )

# ── OVERVIEW ─────────────────────────────────────────────────────────────────
if view_mode == "⊞ Overview":
    COLS = 2
    for row_start in range(0, n_cont, COLS):
        cols = st.columns(COLS)
        for col_idx in range(COLS):
            ci = row_start + col_idx
            if ci >= n_cont:
                break
            cont = containers_result[ci]
            eff  = cont["eff_area"] * 100
            lvl0 = sum(1 for p in cont["placed"] if p.get("z", 1) == 1)
            lvl1 = sum(1 for p in cont["placed"] if p.get("z", 1) == 2)
            with cols[col_idx]:
                st.markdown(f"""
                <div style="text-align:center;margin-bottom:0.3rem;">
                  <span style="font-size:0.7rem;font-weight:700;color:#6aaee8;
                    letter-spacing:0.1em;text-transform:uppercase;">
                    CONTAINER {cont['index']:02d}
                  </span>
                  <span style="font-size:0.65rem;color:rgba(221,230,242,0.35);margin-left:6px;">
                    {eff:.0f}% eff · {lvl0} floor{f' · {lvl1} stacked' if lvl1 else ''}
                  </span>
                </div>
                """, unsafe_allow_html=True)
                fig = draw_container(cont, C, dpi=90, thumb=True)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

# ── SINGLE ────────────────────────────────────────────────────────────────────
else:
    idx = st.session_state.get("cont_idx", 0)
    idx = max(0, min(idx, n_cont - 1))

    cont  = containers_result[idx]
    eff   = cont["eff_area"] * 100
    lvl0  = sum(1 for p in cont["placed"] if p.get("z", 1) == 1)
    lvl1  = sum(1 for p in cont["placed"] if p.get("z", 1) == 2)
    area_m2 = cont["area_used"] / 1_000_000
    floor_m2 = floor_area / 1_000_000

    nav_l, nav_info, nav_r, nav_dl = st.columns([1, 4, 1, 1])
    with nav_l:
        if st.button("← Prev", disabled=(idx == 0), use_container_width=True):
            st.session_state.cont_idx = idx - 1
            st.rerun()
    with nav_info:
        st.markdown(f"""
        <div style="display:flex;justify-content:space-between;align-items:center;padding:0.6rem 0;">
          <div class="sheet-title">
            Container {cont['index']:02d} / {n_cont}
            &nbsp;<span style="color:rgba(221,230,242,0.35);font-size:0.78rem;font-weight:400;">
              {lvl0} floor · {lvl1} stacked · {area_m2:.2f}/{floor_m2:.2f} m²
            </span>
          </div>
          <div class="sheet-eff">{eff:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
    with nav_r:
        if st.button("Next →", disabled=(idx == n_cont - 1), use_container_width=True):
            st.session_state.cont_idx = idx + 1
            st.rerun()

    fig = draw_container(cont, C, dpi=130, thumb=False)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    with nav_dl:
        st.markdown("<div style='margin-top:0.5rem'></div>", unsafe_allow_html=True)
        st.download_button(
            "⬇ PNG", data=buf,
            file_name=f"loadscan_container_{cont['index']:02d}.png",
            mime="image/png", key="dl_single",
            use_container_width=True,
        )

    # Dot navigator
    dots = ""
    for i in range(n_cont):
        active = "background:#6aaee8;width:20px;" if i == idx else "background:rgba(106,174,232,0.25);width:8px;"
        dots += f'<div style="height:6px;border-radius:999px;{active}transition:all 0.2s;"></div>'
    st.markdown(
        f'<div style="display:flex;gap:4px;align-items:center;justify-content:center;margin-top:0.8rem;">{dots}</div>',
        unsafe_allow_html=True
    )

# ── Legend ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="ae-divider"></div>', unsafe_allow_html=True)
legend_html = '<div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:1.2rem;">'
for lbl, col in label_color.items():
    legend_html += (
        f'<div style="display:flex;align-items:center;gap:6px;font-size:0.75rem;color:rgba(221,230,242,0.65);">'
        f'<div style="width:12px;height:12px;border-radius:3px;background:{col};flex-shrink:0;"></div>'
        f'<span style="color:{col};">{lbl}</span></div>'
    )
legend_html += (
    '</div>'
    '<div style="display:flex;gap:16px;font-size:0.72rem;color:rgba(221,230,242,0.35);margin-bottom:0.5rem;">'
    '<span>─── Floor (L0)</span><span style="border-bottom:1px dashed #6aaee8;">- - - Stacked (L1)</span>'
    '</div>'
)
st.markdown(legend_html, unsafe_allow_html=True)

# ── Placement detail table ─────────────────────────────────────────────────────
st.markdown('<div class="ae-label">Placement Detail</div>', unsafe_allow_html=True)

detail = []
for cont in containers_result:
    for p in cont["placed"]:
        cr = p["crate"]
        detail.append({
            "Container": cont["index"],
            "Crate #":   cr.collo,
            "Label":     cr.label,
            "L placed":  int(p["length"]),
            "W placed":  int(p["width"]),
            "H (mm)":    cr.H,
            "X (mm)":    int(p["x"]),
            "Y (mm)":    int(p["y"]),
            "Level":     "L1 stacked" if p.get("z", 1) == 2 else "L0 floor",
            "Rotated":   "↻" if p.get("rotated") else "—",
        })

if detail:
    st.dataframe(
        pd.DataFrame(detail),
        use_container_width=True,
        hide_index=True,
        height=min(400, 40 + len(detail) * 35),
    )

# ── Per-container efficiency table ────────────────────────────────────────────
st.markdown('<div style="margin-top:1.5rem;"></div>', unsafe_allow_html=True)
st.markdown('<div class="ae-label">Container Summary</div>', unsafe_allow_html=True)

summary = []
for cont in containers_result:
    lvl0 = sum(1 for p in cont["placed"] if p.get("z", 1) == 1)
    lvl1 = sum(1 for p in cont["placed"] if p.get("z", 1) == 2)
    summary.append({
        "Container": cont["index"],
        "Crates":    len(cont["placed"]),
        "Floor (L0)": lvl0,
        "Stacked (L1)": lvl1,
        "Area used (m²)": round(cont["area_used"] / 1_000_000, 2),
        "Floor area (m²)": round(floor_area / 1_000_000, 2),
        "Efficiency": f"{cont['eff_area'] * 100:.1f}%",
    })

st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div style="margin-top:1.5rem;padding:1rem 1.2rem;background:var(--bg3);
     border:1px solid var(--border2);border-radius:12px;
     font-size:0.78rem;color:var(--ink3);line-height:1.8;">
  <strong style="color:var(--sky);">LoadScan</strong> · BLF Skyline + Stacking ·
  {len(crates)} crates → {n_cont} containers ·
  Avg efficiency {avg_eff:.1f}% ·
  Container {C.length}×{C.width}×{C.height} mm ·
  {'Stacking enabled' if allow_stack else 'Stacking disabled'}
</div>
""", unsafe_allow_html=True)

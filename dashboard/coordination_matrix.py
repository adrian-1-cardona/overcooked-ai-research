"""
Interactive Streamlit Dashboard for Overcooked-AI Coordination Matrices.

Visualizes:
1. Dynamic Non-Square Cross-Play Matrices (Custom Row / Column Agent Selection).
2. Direct Side-by-Side Comparison (Frame Stack 104ch vs Baseline 26ch).
3. Preset Filters: Full Matrix, Frame Stack Focus, Heuristic Partner Tests.
4. Per-Level Heatmaps and Consolidated Macro Averages.
5. Clean Publication-Grade Agent Nomenclature (PPO[self], PPO[greedy], Greedy).
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gui.model_catalog import (
    CANONICAL_AGENT_NAMES,
    agent_display_name,
    layout_display_name,
)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="Overcooked Matrix Dashboard",
    layout="wide",
)

DEFAULT_CSV = Path("results/matrix.csv")

# Standardized Publication Nomenclature (shared with GUI via gui.model_catalog)
DISPLAY_NAME_MAP = dict(CANONICAL_AGENT_NAMES)
REVERSE_DISPLAY_MAP = {v: k for k, v in DISPLAY_NAME_MAP.items()}


def get_display_name(raw_name: str) -> str:
    return agent_display_name(raw_name)


st.title("Overcooked-AI Coordination Matrix Dashboard")
st.markdown(
    "Customizable cross-play evaluation matrix measuring teamwork and partner adaptation. "
    "Select any custom subset of **Chef 0 (Rows)**, **Chef 1 (Columns)**, and **Layouts**."
)

# -----------------------------------------------------------------------------
# Sidebar: Data & Filters
# -----------------------------------------------------------------------------
st.sidebar.header("Data Source")
csv_path = st.sidebar.text_input("CSV File Path", value=str(DEFAULT_CSV))

if not Path(csv_path).exists():
    st.error(f"No results file found at `{csv_path}`. Run evaluation first!")
    st.stop()

raw_df = pd.read_csv(csv_path)

# Normalize column names for legacy CSVs
if "agent" in raw_df.columns and "agent_0" not in raw_df.columns:
    raw_df = raw_df.rename(columns={"agent": "agent_0", "partner": "agent_1"})

# Add readable display name columns
raw_df["agent_0_display"] = raw_df["agent_0"].map(get_display_name)
raw_df["agent_1_display"] = raw_df["agent_1"].map(get_display_name)

all_raw_agents = sorted(list(set(raw_df["agent_0"].unique()) | set(raw_df["agent_1"].unique())))
all_display_agents = list(dict.fromkeys(get_display_name(a) for a in all_raw_agents))
row_display_options = sorted(raw_df["agent_0_display"].unique())
col_display_options = sorted(raw_df["agent_1_display"].unique())
all_levels = sorted(raw_df["level"].unique())

st.sidebar.markdown("---")
st.sidebar.header("Filter Presets")

preset = st.sidebar.selectbox(
    "Quick Preset",
    options=[
        "Custom Selection",
        "Full Matrix (All Agents)",
        "Replication Check (ppo[new] vs ppo[self])",
        "PPO Variants vs greedy",
        "FrameStack vs Baseline (ppo[fr, new] vs ppo[self])",
        "Partner Test with greedy",
    ],
    index=0,
)

# Presets mapping
if preset == "Full Matrix (All Agents)":
    default_rows = row_display_options
    default_cols = col_display_options
elif preset == "Replication Check (ppo[new] vs ppo[self])":
    default_rows = [
        a for a in row_display_options if a == get_display_name("ppo_sp") or a.startswith("ppo[new")
    ] or row_display_options
    default_cols = [
        a for a in col_display_options if a == get_display_name("ppo_sp") or a.startswith("ppo[new")
    ] or col_display_options
elif preset == "PPO Variants vs greedy":
    default_rows = [
        a for a in row_display_options if a == "UC" or a.startswith(("ppo[", "UC[", "UC ("))
    ] or row_display_options
    greedy_name = get_display_name("greedy")
    default_cols = [greedy_name] if greedy_name in col_display_options else col_display_options
elif preset == "FrameStack vs Baseline (ppo[fr, new] vs ppo[self])":
    default_rows = [
        a for a in row_display_options if "[fr" in a or a == "UC" or a.startswith("UC")
    ] or row_display_options
    candidate_cols = [
        a for a in col_display_options
        if a in (get_display_name("greedy"), get_display_name("ppo_sp"), get_display_name("ppo_fr_self"))
        or "[fr" in a
    ]
    default_cols = candidate_cols or col_display_options
elif preset == "Partner Test with greedy":
    candidate_rows = [
        get_display_name(a) for a in ["ppo_fr_self", "ppo_sp", "greedy"]
    ]
    default_rows = [a for a in candidate_rows if a in row_display_options]
    if not default_rows:
        default_rows = [
            a for a in row_display_options if a == get_display_name("greedy") or a == "UC" or a.startswith(("ppo[", "UC["))
        ] or row_display_options
    candidate_cols = [get_display_name("greedy"), get_display_name("ppo_sp")]
    default_cols = [a for a in candidate_cols if a in col_display_options] or col_display_options
else:
    default_rows = row_display_options
    default_cols = col_display_options

# Filter controls
st.sidebar.markdown("---")
st.sidebar.header("Custom Matrix Dimensions")

selected_rows = st.sidebar.multiselect(
    "Chef 0 (Red Hat - Rows)",
    options=row_display_options,
    default=[a for a in default_rows if a in row_display_options],
)

selected_cols = st.sidebar.multiselect(
    "Chef 1 (Blue Hat - Columns)",
    options=col_display_options,
    default=[a for a in default_cols if a in col_display_options],
)

selected_levels = st.sidebar.multiselect(
    "Kitchen Layouts",
    options=all_levels,
    default=all_levels,
    format_func=layout_display_name,
)

if not selected_rows:
    st.warning("Please select at least 1 agent for Chef 0 (Rows) in the sidebar.")
    st.stop()

if not selected_cols:
    st.warning("Please select at least 1 agent for Chef 1 (Columns) in the sidebar.")
    st.stop()

if not selected_levels:
    st.warning("Please select at least 1 Layout in the sidebar.")
    st.stop()

# Filter dataframe
df = raw_df[
    (raw_df["agent_0_display"].isin(selected_rows))
    & (raw_df["agent_1_display"].isin(selected_cols))
    & (raw_df["level"].isin(selected_levels))
].copy()

# -----------------------------------------------------------------------------
# Top Metric Overview Cards
# -----------------------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4)
m1.metric("Rows (Chef 0)", len(selected_rows))
m2.metric("Columns (Chef 1)", len(selected_cols))
m3.metric("Selected Layouts", len(selected_levels))
avg_filtered_score = df["score"].mean() if len(df) > 0 else 0.0
m4.metric("Mean Filtered Score", f"{avg_filtered_score:.1f}")

st.markdown("---")


# -----------------------------------------------------------------------------
# Matrix Rendering Function
# -----------------------------------------------------------------------------
def render_matrix(
    pivot_table: pd.DataFrame,
    title: str,
    subtitle: str = "",
    cbar_max: float = 250.0,
) -> None:
    # Ensure ordered according to sidebar selection without inventing 0.0 for unmeasured cells.
    pivot = pivot_table.reindex(index=selected_rows, columns=selected_cols)
    has_values = not pivot.isna().all().all()
    max_val = float(np.nanmax(pivot.values)) if has_values else 10.0

    # Dynamic figure sizing: does not need to be square!
    n_rows = max(1, len(selected_rows))
    n_cols = max(1, len(selected_cols))
    fig_w = max(4.5, n_cols * 1.5 + 2.0)
    fig_h = max(3.5, n_rows * 0.9 + 1.8)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    sns.heatmap(
        pivot,
        mask=pivot.isna(),
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        cbar=True,
        vmin=0.0,
        vmax=max(cbar_max, max_val),
        linewidths=1.2,
        linecolor="#1e293b",
        ax=ax,
        annot_kws={"size": 11, "weight": "bold"},
        cbar_kws={"label": "Soup Delivery Score"},
    )

    ax.set_title(title, fontsize=13, weight="bold", pad=12)
    ax.set_xlabel("Chef 1 (Blue Hat - Partner) →", fontsize=11, weight="bold", color="#1d4ed8")
    ax.set_ylabel("Chef 0 (Red Hat - Lead) →", fontsize=11, weight="bold", color="#b91c1c")

    plt.xticks(rotation=20, ha="right", fontsize=10, weight="semibold")
    plt.yticks(rotation=0, fontsize=10, weight="semibold")
    plt.tight_layout()

    st.pyplot(fig)
    if subtitle:
        st.caption(subtitle)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Main Dashboard Tabs
# -----------------------------------------------------------------------------
tab_labels = (
    ["Consolidated (Macro)"]
    + [f"Layout: {layout_display_name(lvl)}" for lvl in selected_levels]
    + ["Training Curves", "Raw Data"]
)
tabs = st.tabs(tab_labels)

# 1. Consolidated Tab
with tabs[0]:
    st.subheader("Consolidated Matrix (Macro Average Across Selected Levels)")
    st.markdown(
        "Shows average score across the selected layouts. "
        "Rows represent **Chef 0 (Red)**; Columns represent **Chef 1 (Blue)**."
    )

    layout_means = df.groupby(
        ["level", "agent_0_display", "agent_1_display"], as_index=False
    )["score"].mean()
    macro_pivot = layout_means.pivot_table(
        index="agent_0_display",
        columns="agent_1_display",
        values="score",
        aggfunc="mean",
    )
    render_matrix(
        macro_pivot,
        title="Consolidated Teamwork Score (Macro Mean)",
        subtitle=f"Averaged across {len(selected_levels)} layout(s): {', '.join(layout_display_name(lvl) for lvl in selected_levels)}",
    )

# 3. Individual Level Tabs
for idx, lvl in enumerate(selected_levels, start=1):
    lvl_display = layout_display_name(lvl)
    with tabs[idx]:
        st.subheader(f"Level: {lvl_display} Coordination Matrix")
        level_df = df[df["level"] == lvl]
        level_pivot = level_df.pivot_table(
            index="agent_0_display",
            columns="agent_1_display",
            values="score",
            aggfunc="mean",
        )
        pair_counts = level_df.groupby(["agent_0_display", "agent_1_display"]).size()
        if len(pair_counts) == 0:
            trial_note = "no recorded trials"
        elif pair_counts.min() == pair_counts.max():
            trial_note = f"{int(pair_counts.iloc[0])} trials per pair"
        else:
            trial_note = f"{int(pair_counts.min())}–{int(pair_counts.max())} trials per pair"
        render_matrix(
            level_pivot,
            title=f"Coordination Matrix - {lvl_display}",
            subtitle=f"Average score across {trial_note} on {lvl_display}.",
        )

# 4. Raw Data Tab
with tabs[-1]:
    st.subheader("Evaluation Trials Data")
    st.dataframe(
        df[["agent_0_display", "agent_1_display", "level", "trial", "score", "dishes", "collisions"]],
        use_container_width=True,
    )
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Filtered CSV",
        data=csv_bytes,
        file_name="filtered_matrix.csv",
        mime="text/csv",
    )

# Training Curves Tab
with tabs[-2]:
    from dashboard.training_curves import discover_progress, read_log
    st.subheader("Training progress by seed and kitchen")
    st.caption("Training reward is collected during learning. The dashed reference is a separate 100-game evaluation, not a stopping target.")
    layout_choice = st.selectbox(
        "Kitchen",
        ["cramped_room", "asymmetric_advantages", "coordination_ring", "forced_coordination", "counter_circuit_o_1order", "all_layouts_padded"],
        format_func=layout_display_name,
    )
    x_axis = st.selectbox("Horizontal axis", ["Environment steps", "Iteration"])
    root = Path(__file__).resolve().parents[1]
    curves = discover_progress(root, layout_choice, steps=x_axis == "Environment steps")
    if not curves:
        for path in sorted((root / "results").glob("*training*.log")) + sorted((root / "results").glob("*multiseed*.log")):
            curves.extend(read_log(path, layout_choice))
        if curves:
            st.caption("Legacy logs: iteration axis; seeds and restarts remain separate.")
    available = {f"{c.source}::{c.label}": c for c in curves}
    selected = st.multiselect("Runs", list(available), default=list(available), format_func=lambda key: available[key].label)
    reference = {"cramped_room": 230.6, "asymmetric_advantages": 438.0, "coordination_ring": 237.8, "forced_coordination": 178.4, "counter_circuit_o_1order": 160.8}
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for key in selected:
        curve = available[key]
        color = None
        for index, segment in enumerate(curve.segments):
            if not segment:
                continue
            line, = ax.plot([p[0] for p in segment], [p[1] for p in segment], label=curve.label if index == 0 else None, color=color, linewidth=1.5)
            color = line.get_color()
    if layout_choice in reference:
        ax.axhline(reference[layout_choice], color="black", linestyle="--", label=f"ppo[self]: separate test mean ({reference[layout_choice]})")
    ax.set(title=f"Training reward: {layout_display_name(layout_choice)}", xlabel=(available[selected[0]].x_label if selected else x_axis), ylabel="Sparse team reward during training")
    ax.grid(True, alpha=.25)
    if selected or layout_choice in reference:
        ax.legend()
    st.pyplot(fig)
    plt.close(fig)

# -----------------------------------------------------------------------------
# Scientific Notes Expander
# -----------------------------------------------------------------------------
with st.expander("Scientific Notes & Reading Guide", expanded=False):
    st.markdown(
        """
        - **Nomenclature Guide:**
          - `UC` / `UC[fr, self, s*]`: Universal Chef PPO policy ($k=4$, 104 ch) trained across all 5 benchmark layouts on 9x5 padded observation grids.
          - `ppo[new]`: Feedforward CNN ($k=1$, 26 ch), trained from scratch with each bundled self-play baseline's configuration and budget.
          - `ppo[new] (legacy)`: Earlier single-frame recurrent run with mismatched training settings.
          - `ppo[fr, new, s*]` / `ppo[fr,self]`: Custom frame-stacked PPO policy ($k=4$, 104 ch), trained in self-play.
          - `ppo[self]`: Bundled pretrained self-play feedforward CNN (shown as `ppo[self]` in Matrix Mode and `ppo[self] (Pretrained RL)` in Live/Train Mode).
          - `ppo[greedy]` / `ppo[self,greedy]`: PPO trained against `greedy` or in a 50/50 self-play + `greedy` mix.
          - `greedy`: Algorithmic heuristic A* motion planner.
          - `random`: Uniform random baseline.
        - **Non-Square Matrices:** Rows and Columns do not need to match. You can inspect isolated 2×3 or 1×6 comparisons.
        - **Role Asymmetry:** Chef indices identify seats; starting positions and possible roles depend on the layout.
        """
    )

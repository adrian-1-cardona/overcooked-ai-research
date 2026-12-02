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

# Standardized Publication Nomenclature
DISPLAY_NAME_MAP = {
    "ppo_padded_all": "UC",
    "ppo_new_self": "ppo[new] (legacy)",
    "ppo_new_self_matched": "ppo[new]",
    "ppo_fr_self": "ppo[fr,self]",
    "ppo_fr_bc": "ppo[fr,bc]",
    "ppo_sp": "ppo[self]",
    "ppo": "ppo[self]",
    "ppo_bc": "ppo[bc]",
    "bc": "bc",
    "greedy": "greedy",
    "random": "random",
}

REVERSE_DISPLAY_MAP = {v: k for k, v in DISPLAY_NAME_MAP.items()}


def get_display_name(raw_name: str) -> str:
    return DISPLAY_NAME_MAP.get(raw_name, raw_name)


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
        "PPO Variants vs greedy (4x1)",
        "FrameStack vs Baseline (ppo[fr,self] vs ppo[self])",
        "Human-Aware Comparison (ppo[fr,bc] vs ppo[bc] & bc)",
        "Partner Test with greedy",
    ],
    index=0,
)

# Presets mapping
if preset == "Full Matrix (All Agents)":
    default_rows = row_display_options
    default_cols = col_display_options
elif preset == "Replication Check (ppo[new] vs ppo[self])":
    candidates = [get_display_name(a) for a in ["ppo_new_self_matched", "ppo_new_self", "ppo_sp"]]
    default_rows = [a for a in candidates if a in row_display_options] or row_display_options
    default_cols = [a for a in candidates if a in col_display_options] or col_display_options
elif preset == "PPO Variants vs greedy (4x1)":
    candidate_rows = [
        get_display_name(a)
        for a in ["ppo_new_self_matched", "ppo_new_self", "ppo_fr_self", "ppo_fr_bc", "ppo_sp", "ppo_padded_all"]
    ]
    default_rows = [a for a in candidate_rows if a in row_display_options] or row_display_options
    greedy_name = get_display_name("greedy")
    default_cols = [greedy_name] if greedy_name in col_display_options else col_display_options
elif preset == "FrameStack vs Baseline (ppo[fr,self] vs ppo[self])":
    candidate_rows = [get_display_name("ppo_fr_self"), get_display_name("ppo_fr_bc")]
    default_rows = [a for a in candidate_rows if a in row_display_options] or row_display_options
    candidate_cols = [get_display_name(a) for a in ["greedy", "ppo_sp", "bc", "ppo_fr_self"]]
    default_cols = [a for a in candidate_cols if a in col_display_options] or col_display_options
elif preset == "Human-Aware Comparison (ppo[fr,bc] vs ppo[bc] & bc)":
    candidate_rows = [get_display_name(a) for a in ["ppo_fr_bc", "ppo_bc", "ppo_fr_self", "ppo_sp"]]
    default_rows = [a for a in candidate_rows if a in row_display_options] or row_display_options
    candidate_cols = [get_display_name(a) for a in ["bc", "ppo_bc", "greedy", "ppo_sp"]]
    default_cols = [a for a in candidate_cols if a in col_display_options] or col_display_options
elif preset == "Partner Test with greedy":
    candidate_rows = [get_display_name(a) for a in ["ppo_fr_self", "ppo_fr_bc", "ppo_sp", "greedy"]]
    default_rows = [a for a in candidate_rows if a in row_display_options] or row_display_options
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
    ["Consolidated (Macro)", "Side-by-Side: fr vs ppo"]
    + [f"Layout: {lvl}" for lvl in selected_levels]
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
        subtitle=f"Averaged across {len(selected_levels)} layout(s): {', '.join(selected_levels)}",
    )

# 2. Side-by-Side Comparison Tab: ppo[fr,...] vs Baseline
with tabs[1]:
    # Determine the primary frame-stack model and baseline model present in data
    pref_fs = get_display_name("ppo_fr_self")
    pref_base = get_display_name("ppo_sp")
    
    fs_key = pref_fs if pref_fs in all_display_agents else (
        get_display_name("frppovgreedy") if get_display_name("frppovgreedy") in all_display_agents else all_display_agents[0]
    )
    base_key = pref_base if pref_base in all_display_agents else (
        get_display_name("ppo_v_greedy") if get_display_name("ppo_v_greedy") in all_display_agents else (
            all_display_agents[1] if len(all_display_agents) > 1 else all_display_agents[0]
        )
    )

    st.subheader(f"Direct Comparison: {fs_key} vs {base_key}")
    st.markdown(
        f"Directly isolates **`{fs_key}`** against the baseline **`{base_key}`** "
        "paired with foreign partners across the selected levels."
    )

    comp_df = raw_df[raw_df["level"].isin(selected_levels)].copy()

    # Compare when playing with Greedy and PPO[self]
    partner_keys = [p for p in [get_display_name("greedy"), get_display_name("ppo_sp"), get_display_name("bc")] if p in all_display_agents]
    if not partner_keys:
        partner_keys = [a for a in all_display_agents if a != fs_key][:2]

    col_fs, col_base, col_delta = st.columns(3)

    fs_scores = comp_df[
        (comp_df["agent_0_display"] == fs_key)
        & (comp_df["agent_1_display"].isin(partner_keys))
    ].groupby("agent_1_display")["score"].mean()

    base_scores = comp_df[
        (comp_df["agent_0_display"] == base_key)
        & (comp_df["agent_1_display"].isin(partner_keys))
    ].groupby("agent_1_display")["score"].mean()

    with col_fs:
        st.markdown(f"#### {fs_key}")
        for p in partner_keys:
            val = fs_scores.get(p, 0.0)
            st.metric(f"Paired with {p}", f"{val:.1f} pts")

    with col_base:
        st.markdown(f"#### {base_key}")
        for p in partner_keys:
            val = base_scores.get(p, 0.0)
            st.metric(f"Paired with {p}", f"{val:.1f} pts")

    with col_delta:
        st.markdown("#### Frame Stack Advantage (Δ)")
        for p in partner_keys:
            v_fs = fs_scores.get(p, 0.0)
            v_base = base_scores.get(p, 0.0)
            diff = v_fs - v_base
            pct = (diff / max(v_base, 0.001)) * 100
            st.metric(
                f"Advantage vs {p}",
                f"{diff:+.1f} pts",
                delta=f"{pct:+.1f}%",
            )

    st.markdown("---")
    st.markdown("##### Detailed Head-to-Head Table")
    head_pivot = comp_df[
        (comp_df["agent_0_display"].isin([fs_key, base_key]))
        & (comp_df["agent_1_display"].isin(selected_cols))
    ].pivot_table(
        index="agent_0_display",
        columns="agent_1_display",
        values="score",
        aggfunc="mean",
    )
    st.dataframe(head_pivot.round(1), use_container_width=True)

# 3. Individual Level Tabs
for idx, lvl in enumerate(selected_levels, start=2):
    with tabs[idx]:
        st.subheader(f"Level: {lvl} Coordination Matrix")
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
            title=f"Coordination Matrix - {lvl}",
            subtitle=f"Average score across {trial_note} on {lvl}.",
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
    import re

    st.subheader("Live & Baseline Training Curves (sparse_reward_mean)")
    st.markdown(
        "Select any training logs in `results/` to compare their learning curves against "
        "**`ppo[new]`** and the **Overcooked devs' `ppo[self]`** baseline."
    )

    BUNDLED_SP_REF = {
        "cramped_room": 230.6,
        "asymmetric_advantages": 438.0,
        "coordination_ring": 237.8,
        "forced_coordination": 178.4,
        "counter_circuit_o_1order": 160.8,
        "all_layouts_padded": 249.12,
    }

    LOG_DISPLAY_MAP = {
        "ppo_new_training": "ppo[new] (matched)",
        "uc_fr_self_multiseed": "UC fr_ppo[new] (live 5-seed)",
        "ppo_fr_self_multiseed": "ppo_fr[self] (live 5-seed)",
        "ppo_fr_self_training": "ppo[fr,self]",
        "ppo_fr_bc_training": "ppo[fr,bc]",
        "ppo_padded_all_training": "UC",
    }

    log_files = sorted(Path("results").glob("*training*.log")) + sorted(Path("results").glob("*multiseed*.log"))
    log_map = {LOG_DISPLAY_MAP.get(p.stem, p.stem): p for p in log_files}

    if not log_map:
        st.info("No training logs found in `results/`.")
    else:
        default_logs = [
            LOG_DISPLAY_MAP[k]
            for k in ("ppo_new_training", "uc_fr_self_multiseed", "ppo_fr_self_multiseed")
            if LOG_DISPLAY_MAP[k] in log_map
        ]
        selected_logs = st.multiselect(
            "Select Agents (Live & Finished)",
            options=list(log_map.keys()),
            default=default_logs or list(log_map.keys())[:2],
        )
        layout_choice = st.selectbox(
            "Layout / Scope",
            options=["cramped_room", "asymmetric_advantages", "coordination_ring", "forced_coordination", "counter_circuit_o_1order", "all_layouts_padded"],
            index=0,
        )

        pat_layout = re.compile(r"\[([a-z0-9_]+)\s+(\d+)/\d+\].*?Reward:\s*([0-9.]+)")
        pat_padded = re.compile(r"^\[(\d+)/\d+\].*?Reward:\s*([0-9.]+)")

        fig, ax = plt.subplots(figsize=(10, 4.5))
        plotted = False
        for name in selected_logs:
            xs, ys = [], []
            for line in log_map[name].read_text(errors="ignore").splitlines():
                m_lay = pat_layout.search(line)
                if m_lay:
                    lay, it, rew = m_lay.group(1), int(m_lay.group(2)), float(m_lay.group(3))
                    if lay == layout_choice:
                        xs.append(it)
                        ys.append(rew)
                else:
                    m_pad = pat_padded.search(line.strip())
                    if m_pad and layout_choice == "all_layouts_padded":
                        xs.append(int(m_pad.group(1)))
                        ys.append(float(m_pad.group(2)))
            if xs:
                ax.plot(xs, ys, label=name, linewidth=2)
                plotted = True

        ref_val = BUNDLED_SP_REF.get(layout_choice)
        if ref_val is not None:
            ax.axhline(ref_val, color="black", linestyle="--", linewidth=1.5, label=f"ppo[self] (Overcooked devs): {ref_val}")

        ax.set_title(f"Training Curve — {layout_choice}")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("sparse_reward_mean")
        ax.grid(True, alpha=0.3)
        if plotted or ref_val is not None:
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
          - `UC`: Universal Chef PPO policy ($k=4$, 104 ch) trained across all 5 benchmark layouts on 9x5 padded observation grids.
          - `ppo[new]`: Feedforward CNN ($k=1$, 26 ch), trained from scratch with each bundled self-play baseline's configuration and budget.
          - `ppo[new] (legacy)`: Earlier single-frame recurrent run with mismatched training settings.
          - `ppo[fr,self]`: Custom frame-stacked PPO policy ($k=4$, 104 ch), trained in self-play; existing checkpoints include an LSTM.
          - `ppo[fr,bc]`: Custom frame-stacked PPO policy ($k=4$, 104 ch), trained alongside BC; existing checkpoints include an LSTM.
          - `ppo[self]`: Bundled pretrained self-play feedforward CNN. This is the same policy as the GUI's `PPO (Pretrained RL)` / `ppo[self] (Pretrained RL)` entry.
          - `ppo[bc]`: Bundled PPO trained with a human BC partner; separate from the self-play policy.
          - `bc`: Human Behavior Cloning policy model.
          - `greedy`: Algorithmic heuristic A* motion planner.
          - `random`: Uniform random baseline.
        - **Non-Square Matrices:** Rows and Columns do not need to match. You can inspect isolated 2×3 or 1×6 comparisons.
        - **Role Asymmetry:** Chef indices identify seats; starting positions and possible roles depend on the layout.
        """
    )

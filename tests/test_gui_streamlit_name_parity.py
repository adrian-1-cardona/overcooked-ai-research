"""Verify GUI and Streamlit dashboards share identical agent and layout display names."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pygame
import pytest

from dashboard.training_curves import discover_progress
from gui import agent_manager
from gui.agent_database import AgentDatabase
from gui.app import OvercookedApp
from gui.model_catalog import agent_display_name, layout_display_name


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("ppo_sp", "ppo[self]"),
        ("ppo", "ppo[self]"),
        ("ppo_bc", "ppo[bc]"),
        ("bc", "bc"),
        ("greedy", "greedy"),
        ("random", "random"),
        ("ppo_new_self_matched", "ppo[new]"),
        ("ppo_new_self", "ppo[new] (legacy)"),
        ("ppo_fr_self", "ppo[fr,self]"),
        ("ppo_fr_self_matched", "ppo[fr,self] (matched)"),
        ("ppo_fr_bc", "ppo[fr,bc]"),
        ("ppo_fr_bc_matched", "ppo[fr,bc] (matched)"),
        ("ppo_padded_all", "UC"),
        ("ppo_padded_all_matched", "UC (matched)"),
        ("ppo_greedy", "ppo[greedy]"),
        ("ppo_v_greedy", "ppo[self,greedy]"),
        ("ppo_50_50", "ppo[self,greedy]"),
        ("frgreedy", "ppo[fr,greedy]"),
        ("frppovgreedy", "ppo[fr,self,greedy]"),
        ("ppo_sp_cramped_room", "ppo[self] (cramped_room)"),
        ("ppo_fr_self_ms_seed0", "ppo[fr, new, s0]"),
        ("uc_fr_self_seed2", "UC[fr, self, s2]"),
        ("custom:/tmp/models/ppo_fr_self", "ppo[fr,self]"),
        ("custom:/tmp/models/ppo_greedy", "ppo[greedy]"),
    ],
)
def test_canonical_agent_display_names(raw, expected):
    assert agent_display_name(raw) == expected


@pytest.mark.parametrize(
    "layout_id,expected",
    [
        ("cramped_room", "Cramped Room"),
        ("asymmetric_advantages", "Asymmetric Advantages"),
        ("coordination_ring", "Coordination Ring"),
        ("forced_coordination", "Forced Coordination"),
        ("counter_circuit_o_1order", "Counter Circuit"),
        ("all_layouts", "All Maps"),
        ("all_layouts_padded", "All Maps (Padded)"),
    ],
)
def test_canonical_layout_display_names(layout_id, expected):
    assert layout_display_name(layout_id) == expected


def _fake_streamlit(monkeypatch, csv_path: Path, preset: str = "Custom Selection"):
    captured: dict[str, object] = {}

    class DummyTab:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class DummySidebar:
        def header(self, *args, **kwargs):
            pass

        def markdown(self, *args, **kwargs):
            pass

        def text_input(self, label, value="", **kwargs):
            return str(csv_path)

        def selectbox(self, label, options, index=0, **kwargs):
            if label == "Quick Preset":
                captured["preset_options"] = list(options)
                return preset
            return options[index]

        def multiselect(self, label, options, default=None, format_func=None, **kwargs):
            formatted = [format_func(o) if format_func else o for o in options]
            captured[label] = {"options": list(options), "formatted": formatted, "default": list(default or [])}
            return list(default or [])

    st = ModuleType("streamlit")
    st.sidebar = DummySidebar()
    st.set_page_config = lambda **kw: None
    st.title = lambda *a, **kw: None
    st.markdown = lambda *a, **kw: None
    st.caption = lambda *a, **kw: None
    st.subheader = lambda *a, **kw: None
    st.error = lambda msg: (_ for _ in ()).throw(AssertionError(f"Unexpected st.error: {msg}"))
    st.warning = lambda msg: (_ for _ in ()).throw(AssertionError(f"Unexpected st.warning: {msg}"))
    st.stop = lambda: (_ for _ in ()).throw(RuntimeError("st.stop"))
    st.columns = lambda n: [SimpleNamespace(metric=lambda *a, **kw: None) for _ in range(n)]
    st.tabs = lambda labels: [DummyTab() for _ in labels]
    st.pyplot = lambda *a, **kw: None
    st.dataframe = lambda *a, **kw: None
    st.download_button = lambda *a, **kw: None
    st.expander = lambda *a, **kw: DummyTab()
    st.selectbox = lambda label, options, index=0, format_func=None, **kw: (
        captured.setdefault("curve_kitchens", [format_func(o) if format_func else o for o in options])
        and options[index]
    )
    st.multiselect = lambda label, options, default=None, format_func=None, **kw: (
        captured.setdefault("curve_runs", [format_func(o) if format_func else o for o in options])
        and list(default or [])
    )

    monkeypatch.setitem(sys.modules, "streamlit", st)
    return captured


def test_gui_and_streamlit_sidebar_names_match(monkeypatch, tmp_path):
    model_names = [
        "ppo_fr_self",
        "ppo_fr_bc",
        "ppo_fr_self_matched",
        "ppo_new_self_matched",
        "ppo_new_self",
        "ppo_padded_all",
        "ppo_greedy",
        "ppo_v_greedy",
        "ppo_fr_self_ms_seed0",
        "uc_fr_self_seed0",
    ]
    models_root = tmp_path / "models"
    models_root.mkdir()
    for name in model_names:
        model_dir = models_root / name
        (model_dir / "cramped_room" / "logs").mkdir(parents=True)
        (model_dir / "metadata.json").write_text("{}")
        (model_dir / "cramped_room" / "logs" / "progress.csv").write_text(
            "training_iteration,num_env_steps_sampled,custom_metrics/sparse_reward_mean\n1,1000,10.0\n"
        )

    monkeypatch.setattr(agent_manager, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(AgentDatabase, "load", lambda **kw: [])
    pygame.init()
    app = OvercookedApp(initial_layout="cramped_room", horizon=2)

    matrix_options = dict(app._get_matrix_agent_options())
    matrix_labels = {
        aid: label for aid, label in app._get_matrix_agent_options()
    }
    full_custom_labels = {
        Path(val.removeprefix("custom:")).name: label
        for label, val in app._get_full_agent_options()
        if val.startswith("custom:")
    }

    csv_agents = ["ppo_sp", "greedy", "random", "bc", "ppo_bc", *model_names]
    csv_levels = [
        "cramped_room",
        "asymmetric_advantages",
        "coordination_ring",
        "forced_coordination",
        "counter_circuit_o_1order",
    ]
    csv_path = tmp_path / "matrix.csv"
    rows = ["agent_0,agent_1,level,trial,score,dishes,collisions"]
    for a in csv_agents:
        for lvl in csv_levels:
            rows.append(f"{a},{a},{lvl},1,100.0,5,0")
    csv_path.write_text("\n".join(rows) + "\n")

    captured = _fake_streamlit(monkeypatch, csv_path)
    ns = runpy.run_path(str(Path(__file__).resolve().parents[1] / "dashboard" / "coordination_matrix.py"))
    st_get_display = ns["get_display_name"]

    for raw in csv_agents:
        st_label = st_get_display(raw)
        if raw in matrix_options:
            assert matrix_labels[raw] == st_label
        if raw in full_custom_labels:
            assert full_custom_labels[raw] == st_label

    st_rows = set(captured["Chef 0 (Red Hat - Rows)"]["options"])
    st_cols = set(captured["Chef 1 (Blue Hat - Columns)"]["options"])
    assert set(matrix_labels.values()).issubset(st_rows)
    assert set(matrix_labels.values()).issubset(st_cols)

    # Sidebar layout names in Streamlit match GUI Matrix Mode layout checkboxes.
    gui_level_labels = {lid: cb.text for lid, cb in app.matrix_level_checkboxes.items()}
    st_layouts = dict(
        zip(
            captured["Kitchen Layouts"]["options"],
            captured["Kitchen Layouts"]["formatted"],
        )
    )
    assert st_layouts == gui_level_labels

    # Live Game layout dropdown labels for the 5 benchmark layouts also match.
    live_layouts = {val: lbl for lbl, val in app.dropdown_layout.options if val in gui_level_labels}
    assert live_layouts == gui_level_labels

    # Training Curves tab displays identical model names.
    curves = {c.source.parent.parent.parent.name: c.label for c in discover_progress(tmp_path, "cramped_room")}
    for name in model_names:
        assert curves[name] == st_get_display(name) == full_custom_labels[name] == matrix_labels[name]


def test_streamlit_ppo_presets_select_seeded_and_matched_variants(monkeypatch, tmp_path):
    csv_path = tmp_path / "matrix.csv"
    agents = ["greedy", "ppo_sp", "ppo_new_self_matched", "ppo_fr_self_ms_seed0", "uc_fr_self_seed0"]
    rows = ["agent_0,agent_1,level,trial,score,dishes,collisions"]
    for a0 in agents:
        for a1 in agents:
            rows.append(f"{a0},{a1},cramped_room,1,120.0,6,0")
    csv_path.write_text("\n".join(rows) + "\n")

    captured = _fake_streamlit(monkeypatch, csv_path, preset="PPO Variants vs greedy")
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "dashboard" / "coordination_matrix.py"))
    assert all("bc" not in opt.lower() for opt in captured["preset_options"])
    assert set(captured["Chef 0 (Red Hat - Rows)"]["default"]) == {
        "ppo[self]",
        "ppo[new]",
        "ppo[fr, new, s0]",
        "UC[fr, self, s0]",
    }
    assert captured["Chef 1 (Blue Hat - Columns)"]["default"] == ["greedy"]


def test_temp_and_checkpoint_dirs_are_excluded_from_gui_options(monkeypatch, tmp_path):
    models_root = tmp_path / "models"
    (models_root / "checkpoint_000001").mkdir(parents=True)
    (models_root / "checkpoint_000001" / "metadata.json").write_text("{}")
    (models_root / "ppo_new_self_matched").mkdir(parents=True)
    (models_root / "ppo_new_self_matched" / "metadata.json").write_text("{}")

    monkeypatch.setattr(agent_manager, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        AgentDatabase,
        "load",
        lambda **kw: [{"id": "run_1", "name": "run", "checkpoint_path": "/private/var/folders/xx/pytest-of-u/pytest-1/run"}],
    )
    labels = [label for label, _ in agent_manager.get_custom_trained_agents()]
    assert labels == ["ppo[new]"]

"""Exercise real checkbox events using temporary model files, never training outputs."""
import json
from pathlib import Path
from unittest.mock import Mock

import pygame
import pytest

from gui.app import OvercookedApp
from gui.agent_database import AgentDatabase
from gui.model_catalog import seed_display_name, training_block_reason


@pytest.mark.parametrize("folder,label", [
    ("ppo_fr_self_ms_seed0", "ppo[fr, new, s0]"),
    ("ppo_fr_self_ms_seed1", "ppo[fr, new, s1]"),
    ("ppo_fr_self_ms_seed4", "ppo[fr, new, s4]"),
    ("uc_fr_self_seed1", "UC[fr, self, s1]"),
    ("uc_fr_bc_seed2", "UC[fr, bc, s2]"),
    ("ppo_new_self_matched", None),
])
def test_seed_labels(folder, label):
    assert seed_display_name(folder) == label


def make_model(root, seed, status):
    path = root / f"ppo_fr_self_ms_seed{seed}"
    path.mkdir()
    (path / "metadata.json").write_text('{}')
    (path / "training_status.json").write_text(json.dumps({"status": status}))
    return path


def test_status_and_manifest_are_read_only(tmp_path):
    path = make_model(tmp_path, 1, "completed")
    manifest = tmp_path / "ppo_fr_self_ms_multiseed_manifest.json"
    manifest.write_text(json.dumps({"status": {"1": "running"}}))
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
    assert training_block_reason(path) == "training"
    assert {p: p.read_bytes() for p in before} == before
    manifest.write_text(json.dumps({"status": {"1": "completed"}}))
    assert training_block_reason(path) is None


@pytest.fixture
def app(monkeypatch, tmp_path):
    import gui.app as module
    completed = make_model(tmp_path, 1, "completed")
    training = make_model(tmp_path, 2, "training")
    choices = [(seed_display_name(p), f"custom:{p}") for p in (completed, training)]
    choices += [(f"Extra {n}", f"custom:{tmp_path / ('extra_' + str(n))}") for n in range(25)]
    monkeypatch.setattr(module, "get_custom_trained_agents", lambda: choices)
    monkeypatch.setattr(AgentDatabase, "load", lambda **kw: [])
    pygame.init()
    instance = OvercookedApp(initial_layout="cramped_room", horizon=2)
    instance._on_mode_changed("matrix")
    instance.train_process = Mock()
    yield instance
    # FontManager caches SDL font objects across GUI tests in this process.
    pygame.event.clear()


def click(app, checkbox):
    pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=checkbox.rect.center))
    app.handle_events()


def test_real_clicks_enable_only_finished_seeds_and_preserve_choices(app):
    ready = app.matrix_agent_checkboxes["ppo_fr_self_ms_seed1"]
    busy = app.matrix_agent_checkboxes["ppo_fr_self_ms_seed2"]
    assert ready.text == "ppo[fr, new, s1]"
    assert ready.is_enabled
    assert not busy.is_enabled
    assert "training" in busy.text
    click(app, ready)
    assert app.matrix_agents["ppo_fr_self_ms_seed1"]
    click(app, busy)
    assert not app.matrix_agents["ppo_fr_self_ms_seed2"]
    app._toggle_matrix_agent("ppo_fr_self_ms_seed2", True)
    assert not app.matrix_agents["ppo_fr_self_ms_seed2"]
    app._refresh_agent_options()
    assert app.matrix_agents["ppo_fr_self_ms_seed1"]
    assert not app.matrix_agents["ppo_fr_self_ms_seed2"]
    values = [val for _, val in app.agent_options]
    assert any("seed1" in val for val in values)
    assert not any("seed2" in val for val in values)
    assert app.train_process.mock_calls == []


def test_scroll_exposes_last_agent_and_keeps_levels_and_run_reachable(app, monkeypatch):
    assert app.matrix_scroll_max > 0
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: app.matrix_agents_viewport.center)
    pygame.event.post(pygame.event.Event(pygame.MOUSEWHEEL, y=-100, x=0))
    app.handle_events()
    last = app.matrix_agent_checkboxes["random"]
    assert app.matrix_agents_viewport.contains(last.rect)
    click(app, last)
    assert app.matrix_agents["random"]
    assert app.matrix_levels_header_y >= app.matrix_agents_viewport.bottom
    assert app.matrix_k_header_y + 30 < app.window_height - 80
    app._draw_frame()
    assert app.btn_run_matrix.rect.bottom < app.window_height
    assert app.train_process.mock_calls == []


def test_selection_does_not_rewrite_registry(monkeypatch, tmp_path):
    import gui.agent_database as database
    registry = tmp_path / "registry.json"
    registry.write_text('[{"id": "stale", "checkpoint_path": "/missing"}]')
    monkeypatch.setattr(database, "REGISTRY_FILE", registry)
    monkeypatch.setattr(database, "MODELS_DIR", tmp_path)
    save = Mock()
    monkeypatch.setattr(AgentDatabase, "save", save)
    original = registry.read_bytes()
    assert AgentDatabase.load(sync=False)[0]["id"] == "stale"
    assert registry.read_bytes() == original
    save.assert_not_called()


def test_live_and_matrix_start_refuse_seed_still_being_written(app, monkeypatch):
    import gui.app as module
    create = Mock()
    monkeypatch.setattr(module, "create_agent", create)
    busy_path = app.matrix_agent_paths["ppo_fr_self_ms_seed2"]
    app.selected_agent_0_type = f"custom:{busy_path}"
    app._start_live_loading()
    assert app.live_load_future is None
    assert "still training" in app.status_message
    app.start_game()
    create.assert_not_called()
    app.matrix_agents = {"ppo_fr_self_ms_seed2": True}
    app.start_matrix_benchmark()
    assert not app.matrix_running
    assert "Still training" in app.matrix_status
    assert app.train_process.mock_calls == []

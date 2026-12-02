"""The replication recipe must not inherit the custom experiment's fixed budget."""
from types import SimpleNamespace
from unittest.mock import Mock
import pytest

from gui.app import OvercookedApp


def test_replication_recipe_launches_with_bundled_budget(monkeypatch, tmp_path):
    import gui.app as module
    app = OvercookedApp.__new__(OvercookedApp)
    for key, value in {
        "train_agent_name": "ppo[new]", "train_recipe": "ppo_new", "train_layout": "all_layouts",
        "train_iters": 650, "btn_view_trained": SimpleNamespace(), "train_log_file": None,
        "btn_pause_training": SimpleNamespace(),
    }.items():
        setattr(app, key, value)
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    popen = Mock(return_value=SimpleNamespace())
    monkeypatch.setattr(module, "subprocess", SimpleNamespace(Popen=popen, STDOUT=module.subprocess.STDOUT))
    app._start_training()
    try:
        cmd = popen.call_args.args[0]
        assert "--iters" not in cmd
        assert cmd[cmd.index("--recipe") + 1] == "ppo_new"
        assert cmd[cmd.index("--out-dir") + 1].endswith("models/ppo_new_self_matched")
        assert app.train_progress_total == 3150
    finally:
        app.train_log_file.close()


@pytest.mark.parametrize("layout,expected", [("all_layouts", 3150), ("cramped_room", 550)])
def test_replication_preview_uses_each_layout_budget(layout, expected):
    app = OvercookedApp.__new__(OvercookedApp)
    app.train_recipe = "ppo_new"
    app.train_iters = 650
    assert app._training_iteration_budget(layout) == expected


def test_replication_completion_registers_matched_checkpoint_dir(monkeypatch, tmp_path):
    import json
    import gui.app as module
    from gui.agent_database import AgentDatabase

    matched_dir = tmp_path / "models" / "ppo_new_self_matched"
    matched_dir.mkdir(parents=True)
    status_file = tmp_path / "results" / "training_status.json"
    status_file.parent.mkdir(parents=True)
    status_file.write_text(json.dumps({
        "status": "completed",
        "recipe": "ppo_new",
        "layout": "all_layouts",
        "reward_mean": 210.0,
        "checkpoint_dir": str(matched_dir),
    }))

    app = OvercookedApp.__new__(OvercookedApp)
    for key, value in {
        "train_is_paused": False,
        "train_view": "active",
        "train_recipe": "ppo_new",
        "train_layout": "all_layouts",
        "train_last_trained_name": "ppo[new]",
        "train_agent_1": "ppo",
        "train_agent_1_pct": 100,
        "train_agent_2": "ppo",
        "train_agent_2_pct": 0,
        "train_reward_mean": 0.0,
        "train_process": None,
        "train_eta_seconds": 10,
        "train_eta_str": "10s",
        "train_last_poll_time": 0.0,
    }.items():
        setattr(app, key, value)

    recorded = {}
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(app, "_refresh_agent_options", lambda: None)
    monkeypatch.setattr(AgentDatabase, "add_agent", lambda **kw: recorded.update(kw))
    app._poll_training_progress()
    assert recorded["checkpoint_path"] == matched_dir
    assert recorded["name"] == "ppo[new]"
    assert app.train_view == "complete"

"""Evaluation controls remain responsive without changing training or selections."""
from concurrent.futures import Future
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

from gui.app import AppState, OvercookedApp


def test_live_loading_is_nonblocking_and_uses_only_selected_agents(monkeypatch):
    import gui.app as module
    app = OvercookedApp.__new__(OvercookedApp)
    app.active_mode = "live"
    app.state = AppState.SETUP
    app.selected_agent_0_type = "greedy"
    app.selected_agent_1_type = "stay"
    app.mdp, app.current_layout = object(), "cramped_room"
    app.train_process = Mock()
    entered, release = Event(), Event()
    loaded = []

    def create(name, seat, mdp, layout):
        entered.set()
        assert release.wait(5)
        loaded.append(name)
        return (name, None)

    monkeypatch.setattr(module, "create_agent", create)
    app.start_game = Mock()
    try:
        app.handle_run_or_restart_click()
        assert entered.wait(2)
        assert app.is_mid_run
        app._poll_live_loading()
        app.start_game.assert_not_called()
        app.handle_run_or_restart_click()  # Repeated clicks cannot start another loader.
    finally:
        release.set()
    future = app.live_load_future
    assert future.result(timeout=5) == (("greedy", None), ("stay", None))
    app._poll_live_loading()
    assert loaded == ["greedy", "stay"]
    app.start_game.assert_called_once_with(_loaded_agents=(("greedy", None), ("stay", None)))
    assert not app.is_mid_run
    assert app.train_process.mock_calls == []


def test_loading_failure_is_reported_without_touching_training():
    app = OvercookedApp.__new__(OvercookedApp)
    app.active_mode = "live"
    app.train_process = Mock()
    app.live_load_future = Future()
    app.live_load_future.set_exception(RuntimeError("unavailable checkpoint"))
    app._poll_live_loading()
    assert "unavailable checkpoint" in app.status_message
    assert app.live_load_future is None
    assert app.train_process.mock_calls == []


def test_refresh_preserves_choices_and_leaves_new_agents_off(monkeypatch):
    import gui.app as module
    app = OvercookedApp.__new__(OvercookedApp)
    app.active_mode = "live"
    app.game_pane_width = 800
    app.matrix_agents = {"greedy": True, "ppo_sp": False}
    app.matrix_levels = {}
    app._get_matrix_agent_options = lambda: [
        ("greedy", "Greedy"), ("ppo_sp", "PPO"), ("new_checkpoint", "New")]
    monkeypatch.setattr(module, "UICheckbox", lambda *a, **kw: SimpleNamespace(**kw))
    app._refresh_matrix_widgets()
    assert app.matrix_agents == {"greedy": True, "ppo_sp": False, "new_checkpoint": False}
    assert not app.matrix_agent_checkboxes["new_checkpoint"].checked


def test_bundled_loader_uses_private_cpu_only_runtime(monkeypatch, tmp_path):
    import ray
    import os
    import tempfile
    from pathlib import Path
    # Reproduce the long default macOS temp root without starting a Ray cluster.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / ("long-macos-temp-" * 8)))
    from experiments import run_pretrained_policy_comparison as assets
    from human_aware_rl.rllib import rllib

    init = Mock()
    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    monkeypatch.setattr(ray, "init", init)
    trainer = Mock()
    build = Mock(return_value=trainer)
    monkeypatch.setattr(rllib, "gen_trainer_from_params", build)
    path = assets.bundled_checkpoint("cramped_room", "SP")
    config_file = assets.resolve_checkpoint_files(path).config
    original_config = config_file.read_bytes()
    assert assets.load_trainer(path) is trainer
    options = init.call_args.kwargs
    assert options["address"] == "local"
    assert options["num_cpus"] == 1
    assert options["num_gpus"] == 0
    assert "oc-eval-" in options["_temp_dir"]
    assert Path(options["_temp_dir"]).parent == Path("/tmp")
    socket_path = Path(options["_temp_dir"]) / "session_2099-12-31_23-59-59_999999_1234567/sockets/plasma_store"
    assert len(os.fsencode(socket_path)) <= 103
    config = build.call_args.args[0]["training_params"]
    assert config["num_workers"] == 0
    assert config["evaluation_num_workers"] == 0
    assert config["local_tf_session_args"]["intra_op_parallelism_threads"] == 1
    assert config_file.read_bytes() == original_config
    trainer.load_checkpoint.assert_called_once()


def test_matrix_failure_preserves_output_without_touching_training(monkeypatch, tmp_path):
    import io
    import gui.app as module
    app = OvercookedApp.__new__(OvercookedApp)
    app.matrix_running = True
    app.matrix_done = False
    app.train_process = Mock()
    app.btn_matrix_view_graphs = SimpleNamespace(is_visible=False)
    error = 'Traceback: model could not open its process socket\nRuntimeError: too long\n'
    proc = SimpleNamespace(stdout=io.StringIO(error), wait=lambda: 1)
    launch = Mock(return_value=proc)
    monkeypatch.setattr(module, 'REPO_ROOT', tmp_path)
    monkeypatch.setattr(module.subprocess, 'Popen', launch)
    app._run_matrix_worker(['ppo_sp'], ['cramped_room'], 1)
    assert (tmp_path / 'results/matrix_latest.log').read_text() == error
    assert 'results/matrix_latest.log' in app.matrix_status
    assert not app.matrix_running
    assert not app.matrix_done
    assert app.train_process.mock_calls == []
    assert launch.call_args.kwargs['env']['OMP_NUM_THREADS'] == '1'

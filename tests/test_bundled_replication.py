"""Regression checks against the shipped baseline configurations and game rules."""
import json
from types import SimpleNamespace

import pytest

from training.bundled_self_play import (
    LAYOUT_ASSETS, bundled_run, load_bundled_parameters, resolve_run_settings,
    verify_run_directory, write_run_config,
)
from training import train_agent
from training.padded_layouts import get_padded_mdp
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, SoupState
from human_aware_rl.rllib import rllib


@pytest.mark.parametrize("layout", LAYOUT_ASSETS)
def test_trainer_uses_the_actual_bundled_configuration(layout, monkeypatch, tmp_path):
    expected, _ = load_bundled_parameters(layout)
    monkeypatch.setattr(rllib.ray, "is_initialized", lambda: True)
    def capture_trainer(*, config, **kwargs):
        return SimpleNamespace(config=config)
    monkeypatch.setattr(rllib, "PPOTrainer", capture_trainer)
    trainer, _ = train_agent.build_trainer(layout_name=layout, profile="bundled_sp", out_dir=tmp_path)
    config = trainer.config
    for key, value in expected["training_params"].items():
        if key != "num_gpus":
            assert config[key] == value, key
    assert config["callbacks"] is rllib.TrainingCallbacks
    policy = config["multiagent"]["policies"]["ppo"]
    assert policy[1].shape[-1] == 26
    assert policy[3]["model"]["custom_model_config"] == expected["model_params"]
    assert not policy[3]["model"]["custom_model_config"]["use_lstm"]
    env = rllib.OvercookedMultiAgent.from_config(config["env_config"])
    assert env.base_env.mdp.old_dynamics is True
    assert env.reward_shaping_horizon == expected["environment_params"]["multi_agent_params"]["reward_shaping_horizon"]


@pytest.mark.parametrize("layout", LAYOUT_ASSETS)
def test_default_budget_and_seed_match_each_asset(layout):
    expected, _ = load_bundled_parameters(layout)
    settings, _, budget = resolve_run_settings("ppo_sp", layout, "ppo", 0, frame_stack=1)
    assert settings["profile"] == "bundled_sp"
    assert settings["seed"] == expected["training_params"]["seed"]
    assert settings["num_iters"] == expected["num_training_iters"]
    assert budget["environment_steps"] == (6_600_000 if layout == "cramped_room" else 7_800_000)
    assert budget["matches_bundled_budget"]


def test_reduced_workers_preserve_batches_and_incompatible_overrides_fail():
    params, _, budget = bundled_run("cramped_room", num_workers=6)
    assert params["training_params"]["train_batch_size"] == 12000
    assert budget["environment_steps"] == 6_600_000
    for overrides in ({"num_workers": 4}, {"use_lstm": True}, {"train_batch_size": 4000},
                      {"sgd_minibatch_size": 4000}, {"frame_stack": 4}):
        with pytest.raises(ValueError):
            bundled_run("cramped_room", **overrides)
    assert not bundled_run("cramped_room", num_iters=1)[2]["matches_bundled_budget"]


def test_old_checkpoints_cannot_be_silently_skipped_or_resumed(tmp_path, monkeypatch):
    (tmp_path / "checkpoint_000650").mkdir()
    monkeypatch.setattr(train_agent, "build_trainer", lambda **kw: pytest.fail("must validate before building"))
    with pytest.raises(ValueError, match="unverified older run"):
        train_agent.train_single_layout(layout_name="cramped_room", frame_stack=1, out_dir=tmp_path)


def test_run_identity_and_budget_are_persisted_separately(tmp_path):
    _, manifest, budget = bundled_run("coordination_ring", num_workers=0)
    write_run_config(tmp_path, manifest, budget)
    verify_run_directory(tmp_path, manifest)
    changed = json.loads(json.dumps(manifest))
    changed["model"]["use_lstm"] = True
    with pytest.raises(ValueError, match="configuration differs"):
        verify_run_directory(tmp_path, changed)


def test_callback_anneals_at_global_environment_steps_and_records_sparse_reward():
    env = rllib.OvercookedMultiAgent.from_config({
        **load_bundled_parameters("cramped_room")[0]["environment_params"],
    })
    worker = SimpleNamespace(foreach_env=lambda fn: fn(env))
    trainer = SimpleNamespace(workers=SimpleNamespace(foreach_worker=lambda fn: fn(worker)))
    callback = rllib.TrainingCallbacks()
    callback.on_train_result(trainer, {"timesteps_total": env.reward_shaping_horizon / 2})
    assert env.reward_shaping_factor == pytest.approx(0.5)
    callback.on_train_result(trainer, {"timesteps_total": env.reward_shaping_horizon})
    assert env.reward_shaping_factor == 0
    stats = {event: ([], []) for event in rllib.EVENT_TYPES}
    episode = SimpleNamespace(custom_metrics={}, last_info_for=lambda _: {
        "episode": {"ep_sparse_r": 20, "ep_shaped_r": 17, "ep_game_stats": stats}})
    callback.on_episode_end(None, SimpleNamespace(get_sub_environments=lambda: [env]), None, episode)
    assert episode.custom_metrics["sparse_reward"] == 20
    assert episode.custom_metrics["shaped_reward"] == 17


@pytest.mark.parametrize("layout", LAYOUT_ASSETS)
def test_padded_and_canonical_layouts_share_recipes_and_automatic_cooking(layout):
    canonical = OvercookedGridworld.from_layout_name(layout, old_dynamics=True)
    padded = get_padded_mdp(layout)
    assert padded.start_all_orders == canonical.start_all_orders
    assert padded.old_dynamics
    state = padded.get_standard_start_state()
    pos = padded.get_pot_locations()[0]
    state.add_object(SoupState.get_soup(pos, num_onions=1, cooking_tick=-1))
    padded.step_environment_effects(state)
    assert not state.get_object(pos).is_cooking
    state.remove_object(pos)
    state.add_object(SoupState.get_soup(pos, num_onions=3, cooking_tick=-1))
    padded.step_environment_effects(state)
    assert state.get_object(pos).is_cooking


def test_progress_uses_layout_specific_iteration_budgets(tmp_path):
    budgets = {"cramped_room": 550, "coordination_ring": 650}
    path = tmp_path / "cramped_room"
    path.mkdir()
    (path / "metadata.json").write_text(json.dumps({"current_iter": 550}))
    assert train_agent.compute_multi_layout_progress(
        tmp_path, list(budgets), budgets, "coordination_ring", 50
    ) == (600, 1200, 50.0)


def test_resume_restores_sampling_counters_omitted_by_rllib(tmp_path):
    import numpy as np
    trainer = SimpleNamespace(
        iteration=np.int64(50),
        _counters={"num_env_steps_sampled": np.int64(600000), "num_agent_steps_sampled": np.int64(1200000)},
        save=lambda _: str(tmp_path),
    )
    train_agent.save_training_checkpoint(trainer, tmp_path)
    restored = SimpleNamespace(iteration=50, _counters={"num_env_steps_sampled": 0}, restore=lambda _: None)
    train_agent.restore_training_checkpoint(restored, tmp_path)
    assert restored._counters["num_env_steps_sampled"] == 600000
    assert restored._counters["num_agent_steps_sampled"] == 1200000
    (tmp_path / "training_state.json").unlink()
    with pytest.raises(ValueError, match="Missing sampling counters"):
        train_agent.restore_training_checkpoint(restored, tmp_path)


def test_multi_layout_dispatch_preserves_each_budget_and_seed(tmp_path, monkeypatch):
    from gui.agent_database import AgentDatabase
    commands = []
    def launch(cmd, **kwargs):
        commands.append(cmd)
        layout = cmd[cmd.index("--layout") + 1]
        iterations = int(cmd[cmd.index("--iters") + 1])
        path = Path(cmd[cmd.index("--out-dir") + 1])
        path.mkdir(parents=True)
        (path / "metadata.json").write_text(json.dumps({"reward_mean": 20,
                                                       "environment_steps": iterations * 12000}))
        return SimpleNamespace(poll=lambda: 0)
    from pathlib import Path
    monkeypatch.setattr(train_agent, "subprocess", SimpleNamespace(Popen=launch))
    monkeypatch.setattr(train_agent, "STATUS_FILE", tmp_path / "latest.json")
    monkeypatch.setattr(AgentDatabase, "add_agent", lambda **kw: None)
    train_agent.train_multi_layout(recipe="ppo_new", out_dir=tmp_path / "run")
    assert len(commands) == 5
    for cmd in commands:
        layout = cmd[cmd.index("--layout") + 1]
        params, _ = load_bundled_parameters(layout)
        assert int(cmd[cmd.index("--iters") + 1]) == params["num_training_iters"]
        assert int(cmd[cmd.index("--seed") + 1]) == params["training_params"]["seed"]
        assert cmd[cmd.index("--profile") + 1] == "bundled_sp"
        assert "--no-lstm" in cmd
    metadata = json.loads((tmp_path / "run/metadata.json").read_text())
    assert metadata["total_iters"] == 3150
    assert metadata["environment_steps"] == 37_800_000

"""UC must route each kitchen to its own frozen BC partner in either seat."""
from types import SimpleNamespace

import numpy as np
import pytest

from training import train_agent
from training.bc_partners import bc_policy_specs, UCBCTrainingCallbacks
from training.env_wrapper import create_padded_multi_layout_env
from training.padded_layouts import PADDED_LAYOUT_GRIDS, get_padded_mdp


@pytest.mark.parametrize("layout", PADDED_LAYOUT_GRIDS)
@pytest.mark.parametrize("bc_seat", [0, 1])
def test_uc_bc_routes_layout_and_preserves_canonical_features(layout, bc_seat, monkeypatch):
    monkeypatch.setattr(np.random, "shuffle", lambda agents: agents.reverse() if bc_seat == 0 else None)
    env = create_padded_multi_layout_env([layout], partner_type="bc", partner_prob=1.0, horizon=4)
    obs = env.reset()
    bc_id = f"bc_{layout}_{bc_seat}"
    assert env.curr_agents[bc_seat] == bc_id
    canonical = env._bc_envs[layout]
    for timestep in range(4):
        expected = canonical.featurize_state_mdp(env.base_env.state)[bc_seat]
        np.testing.assert_array_equal(obs[bc_id], expected)
        assert obs[bc_id].shape == (96,)
        ppo_id = env.curr_agents[1 - bc_seat]
        assert obs[ppo_id].shape == (9, 5, 104)
        assert env.observation_space[bc_id].contains(obs[bc_id])
        obs, _, done, _ = env.step({agent: timestep % 6 for agent in obs})
    assert done["__all__"]


def test_uc_bc_switches_policy_when_kitchen_changes_and_mixes_self_play(monkeypatch):
    env = create_padded_multi_layout_env(partner_type="bc", partner_prob=0.5, horizon=2)
    monkeypatch.setattr(np.random, "shuffle", lambda _: None)
    for layout in PADDED_LAYOUT_GRIDS:
        env.base_env.mdp_generator_fn = lambda _=None, layout=layout: get_padded_mdp(layout)
        monkeypatch.setattr(np.random, "uniform", lambda: 0.25)
        obs = env.reset()
        assert list(obs) == ["ppo_0", f"bc_{layout}_1"]
        assert f"bc_{layout}_1" in env._agent_ids
        monkeypatch.setattr(np.random, "uniform", lambda: 0.75)
        assert list(env.reset(regen_mdp=False)) == ["ppo_0", "ppo_1"]


def test_uc_trainer_registers_all_frozen_bc_policies_and_one_trainable_ppo(monkeypatch, tmp_path):
    monkeypatch.setattr(train_agent.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(train_agent, "PPOTrainer", lambda **kw: SimpleNamespace(**kw))
    trainer, _ = train_agent.build_trainer(
        recipe="ppo_bc", layout_name="all_layouts_padded", partner_type="bc", partner_prob=0.5,
        num_workers=0, frame_stack=4, use_lstm=False, out_dir=tmp_path,
    )
    multi = trainer.config["multiagent"]
    assert set(multi["policies"]) == {"ppo", *(f"bc_{name}" for name in PADDED_LAYOUT_GRIDS)}
    assert multi["policies_to_train"] == ["ppo"]
    for layout in PADDED_LAYOUT_GRIDS:
        for seat in (0, 1):
            assert multi["policy_mapping_fn"](f"bc_{layout}_{seat}") == f"bc_{layout}"
    assert multi["policy_mapping_fn"]("ppo_1") == "ppo"
    assert trainer.config["env_config"]["partner_prob"] == 0.5
    assert trainer.config["callbacks"] is UCBCTrainingCallbacks


@pytest.mark.parametrize("partner_prob", [0.0, 1.0])
def test_uc_bc_metrics_identify_kitchen_partner_and_keep_sparse_reward(partner_prob):
    env = create_padded_multi_layout_env(["forced_coordination"], partner_type="bc",
                                         partner_prob=partner_prob, horizon=2)
    obs = env.reset()
    for _ in range(2):
        obs, _, _, infos = env.step({agent: 4 for agent in obs})
    episode = SimpleNamespace(custom_metrics={}, last_info_for=lambda agent: infos[agent])
    UCBCTrainingCallbacks().on_episode_end(
        None, SimpleNamespace(get_sub_environments=lambda: [env]), None, episode,
    )
    metrics = episode.custom_metrics
    partner = "bc" if partner_prob else "self_play"
    assert metrics[f"sparse_reward_forced_coordination_{partner}"] == metrics["sparse_reward"]
    assert metrics["bc_episode_fraction"] == partner_prob
    assert metrics["kitchen_fraction_forced_coordination"] == 1


def test_missing_bc_asset_fails_before_training(monkeypatch, tmp_path):
    from experiments import run_pretrained_policy_comparison as assets
    monkeypatch.setattr(assets, "bundled_checkpoint", lambda *args: tmp_path)
    with pytest.raises(ValueError, match="exactly one BC model"):
        bc_policy_specs(["cramped_room"], None, None)


@pytest.mark.parametrize("layout", PADDED_LAYOUT_GRIDS)
def test_real_bundled_bc_policy_takes_actions_in_padded_kitchen(layout):
    import tensorflow as tf

    env = create_padded_multi_layout_env([layout], partner_type="bc", partner_prob=1, horizon=4)
    spec = bc_policy_specs([layout], env.bc_observation_space, env.shared_action_space,
                           multi_layout=True)[f"bc_{layout}"]
    with tf.Graph().as_default(), tf.compat.v1.Session().as_default():
        policy = spec[0](*spec[1:])
        observations = env.reset()
        before = policy.model.get_weights()
        for _ in range(4):
            actions = {}
            for agent, obs in observations.items():
                if agent.startswith("bc"):
                    action, _, info = policy.compute_actions(np.asarray([obs]))
                    assert info["action_dist_inputs"].shape == (1, 6)
                    assert np.isfinite(info["action_dist_inputs"]).all()
                    actions[agent] = int(action[0])
                else:
                    actions[agent] = 4
            observations, _, done, _ = env.step(actions)
        assert done["__all__"]
        assert policy.learn_on_batch({}) == {}
        for previous, current in zip(before, policy.model.get_weights()):
            np.testing.assert_array_equal(previous, current)

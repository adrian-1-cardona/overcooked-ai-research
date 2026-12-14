"""Pretrained RL and self-play names must select the same shipped policy."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gui import agent_manager
from human_aware_rl.rllib import rllib
from experiments import run_pretrained_policy_comparison as assets
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld


class PolicyAgent:
    def __init__(self, policy):
        self.policy = policy

    def set_mdp(self, mdp):
        self.mdp = mdp

    def reset(self):
        pass

    def set_agent_index(self, index):
        self.agent_index = index


@pytest.mark.parametrize("layout", agent_manager.LAYOUT_TO_ASSET_NAME)
def test_pretrained_and_self_play_aliases_share_checkpoint_and_policy(layout, monkeypatch):
    # Keep the real factory, path resolver and cache; isolate expensive trainer startup.
    policy = object()
    trainer = SimpleNamespace(policy=policy)
    load = Mock(return_value=trainer)
    monkeypatch.setattr(assets, "load_trainer", load)
    monkeypatch.setattr(rllib, "get_agent_from_trainer", lambda trainer, **kw: PolicyAgent(trainer.policy))
    monkeypatch.setattr(agent_manager, "_TRAINER_CACHE", {})
    mdp = OvercookedGridworld.from_layout_name(layout, old_dynamics=True)
    wrappers = []
    for name in ("ppo", "ppo_sp", "ppo[self]", "PPO (Pretrained RL)",
                 "ppo[pretrained RL]", "ppo_pretrain", agent_manager.BUNDLED_PPO_LABEL):
        agent, warning = agent_manager.create_agent(name, 0, mdp, layout)
        assert warning is None
        assert agent.policy is policy
        wrappers.append(agent)
    expected = assets.bundled_checkpoint(layout, "SP")
    assert expected.is_dir()
    assert (expected / "config.pkl").is_file()
    assert any((expected / "agent").glob("checkpoint-*"))
    load.assert_called_once_with(expected)
    assert len({id(agent) for agent in wrappers}) == len(wrappers)


@pytest.mark.parametrize("name", ["ppo_bc", "ppo[bc]", "ppo[new]", "ppo_fr_self", "bc"])
def test_distinct_policies_are_not_pretrained_self_play_aliases(name):
    assert not agent_manager.is_bundled_ppo_alias(name)

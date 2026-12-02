"""Benchmark failures, reproducibility, and movement metrics."""
import random

import numpy as np
import pytest

from evaluation import eval_matrix
from overcooked_ai_py.mdp.actions import Action


class TestAgent:
    __test__ = False

    def __init__(self, trace, action=None):
        self.trace = trace
        self.fixed_action = action

    def reset(self):
        self.agent_index = None
        random.random()

    def set_agent_index(self, index):
        self.agent_index = index

    def set_mdp(self, mdp):
        assert mdp.old_dynamics

    def action(self, state):
        assert self.agent_index in (0, 1)
        value = (self.agent_index, random.random(), np.random.random())
        self.trace.append(value)
        action = self.fixed_action if self.fixed_action is not None else random.choice(Action.ALL_ACTIONS)
        return action, {}


def test_episode_seeds_are_applied_after_loading_and_reset(monkeypatch):
    trace = []
    def factory(*args, **kwargs):
        random.random()
        np.random.random()
        return TestAgent(trace), None
    monkeypatch.setattr(eval_matrix, "create_agent", factory)
    random.seed(77)
    first = eval_matrix.run_single_episode("a", "b", "cramped_room", 12, 1000)
    first_trace = trace[:]
    trace.clear()
    random.seed(999)
    np.random.seed(99)
    assert eval_matrix.run_single_episode("a", "b", "cramped_room", 12, 1000) == first
    assert trace == first_trace
    trace.clear()
    eval_matrix.run_single_episode("a", "b", "cramped_room", 12, 1037)
    assert trace != first_trace


def test_loading_warning_aborts_instead_of_evaluating_a_fallback(monkeypatch):
    monkeypatch.setattr(eval_matrix, "create_agent", lambda *a, **kw: (TestAgent([]), "Using Greedy agent"))
    with pytest.raises(RuntimeError, match="Using Greedy"):
        eval_matrix.run_single_episode("missing", "b", "cramped_room", 4, 1)


def test_interactions_are_not_collisions(monkeypatch):
    monkeypatch.setattr(eval_matrix, "create_agent", lambda *a, **kw: (TestAgent([], Action.INTERACT), None))
    assert eval_matrix.run_single_episode("a", "b", "cramped_room", 5, 1)[2] == 0


def test_worker_records_seed_and_rules_and_propagates_failure(monkeypatch):
    monkeypatch.setattr(eval_matrix, "run_single_episode", lambda **kw: (20, 1, 0))
    rows = eval_matrix._evaluate_level_worker("cramped_room", ["a"], 2, 400, None, 42)
    assert [row["seed"] for row in rows] == [42, 79]
    assert all(row["old_dynamics"] and row["horizon"] == 400 for row in rows)
    def fail(**kw):
        raise RuntimeError("missing checkpoint")
    monkeypatch.setattr(eval_matrix, "run_single_episode", fail)
    with pytest.raises(RuntimeError, match="missing checkpoint"):
        eval_matrix._evaluate_level_worker("cramped_room", ["a"], 2, 400, None)


@pytest.mark.parametrize("name,folder", [("ppo_fr_self", "ppo_fr_self"),
                                         ("ppo[new]", "ppo_new_self_matched"),
                                         ("ppo_new_self", "ppo_new_self")])
def test_model_alias_is_resolved_to_a_path_before_interactive_fallback(monkeypatch, name, folder):
    seen = []
    def factory(name, **kw):
        seen.append(name)
        return TestAgent([]), "missing checkpoint"
    monkeypatch.setattr(eval_matrix, "create_agent", factory)
    with pytest.raises(RuntimeError, match="missing checkpoint"):
        eval_matrix.run_single_episode(name, "b", "cramped_room", 4, 1)
    assert seen[0].startswith("custom:") and seen[0].endswith(f"models/{folder}")


def test_additional_evaluators_share_rules_and_seed_after_loading(monkeypatch):
    from evaluation import eval_ppo_pairings, frame_stacking_eval
    trace = []
    def factory(*args, **kw):
        return TestAgent(trace), None
    monkeypatch.setattr(eval_ppo_pairings, "create_agent", factory)
    first = eval_ppo_pairings.run_episode("a", "b", "cramped_room", 1000, horizon=8)
    first_trace = trace[:]
    trace.clear()
    assert eval_ppo_pairings.run_episode("a", "b", "cramped_room", 1000, horizon=8) == first
    assert trace == first_trace
    trace.clear()
    def adapt(policy, seat, env):
        assert env.mdp.old_dynamics
        random.random()
        agent = TestAgent(trace)
        agent.set_agent_index(seat)
        return agent
    monkeypatch.setattr(frame_stacking_eval, "agent_from_policy", adapt)
    first = frame_stacking_eval.episode(("a", "b"), {"a": None, "b": None}, 1000, horizon=8)
    first_trace = trace[:]
    trace.clear()
    assert frame_stacking_eval.episode(("a", "b"), {"a": None, "b": None}, 1000, horizon=8) == first
    assert trace == first_trace


def test_rectangular_and_self_play_only_matchup_filtering(monkeypatch):
    monkeypatch.setattr(eval_matrix, "run_single_episode", lambda **kw: (20, 1, 0))
    rect_rows = eval_matrix._evaluate_level_worker(
        "cramped_room", ["ppo_a", "ppo_b", "ppo_c", "ppo_d"], 1, 400, None, 1000,
        col_agents=["greedy"],
    )
    assert [(r["agent_0"], r["agent_1"]) for r in rect_rows] == [
        ("ppo_a", "greedy"),
        ("ppo_b", "greedy"),
        ("ppo_c", "greedy"),
        ("ppo_d", "greedy"),
    ]
    diag_rows = eval_matrix._evaluate_level_worker(
        "cramped_room", ["ppo_new_self_matched", "ppo_sp"], 1, 400, None, 1000,
        self_play_only=True,
    )
    assert [(r["agent_0"], r["agent_1"]) for r in diag_rows] == [
        ("ppo_new_self_matched", "ppo_new_self_matched"),
        ("ppo_sp", "ppo_sp"),
    ]


def test_eval_matrix_main_manifest_records_rectangular_agents(monkeypatch, tmp_path):
    import json
    import sys

    out_csv = tmp_path / "rect.csv"
    monkeypatch.setattr(eval_matrix, "run_single_episode", lambda **kw: (40.0, 2, 5))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_matrix.py",
            "--row-agents", "ppo_fr_self", "ppo_sp",
            "--col-agents", "greedy",
            "--levels", "cramped_room",
            "--episodes", "1",
            "--workers", "1",
            "--output", str(out_csv),
        ],
    )
    eval_matrix.main()
    manifest = json.loads(out_csv.with_suffix(".manifest.json").read_text())
    assert manifest["agents"] == ["ppo_fr_self", "ppo_sp", "greedy"]
    assert manifest["row_agents"] == ["ppo_fr_self", "ppo_sp"]
    assert manifest["col_agents"] == ["greedy"]

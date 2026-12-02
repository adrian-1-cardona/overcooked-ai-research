"""Batched evaluation must keep each episode's RNG, frame history, and seats."""
from types import SimpleNamespace
import csv
import hashlib
import json
import sys

import numpy as np
import pytest

from evaluation import eval_matrix
from evaluation.batched_self_play import rollout_batch
from training.checkpoint_policy import agent_from_policy
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv


class FrozenPolicy:
    observation_space = SimpleNamespace(shape=(9, 5, 104))
    model = SimpleNamespace()

    def compute_actions(self, observations, states):
        obs = np.asarray(observations)
        scale = obs[:, 1, 1, 0] + obs[:, 2, 2, 1]
        logits = np.asarray([0.1, 1, 2, -1, 0, 0.5])[None, :] + scale[:, None] * np.arange(6)[None, :]
        return np.zeros(len(obs)), [], {"action_dist_inputs": logits}


def test_batched_actions_and_metrics_match_the_original_episode_evaluator(monkeypatch):
    policy = FrozenPolicy()
    reference_traces = [[], []]

    def factory(name, agent_index, mdp, layout_name):
        agent = agent_from_policy(policy, agent_index, OvercookedEnv.from_mdp(mdp, horizon=20))
        original_action = agent.action
        def action(state):
            result = original_action(state)
            reference_traces[agent_index].append(result[0])
            return result
        agent.action = action
        return agent, None

    monkeypatch.setattr(eval_matrix, "create_agent", factory)
    seeds = [1000, 1037, 1074]
    batch_traces = [[] for _ in seeds]
    actual = rollout_batch(policy, "cramped_room", seeds, horizon=20, trace=batch_traces)
    for i, seed in enumerate(seeds):
        reference_traces[0].clear()
        reference_traces[1].clear()
        expected = eval_matrix.run_single_episode("a", "a", "cramped_room", 20, seed)
        assert actual[i] == expected
        assert batch_traces[i] == list(zip(*reference_traces))


def test_batch_composition_does_not_change_an_episodes_actions():
    policy = FrozenPolicy()
    combined_traces = [[], []]
    combined = rollout_batch(policy, "coordination_ring", [1000, 1037], horizon=20, trace=combined_traces)
    for i, seed in enumerate([1000, 1037]):
        alone_trace = [[]]
        assert rollout_batch(policy, "coordination_ring", [seed], horizon=20, trace=alone_trace)[0] == combined[i]
        assert alone_trace[0] == combined_traces[i]


@pytest.mark.parametrize("changed_checkpoint", [False, True])
def test_resume_skips_completed_games_and_rejects_changed_weights(monkeypatch, tmp_path, changed_checkpoint):
    from evaluation import batched_self_play as batch

    model_dir = tmp_path / "models/experiment_seed0"
    checkpoint_dir = model_dir / "checkpoint_000002"
    checkpoint_dir.mkdir(parents=True)
    checkpoint = checkpoint_dir / "checkpoint-2"
    checkpoint.write_bytes(b"frozen checkpoint")
    (model_dir / "metadata.json").write_text(json.dumps({"current_iter": 2, "total_iters": 2, "use_lstm": False}))
    output = tmp_path / "evaluation.csv"
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=batch.FIELDS)
        writer.writeheader()
        writer.writerow(dict(zip(batch.FIELDS, ["experiment_seed0", "experiment_seed0", "cramped_room", 1,
                                               20, 1, 0, 1000, 400, True])))
    output.with_suffix(".manifest.json").write_text(json.dumps({"checkpoints": {
        "experiment_seed0": {"path": str(checkpoint), "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()},
    }}))
    if changed_checkpoint:
        checkpoint.write_bytes(b"different weights")
    policy = SimpleNamespace(get_session=lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    monkeypatch.setattr(batch, "load_checkpoint_policy", lambda _: policy)
    evaluated = []
    def rollout(policy, layout, seeds, **kwargs):
        evaluated.extend(seeds)
        return [(40, 2, 0) for _ in seeds]
    monkeypatch.setattr(batch, "rollout_batch", rollout)
    monkeypatch.setattr(sys, "argv", ["batched_self_play", "--name", "experiment", "--seeds", "0",
                                      "--levels", "cramped_room", "--episodes", "3", "--resume", "--output", str(output)])
    if changed_checkpoint:
        with pytest.raises(ValueError, match="checkpoint differs"):
            batch.main()
        assert not evaluated
    else:
        batch.main()
        assert evaluated == [1037, 1074]
        with output.open() as stream:
            assert len(list(csv.DictReader(stream))) == 3
        assert json.loads(output.with_suffix(".manifest.json").read_text())["complete"]

"""Evaluate frozen feedforward policies with independent, seeded episode RNGs.

Batching neural-network inputs across games avoids a TensorFlow session call
for every chef's move. Each game keeps its own frame history and action RNG.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

from evaluation.eval_matrix import DEFAULT_LEVELS, DEFAULT_HORIZON
from evaluation.policy_setup import seed_episode
from training.checkpoint_policy import agent_from_policy, load_checkpoint_policy
from human_aware_rl.rllib.rllib import softmax
from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["agent_0", "agent_1", "level", "trial", "score", "dishes", "collisions", "seed", "horizon", "old_dynamics"]


def rollout_batch(policy, layout, seeds, *, horizon=400, trace=None):
    """Return one score/dishes/collisions tuple per seed, preserving seat order."""
    mdp = OvercookedGridworld.from_layout_name(layout, old_dynamics=True)
    envs = [OvercookedEnv.from_mdp(mdp, horizon=horizon) for _ in seeds]
    # Every game uses the same static movement graph. Sharing it avoids loading
    # a separate all-pairs planner for each game in a large batch.
    if envs:
        planner = envs[0].mp
        for env in envs:
            env._mp = planner
    encoders = [agent_from_policy(policy, 0, env) for env in envs]
    if any(agent.rnn_state for agent in encoders):
        raise ValueError("Batched self-play currently requires feedforward checkpoints")
    rngs = [random.Random(seed) for seed in seeds]
    scores = [0.0] * len(seeds)
    dishes = [0] * len(seeds)
    collisions = [0] * len(seeds)
    valid_tiles = set(mdp.get_valid_player_positions())
    while True:
        active = [i for i, env in enumerate(envs) if not env.is_done()]
        if not active:
            break
        observations = []
        for i in active:
            # A frame adapter maintains both seats' independent histories.
            observations.extend(encoders[i].featurize(envs[i].state))
        _, states, info = policy.compute_actions(np.asarray(observations), [])
        if states:
            raise ValueError("Batched self-play cannot discard recurrent states")
        probabilities = softmax(info["action_dist_inputs"])
        for offset, i in enumerate(active):
            actions = tuple(Action.INDEX_TO_ACTION[rngs[i].choices(
                range(Action.NUM_ACTIONS), probabilities[2 * offset + seat],
            )[0]] for seat in (0, 1))
            if trace is not None:
                trace[i].append(actions)
            env = envs[i]
            positions = [player.position for player in env.state.players]
            next_state, reward, _, _ = env.step(actions)
            scores[i] += reward
            dishes[i] += int(round(reward / 20.0))
            for seat, action in enumerate(actions):
                before = positions[seat]
                if action in Direction.ALL_DIRECTIONS and before == next_state.players[seat].position:
                    target = (before[0] + action[0], before[1] + action[1])
                    collisions[i] += int(target in valid_tiles)
    return list(zip(scores, dishes, collisions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="uc_fr_self")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--levels", nargs="+", default=DEFAULT_LEVELS)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Continue a partial CSV after validating its episode identities.")
    args = parser.parse_args()
    if min(args.episodes, args.batch_size, args.horizon) < 1:
        parser.error("episodes, batch size, and horizon must be positive")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.levels)) != len(args.levels):
        parser.error("training seeds and layouts must be unique")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output.with_suffix(".manifest.json")
    previous = {}
    if args.resume and args.output.exists():
        if not manifest_path.exists():
            raise ValueError("Cannot resume without checkpoint provenance in a companion manifest")
        previous = json.loads(manifest_path.read_text())
    requested_names = {f"{args.name}_seed{s}" for s in args.seeds}
    sources = {name: source for name, source in previous.get("checkpoints", {}).items()
               if name in requested_names}
    manifest = {"implementation": "batched_feedforward_self_play_v1", "checkpoints": sources,
                "training_seeds": args.seeds, "layouts": args.levels,
                "episodes_per_pair_per_layout": args.episodes, "horizon": args.horizon,
                "episode_seeds": [args.seed + trial * 37 for trial in range(args.episodes)],
                "batch_size": args.batch_size, "old_dynamics": True, "score_metric": "team_sparse_return",
                "episode_rng": "independent_python_random_per_episode", "self_play_only": True,
                "complete": False}
    existing = {}
    if args.resume and args.output.exists():
        with args.output.open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = (row["agent_0"], row["level"], int(row["trial"]))
                if (key in existing or row["agent_0"] != row["agent_1"]
                        or key[0] not in {f"{args.name}_seed{s}" for s in args.seeds}
                        or key[1] not in args.levels or not 1 <= key[2] <= args.episodes
                        or int(row["seed"]) != args.seed + (key[2] - 1) * 37
                        or int(row["horizon"]) != args.horizon or row["old_dynamics"] != "True"):
                    raise ValueError(f"Incompatible or duplicate saved evaluation row: {key}")
                existing[key] = row
    with args.output.open("a" if existing else "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if not existing:
            writer.writeheader()
        for training_seed in args.seeds:
            name = f"{args.name}_seed{training_seed}"
            model_dir = ROOT / "models" / name
            metadata = json.loads((model_dir / "metadata.json").read_text())
            if metadata["current_iter"] != metadata["total_iters"] or metadata["use_lstm"]:
                raise ValueError(f"{name} must be a completed feedforward run")
            checkpoint_dir = model_dir / f"checkpoint_{metadata['total_iters']:06d}"
            checkpoint = checkpoint_dir / f"checkpoint-{metadata['total_iters']}"
            source = {"path": str(checkpoint), "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
            if any(key[0] == name for key in existing) and sources.get(name) != source:
                raise ValueError(f"Saved evaluation checkpoint differs for {name}")
            sources[name] = source
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
            policy = load_checkpoint_policy(checkpoint)
            try:
                for layout in args.levels:
                    pending = [trial for trial in range(args.episodes) if (name, layout, trial + 1) not in existing]
                    for start in range(0, len(pending), args.batch_size):
                        trials = pending[start:start + args.batch_size]
                        seeds = [args.seed + trial * 37 for trial in trials]
                        seed_episode(args.seed)
                        results = rollout_batch(policy, layout, seeds, horizon=args.horizon)
                        for trial, episode_seed, (score, dishes, collisions) in zip(trials, seeds, results):
                            writer.writerow(dict(zip(FIELDS, [name, name, layout, trial + 1, score, dishes,
                                                               collisions, episode_seed, args.horizon, True])))
                        stream.flush()
                        completed = args.episodes - len(pending) + start + len(trials)
                        print(f"{name} {layout}: {completed}/{args.episodes} games complete", flush=True)
            finally:
                policy.get_session().close()
    manifest["complete"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

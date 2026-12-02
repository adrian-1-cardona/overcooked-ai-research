"""
Automated n x n x m x k Headless Evaluation Engine for Overcooked-AI.

Runs all n x n agent pairings across m levels for k episodes each.
Executes purely in memory (headless, no rendering window) for maximum speed.
Supports multi-process level sharding across CPU cores.
Saves results to results/matrix.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import itertools
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project directories are in sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_EVAL_DIR = REPO_ROOT / "overcooked-agent-eval"
EXTERNAL_OVERCOOKED = REPO_ROOT / "external" / "overcooked_ai" / "src"

for p in (REPO_ROOT, AGENT_EVAL_DIR, EXTERNAL_OVERCOOKED):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
from overcooked_ai_py.agents.benchmarking import AgentEvaluator
from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.actions import Direction
from gui.agent_manager import create_agent, is_ppo_supported
from evaluation.policy_setup import load_evaluation_agents, seed_episode

DEFAULT_AGENTS = ["ppo_fr_self", "ppo_fr_bc", "ppo_sp", "bc", "greedy"]
DEFAULT_LEVELS = [
    "cramped_room",
    "asymmetric_advantages",
    "coordination_ring",
    "forced_coordination",
    "counter_circuit_o_1order",
]
DEFAULT_HORIZON = 400
DEFAULT_K = 100
DEFAULT_OUTPUT = REPO_ROOT / "results" / "matrix.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated n x n (or r x c) x m x k Overcooked-AI Evaluation Engine"
    )
    parser.add_argument(
        "--agents",
        nargs="+",
        default=DEFAULT_AGENTS,
        help="List of n agents to test in cross-play (default for --row-agents and --col-agents).",
    )
    parser.add_argument(
        "--row-agents",
        "--agents-0",
        dest="row_agents",
        nargs="+",
        default=None,
        help="Optional Chef 0 (row) agents for focused rectangular evaluation (e.g., 4x1 vs greedy).",
    )
    parser.add_argument(
        "--col-agents",
        "--agents-1",
        dest="col_agents",
        nargs="+",
        default=None,
        help="Optional Chef 1 (column) agents for focused rectangular evaluation (e.g., greedy).",
    )
    parser.add_argument(
        "--self-play-only",
        action="store_true",
        help="Only evaluate main-diagonal self-play pairings where agent_0 == agent_1.",
    )
    parser.add_argument(
        "--levels",
        nargs="+",
        default=DEFAULT_LEVELS,
        help="List of m layout names (e.g., cramped_room forced_coordination).",
    )
    parser.add_argument(
        "-k",
        "--episodes",
        type=int,
        default=DEFAULT_K,
        help="Episodes per pairing and layout (default: 100; these are evaluation seeds, not training seeds).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=DEFAULT_HORIZON,
        help="Timestep horizon per episode (default: 400).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=5,
        help="Number of parallel worker processes across layout levels (default: 5).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to save the output CSV (default: results/matrix.csv).",
    )
    parser.add_argument("--seed", type=int, default=1000, help="First paired episode seed (stride: 37).")
    parser.add_argument("--focus-agent", default=None,
                        help="Only evaluate pairings containing this agent, including both seats.")
    args = parser.parse_args()
    if args.episodes < 1 or args.horizon < 1 or args.workers < 1:
        parser.error("episodes, horizon, and workers must be positive")
    row_agents = args.row_agents if args.row_agents is not None else list(args.agents)
    col_agents = args.col_agents if args.col_agents is not None else list(args.agents)
    if not build_matchups(row_agents, col_agents, self_play_only=args.self_play_only, focus_agent=args.focus_agent):
        parser.error("No matchups remain for the selected --row-agents, --col-agents, and --self-play-only flags.")
    return args


def build_matchups(
    row_agents: list[str],
    col_agents: list[str],
    self_play_only: bool = False,
    focus_agent: str | None = None,
) -> list[tuple[str, str]]:
    """Build ordered (agent_0, agent_1) pairs for square, rectangular, or diagonal evaluation."""
    pairs = list(itertools.product(row_agents, col_agents))
    if self_play_only:
        pairs = [(a0, a1) for a0, a1 in pairs if a0 == a1]
    if focus_agent is not None:
        pairs = [(a0, a1) for a0, a1 in pairs if focus_agent in (a0, a1)]
    return pairs


def run_single_episode(
    agent_0_type: str,
    agent_1_type: str,
    layout_name: str,
    horizon: int,
    seed: int,
) -> tuple[float, int, int]:
    """Run one episode headlessly in memory.

    Returns:
        (cumulative_sparse_reward, dishes_served, collision_count)
    """
    evaluator = AgentEvaluator.from_layout_name(
        {"layout_name": layout_name, "old_dynamics": True}, {"horizon": horizon},
    )
    env = evaluator.env
    mdp = env.mdp

    env.reset()
    agent_0, agent_1 = load_evaluation_agents(
        create_agent, (agent_0_type, agent_1_type), mdp, layout_name,
    )
    seed_episode(seed)
    valid_tiles = set(mdp.get_valid_player_positions())

    total_reward = 0.0
    dishes_served = 0
    collisions = 0

    while not env.is_done():
        state = env.state
        a0, _ = agent_0.action(state)
        a1, _ = agent_1.action(state)
        joint_action = (a0, a1)

        # Track collisions (both moving into same tile or bumping head-on)
        p0_pos = state.players[0].position
        p1_pos = state.players[1].position
        next_state, reward, done, info = env.step(joint_action)

        if reward > 0:
            total_reward += reward
            # Standard Overcooked soup delivery reward is 20
            dishes_served += int(round(reward / 20.0))

        # Check for collision / mutual obstruction
        new_p0 = next_state.players[0].position
        new_p1 = next_state.players[1].position
        for action, before, after in ((a0, p0_pos, new_p0), (a1, p1_pos, new_p1)):
            if action in Direction.ALL_DIRECTIONS and before == after:
                target = (before[0] + action[0], before[1] + action[1])
                collisions += int(target in valid_tiles)

    return total_reward, dishes_served, collisions


def _evaluate_level_worker(
    level: str,
    agents: list[str],
    k: int,
    horizon: int,
    progress_queue: Any,
    base_seed: int = 1000,
    col_agents: list[str] | None = None,
    self_play_only: bool = False,
    focus_agent: str | None = None,
) -> list[dict[str, Any]]:
    """Worker process evaluating selected agent pairings on a single layout."""
    rows = []
    effective_col_agents = agents if col_agents is None else col_agents
    for a0, a1 in build_matchups(agents, effective_col_agents, self_play_only=self_play_only, focus_agent=focus_agent):
        for trial in range(k):
            seed = base_seed + trial * 37
            score, dishes, collisions = run_single_episode(
                agent_0_type=a0,
                agent_1_type=a1,
                layout_name=level,
                horizon=horizon,
                seed=seed,
            )
            row = {
                "agent_0": a0,
                "agent_1": a1,
                "level": level,
                "trial": trial + 1,
                "score": score,
                "dishes": dishes,
                "collisions": collisions,
                "seed": seed,
                "horizon": horizon,
                "old_dynamics": True,
            }
            rows.append(row)
            if progress_queue is not None:
                progress_queue.put(("row", row))
    if progress_queue is not None:
        progress_queue.put(("done", level))
    return rows


def main() -> None:
    args = parse_args()
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    row_agents = args.row_agents if args.row_agents is not None else list(args.agents)
    col_agents = args.col_agents if args.col_agents is not None else list(args.agents)
    matchups = build_matchups(row_agents, col_agents, self_play_only=args.self_play_only, focus_agent=args.focus_agent)
    levels = args.levels
    k = args.episodes
    horizon = args.horizon

    r_count = len(row_agents)
    c_count = len(col_agents)
    m = len(levels)
    total_matchups = len(matchups) * m
    total_episodes = total_matchups * k

    print("=" * 60)
    print("Overcooked-AI Matrix Benchmark Engine")
    print(f"Row Agents ({r_count}): {', '.join(row_agents)}")
    print(f"Col Agents ({c_count}): {', '.join(col_agents)}")
    if args.self_play_only:
        print("Mode: Main Diagonal Only (--self-play-only)")
    print(f"Levels (m={m}): {', '.join(levels)}")
    print(f"Trials per pair (k): {k}")
    print(f"Horizon per episode: {horizon}")
    print(f"Total Matchups: {total_matchups} ({len(matchups)} pairings/layout x {m} levels)")
    print(f"Total Episodes: {total_episodes}")
    print(f"Output Path: {output_path}")
    print("=" * 60, flush=True)

    rows: list[dict[str, Any]] = []
    start_time = time.time()
    completed_episodes = 0

    num_workers = min(args.workers, len(levels))
    if num_workers > 1:
        print(f"Executing with {num_workers} parallel layout worker processes...\n", flush=True)
        # Future.result propagates loader failures and worker crashes. A queue-only
        # done protocol can wait forever when a worker exits before sending done.
        with ProcessPoolExecutor(max_workers=num_workers, mp_context=mp.get_context("spawn")) as pool:
            futures = [
                pool.submit(
                    _evaluate_level_worker,
                    level,
                    row_agents,
                    k,
                    horizon,
                    None,
                    args.seed,
                    col_agents,
                    args.self_play_only,
                    args.focus_agent,
                )
                for level in levels
            ]
            for future in as_completed(futures):
                level_rows = future.result()
                rows.extend(level_rows)
                completed_episodes += len(level_rows)
                print(f"[{completed_episodes}/{total_episodes}] Finished layout", flush=True)
    else:
        for level in levels:
            print(f"\n--- [Level: {level}] ---", flush=True)
            for a0, a1 in matchups:
                scores: list[float] = []
                dishes_list: list[int] = []
                collisions_list: list[int] = []

                for trial in range(k):
                    seed = args.seed + trial * 37
                    score, dishes, collisions = run_single_episode(
                        agent_0_type=a0,
                        agent_1_type=a1,
                        layout_name=level,
                        horizon=horizon,
                        seed=seed,
                    )
                    completed_episodes += 1
                    scores.append(score)
                    dishes_list.append(dishes)
                    collisions_list.append(collisions)

                    rows.append({
                        "agent_0": a0,
                        "agent_1": a1,
                        "level": level,
                        "trial": trial + 1,
                        "score": score,
                        "dishes": dishes,
                        "collisions": collisions,
                        "seed": seed, "horizon": horizon, "old_dynamics": True,
                    })

                    progress = f"[{completed_episodes}/{total_episodes}]"
                    print(
                        f"{progress} {a0} x {a1} ({level}) Trial {trial+1}/{k}: Score = {score:.1f}, Dishes = {dishes}",
                        flush=True,
                    )

                mean_score = np.mean(scores)
                std_score = np.std(scores)
                mean_dishes = np.mean(dishes_list)
                is_self_play = (a0 == a1)
                play_type = "Self-Play" if is_self_play else "Cross-Play"

                print(
                    f"    Summary {a0:>8} x {a1:<8} ({play_type:>10}): "
                    f"Mean Score = {mean_score:5.1f} +/- {std_score:4.1f} | "
                    f"Avg Dishes = {mean_dishes:3.1f}",
                    flush=True,
                )

    # Sort rows to ensure deterministic ordering: level, agent_0, agent_1, trial
    level_order = {lvl: i for i, lvl in enumerate(levels)}
    row_order = {ag: i for i, ag in enumerate(row_agents)}
    col_order = {ag: i for i, ag in enumerate(col_agents)}
    rows.sort(
        key=lambda r: (
            level_order.get(r["level"], 999),
            row_order.get(r["agent_0"], 999),
            col_order.get(r["agent_1"], 999),
            r["trial"],
        )
    )

    # Print summary table across layouts
    print("\n" + "=" * 60, flush=True)
    print("Cross-Play Macro Summary (Mean Score across trials):", flush=True)
    for lvl in levels:
        print(f"\n--- Level: {lvl} ---", flush=True)
        for a0 in row_agents:
            pair_strs = []
            for a1 in col_agents:
                pair_scores = [
                    r["score"]
                    for r in rows
                    if r["level"] == lvl and r["agent_0"] == a0 and r["agent_1"] == a1
                ]
                if not pair_scores:
                    continue
                mean_s = np.mean(pair_scores)
                pair_strs.append(f"{a1}:{mean_s:.1f}")
            if pair_strs:
                print(f"  {a0:<14} -> " + ", ".join(pair_strs), flush=True)

    # Save to CSV
    fieldnames = ["agent_0", "agent_1", "level", "trial", "score", "dishes", "collisions", "seed", "horizon", "old_dynamics"]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())

    manifest = {"agents": list(dict.fromkeys([*row_agents, *col_agents])),
                "focus_agent": args.focus_agent,
                "row_agents": row_agents, "col_agents": col_agents,
                "self_play_only": args.self_play_only, "layouts": levels, "episodes_per_pair_per_layout": k,
                "episode_seeds": [args.seed + trial * 37 for trial in range(k)],
                "horizon": horizon, "old_dynamics": True, "score_metric": "team_sparse_return",
                "collision_metric": "blocked_directional_moves_toward_walkable_tiles",
                "policy_loading": "strict_no_fallback", "training_seed_variability_measured": False}
    output_path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    elapsed = time.time() - start_time
    print("\n" + "=" * 60, flush=True)
    print(f"Benchmark Complete in {elapsed:.1f}s ({total_episodes / max(elapsed, 0.001):.1f} eps/sec)", flush=True)
    print(f"Results saved to: {output_path}", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()

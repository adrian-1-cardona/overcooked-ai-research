"""Evaluate and aggregate multi-seed results (mean ± std across training seeds)."""
from __future__ import annotations

import argparse
import collections
import csv
import math
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]


def seed_checkpoint_source(seed_agent):
    model_dir = REPO_ROOT / "models" / seed_agent
    metadata = json.loads((model_dir / "metadata.json").read_text())
    iteration = metadata["total_iters"]
    if metadata["current_iter"] != iteration:
        raise ValueError(f"Training is incomplete for {seed_agent}")
    checkpoint = model_dir / f"checkpoint_{iteration:06d}" / f"checkpoint-{iteration}"
    return {"path": str(checkpoint), "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Return (mean, sample_std) for a sequence of floats (std=0.0 if n < 2)."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    m = sum(values) / n
    if n < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in values) / (n - 1)
    return m, math.sqrt(var)


def load_csv_means(csv_path: Path, seed_label: str, base_name: str) -> dict[tuple[str, str, str], float]:
    """Read an eval_matrix CSV and return {(level, norm_a0, norm_a1): episode_mean}."""
    grouped: dict[tuple[str, str, str], list[float]] = collections.defaultdict(list)
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            a0 = base_name if row["agent_0"] == seed_label else row["agent_0"]
            a1 = base_name if row["agent_1"] == seed_label else row["agent_1"]
            grouped[(row["level"], a0, a1)].append(float(row["score"]))
    return {k: sum(v) / len(v) for k, v in grouped.items()}


def run_seed_eval(
    *,
    seed_agent: str,
    partners: Sequence[str],
    levels: Sequence[str],
    episodes: int,
    workers: int,
    output_csv: Path,
    focus_target: bool = False,
) -> None:
    """Invoke evaluation.eval_matrix for one training seed against partner agents."""
    agents = [seed_agent] + [p for p in partners if p != seed_agent]
    cmd = [
        sys.executable, "-u", "-m", "evaluation.eval_matrix",
        "--agents", *agents,
        "--levels", *levels,
        "--episodes", str(episodes),
        "--workers", str(workers),
        "--output", str(output_csv),
    ]
    if focus_target:
        cmd.extend(["--focus-agent", seed_agent])
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def validate_eval_csv(csv_path, seed_agent, partners, levels, episodes, *, focus_target=False, checkpoint_source=None):
    """Reject missing games, duplicate seeds, mixed rules, and unexpected pairs."""
    agents = list(dict.fromkeys([seed_agent, *partners]))
    pairs = {(a, b) for a in agents for b in agents
             if not focus_target or seed_agent in (a, b)}
    expected = {(level, a, b, trial) for level in levels for a, b in pairs
                for trial in range(1, episodes + 1)}
    manifest_path = csv_path.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text())
    if (set(manifest["layouts"]) != set(levels)
            or manifest["episodes_per_pair_per_layout"] != episodes
            or manifest["episode_seeds"] != [1000 + i * 37 for i in range(episodes)]
            or manifest["horizon"] != 400 or manifest["old_dynamics"] is not True
            or manifest["score_metric"] != "team_sparse_return"
            or manifest["policy_loading"] != "strict_no_fallback"
            or manifest.get("focus_agent") != (seed_agent if focus_target else None)):
        raise ValueError(f"Incompatible evaluation manifest: {manifest_path}")
    if checkpoint_source is not None and manifest.get("target_checkpoint") != checkpoint_source:
        raise ValueError(f"Evaluation checkpoint differs: {manifest_path}")
    seen = set()
    with csv_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            trial = int(row["trial"])
            key = (row["level"], row["agent_0"], row["agent_1"], trial)
            if (key not in expected or key in seen
                    or int(row["seed"]) != 1000 + (trial - 1) * 37
                    or int(row["horizon"]) != 400 or row["old_dynamics"] != "True"
                    or not math.isfinite(float(row["score"]))):
                raise ValueError(f"Invalid or duplicate evaluation row in {csv_path}: {key}")
            seen.add(key)
    if seen != expected:
        raise ValueError(f"Incomplete evaluation {csv_path}: {len(seen)}/{len(expected)} games")
    return {"csv": str(csv_path), "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(), "episodes": len(seen)}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run/aggregate 5-seed Overcooked evaluations and report mean ± std across seeds."
    )
    parser.add_argument("--name", required=True, help="Base experiment name (models/<name>_seed<S>).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                        help="Training seeds to aggregate (default: 0 1 2 3 4).")
    parser.add_argument("--partners", nargs="+", default=["ppo_sp", "greedy"],
                        help="Partner agents to cross-play against (default: ppo_sp greedy).")
    parser.add_argument("--levels", nargs="+",
                        default=["cramped_room", "asymmetric_advantages", "coordination_ring",
                                 "forced_coordination", "counter_circuit_o_1order"])
    parser.add_argument("--episodes", type=int, default=100, help="Eval episodes per pairing/layout/seed.")
    parser.add_argument("--workers", type=int, default=5, help="Parallel layout workers for eval_matrix.")
    parser.add_argument("--skip-eval", action="store_true",
                        help="Only aggregate existing results/<name>_seed<S>_eval.csv files.")
    parser.add_argument("--focus-target", action="store_true",
                        help="Evaluate only the target's self-play and both seat orders with partners.")
    parser.add_argument("--reuse-validated", action="store_true",
                        help="Reuse complete seed evaluations only when rules, coverage, and checkpoint hashes match.")
    parser.add_argument("--output", type=Path, default=None,
                        help="Optional summary CSV path (default: results/<name>_multiseed_summary.csv).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if (args.episodes < 1 or args.workers < 1 or not args.seeds
            or len(set(args.seeds)) != len(args.seeds) or len(set(args.levels)) != len(args.levels)
            or len(set(args.partners)) != len(args.partners)):
        raise ValueError("Use positive episode/worker counts and unique seeds, layouts, and partners")
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # {(level, a0, a1): [seed0_mean, seed1_mean, ...]}
    seed_means: dict[tuple[str, str, str], list[float]] = collections.defaultdict(list)
    # {(a0, a1): [seed0_macro_mean, seed1_macro_mean, ...]}
    macro_by_seed: dict[tuple[str, str], list[float]] = collections.defaultdict(list)
    sources = {}

    for seed in args.seeds:
        seed_agent = f"{args.name}_seed{seed}"
        csv_path = results_dir / f"{seed_agent}_eval.csv"
        checkpoint_source = seed_checkpoint_source(seed_agent)
        reuse = False
        if args.reuse_validated:
            try:
                validate_eval_csv(csv_path, seed_agent, args.partners, args.levels, args.episodes,
                                  focus_target=args.focus_target, checkpoint_source=checkpoint_source)
                reuse = True
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if not args.skip_eval and not reuse:
            print(f"[AggregateSeeds] Evaluating {seed_agent} ({args.episodes} episodes/pair)...")
            run_seed_eval(
                seed_agent=seed_agent,
                partners=args.partners,
                levels=args.levels,
                episodes=args.episodes,
                workers=args.workers,
                output_csv=csv_path,
                focus_target=args.focus_target,
            )
            validate_eval_csv(csv_path, seed_agent, args.partners, args.levels, args.episodes,
                              focus_target=args.focus_target)
            manifest_path = csv_path.with_suffix(".manifest.json")
            manifest = json.loads(manifest_path.read_text())
            manifest["target_checkpoint"] = checkpoint_source
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing evaluation CSV for seed {seed}: {csv_path}")
        sources[str(seed)] = validate_eval_csv(csv_path, seed_agent, args.partners, args.levels,
                                              args.episodes, focus_target=args.focus_target,
                                              checkpoint_source=checkpoint_source)

        per_layout = load_csv_means(csv_path, seed_agent, args.name)
        by_pair: dict[tuple[str, str], list[float]] = collections.defaultdict(list)
        for (level, a0, a1), val in per_layout.items():
            seed_means[(level, a0, a1)].append(val)
            by_pair[(a0, a1)].append(val)
        for pair, vals in by_pair.items():
            macro_by_seed[pair].append(sum(vals) / len(vals))

    summary_csv = args.output or (results_dir / f"{args.name}_multiseed_summary.csv")
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with summary_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["level", "agent_0", "agent_1", "n_seeds", "mean", "std"])
        print("\n=== Multi-Seed Summary (mean ± std across training seeds) ===")
        for (level, a0, a1), vals in sorted(seed_means.items()):
            m, s = mean_std(vals)
            writer.writerow([level, a0, a1, len(vals), f"{m:.2f}", f"{s:.2f}"])
            print(f"  {level:25s} | {a0:18s} -> {a1:18s} | {m:6.1f} ± {s:4.1f} (n={len(vals)})")

        print("\n=== Macro Average Across Layouts (mean ± std across seeds) ===")
        for (a0, a1), vals in sorted(macro_by_seed.items()):
            m, s = mean_std(vals)
            writer.writerow(["MACRO", a0, a1, len(vals), f"{m:.2f}", f"{s:.2f}"])
            print(f"  MACRO                     | {a0:18s} -> {a1:18s} | {m:6.1f} ± {s:4.1f} (n={len(vals)})")

    print(f"\nSaved summary CSV to: {summary_csv}")
    summary_csv.with_suffix(".manifest.json").write_text(json.dumps({
        "complete": True, "experiment": args.name, "training_seeds": args.seeds,
        "n_training_seeds": len(args.seeds), "layouts": args.levels, "partners": args.partners,
        "focus_target": args.focus_target, "episodes_per_pair_per_layout": args.episodes,
        "horizon": 400, "old_dynamics": True, "score_metric": "team_sparse_return",
        "std": "sample standard deviation across target training seeds",
        "training_seed_variability_measured": True, "sources": sources,
        "total_episodes_verified": sum(source["episodes"] for source in sources.values()),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()

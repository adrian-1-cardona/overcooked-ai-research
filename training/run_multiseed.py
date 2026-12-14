"""Run an experiment across multiple independent training seeds (default: 5 seeds)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEEDS = [0, 1, 2, 3, 4]


def build_seed_command(
    *,
    python_bin: str,
    seed: int,
    out_dir: Path,
    args: argparse.Namespace,
) -> list[str]:
    """Build the training.train_agent CLI command for a single training seed."""
    cmd = [
        python_bin, "-u", "-m", "training.train_agent",
        "--recipe", args.recipe,
        "--out-dir", str(out_dir),
        "--seed", str(seed),
        "--profile", args.profile,
    ]
    if args.all_padded:
        cmd.append("--all-padded")
    else:
        cmd.extend(["--layout", args.layout])

    if args.partner_type is not None:
        cmd.extend(["--partner-type", args.partner_type])
    if args.partner_prob is not None:
        cmd.extend(["--partner-prob", str(args.partner_prob)])
    if args.iters is not None:
        cmd.extend(["--iters", str(args.iters)])
    if args.num_workers is not None:
        cmd.extend(["--num-workers", str(args.num_workers)])
    if args.frame_stack is not None:
        cmd.extend(["--frame-stack", str(args.frame_stack)])
    if args.train_batch_size is not None:
        cmd.extend(["--train-batch-size", str(args.train_batch_size)])
    if args.sgd_minibatch_size is not None:
        cmd.extend(["--sgd-minibatch-size", str(args.sgd_minibatch_size)])
    if args.use_lstm is True:
        cmd.append("--use-lstm")
    elif args.use_lstm is False:
        cmd.append("--no-lstm")
    if args.dry_run:
        cmd.append("--dry-run")
    if getattr(args, 'fixed_budget', False):
        cmd.append('--fixed-budget')
    return cmd


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch and track multi-seed training runs (default: 5 seeds: 0 1 2 3 4)."
    )
    parser.add_argument("--name", required=True, help="Base experiment name (outputs to models/<name>_seed<S>).")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS,
                        help="List of integer training seeds (default: 0 1 2 3 4).")
    parser.add_argument("--recipe", default="ppo_sp",
                        choices=["ppo", "ppo_sp", "ppo_new", "ppo_bc", "greedy", "ppo_greedy", "ppo_50_50", "custom"],
                        help="Training recipe passed to training.train_agent.")
    parser.add_argument("--layout", default="cramped_room", help="Layout name or 'all_layouts'.")
    parser.add_argument("--all-padded", action="store_true", help="Train across all 5 layouts padded to 9x5 (UC).")
    parser.add_argument("--partner-type", default=None, choices=["greedy", "bc", "ppo", "random"])
    parser.add_argument("--partner-prob", type=float, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--frame-stack", type=int, default=None)
    parser.add_argument("--train-batch-size", type=int, default=None)
    parser.add_argument("--sgd-minibatch-size", type=int, default=None)
    parser.add_argument("--profile", choices=["auto", "bundled_sp", "custom"], default="auto")
    parser.add_argument("--use-lstm", dest="use_lstm", action="store_true", default=None)
    parser.add_argument("--no-lstm", dest="use_lstm", action="store_false")
    parser.add_argument("--max-parallel", type=int, default=1,
                        help="Maximum concurrent seed runs (default: 1 to avoid Ray OOM).")
    parser.add_argument("--dry-run", action="store_true", help="Validate trainer init for all seeds without training.")
    parser.add_argument("--fixed-budget", action="store_true", help="Disable adaptive stopping for new full-budget runs.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.max_parallel < 1:
        raise SystemExit("--max-parallel must be >= 1")

    models_root = REPO_ROOT / "models"
    manifest_path = models_root / f"{args.name}_multiseed_manifest.json"
    seed_dirs = {seed: models_root / f"{args.name}_seed{seed}" for seed in args.seeds}

    manifest = {
        "name": args.name,
        "recipe": args.recipe,
        "layout": "all_layouts_padded" if args.all_padded else args.layout,
        "seeds": list(args.seeds),
        "seed_dirs": {str(s): str(p) for s, p in seed_dirs.items()},
        "status": {str(s): "pending" for s in args.seeds},
    }
    models_root.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    pending = list(args.seeds)
    active: dict[int, subprocess.Popen[bytes]] = {}
    try:
        while pending or active:
            while pending and len(active) < args.max_parallel:
                seed = pending.pop(0)
                out_dir = seed_dirs[seed]
                cmd = build_seed_command(
                    python_bin=sys.executable, seed=seed, out_dir=out_dir, args=args,
                )
                print(f"[MultiSeed] Starting seed={seed} -> {out_dir}")
                manifest["status"][str(seed)] = "running"
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
                active[seed] = subprocess.Popen(cmd, cwd=str(REPO_ROOT))

            for seed, proc in list(active.items()):
                rc = proc.poll()
                if rc is not None:
                    del active[seed]
                    manifest["status"][str(seed)] = "completed" if rc == 0 else f"failed ({rc})"
                    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
                    if rc != 0:
                        raise RuntimeError(f"Seed {seed} failed with exit code {rc}")
                    print(f"[MultiSeed] Completed seed={seed}")
            if active:
                time.sleep(1.0)
    finally:
        for proc in active.values():
            proc.terminate()
        for proc in active.values():
            proc.wait()

    print(f"[MultiSeed] All {len(args.seeds)} seeds finished. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()

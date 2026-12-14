"""Wait for both self-play experiments, train five UC+BC seeds, then evaluate.

This local queue is managed by launchd, not by a timed Codex automation.
Only completion records and verified checkpoints can release the dependency gate.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [0, 1, 2, 3, 4]
LAYOUTS = ["cramped_room", "asymmetric_advantages", "coordination_ring",
           "forced_coordination", "counter_circuit_o_1order"]
DEPENDENCIES = {"uc_fr_self": "all_layouts_padded", "ppo_fr_self_ms": "all_layouts"}
TARGET = "uc_fr_bc"
ITERATIONS = 650
BATCH = 12800
DEFAULT_PLAN = ROOT / "results/uc_fr_bc_pipeline/plan.json"


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def revision(root):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def configure(root, plan_path):
    root = Path(root).resolve()
    plan_path = Path(plan_path)
    if plan_path.exists():
        raise ValueError(f"Queue plan already exists: {plan_path}")
    for name in DEPENDENCIES:
        manifest = read_json(root / "models" / f"{name}_multiseed_manifest.json")
        if manifest["name"] != name or manifest["seeds"] != SEEDS:
            raise ValueError(f"Unexpected prerequisite experiment: {name}")
    if any((root / "models" / f"{TARGET}_seed{s}").exists() for s in SEEDS):
        raise ValueError("Step 2 model directories already exist; inspect them before creating a new queue")
    python = root / "overcooked-agent-eval/.venv/bin/python"
    if not python.is_file():
        raise FileNotFoundError(python)
    sources = sorted({*root.glob("training/*.py"), *root.glob("evaluation/*.py"), root / "gui/agent_manager.py"})
    for source_dir in ["agents", "overcooked-agent-eval/agents", "overcooked-agent-eval/experiments",
                       "external/overcooked_ai/src"]:
        sources.extend(sorted((root / source_dir).rglob("*.py")))
    asset_root = root / "external/overcooked_ai/src/overcooked_demo/server/static/assets/agents"
    sources.extend(sorted(path for path in asset_root.glob("*BC/bc_params/**/*")
                          if path.is_file() and not path.name.startswith(".")))
    sources.extend(sorted(path for path in asset_root.glob("*SP/**/*")
                          if path.is_file() and not path.name.startswith(".")))
    train = [str(python), "-u", "-m", "training.run_multiseed", "--name", TARGET,
             "--seeds", *map(str, SEEDS), "--recipe", "ppo_bc", "--all-padded",
             "--profile", "custom", "--no-lstm", "--frame-stack", "4",
             "--partner-type", "bc", "--partner-prob", "0.5", "--iters", str(ITERATIONS),
             "--train-batch-size", str(BATCH), "--sgd-minibatch-size", "2000",
             "--num-workers", "4", "--max-parallel", "1"]
    evaluate = [str(python), "-u", "-m", "evaluation.aggregate_seeds", "--name", TARGET,
                "--seeds", *map(str, SEEDS), "--partners", "ppo_sp", "greedy",
                "--episodes", "100", "--workers", "1", "--focus-target", "--reuse-validated"]
    plan = {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
            "root": str(root), "configured_commit": revision(root),
            "python_version": sys.version,
            "dependencies": DEPENDENCIES, "seeds": SEEDS,
            "train_command": train, "evaluate_command": evaluate,
            "source_sha256": {str(path.relative_to(root)): digest(path) for path in sources},
            "expected_evaluation_games": 12500, "poll_seconds": 30}
    write_json(plan_path, plan)
    return plan


def dependency_status(root, dependencies):
    progress = {}
    for name, layout in dependencies.items():
        try:
            manifest = read_json(root / "models" / f"{name}_multiseed_manifest.json")
        except (FileNotFoundError, json.JSONDecodeError):
            progress[name] = {"state": "manifest_updating"}
            continue
        if manifest["name"] != name or manifest["layout"] != layout or manifest["seeds"] != SEEDS:
            raise ValueError(f"Prerequisite experiment configuration changed: {name}")
        statuses = manifest["status"]
        if set(statuses) != set(map(str, SEEDS)):
            raise ValueError(f"Missing prerequisite seed statuses: {name}")
        if any(str(status).startswith("failed") for status in statuses.values()):
            raise RuntimeError(f"Prerequisite training failed: {name}: {statuses}")
        progress[name] = {"state": "completed" if all(s == "completed" for s in statuses.values()) else "waiting",
                          "seed_status": statuses}
    return all(item["state"] == "completed" for item in progress.values()), progress


def active_runners(names):
    """Match full runner names, so a reused PID cannot release or block the gate."""
    commands = subprocess.check_output(["/bin/ps", "-axo", "command="], text=True)
    active = set()
    for line in commands.splitlines():
        try:
            args = shlex.split(line)
            module = args[args.index("-m") + 1]
            name = args[args.index("--name") + 1]
        except (ValueError, IndexError):
            continue
        if module in {"training.run_multiseed", "evaluation.aggregate_seeds"} and name in names:
            active.add(name)
    return active


def verify_sources(root, plan):
    changed = [name for name, expected in plan["source_sha256"].items()
               if not (root / name).is_file() or digest(root / name) != expected]
    if changed:
        raise ValueError(f"Queued code or BC assets changed; review and reconfigure before training: {changed}")


def validate_completed_training(root, name, layout_mode, *, bc=False):
    ready, _ = dependency_status(root, {name: layout_mode})
    if not ready:
        raise ValueError(f"Experiment has not completed all five seeds: {name}")
    inventory = []
    for seed in SEEDS:
        seed_dir = root / "models" / f"{name}_seed{seed}"
        for layout in LAYOUTS if layout_mode == "all_layouts" else [layout_mode]:
            directory = seed_dir / layout if layout_mode == "all_layouts" else seed_dir
            meta = read_json(directory / "metadata.json")
            config = read_json(directory / "run_config.json")
            budget = read_json(directory / "training_budget.json")
            settings = config["settings"]
            expected_settings = {"seed": seed, "frame_stack": 4, "use_lstm": False,
                                 "train_batch_size": BATCH, "sgd_minibatch_size": 2000,
                                 "num_workers": 4, "profile": "custom"}
            recipe = "ppo_bc" if bc else "ppo_sp"
            if (any(settings.get(k) != v for k, v in expected_settings.items())
                    or config["recipe"] != recipe or config["layout"] != layout
                    or config["old_dynamics"] is not True
                    or config["partner_type"] != ("bc" if bc else "ppo")
                    or config["partner_prob"] != (0.5 if bc else 0.0)
                    or (bc and config.get("bc_partner_routing") != "canonical_layout_v1")
                    or meta["current_iter"] != ITERATIONS or meta["total_iters"] != ITERATIONS
                    or meta["environment_steps"] != ITERATIONS * BATCH
                    or budget["iterations"] != ITERATIONS or budget["environment_steps"] != ITERATIONS * BATCH):
                raise ValueError(f"Incomplete or incompatible training record: {directory}")
            checkpoint_dir = directory / f"checkpoint_{ITERATIONS:06d}"
            checkpoint = checkpoint_dir / f"checkpoint-{ITERATIONS}"
            state = read_json(checkpoint_dir / "training_state.json")
            if (state["iteration"] != ITERATIONS or checkpoint.stat().st_size == 0
                    or any(state["counters"][key] != ITERATIONS * BATCH
                           for key in ["num_env_steps_sampled", "num_env_steps_trained"])):
                raise ValueError(f"Checkpoint counters disagree: {checkpoint_dir}")
            inventory.append({"seed": seed, "layout": layout, "checkpoint": str(checkpoint),
                              "sha256": digest(checkpoint), "environment_steps": ITERATIONS * BATCH})
    return inventory


def verify_summary(root):
    path = root / "results" / f"{TARGET}_multiseed_summary.csv"
    manifest = read_json(path.with_suffix(".manifest.json"))
    if (manifest.get("complete") is not True or manifest["training_seeds"] != SEEDS
            or manifest["layouts"] != LAYOUTS or manifest["partners"] != ["ppo_sp", "greedy"]
            or manifest["episodes_per_pair_per_layout"] != 100 or manifest["focus_target"] is not True
            or manifest["total_episodes_verified"] != 12500 or manifest["n_training_seeds"] != 5):
        raise ValueError("Step 2 evaluation summary is incomplete or incompatible")
    if (set(manifest["sources"]) != set(map(str, SEEDS))
            or any(source["episodes"] != 2500 for source in manifest["sources"].values())):
        raise ValueError("Step 2 evaluation is missing seed episode provenance")
    pairs = {(TARGET, TARGET), (TARGET, "ppo_sp"), ("ppo_sp", TARGET),
             (TARGET, "greedy"), ("greedy", TARGET)}
    expected = {(layout, a, b) for layout in [*LAYOUTS, "MACRO"] for a, b in pairs}
    seen = set()
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["level"], row["agent_0"], row["agent_1"])
            if (key not in expected or key in seen or int(row["n_seeds"]) != 5
                    or not math.isfinite(float(row["mean"]))
                    or not math.isfinite(float(row["std"])) or float(row["std"]) < 0):
                raise ValueError(f"Invalid seed summary row: {key}")
            seen.add(key)
    if seen != expected:
        raise ValueError("Missing kitchen or seat order in final summary")
    for source in manifest["sources"].values():
        csv_path = Path(source["csv"])
        if digest(csv_path) != source["sha256"] or digest(csv_path.with_suffix(".manifest.json")) != source["manifest_sha256"]:
            raise ValueError("Evaluation sources changed after aggregation")
    return {"summary": str(path), "sha256": digest(path), "games": 12500,
            "training_seeds": 5, "scope": "self-play and both seats with PPO_SP and greedy; no held-out-kitchen or human claim"}


def run_stage(command, root, directory, stage, record):
    with (directory / f"{stage}.log").open("a", buffering=1) as log:
        child = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        record(stage, child_pid=child.pid, command=command, log=str(directory / f"{stage}.log"))
        try:
            code = child.wait()
        except BaseException:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            raise
    if code:
        raise RuntimeError(f"{stage} exited with code {code}; see {directory / f'{stage}.log'}")


def run(plan, directory, *, retry_failed=False):
    root = Path(plan["root"])
    status_path = directory / "status.json"
    previous = read_json(status_path) if status_path.exists() else {}
    if previous.get("stage") == "complete":
        return
    if previous.get("stage") == "failed" and not retry_failed:
        print("Queue remains stopped after a recorded failure; inspect status and logs before --retry-failed", flush=True)
        return

    def record(stage, **details):
        write_json(status_path, {"stage": stage, "pid": os.getpid(),
                   "updated_at": datetime.now(timezone.utc).isoformat(), **details})

    try:
        while True:
            ready, progress = dependency_status(root, plan["dependencies"])
            active = active_runners([*plan["dependencies"], TARGET]) if ready else set()
            record("waiting_dependencies", experiments=progress, active_runners=sorted(active))
            if ready and not active:
                break
            time.sleep(plan["poll_seconds"])
        verify_sources(root, plan)
        dependencies = {name: validate_completed_training(root, name, layout)
                        for name, layout in plan["dependencies"].items()}
        write_json(directory / "dependencies_verified.json", dependencies)
        try:
            target_ready, _ = dependency_status(root, {TARGET: "all_layouts_padded"})
        except FileNotFoundError:
            target_ready = False
        except RuntimeError:
            if not retry_failed:
                raise
            target_ready = False
        if not target_ready:
            run_stage(plan["train_command"], root, directory, "training", record)
        inventory = validate_completed_training(root, TARGET, "all_layouts_padded", bc=True)
        write_json(directory / "trained_checkpoints.json", inventory)
        verify_sources(root, plan)
        run_stage(plan["evaluate_command"], root, directory, "evaluation", record)
        verify_sources(root, plan)
        for item in inventory:
            if digest(item["checkpoint"]) != item["sha256"]:
                raise ValueError("UC+BC checkpoints changed during evaluation")
        result = verify_summary(root)
        record("complete", **result, configured_commit=plan["configured_commit"], execution_commit=revision(root))
    except (KeyboardInterrupt, SystemExit):
        record("interrupted", message="Queue can resume at next login or manual launch; checkpoints are preserved")
        raise
    except Exception as exc:
        record("failed", error=f"{type(exc).__name__}: {exc}")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--configure", action="store_true")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if args.configure:
        print(json.dumps(configure(ROOT, args.plan), indent=2))
        return
    plan = read_json(args.plan)
    if args.inspect:
        ready, progress = dependency_status(Path(plan["root"]), plan["dependencies"])
        print(json.dumps({"dependencies_complete": ready, "experiments": progress,
                          "train_command": plan["train_command"], "evaluate_command": plan["evaluate_command"]}, indent=2))
        return
    directory = args.plan.parent
    with (directory / "queue.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This queue is already running")
        def interrupted(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupted)
        run(plan, directory, retry_failed=args.retry_failed)


if __name__ == "__main__":
    main()

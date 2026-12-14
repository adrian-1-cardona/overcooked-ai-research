"""The follow-on queue must never train early or accept incomplete evidence."""
import csv
import json
from pathlib import Path

import pytest

from training import queue_uc_bc as queue


def experiment(root, name, mode, *, complete=True, bc=False):
    manifest = {"name": name, "layout": mode, "seeds": queue.SEEDS,
                "status": {str(s): "completed" if complete else "running" for s in queue.SEEDS}}
    queue.write_json(root / "models" / f"{name}_multiseed_manifest.json", manifest)
    if not complete:
        return
    for seed in queue.SEEDS:
        for layout in queue.LAYOUTS if mode == "all_layouts" else [mode]:
            directory = root / "models" / f"{name}_seed{seed}"
            if mode == "all_layouts":
                directory /= layout
            steps = 650 * 12800
            queue.write_json(directory / "metadata.json", {"current_iter": 650, "total_iters": 650, "environment_steps": steps})
            queue.write_json(directory / "training_budget.json", {"iterations": 650, "environment_steps": steps})
            queue.write_json(directory / "run_config.json", {
                "recipe": "ppo_bc" if bc else "ppo_sp", "layout": layout, "old_dynamics": True,
                "partner_type": "bc" if bc else "ppo", "partner_prob": 0.5 if bc else 0.0,
                "bc_partner_routing": "canonical_layout_v1" if bc else None,
                "settings": {"seed": seed, "frame_stack": 4, "use_lstm": False, "train_batch_size": 12800,
                             "sgd_minibatch_size": 2000, "num_workers": 4, "profile": "custom"}})
            checkpoint = directory / "checkpoint_000650"
            queue.write_json(checkpoint / "training_state.json", {
                "iteration": 650, "counters": {"num_env_steps_sampled": steps, "num_env_steps_trained": steps}})
            (checkpoint / "checkpoint-650").write_bytes(f"{name}:{seed}:{layout}".encode())


def evaluation(root):
    path = root / "results/uc_fr_bc_multiseed_summary.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pairs = [(queue.TARGET, queue.TARGET), (queue.TARGET, "ppo_sp"), ("ppo_sp", queue.TARGET),
             (queue.TARGET, "greedy"), ("greedy", queue.TARGET)]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["level", "agent_0", "agent_1", "n_seeds", "mean", "std"])
        for layout in [*queue.LAYOUTS, "MACRO"]:
            for a, b in pairs:
                writer.writerow([layout, a, b, 5, 40, 2])
    sources = {}
    for seed in queue.SEEDS:
        source = root / "results" / f"seed{seed}.csv"
        source.write_text("validated episode fixture\n")
        queue.write_json(source.with_suffix(".manifest.json"), {"fixture": True})
        sources[str(seed)] = {"csv": str(source), "sha256": queue.digest(source), "episodes": 2500,
                              "manifest_sha256": queue.digest(source.with_suffix(".manifest.json"))}
    queue.write_json(path.with_suffix(".manifest.json"), {
        "complete": True, "training_seeds": queue.SEEDS, "layouts": queue.LAYOUTS,
        "partners": ["ppo_sp", "greedy"], "episodes_per_pair_per_layout": 100,
        "focus_target": True, "total_episodes_verified": 12500, "n_training_seeds": 5, "sources": sources})


def plan(root):
    source = root / "source.py"
    source.write_text("validated source\n")
    return {"root": str(root), "dependencies": queue.DEPENDENCIES, "source_sha256": {"source.py": queue.digest(source)},
            "train_command": ["train"], "evaluate_command": ["evaluate"], "poll_seconds": 30,
            "configured_commit": "configured"}


def test_waits_for_every_seed_of_both_experiments(tmp_path):
    experiment(tmp_path, "uc_fr_self", "all_layouts_padded")
    experiment(tmp_path, "ppo_fr_self_ms", "all_layouts", complete=False)
    ready, progress = queue.dependency_status(tmp_path, queue.DEPENDENCIES)
    assert not ready and progress["ppo_fr_self_ms"]["state"] == "waiting"
    manifest_path = tmp_path / "models/ppo_fr_self_ms_multiseed_manifest.json"
    manifest = queue.read_json(manifest_path)
    manifest["status"]["4"] = "failed (1)"
    queue.write_json(manifest_path, manifest)
    with pytest.raises(RuntimeError, match="Prerequisite training failed"):
        queue.dependency_status(tmp_path, queue.DEPENDENCIES)


def test_final_iteration_alone_cannot_release_artifact_gate(tmp_path):
    experiment(tmp_path, "uc_fr_self", "all_layouts_padded")
    state = tmp_path / "models/uc_fr_self_seed4/checkpoint_000650/training_state.json"
    record = queue.read_json(state)
    record["counters"]["num_env_steps_trained"] -= 12800
    queue.write_json(state, record)
    with pytest.raises(ValueError, match="counters disagree"):
        queue.validate_completed_training(tmp_path, "uc_fr_self", "all_layouts_padded")


def test_queue_stages_wait_for_runner_exit_then_train_and_evaluate(tmp_path, monkeypatch):
    config = plan(tmp_path)
    directory = tmp_path / "queue"
    directory.mkdir()
    for name, mode in queue.DEPENDENCIES.items():
        experiment(tmp_path, name, mode)
    runners = iter([{"ppo_fr_self_ms"}, set()])
    monkeypatch.setattr(queue, "active_runners", lambda _: next(runners))
    sleeps = []
    monkeypatch.setattr(queue.time, "sleep", sleeps.append)
    monkeypatch.setattr(queue, "revision", lambda _: "executed")
    stages = []
    def stage(command, root, output, name, record):
        stages.append(name)
        if name == "training":
            experiment(root, queue.TARGET, "all_layouts_padded", bc=True)
        else:
            assert len(queue.read_json(output / "trained_checkpoints.json")) == 5
            evaluation(root)
    monkeypatch.setattr(queue, "run_stage", stage)
    queue.run(config, directory)
    assert sleeps == [30]
    assert stages == ["training", "evaluation"]
    status = queue.read_json(directory / "status.json")
    assert status["stage"] == "complete" and status["games"] == 12500
    assert len(queue.read_json(directory / "dependencies_verified.json")["ppo_fr_self_ms"]) == 25


def test_changed_source_stops_before_training(tmp_path, monkeypatch):
    config = plan(tmp_path)
    (tmp_path / "source.py").write_text("unreviewed change\n")
    for name, mode in queue.DEPENDENCIES.items():
        experiment(tmp_path, name, mode)
    directory = tmp_path / "queue"
    directory.mkdir()
    monkeypatch.setattr(queue, "active_runners", lambda _: set())
    monkeypatch.setattr(queue, "run_stage", lambda *args: pytest.fail("must not launch"))
    with pytest.raises(ValueError, match="sources|assets changed"):
        queue.run(config, directory)
    assert queue.read_json(directory / "status.json")["stage"] == "failed"


def test_incomplete_summary_or_changed_episode_file_is_rejected(tmp_path):
    evaluation(tmp_path)
    assert queue.verify_summary(tmp_path)["games"] == 12500
    (tmp_path / "results/seed4.csv").write_text("changed\n")
    with pytest.raises(ValueError, match="sources changed"):
        queue.verify_summary(tmp_path)


def test_failed_queue_does_not_retry_without_explicit_request(tmp_path, monkeypatch):
    directory = tmp_path / "queue"
    queue.write_json(directory / "status.json", {"stage": "failed", "error": "worker failure"})
    monkeypatch.setattr(queue, "dependency_status", lambda *a: pytest.fail("must stay stopped"))
    queue.run(plan(tmp_path), directory)


def test_configure_records_all_seeds_and_does_not_start_training(tmp_path, monkeypatch):
    for name, mode in queue.DEPENDENCIES.items():
        experiment(tmp_path, name, mode, complete=False)
    python = tmp_path / "overcooked-agent-eval/.venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    source = tmp_path / "gui/agent_manager.py"
    source.parent.mkdir()
    source.write_text("# factory\n")
    monkeypatch.setattr(queue, "revision", lambda _: "reviewed")
    monkeypatch.setattr(queue, "run_stage", lambda *args: pytest.fail("configuration must not launch training"))
    config = queue.configure(tmp_path, tmp_path / "queue/plan.json")
    command = config["train_command"]
    assert command[command.index("--seeds") + 1:command.index("--seeds") + 6] == ["0", "1", "2", "3", "4"]
    assert "--no-lstm" in command and "--all-padded" in command
    assert command[command.index("--partner-prob") + 1] == "0.5"
    assert config["expected_evaluation_games"] == 12500
    assert "--focus-target" in config["evaluate_command"]
    assert "--reuse-validated" in config["evaluate_command"]


def test_launch_agent_runs_independently_of_codex_and_at_login(tmp_path):
    from training.install_uc_bc_queue import agent_spec

    spec = agent_spec(tmp_path, tmp_path / "queue/plan.json")
    assert spec["RunAtLoad"] is True and spec["KeepAlive"] is False
    assert spec["WorkingDirectory"] == str(tmp_path)
    assert "training.queue_uc_bc" in spec["ProgramArguments"]
    assert spec["ProgramArguments"][:2] == ["/usr/bin/caffeinate", "-i"]

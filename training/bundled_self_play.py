"""Resolve self-play replication runs from the bundled assets, not copied defaults."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "external/overcooked_ai/src/overcooked_demo/server/static/assets/agents"
LAYOUT_ASSETS = {
    "cramped_room": "CrampedRoom",
    "asymmetric_advantages": "AsymmetricAdvantages",
    "coordination_ring": "CoordinationRing",
    "forced_coordination": "ForcedCoordination",
    "counter_circuit_o_1order": "CounterCircuit1Order",
}


def load_bundled_parameters(layout: str) -> tuple[dict[str, Any], Path]:
    import dill

    if layout not in LAYOUT_ASSETS:
        raise ValueError(f"No bundled self-play configuration for {layout!r}")
    source = ASSETS / f"Rllib{LAYOUT_ASSETS[layout]}SP/config.pkl"
    with source.open("rb") as stream:
        params = dill.load(stream)
    return params, source


def resolve_profile(profile, recipe, partner_type, partner_prob, frame_stack):
    if profile == "auto":
        profile = "bundled_sp" if recipe == "ppo_new" or (recipe in ("ppo", "ppo_sp") and frame_stack == 1) else "custom"
    if profile not in ("custom", "bundled_sp"):
        raise ValueError(f"Unknown training profile: {profile}")
    if profile == "bundled_sp" and (
        recipe not in ("ppo", "ppo_sp", "ppo_new") or partner_type != "ppo" or partner_prob != 0
    ):
        raise ValueError("bundled_sp requires pure PPO self-play")
    return profile


def bundled_run(layout, *, num_iters=None, num_workers=None, seed=None,
                use_lstm=None, frame_stack=None, train_batch_size=None,
                sgd_minibatch_size=None, lr=None):
    params, source = load_bundled_parameters(layout)
    training = params["training_params"]
    expected = {"use_lstm": params["model_params"]["use_lstm"], "frame_stack": 1,
                "train_batch_size": training["train_batch_size"],
                "sgd_minibatch_size": training["sgd_minibatch_size"], "lr": training["lr"]}
    supplied = locals()
    for key, value in expected.items():
        if supplied[key] is not None and supplied[key] != value:
            raise ValueError(f"bundled_sp requires {key}={value}; use --profile custom for an ablation")
    iterations = params["num_training_iters"] if num_iters is None else num_iters
    if iterations < 1:
        raise ValueError("Training iterations must be positive")
    if num_workers is not None:
        training["num_workers"] = num_workers
    if training["num_workers"] < 0:
        raise ValueError("Worker count cannot be negative")
    multiple = max(1, training["num_workers"]) * training["rollout_fragment_length"]
    if training["train_batch_size"] % multiple:
        raise ValueError("Keep the bundled 12000-step batch and 400-step fragments: "
                         "choose 0, 1, 2, 3, 5, 6, 10, 15, or 30 workers")
    if seed is not None:
        training["seed"] = seed
    # Hardware placement is independent of the optimizer and sampling budget.
    training["num_gpus"] = 0
    manifest = {
        "schema_version": 2, "profile": "bundled_sp", "layout": layout,
        "source": str(source.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "model": params["model_params"], "training": dict(training),
        "environment": params["environment_params"],
        "reward_metric": "sparse_reward_mean", "frame_stack": 1,
    }
    budget = {"iterations": iterations, "environment_steps": iterations * training["train_batch_size"],
              "bundled_iterations": params["num_training_iters"],
              "matches_bundled_budget": iterations == params["num_training_iters"]}
    return params, manifest, budget


def verify_run_directory(path: Path, manifest: dict) -> None:
    """Never resume or skip a legacy/incompatible run because its iteration matches."""
    saved = path / "run_config.json"
    if saved.exists():
        if json.loads(saved.read_text()) != json.loads(json.dumps(manifest)):
            raise ValueError(f"Training configuration differs from {saved}. Choose a fresh --out-dir.")
    elif any(path.glob("checkpoint_*")) or (path / "logs").exists():
        raise ValueError(f"{path} contains an unverified older run. Choose a fresh --out-dir; "
                         "old checkpoints cannot be reused for corrected training.")


def write_run_config(path: Path, manifest: dict, budget: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "run_config.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (path / "training_budget.json").write_text(json.dumps(budget, indent=2) + "\n")


def resolve_run_settings(recipe, layout, partner_type, partner_prob, *, profile="auto",
                         num_iters=None, num_workers=None, seed=None, use_lstm=None,
                         frame_stack=None, train_batch_size=None, sgd_minibatch_size=None):
    profile = resolve_profile(profile, recipe, partner_type, partner_prob, frame_stack)
    if profile == "bundled_sp":
        params, manifest, budget = bundled_run(
            layout, num_iters=num_iters, num_workers=num_workers, seed=seed,
            use_lstm=use_lstm, frame_stack=frame_stack, train_batch_size=train_batch_size,
            sgd_minibatch_size=sgd_minibatch_size,
        )
        t = params["training_params"]
        settings = {"num_iters": budget["iterations"], "num_workers": t["num_workers"],
                    "seed": t["seed"], "use_lstm": False, "frame_stack": 1,
                    "train_batch_size": t["train_batch_size"],
                    "sgd_minibatch_size": t["sgd_minibatch_size"], "profile": profile}
    else:
        import math
        workers = 4 if num_workers is None else num_workers
        if workers < 0:
            raise ValueError("Worker count cannot be negative")
        batch = max(4000, workers * 400) if train_batch_size is None else train_batch_size
        if batch < 1 or (sgd_minibatch_size is not None and sgd_minibatch_size < 1):
            raise ValueError("Batch sizes must be positive")
        multiple = max(1, workers) * 400
        batch = math.ceil(batch / multiple) * multiple
        settings = {"num_iters": 650 if num_iters is None else num_iters,
                    "num_workers": workers, "seed": 0 if seed is None else seed,
                    "use_lstm": True if use_lstm is None else use_lstm,
                    "frame_stack": 4 if frame_stack is None else frame_stack,
                    "train_batch_size": batch,
                    "sgd_minibatch_size": min(4000 if sgd_minibatch_size is None else sgd_minibatch_size, batch),
                    "profile": profile}
        manifest = {"schema_version": 2, "profile": profile, "recipe": recipe,
                    "layout": layout, "partner_type": partner_type, "partner_prob": partner_prob,
                    "settings": {k: v for k, v in settings.items() if k != "num_iters"},
                    "old_dynamics": True,
                    "reward_shaping_horizon": max(1, min(5_000_000, int(settings["num_iters"] * batch * 0.8))),
                    "anneal_shaping": True, "entropy_coeff": 0.1,
                    "reward_metric": "sparse_reward_mean"}
        if partner_type == "bc" and partner_prob > 0:
            # Corrected BC runs must never resume older partner-loading behavior.
            manifest["bc_partner_routing"] = "canonical_layout_v1"
        budget = {"iterations": settings["num_iters"],
                  "environment_steps": settings["num_iters"] * batch,
                  "matches_bundled_budget": False}
    if settings["num_iters"] < 1 or settings["frame_stack"] < 1:
        raise ValueError("Iterations and frame stack must be positive")
    return settings, manifest, budget

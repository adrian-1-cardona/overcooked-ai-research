"""Training runner for PPO agents with custom partner recipes (Greedy Specialist, 50/50 Mix, Self-Play).

Repositories & Upstream Sources:
- HumanCompatibleAI/overcooked_ai:
  https://github.com/HumanCompatibleAI/overcooked_ai
  Provides the Overcooked-AI Markov Decision Process (OvercookedGridworld, OvercookedEnv),
  grid layouts, object states, low-level action space, and heuristic motion planners.
- HumanCompatibleAI/human_aware_rl:
  https://github.com/HumanCompatibleAI/human_aware_rl
  Provides Berkeley's Human-Aware Reinforcement Learning PPO model architecture (RllibPPOModel),
  multi-agent wrappers, checkpoint saving utilities, and baseline hyperparameters.
- Ray RLlib (ray-project/ray):
  https://github.com/ray-project/ray
  Provides distributed reinforcement learning execution via PPOTrainer, Policy API,
  and rollout worker management.

Academic Papers & Citations:
- Carroll et al. (NeurIPS 2019):
  "On the Utility of Learning about Humans for Human-AI Coordination"
  https://arxiv.org/abs/1910.05789
  Established the Overcooked-AI benchmark and its five canonical layouts.
  Bundled RLlib checkpoints have their own later, layout-specific configurations;
  these are distinct from the paper's original Baselines experiments.
- Schulman et al. (2017):
  "Proximal Policy Optimization Algorithms"
  https://arxiv.org/abs/1707.06347
  Core policy gradient optimization algorithm used for training.
- Strouse et al. (NeurIPS 2021) / Charakorn et al. (2020):
  "Collaborating with Humans without Human Data" (Fictitious Co-Play)
  https://arxiv.org/abs/2110.08176
  Foundation for training partner-robust agents via diverse rule-based and synthetic partners,
  directly informing our ppo_greedy (specialist) and ppo_v_greedy (50/50 mix) recipes.

Advisor / Guidance:
- Prof. Rodrigo Canaan, California Polytechnic State University (Cal Poly)
  Research advisor guiding the multi-agent coordination benchmark and partner recipes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_EVAL_DIR = REPO_ROOT / "overcooked-agent-eval"
EXTERNAL_OVERCOOKED = REPO_ROOT / "external" / "overcooked_ai" / "src"

for p in (REPO_ROOT, AGENT_EVAL_DIR, EXTERNAL_OVERCOOKED):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# Ray defaults rollout workers to nice=15, which macOS treats as background
# work. Start future workers at normal priority without changing the learning
# recipe or requiring a restart of an already-running trainer. Honor overrides.
os.environ.setdefault("RAY_worker_niceness", "0")

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import ray
from ray.rllib.agents.ppo import PPOTrainer
from ray.rllib.models import ModelCatalog
from ray.tune.registry import register_env
from ray.tune.logger import UnifiedLogger

from human_aware_rl.ppo.ppo_rllib import RllibLSTMPPOModel, RllibPPOModel
from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

from training.env_wrapper import OvercookedPartnerMultiAgent
from training.greedy_policy import GreedyRllibPolicy
from training.bundled_self_play import (
    bundled_run, resolve_profile, verify_run_directory, write_run_config,
    resolve_run_settings,
)
from human_aware_rl.rllib.rllib import TrainingCallbacks, gen_trainer_from_params

STATUS_FILE = REPO_ROOT / "results" / "training_status.json"


def _to_json_scalar(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def save_training_checkpoint(trainer, save_path):
    checkpoint = Path(trainer.save(str(save_path)))
    # Ray 2.0's legacy checkpoint saves worker/policy state but omits algorithm
    # counters. Persist them at every checkpoint, including intermediate saves.
    counters = {k: _to_json_scalar(v) for k, v in trainer._counters.items()}
    (checkpoint / "training_state.json").write_text(json.dumps({
        "iteration": int(trainer.iteration), "counters": counters,
    }, indent=2) + "\n")
    return checkpoint


def restore_training_checkpoint(trainer, checkpoint):
    state_file = checkpoint / "training_state.json"
    if not state_file.exists():
        raise ValueError(f"Missing sampling counters in {checkpoint}; cannot safely resume this checkpoint")
    state = json.loads(state_file.read_text())
    trainer.restore(str(checkpoint))
    if int(trainer.iteration) != int(state["iteration"]):
        raise ValueError("Checkpoint iteration and saved sampling counters disagree")
    trainer._counters.clear()
    trainer._counters.update(state["counters"])


def update_status(data: dict[str, Any], out_dir: str | Path) -> None:
    """Keep a run's status alongside its outputs and update the GUI's latest status."""
    data.setdefault("reward_metric", "sparse_reward_mean")
    for status_file in (Path(out_dir) / "training_status.json", STATUS_FILE):
        tmp = status_file.with_suffix(f".{os.getpid()}.tmp")
        try:
            status_file.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            tmp.replace(status_file)
        except OSError:
            pass


def resolve_recipe_partner(
    recipe: str, partner_type: str | None = None, partner_prob: float | None = None
) -> tuple[str, float]:
    """Resolve partner type and probability based on training recipe."""
    if recipe in ("greedy", "ppo_greedy"):
        return ("greedy" if partner_type is None else partner_type, 1.0 if partner_prob is None else partner_prob)
    if recipe == "ppo_50_50":
        return ("greedy" if partner_type is None else partner_type, 0.5 if partner_prob is None else partner_prob)
    if recipe in ("ppo_bc", "bc"):
        return ("bc" if partner_type is None else partner_type, 0.5 if partner_prob is None else partner_prob)
    if recipe in ("ppo", "ppo_sp", "ppo_new"):
        return ("ppo" if partner_type is None else partner_type, 0.0 if partner_prob is None else partner_prob)
    return (partner_type or "ppo", 0.5 if partner_prob is None else partner_prob)


def build_trainer(
    recipe: str = "ppo_sp",
    layout_name: str = "cramped_room",
    partner_type: str | None = None,
    partner_prob: float | None = None,
    num_workers: int | None = None,
    lr: float | None = None,
    train_batch_size: int | None = None,
    sgd_minibatch_size: int | None = None,
    seed: int | None = None,
    out_dir: str | Path | None = None,
    use_lstm: bool | None = None,
    frame_stack: int | None = None,
    profile: str = "auto",
    reward_shaping_horizon: int = 5_000_000,
    research_options: dict[str, Any] | None = None,
) -> tuple[PPOTrainer, dict[str, Any]]:
    """Build and configure the PPOTrainer with the requested partner recipe."""
    partner_type, partner_prob = resolve_recipe_partner(recipe, partner_type, partner_prob)
    profile = resolve_profile(profile, recipe, partner_type, partner_prob, frame_stack)
    save_path = Path(out_dir) if out_dir else REPO_ROOT / "models" / f"{recipe}_{layout_name}"
    if research_options and profile != "custom":
        raise ValueError("Research controls require an explicit custom profile")
    if research_options:
        allowed = {"training_layouts", "pad_single_layout", "repeat_current_frame"}
        if set(research_options) - allowed:
            raise ValueError("Unknown research option")
        kitchens = research_options.get("training_layouts", [layout_name])
        if not kitchens or len(kitchens) != len(set(kitchens)) or set(kitchens) - set(BENCHMARK_LAYOUTS):
            raise ValueError("Invalid training kitchens")
        if research_options.get("repeat_current_frame") and frame_stack != 4:
            raise ValueError("Repeated-current-frame control requires four frames")
    if profile == "bundled_sp":
        params, manifest, budget = bundled_run(
            layout_name, num_workers=num_workers, seed=seed, use_lstm=use_lstm,
            frame_stack=frame_stack, train_batch_size=train_batch_size,
            sgd_minibatch_size=sgd_minibatch_size, lr=lr,
        )
        params["results_dir"] = str(save_path.resolve() / "logs")
        params["verbose"] = False
        params["training_params"].update(disable_env_checking=True, framework="tf")
        trainer = gen_trainer_from_params(params)
        return trainer, {"save_path": save_path, "recipe": recipe, "layout_name": layout_name,
                         "partner_prob": 0.0, "config": trainer.config,
                         "run_config": manifest, "training_budget": budget}

    num_workers = 4 if num_workers is None else num_workers
    lr = 1.63e-4 if lr is None else lr
    seed = 0 if seed is None else seed
    use_lstm = True if use_lstm is None else use_lstm
    frame_stack = 4 if frame_stack is None else frame_stack
    sgd_minibatch_size = 4000 if sgd_minibatch_size is None else sgd_minibatch_size
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, include_dashboard=False, log_to_driver=False)

    if partner_prob is None or partner_type is None:
        partner_type, partner_prob = resolve_recipe_partner(recipe, partner_type, partner_prob)

    # Recurrence is an optional experiment, not the paper's feedforward baseline.
    custom_model_cls = RllibLSTMPPOModel if use_lstm else RllibPPOModel
    ModelCatalog.register_custom_model("MyPPOModel", custom_model_cls)
    ModelCatalog.register_custom_model("MyLSTMPPOModel", RllibLSTMPPOModel)
    ModelCatalog.register_custom_model("RllibLSTMPPOModel", RllibLSTMPPOModel)
    ModelCatalog.register_custom_model("RllibPPOModel", RllibPPOModel)

    if layout_name in ("all_layouts_padded", "all_padded", "padded_all"):
        from training.padded_layouts import precompute_planners
        precompute_planners()

    env_config = {
        "layout_name": layout_name,
        "partner_type": partner_type,
        "partner_prob": partner_prob,
        "horizon": 400,
        "frame_stack": frame_stack,
    }

    if research_options:
        env_config.update(research_options)

    def env_creator(cfg: dict[str, Any]) -> OvercookedPartnerMultiAgent:
        layout = cfg.get("layout_name", layout_name)
        prob = cfg.get("partner_prob", partner_prob)
        ptype = cfg.get("partner_type", partner_type)
        k = cfg.get("frame_stack", frame_stack)
        if layout in ("all_layouts_padded", "all_padded", "padded_all"):
            from training.env_wrapper import create_padded_multi_layout_env
            return create_padded_multi_layout_env(
                layout_names=cfg.get("training_layouts"),
                repeat_current_frame=cfg.get("repeat_current_frame", False),
                horizon=cfg.get("horizon", 400),
                partner_type=ptype,
                partner_prob=prob,
                frame_stack=k,
                reward_shaping_horizon=reward_shaping_horizon,
            )
        if cfg.get("pad_single_layout", False):
            from training.padded_layouts import get_padded_mdp
            mdp = get_padded_mdp(layout)
        else:
            mdp = OvercookedGridworld.from_layout_name(layout, old_dynamics=True)
        base_env = OvercookedEnv.from_mdp(mdp, horizon=cfg.get("horizon", 400))
        return OvercookedPartnerMultiAgent(
            base_env=base_env,
            repeat_current_frame=cfg.get("repeat_current_frame", False),
            reward_shaping_factor=1.0,
            reward_shaping_horizon=reward_shaping_horizon,
            use_phi=False,
            partner_type=ptype,
            partner_prob=prob,
            frame_stack=k,
        )

    env_name = f"OvercookedPartnerEnv_{recipe}_{partner_type}_{int(partner_prob*100)}_{layout_name}_fs{frame_stack}"
    register_env(env_name, env_creator)

    # Probe spaces with a dummy environment
    probe_env = env_creator(env_config)
    if partner_type == "bc" and partner_prob > 0:
        # Warm canonical BC planners in the driver before rollout workers start.
        for bc_env in probe_env._bc_envs.values():
            _ = bc_env.mlam
    # RllibPPOModel/RllibLSTMPPOModel derives its convolutional input shape from this stacked space.
    ppo_obs_space = probe_env.ppo_observation_space
    greedy_obs_space = probe_env.greedy_observation_space
    action_space = probe_env.shared_action_space

    custom_model_config = {
        "use_lstm": use_lstm,
        "NUM_HIDDEN_LAYERS": 3,
        "SIZE_HIDDEN_LAYERS": 64,
        "NUM_FILTERS": 25,
        "NUM_CONV_LAYERS": 3,
        "CELL_SIZE": 256,
        "D2RL": False,
    }

    ppo_policy_config = {
        "model": {
            "custom_model": "MyPPOModel",
            "custom_model_config": custom_model_config,
        }
    }

    policies = {
        "ppo": (None, ppo_obs_space, action_space, ppo_policy_config),
    }

    if partner_prob > 0.0:
        if partner_type == "greedy":
            policies["greedy"] = (GreedyRllibPolicy, greedy_obs_space, action_space, {})
        elif partner_type == "bc":
            from training.bc_partners import bc_policy_specs

            layouts = probe_env.bc_layout_names or [layout_name]
            policies.update(bc_policy_specs(
                layouts, probe_env.bc_observation_space, action_space,
                multi_layout=bool(probe_env.bc_layout_names),
            ))

    def policy_mapping_fn(agent_id: str, *args: Any, **kwargs: Any) -> str:
        if agent_id.startswith("greedy"):
            return "greedy"
        if agent_id.startswith("bc"):
            # Strip only the seat suffix; layout names themselves contain underscores.
            return agent_id.rsplit("_", 1)[0]
        return "ppo"

    multiagent_config = {
        "policies": policies,
        "policy_mapping_fn": policy_mapping_fn,
        "policies_to_train": ["ppo"],
    }

    rollout_fragment_length = 400
    if train_batch_size is None:
        train_batch_size = max(4000, num_workers * rollout_fragment_length)
    if num_workers > 0:
        batch_multiple = num_workers * rollout_fragment_length
        if train_batch_size % batch_multiple != 0:
            import math
            train_batch_size = max(train_batch_size, math.ceil(train_batch_size / batch_multiple) * batch_multiple)
    sgd_minibatch_size = min(sgd_minibatch_size, train_batch_size)

    callbacks = TrainingCallbacks
    if partner_type == "bc" and partner_prob > 0 and probe_env.bc_layout_names:
        from training.bc_partners import UCBCTrainingCallbacks
        callbacks = UCBCTrainingCallbacks

    trainer_config = {
        "env": env_name,
        "env_config": env_config,
        "multiagent": multiagent_config,
        "disable_env_checking": True,
        "callbacks": callbacks,
        "num_workers": num_workers,
        "num_gpus": 0,
        "train_batch_size": train_batch_size,
        "sgd_minibatch_size": sgd_minibatch_size,
        "rollout_fragment_length": rollout_fragment_length,
        "num_sgd_iter": 8,
        "lr": lr,
        "gamma": 0.964,
        "lambda": 0.6,
        "clip_param": 0.132,
        "vf_loss_coeff": 0.01,
        "kl_coeff": 0.2,
        "grad_clip": 0.25,
        "entropy_coeff_schedule": [[0, 0.2], [300000, 0.1]],
        "seed": seed,
        "framework": "tf",
        "eager_tracing": False,
    }

    log_dir = save_path.resolve() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    def logger_creator(config: dict[str, Any]) -> UnifiedLogger:
        return UnifiedLogger(config, str(log_dir), loggers=None)

    trainer = PPOTrainer(config=trainer_config, logger_creator=logger_creator)
    return trainer, {
        "save_path": save_path,
        "recipe": recipe,
        "layout_name": layout_name,
        "partner_prob": partner_prob,
        "config": trainer_config,
    }


BENCHMARK_LAYOUTS = [
    "cramped_room",
    "asymmetric_advantages",
    "coordination_ring",
    "forced_coordination",
    "counter_circuit_o_1order",
]

import subprocess


def compute_multi_layout_progress(
    parent_dir: Path,
    layouts: list[str],
    num_iters: int | dict[str, int],
    current_layout: str,
    current_iter: int,
) -> tuple[int, int, float]:
    """Compute true total completed iterations across all layouts in parent_dir.
    Returns (overall_current_iters, overall_total_iters, overall_percent).
    """
    budgets = num_iters if isinstance(num_iters, dict) else dict.fromkeys(layouts, num_iters)
    total_iters = sum(budgets.values())
    completed_iters = 0
    for l in layouts:
        layout_budget = budgets[l]
        if l == current_layout:
            completed_iters += current_iter
            continue
        l_status = parent_dir / l / "training_status.json"
        if l_status.is_file():
            try:
                with open(l_status, "r", encoding="utf-8") as f:
                    st = json.load(f)
                    completed_iters += min(layout_budget, st.get("layout_iter", st.get("current_iter", 0)))
                continue
            except Exception:
                pass
        meta = parent_dir / l / "metadata.json"
        if meta.is_file():
            try:
                with open(meta, "r", encoding="utf-8") as f:
                    if json.load(f).get("current_iter", 0) >= layout_budget:
                        completed_iters += layout_budget
                        continue
            except Exception:
                pass
        ckpts = sorted((parent_dir / l).glob("checkpoint_*"))
        if ckpts:
            try:
                c_num = int(ckpts[-1].name.split("_")[-1])
                completed_iters += min(layout_budget, c_num)
            except Exception:
                pass
    pct = round((completed_iters / max(1, total_iters)) * 100.0, 1)
    return completed_iters, total_iters, pct


def train_single_layout(
    recipe: str = "ppo_sp",
    layout_name: str = "cramped_room",
    partner_type: str | None = None,
    partner_prob: float | None = None,
    num_iters: int | None = None,
    num_workers: int | None = None,
    out_dir: str | Path | None = None,
    dry_run: bool = False,
    layout_index: int | None = None,
    total_layouts: int | None = None,
    multi_layout_parent: str | Path | None = None,
    shutdown_at_end: bool = True,
    use_lstm: bool | None = None,
    train_batch_size: int | None = None,
    sgd_minibatch_size: int | None = None,
    frame_stack: int | None = None,
    profile: str = "auto",
    seed: int | None = None,
) -> Path:
    """Execute training run for a single layout."""
    partner_type, partner_prob = resolve_recipe_partner(recipe, partner_type, partner_prob)
    settings, manifest, budget = resolve_run_settings(
        recipe, layout_name, partner_type, partner_prob, profile=profile,
        num_iters=num_iters, num_workers=num_workers, seed=seed, use_lstm=use_lstm,
        frame_stack=frame_stack, train_batch_size=train_batch_size,
        sgd_minibatch_size=sgd_minibatch_size,
    )
    num_iters = settings["num_iters"]
    num_workers = settings["num_workers"]
    use_lstm = settings["use_lstm"]
    frame_stack = settings["frame_stack"]
    seed = settings["seed"]
    profile = settings["profile"]
    train_batch_size = settings["train_batch_size"]
    sgd_minibatch_size = settings["sgd_minibatch_size"]
    print("=" * 60)
    print(f"STARTING TRAINING PIPELINE: {recipe.upper()}")
    print(f"  Layout: {layout_name}")
    print(f"  Partner Type: {partner_type}")
    print(f"  Partner Prob: {partner_prob}")
    print(f"  Frame Stack: {frame_stack} ({'Vanilla k=1' if frame_stack == 1 else f'Stacked k={frame_stack}'})")
    print(f"  Iterations: {num_iters}")
    print(f"  Workers: {num_workers}")
    print(f"  Profile: {profile} | Target environment steps: {budget['environment_steps']:,}")
    if profile == "bundled_sp" and not budget["matches_bundled_budget"]:
        print("  Explicit iteration override: this run does not use the full bundled training budget.")
    if layout_index and total_layouts:
        print(f"  Multi-Layout Mode: Step {layout_index}/{total_layouts}")
    print("=" * 60)

    if out_dir:
        save_path = Path(out_dir)
    else:
        prefix = f"{recipe}"
        if frame_stack == 1 and recipe in ("ppo", "ppo_sp", "ppo_new"):
            prefix = "ppo_new_self_matched" if profile == "bundled_sp" else "ppo_new_self"
        elif frame_stack > 1 and recipe in ("ppo", "ppo_sp"):
            prefix = "ppo_fr_self"
        if layout_name in ("all_layouts_padded", "all_padded", "padded_all"):
            save_path = REPO_ROOT / "models" / f"{prefix}_padded_all"
        else:
            save_path = REPO_ROOT / "models" / f"{prefix}_{layout_name}"
    save_path.mkdir(parents=True, exist_ok=True)
    verify_run_directory(save_path, manifest)
    write_run_config(save_path, manifest, budget)
    status_dir = Path(multi_layout_parent) if multi_layout_parent else save_path

    is_multi = layout_index is not None and total_layouts is not None
    pipeline_file = status_dir / "layout_budgets.json"
    layout_budgets = json.loads(pipeline_file.read_text()) if is_multi and pipeline_file.exists() else dict.fromkeys(BENCHMARK_LAYOUTS, num_iters)
    overall_total_iters = sum(layout_budgets.values()) if is_multi else num_iters
    initial_eta = overall_total_iters * 2

    status_layout = "all_layouts" if is_multi else layout_name
    curr_overall = sum(layout_budgets[l] for l in BENCHMARK_LAYOUTS[:layout_index - 1]) if is_multi else 0

    update_status({
        "status": "initializing",
        "recipe": recipe,
        "layout": status_layout,
        "current_layout": layout_name,
        "current_iter": curr_overall,
        "total_iters": overall_total_iters,
        "reward_mean": 0.0,
        "percent": round((curr_overall / max(1, overall_total_iters)) * 100.0, 1),
        "eta_seconds": initial_eta,
    }, status_dir)

    if dry_run:
        print(f"[Dry Run] Verifying trainer initialization for {layout_name}...")
        trainer, meta = build_trainer(
            recipe=recipe,
            layout_name=layout_name,
            partner_type=partner_type,
            partner_prob=partner_prob,
            num_workers=0,
            out_dir=save_path,
            use_lstm=use_lstm,
            frame_stack=frame_stack,
            profile=profile,
            seed=seed,
            train_batch_size=train_batch_size,
            sgd_minibatch_size=sgd_minibatch_size,
            reward_shaping_horizon=manifest.get("reward_shaping_horizon", 5_000_000),
        )
        print(f"[Dry Run] Trainer for {layout_name} passed!")
        trainer.stop()
        if shutdown_at_end and ray.is_initialized():
            ray.shutdown()
        update_status({
            "status": "ready",
            "recipe": recipe,
            "layout": status_layout,
            "current_layout": layout_name,
            "current_iter": curr_overall,
            "total_iters": overall_total_iters,
            "reward_mean": 0.0,
            "percent": 0.0,
            "eta_seconds": 0,
        }, status_dir)
        return save_path

    reward_mean = 0.0
    meta_file = save_path / "metadata.json"
    if meta_file.is_file():
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                reward_mean = json.load(f).get("reward_mean", 0.0)
        except Exception:
            pass

    existing_ckpts = sorted(p for p in save_path.glob("checkpoint_*") if p.is_dir())
    completed = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    if completed.get("status") == "early_stopped":
        from training.plateau import controller_for
        retained = controller_for(save_path, layout_name, partner_type, partner_prob)
        if retained is None or not retained.should_stop:
            raise ValueError("Existing adaptive run stopped under a different protocol; choose a new output directory")
        retained.publish(True)
        if not is_multi:
            update_status({**completed, 'layout': layout_name, 'percent': 100.0, 'eta_seconds': 0}, status_dir)
        print(f"[Skip] {layout_name} already plateau-stopped; best validated checkpoint retained.", flush=True)
        return Path(completed["checkpoint_dir"])
    if existing_ckpts:
        latest_ckpt_dir = existing_ckpts[-1]
        ckpt_num = int(latest_ckpt_dir.name.split("_")[-1])
        if ckpt_num > num_iters:
            raise ValueError("Existing run exceeds the requested training budget. Choose a fresh --out-dir.")
        if ckpt_num == num_iters:
            completed = json.loads(meta_file.read_text()) if meta_file.exists() else {}
            if completed.get("environment_steps") != budget["environment_steps"]:
                raise ValueError("Final checkpoint has no matching completion record; refusing to label it complete.")
            print(f"[Skip] {layout_name} completed: {ckpt_num} iterations, {budget['environment_steps']:,} steps.")
            if not is_multi:
                update_status({**completed, 'status': 'completed', 'layout': layout_name,
                               'percent': 100.0, 'eta_seconds': 0}, status_dir)
            return save_path

    trainer, meta = build_trainer(
        recipe=recipe,
        layout_name=layout_name,
        partner_type=partner_type,
        partner_prob=partner_prob,
        num_workers=num_workers,
        out_dir=save_path,
        use_lstm=use_lstm,
        train_batch_size=train_batch_size,
        sgd_minibatch_size=sgd_minibatch_size,
        frame_stack=frame_stack,
        profile=profile,
        seed=seed,
        reward_shaping_horizon=manifest.get("reward_shaping_horizon", 5_000_000),
    )

    try:
        start_iter = 1
        if existing_ckpts:
            latest_ckpt_dir = existing_ckpts[-1]
            ckpt_num = int(latest_ckpt_dir.name.split("_")[-1])
            ckpt_file = latest_ckpt_dir / f"checkpoint-{ckpt_num}"
            if not ckpt_file.is_file():
                raise FileNotFoundError(ckpt_file)
            restore_training_checkpoint(trainer, latest_ckpt_dir)
            start_iter = ckpt_num + 1
            print(f"[Resume] Restored {layout_name} from {latest_ckpt_dir.name} (resuming at iteration {start_iter}/{num_iters})")

        # Restore annealing before collecting another rollout; environment state is
        # rebuilt by RLlib rather than saved with the policy checkpoint.
        sampled_steps = trainer._counters.get("num_env_steps_sampled", 0)
        TrainingCallbacks().on_train_result(trainer, {"timesteps_total": sampled_steps})

        start_time = time.time()
        iter_durations: list[float] = []

        from training.plateau import controller_for
        plateau = controller_for(save_path, layout_name, partner_type, partner_prob)
        stop_for_plateau = plateau.scan(start_iter - 1) if plateau else False
        iteration = start_iter - 1
        shaped_reward_mean = float(completed.get("shaped_reward_mean", 0.0))
        res = {"num_env_steps_sampled": int(trainer._counters.get("num_env_steps_sampled", 0))}

        for iteration in range(start_iter, num_iters + 1):
            if stop_for_plateau:
                iteration -= 1
                break
            iter_start = time.time()
            res = trainer.train()
            reward_mean = res["custom_metrics"]["sparse_reward_mean"]
            shaped_reward_mean = res["custom_metrics"]["shaped_reward_mean"]
            iter_time = time.time() - iter_start
            iter_durations.append(iter_time)

            window = iter_durations[-5:] if len(iter_durations) >= 5 else iter_durations
            avg_iter_time = sum(window) / len(window)

            if is_multi:
                parent_p = Path(multi_layout_parent) if multi_layout_parent else save_path.parent
                overall_current_iter, overall_total_iters, pct = compute_multi_layout_progress(
                    parent_dir=parent_p,
                    layouts=BENCHMARK_LAYOUTS,
                    num_iters=layout_budgets,
                    current_layout=layout_name,
                    current_iter=iteration,
                )
                overall_remaining_iters = overall_total_iters - overall_current_iter
                layout_remaining_iters = num_iters - iteration
                layout_eta_seconds = max(0, int(layout_remaining_iters * avg_iter_time))
                # With concurrent layouts, pipeline completes faster
                eta_seconds = max(0, int(overall_remaining_iters * avg_iter_time))

                print(
                    f"[{layout_name} {iteration:03d}/{num_iters:03d}] "
                    f"Overall: {overall_current_iter:03d}/{overall_total_iters:03d} ({pct}%) | "
                    f"Reward: {reward_mean:.2f} | Layout ETA: {layout_eta_seconds}s | Total ETA: {eta_seconds}s ({avg_iter_time:.1f}s/iter)",
                    flush=True,
                )

                update_status({
                    "status": "training",
                    "recipe": recipe,
                    "layout": "all_layouts",
                    "current_layout": layout_name,
                    "layout_index": layout_index,
                    "total_layouts": total_layouts,
                    "current_iter": overall_current_iter,
                    "total_iters": overall_total_iters,
                    "layout_iter": iteration,
                    "layout_total_iters": num_iters,
                    "reward_mean": round(float(reward_mean), 2),
                    "percent": pct,
                    "eta_seconds": eta_seconds,
                    "layout_eta_seconds": layout_eta_seconds,
                }, status_dir)
            else:
                remaining_iters = num_iters - iteration
                eta_seconds = max(0, int(remaining_iters * avg_iter_time))
                pct = round((iteration / num_iters) * 100.0, 1)

                print(f"[{iteration:03d}/{num_iters:03d}] {pct}% | Reward: {reward_mean:.2f} | ETA: {eta_seconds}s ({avg_iter_time:.1f}s/iter)")

                update_status({
                    "status": "training",
                    "recipe": recipe,
                    "layout": layout_name,
                    "current_iter": iteration,
                    "total_iters": num_iters,
                    "reward_mean": round(float(reward_mean), 2),
                    "percent": pct,
                    "eta_seconds": eta_seconds,
                }, status_dir)

            if iteration % 50 == 0 and iteration < num_iters:
                checkpoint_dir = save_training_checkpoint(trainer, save_path)
                print(f"Checkpoint saved to: {checkpoint_dir}")
                if plateau:
                    stop_for_plateau = plateau.scan(iteration)

        if int(res["num_env_steps_sampled"]) != iteration * train_batch_size:
            raise RuntimeError("Sampled environment steps differ from the requested training budget")

        # Save final checkpoint for this layout
        checkpoint_dir = save_path / f"checkpoint_{iteration:06d}"
        if not checkpoint_dir.is_dir():
            checkpoint_dir = save_training_checkpoint(trainer, save_path)
        if stop_for_plateau and start_iter - 1 == iteration:
            import csv
            for progress in (save_path / 'logs').rglob('progress.csv'):
                with progress.open() as stream:
                    for row in csv.DictReader(stream):
                        if row.get('training_iteration') == str(iteration):
                            reward_mean = float(row['custom_metrics/sparse_reward_mean'])
                            shaped_reward_mean = float(row['custom_metrics/shaped_reward_mean'])
        if plateau:
            plateau.scan(iteration)
            plateau.publish(True)
        run_status = "early_stopped" if iteration < num_iters else "completed"
        if run_status == "early_stopped":
            print(f"[Plateau] Stopped {layout_name} at {iteration}/{num_iters}; using best validated checkpoint.", flush=True)
        print(f"\nLayout {layout_name} training complete! Checkpoint saved to: {checkpoint_dir}")

        meta = {
            "status": run_status,
            "selection_scope": "adaptive_stopping_pilot" if plateau else "fixed_budget",
            "selection_file": str(save_path / 'selection.json') if plateau else None,
            "plateau_policy": plateau.policy if plateau else None,
            "recipe": recipe,
            "layout_name": layout_name,
            "partner_type": partner_type,
            "partner_prob": partner_prob,
            "use_lstm": use_lstm,
            "frame_stack": frame_stack,
            "current_iter": iteration,
            "total_iters": num_iters,
            "reward_mean": round(float(reward_mean), 2),
            "reward_metric": "sparse_reward_mean",
            "shaped_reward_mean": float(shaped_reward_mean),
            "environment_steps": int(res["num_env_steps_sampled"]),
            "training_budget": budget,
            "profile": profile,
            "checkpoint_dir": str(checkpoint_dir),
        }
        with open(save_path / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        if not is_multi:
            is_temp_run = "pytest-of-" in str(save_path) or str(save_path).startswith(
                ("/tmp/", "/var/folders/", "/private/var/folders/")
            )
            if not is_temp_run:
                update_status({
                    "status": run_status,
                    "recipe": recipe,
                    "layout": layout_name,
                    "current_iter": iteration,
                    "total_iters": num_iters,
                    "reward_mean": round(float(reward_mean), 2),
                    "percent": 100.0,
                    "eta_seconds": 0,
                    "checkpoint_dir": str(checkpoint_dir),
                }, status_dir)
            try:
                from gui.agent_database import AgentDatabase
                agent_1_type = "ppo"
                agent_2_type = partner_type or "greedy"
                agent_1_pct = 100 if partner_prob is None or partner_prob == 0 else int((1.0 - partner_prob) * 100)
                agent_2_pct = 0 if partner_prob is None or partner_prob == 0 else int(partner_prob * 100)
                AgentDatabase.add_agent(
                    name=save_path.name,
                    layout=layout_name,
                    checkpoint_path=save_path,
                    agent_1=agent_1_type,
                    agent_1_pct=agent_1_pct,
                    agent_2=agent_2_type,
                    agent_2_pct=agent_2_pct,
                    reward_mean=round(float(reward_mean), 2),
                )
            except Exception as e:
                print(f"[Training] Notice: could not auto-register agent in AgentDatabase: {e}")

        return Path(checkpoint_dir)
    finally:
        trainer.stop()
        if shutdown_at_end and ray.is_initialized():
            ray.shutdown()



def train_multi_layout(
    recipe: str = "ppo_sp", partner_type: str | None = None,
    partner_prob: float | None = None, num_iters: int | None = None,
    num_workers: int | None = None, out_dir: str | Path | None = None,
    dry_run: bool = False, max_concurrent: int = 1,
    use_lstm: bool | None = None, train_batch_size: int | None = None,
    sgd_minibatch_size: int | None = None, frame_stack: int | None = None,
    profile: str = "auto", seed: int | None = None,
) -> Path:
    """Train separate policies using each layout's own configuration and budget."""
    partner_type, partner_prob = resolve_recipe_partner(recipe, partner_type, partner_prob)
    runs = {
        layout: resolve_run_settings(
            recipe, layout, partner_type, partner_prob, profile=profile,
            num_iters=num_iters, num_workers=num_workers, seed=seed, use_lstm=use_lstm,
            frame_stack=frame_stack, train_batch_size=train_batch_size,
            sgd_minibatch_size=sgd_minibatch_size,
        ) for layout in BENCHMARK_LAYOUTS
    }
    first = runs[BENCHMARK_LAYOUTS[0]][0]
    if out_dir:
        save_path = Path(out_dir)
    elif first["profile"] == "bundled_sp":
        save_path = REPO_ROOT / "models/ppo_new_self_matched"
    elif recipe in ("ppo", "ppo_sp") and first["frame_stack"] > 1:
        save_path = REPO_ROOT / "models/ppo_fr_self"
    else:
        save_path = REPO_ROOT / "models" / f"{recipe}_all_layouts"
    # Validate every destination before touching status or starting any workers.
    for layout, (_, manifest, _) in runs.items():
        verify_run_directory(save_path / layout, manifest)
    budgets = {layout: settings["num_iters"] for layout, (settings, _, _) in runs.items()}
    total_iters = sum(budgets.values())
    save_path.mkdir(parents=True, exist_ok=True)
    (save_path / "layout_budgets.json").write_text(json.dumps(budgets, indent=2) + "\n")
    update_status({"status": "initializing", "recipe": recipe, "layout": "all_layouts",
                   "current_iter": 0, "total_iters": total_iters, "reward_mean": 0,
                   "percent": 0, "eta_seconds": total_iters * 2}, save_path)
    if dry_run:
        for index, (layout, (settings, _, _)) in enumerate(runs.items(), 1):
            train_single_layout(recipe=recipe, layout_name=layout, partner_type=partner_type,
                                partner_prob=partner_prob, out_dir=save_path / layout,
                                dry_run=True, layout_index=index, total_layouts=len(runs),
                                multi_layout_parent=save_path, **settings)
        return save_path

    python_bin = sys.executable
    pending = list(enumerate(BENCHMARK_LAYOUTS, 1))
    active = {}
    try:
        while pending or active:
            while pending and len(active) < max(1, max_concurrent):
                index, layout = pending.pop(0)
                settings = runs[layout][0]
                cmd = [python_bin, "-u", "-m", "training.train_agent",
                       "--recipe", recipe, "--partner-type", partner_type,
                       "--partner-prob", str(partner_prob), "--layout", layout,
                       "--out-dir", str(save_path / layout), "--layout-index", str(index),
                       "--total-layouts", str(len(runs)), "--multi-layout-parent", str(save_path)]
                for key in ("profile", "num_iters", "num_workers", "seed", "frame_stack",
                            "train_batch_size", "sgd_minibatch_size"):
                    flag = "--iters" if key == "num_iters" else "--" + key.replace("_", "-")
                    cmd.extend([flag, str(settings[key])])
                cmd.append("--use-lstm" if settings["use_lstm"] else "--no-lstm")
                active[layout] = subprocess.Popen(cmd, cwd=str(REPO_ROOT))
            for layout, process in list(active.items()):
                result = process.poll()
                if result is not None:
                    del active[layout]
                    if result:
                        raise RuntimeError(f"Training failed for {layout} with exit code {result}")
            if active:
                time.sleep(0.5)
    finally:
        for process in active.values():
            process.terminate()
        for process in active.values():
            process.wait()

    metadata = {layout: json.loads((save_path / layout / "metadata.json").read_text())
                for layout in runs}
    rewards = {layout: meta["reward_mean"] for layout, meta in metadata.items()}
    reward_mean = round(sum(rewards.values()) / len(rewards), 2)
    actual_iters = sum(m.get("current_iter", budgets[layout]) for layout, m in metadata.items())
    root_status = "early_stopped" if any(m.get("status") == "early_stopped" for m in metadata.values()) else "completed"
    root_meta = {"recipe": recipe, "layout_name": "all_layouts", "layouts": list(runs),
                 "partner_type": partner_type, "partner_prob": partner_prob,
                 "status": root_status, "selection_scope": "adaptive_stopping_pilot" if any(m.get('selection_scope') == 'adaptive_stopping_pilot' for m in metadata.values()) else "fixed_budget",
                 "profile": first["profile"], "current_iter": actual_iters,
                 "total_iters": total_iters, "layout_budgets": budgets,
                 "environment_steps": sum(m["environment_steps"] for m in metadata.values()),
                 "reward_metric": "sparse_reward_mean", "reward_mean": reward_mean,
                 "reward_means": rewards, "checkpoint_dir": str(save_path)}
    (save_path / "metadata.json").write_text(json.dumps(root_meta, indent=2) + "\n")
    update_status({"status": root_status, "recipe": recipe, "layout": "all_layouts",
                   "current_layout": "all_layouts", "current_iter": actual_iters,
                   "total_iters": total_iters, "reward_mean": reward_mean,
                   "reward_metric": "sparse_reward_mean", "percent": 100,
                   "eta_seconds": 0, "checkpoint_dir": str(save_path)}, save_path)
    from gui.agent_database import AgentDatabase
    AgentDatabase.add_agent(
        name="ppo[new]" if save_path.name == "ppo_new_self_matched" else save_path.name,
        layout="all_layouts", checkpoint_path=save_path, agent_1="ppo",
        agent_1_pct=round(100 * (1 - partner_prob)), agent_2=partner_type,
        agent_2_pct=round(100 * partner_prob), reward_mean=reward_mean,
    )
    return save_path


def train(
    recipe: str = "ppo_sp",
    layout_name: str = "cramped_room",
    partner_type: str | None = None,
    partner_prob: float | None = None,
    num_iters: int | None = None,
    num_workers: int | None = None,
    out_dir: str | Path | None = None,
    dry_run: bool = False,
    layout_index: int | None = None,
    total_layouts: int | None = None,
    multi_layout_parent: str | Path | None = None,
    shutdown_at_end: bool = True,
    max_concurrent: int = 1,
    use_lstm: bool | None = None,
    train_batch_size: int | None = None,
    sgd_minibatch_size: int | None = None,
    frame_stack: int | None = None,
    profile: str = "auto",
    seed: int | None = None,
) -> Path:
    """Execute training run supporting single-layout or all-maps training."""
    partner_type, partner_prob = resolve_recipe_partner(recipe, partner_type, partner_prob)
    if layout_name in ("all_layouts_padded", "all_padded", "padded_all"):
        return train_single_layout(
            recipe=recipe,
            layout_name="all_layouts_padded",
            partner_type=partner_type,
            partner_prob=partner_prob,
            num_iters=num_iters,
            num_workers=num_workers,
            out_dir=out_dir,
            dry_run=dry_run,
            shutdown_at_end=shutdown_at_end,
            use_lstm=use_lstm,
            train_batch_size=train_batch_size,
            sgd_minibatch_size=sgd_minibatch_size,
            frame_stack=frame_stack,
            profile=profile,
            seed=seed,
        )
    if layout_name in ("all", "all_layouts", "all_maps"):
        return train_multi_layout(
            recipe=recipe,
            partner_type=partner_type,
            partner_prob=partner_prob,
            num_iters=num_iters,
            num_workers=num_workers,
            out_dir=out_dir,
            dry_run=dry_run,
            max_concurrent=max_concurrent,
            use_lstm=use_lstm,
            train_batch_size=train_batch_size,
            sgd_minibatch_size=sgd_minibatch_size,
            frame_stack=frame_stack,
            profile=profile,
            seed=seed,
        )
    return train_single_layout(
        recipe=recipe,
        layout_name=layout_name,
        partner_type=partner_type,
        partner_prob=partner_prob,
        num_iters=num_iters,
        num_workers=num_workers,
        out_dir=out_dir,
        dry_run=dry_run,
        layout_index=layout_index,
        total_layouts=total_layouts,
        multi_layout_parent=multi_layout_parent,
        shutdown_at_end=shutdown_at_end,
        use_lstm=use_lstm,
        train_batch_size=train_batch_size,
        sgd_minibatch_size=sgd_minibatch_size,
        frame_stack=frame_stack,
        profile=profile,
        seed=seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO Overcooked agents with partner recipes.")
    parser.add_argument(
        "--recipe",
        type=str,
        choices=["ppo", "ppo_sp", "ppo_new", "ppo_bc", "greedy", "ppo_greedy", "ppo_50_50", "custom"],
        default="ppo_sp",
        help="ppo_new replicates bundled self-play PPO; other recipes support custom experiments.",
    )
    parser.add_argument(
        "--partner-type",
        type=str,
        default=None,
        choices=["greedy", "bc", "ppo", "random"],
        help="Partner type for rollouts.",
    )
    parser.add_argument(
        "--partner-prob",
        type=float,
        default=None,
        help="Probability of sampling partner agent (e.g. 0.5 for 50/50).",
    )
    parser.add_argument(
        "--layout",
        type=str,
        default="cramped_room",
        help="Layout name (default: cramped_room, or 'all_layouts' for all benchmark maps)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=None,
        help="Iterations (default: bundled layout budget, or 650 for custom training)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Rollout workers (default: 30 bundled, 4 custom; bundled batches stay fixed)",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=1,
        help="Maximum concurrent layouts to train in parallel (default: 1)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for saved model checkpoints.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Initialize and verify trainer without running full training iterations.",
    )
    parser.add_argument(
        "--layout-index",
        type=int,
        default=None,
        help="Layout index when running in multi-layout mode.",
    )
    parser.add_argument(
        "--total-layouts",
        type=int,
        default=None,
        help="Total number of layouts in multi-layout mode.",
    )
    parser.add_argument(
        "--multi-layout-parent",
        type=str,
        default=None,
        help="Parent directory for multi-layout run.",
    )
    parser.add_argument(
        "--use-lstm",
        dest="use_lstm",
        action="store_true",
        default=None,
        help="Enable experimental recurrence (custom profile only).",
    )
    parser.add_argument(
        "--no-lstm",
        dest="use_lstm",
        action="store_false",
        help="Disable LSTM recurrence (use feedforward network).",
    )
    parser.add_argument(
        "--train-batch-size",
        type=int,
        default=None,
        help="Training batch (default: 12000 bundled; worker-aligned batch for custom).",
    )
    parser.add_argument(
        "--sgd-minibatch-size",
        type=int,
        default=None,
        help="SGD minibatch (default: 2000 bundled, 4000 custom).",
    )
    parser.add_argument(
        "--frame-stack",
        type=int,
        default=None,
        help="Observation history (default: 1 bundled, 4 custom; self-play k=1 selects bundled_sp).",
    )
    parser.add_argument(
        "--vanilla",
        action="store_true",
        help="Replicate bundled self-play PPO: k=1, feedforward network, per-layout parameters and budget.",
    )
    parser.add_argument(
        "--all-padded",
        action="store_true",
        help="Train a single universal network across all 5 benchmark layouts padded to 9x5 (sampling random layout on reset).",
    )
    parser.add_argument("--profile", choices=["auto", "bundled_sp", "custom"], default="auto",
                        help="bundled_sp reads each bundled SP config; auto selects it for single-frame self-play.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Training seed (default: bundled per-layout seed, or 0 custom).")
    parser.add_argument("--fixed-budget", action="store_true",
                        help="Disable adaptive plateau selection/stopping for a new exact-budget replication.")
    args = parser.parse_args()
    if args.fixed_budget:
        os.environ['OVERCOOKED_FIXED_BUDGET'] = '1'

    frame_stack = 1 if args.vanilla else args.frame_stack
    layout_name = "all_layouts_padded" if args.all_padded else args.layout

    train(
        recipe=args.recipe,
        layout_name=layout_name,
        partner_type=args.partner_type,
        partner_prob=args.partner_prob,
        num_iters=args.iters,
        num_workers=args.num_workers,
        out_dir=args.out_dir,
        dry_run=args.dry_run,
        layout_index=args.layout_index,
        total_layouts=args.total_layouts,
        multi_layout_parent=args.multi_layout_parent,
        max_concurrent=args.max_concurrent,
        use_lstm=args.use_lstm,
        train_batch_size=args.train_batch_size,
        sgd_minibatch_size=args.sgd_minibatch_size,
        frame_stack=frame_stack,
        profile=args.profile,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

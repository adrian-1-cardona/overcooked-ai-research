"""Frozen kitchen-specific BC policies for single-kitchen and universal PPO runs."""
from human_aware_rl.imitation.behavior_cloning_tf2 import BehaviorCloningPolicy
from human_aware_rl.rllib.rllib import TrainingCallbacks


class UCBCTrainingCallbacks(TrainingCallbacks):
    """Keep the shared reward/shaping logic and expose kitchen/partner coverage."""

    def on_episode_end(self, worker, base_env, policies, episode, **kwargs):
        super().on_episode_end(worker, base_env, policies, episode, **kwargs)
        env = base_env.get_sub_environments()[0]
        layout = env._current_bc_layout()
        with_bc = any(agent.startswith("bc_") for agent in env.curr_agents)
        partner = "bc" if with_bc else "self_play"
        score = episode.custom_metrics["sparse_reward"]
        episode.custom_metrics[f"sparse_reward_{layout}"] = score
        episode.custom_metrics[f"sparse_reward_{layout}_{partner}"] = score
        episode.custom_metrics["bc_episode_fraction"] = float(with_bc)
        if with_bc:
            episode.custom_metrics["bc_seat_0_fraction"] = float(env.curr_agents[0].startswith("bc_"))
        for name in env.bc_layout_names:
            episode.custom_metrics[f"kitchen_fraction_{name}"] = float(name == layout)


def bc_policy_specs(layouts, observation_space, action_space, *, multi_layout=False):
    """Resolve every BC asset before creating workers; never silently omit one.

    BehaviorCloningPolicy's loader supports the bundled SavedModel format and
    loads it in the worker's TensorFlow session. No driver-only loader patch is
    needed, so spawned workers construct the same frozen policies as the driver.
    """
    from experiments.run_pretrained_policy_comparison import bundled_checkpoint

    policies = {}
    for layout in layouts:
        root = bundled_checkpoint(layout, "BC") / "bc_params"
        candidates = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
        if len(candidates) != 1:
            raise ValueError(f"Expected exactly one BC model for {layout} under {root}; found {len(candidates)}")
        model_dir = candidates[0]
        if not (model_dir / "metadata.pickle").is_file() or not any(
            (model_dir / filename).is_file() for filename in ("model.keras", "saved_model.pb")
        ):
            raise FileNotFoundError(f"Incomplete BC model for {layout}: {model_dir}")
        key = f"bc_{layout}" if multi_layout else "bc"
        policies[key] = (
            BehaviorCloningPolicy, observation_space, action_space,
            {"model_dir": str(model_dir.resolve()), "stochastic": True},
        )
    return policies

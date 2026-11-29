"""Strict policy loading and episode seeding shared by benchmark runners."""
import random
from pathlib import Path

import numpy as np


def load_evaluation_agents(create_agent, names, mdp, layout):
    agents = []
    for seat, name in enumerate(names):
        # Resolve model aliases to paths so a missing model cannot silently
        # become a bundled PPO through the interactive factory's convenience aliases.
        aliases = {"ppofrself": "ppo_fr_self", "ppo[fr,self]": "ppo_fr_self",
                   "ppofrbc": "ppo_fr_bc", "ppo[fr,bc]": "ppo_fr_bc",
                   "ppo[new]": "ppo_new_self_matched",
                   "pponewselfmatched": "ppo_new_self_matched",
                   "ppopaddedall": "ppo_padded_all", "uc": "ppo_padded_all"}
        key = name.lower().replace("_", "").replace(" ", "")
        resolved = name
        if key in aliases:
            target = Path(__file__).resolve().parents[1] / "models" / aliases[key]
            resolved = f"custom:{target}"
        elif name.lower() == "ppo_new_self":
            resolved = f"custom:{Path(__file__).resolve().parents[1] / 'models/ppo_new_self'}"
        agent, warning = create_agent(resolved, agent_index=seat, mdp=mdp, layout_name=layout)
        if warning:
            raise RuntimeError(f"Cannot evaluate {name!r} on {layout}: {warning}")
        agent.reset()
        agent.set_agent_index(seat)
        agent.set_mdp(mdp)
        agents.append(agent)
    return agents


def seed_episode(seed):
    # Loaders/initializers may consume or reset either generator. Call after
    # constructing and resetting every policy, immediately before the rollout.
    random.seed(seed)
    np.random.seed(seed)

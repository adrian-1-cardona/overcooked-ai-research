"""Read-only display names and availability for training outputs."""
import json
import re
from pathlib import Path

CANONICAL_AGENT_NAMES: dict[str, str] = {
    "ppo": "ppo[self]",
    "ppo_sp": "ppo[self]",
    "ppo_bc": "ppo[bc]",
    "bc": "bc",
    "greedy": "greedy",
    "random": "random",
    "stay": "stay",
    "human": "human",
    "ppo_padded_all": "UC",
    "ppo_padded": "UC",
    "padded_all": "UC",
    "uc": "UC",
    "universal chef": "UC",
    "ppo_padded_all_matched": "UC (matched)",
    "ppo_new_self_matched": "ppo[new]",
    "ppo[new]": "ppo[new]",
    "ppo_new_self": "ppo[new] (legacy)",
    "ppo_new": "ppo[new] (legacy)",
    "ppo_new_sp": "ppo[new] (legacy)",
    "ppo_fr_self": "ppo[fr,self]",
    "fr_self": "ppo[fr,self]",
    "ppo_fr_self_matched": "ppo[fr,self] (matched)",
    "ppo_fr_bc": "ppo[fr,bc]",
    "fr_bc": "ppo[fr,bc]",
    "ppo_fr_bc_matched": "ppo[fr,bc] (matched)",
    "ppo_greedy": "ppo[greedy]",
    "ppo greedy": "ppo[greedy]",
    "ppo_v_greedy": "ppo[self,greedy]",
    "ppo v greedy": "ppo[self,greedy]",
    "ppo_50_50": "ppo[self,greedy]",
    "frgreedy": "ppo[fr,greedy]",
    "fr_greedy": "ppo[fr,greedy]",
    "frppovgreedy": "ppo[fr,self,greedy]",
    "fr_ppo_v_greedy": "ppo[fr,self,greedy]",
    "frsp": "ppo[fr,self,greedy]",
    "fr_sp": "ppo[fr,self,greedy]",
}

LAYOUT_DISPLAY_NAMES: dict[str, str] = {
    "cramped_room": "Cramped Room",
    "asymmetric_advantages": "Asymmetric Advantages",
    "coordination_ring": "Coordination Ring",
    "forced_coordination": "Forced Coordination",
    "counter_circuit_o_1order": "Counter Circuit",
    "all_layouts": "All Maps",
    "all_layouts_padded": "All Maps (Padded)",
}


def layout_display_name(layout: str) -> str:
    """Return the user-facing layout name shared across GUI and Streamlit."""
    return LAYOUT_DISPLAY_NAMES.get(str(layout), str(layout))


def seed_display_name(path):
    """Keep display seed numbers identical to the saved training seed."""
    name = Path(path).name
    families = {
        "ppo_fr_self_ms": "ppo[fr, new, s{}]",
        "ppo_k1_matched": "ppo[new, s{}] (matched frames)",
        "ppo_fr_k4_matched": "ppo[fr, new, s{}] (matched frames)",
        "ppo_repeat4_matched": "ppo[repeat4, s{}] (control)",
        "uc_fr_self": "UC[fr, self, s{}]",
        "uc_fr_bc": "UC[fr, bc, s{}]",
    }
    for prefix, label in families.items():
        match = re.fullmatch(re.escape(prefix) + r"_seed(\d+)", name)
        if match:
            return label.format(int(match[1]))
    match = re.fullmatch(r"ppo_padding_(native|padded)_seed(\d+)", name)
    if match:
        return f"ppo[fr, new, s{int(match[2])}] ({match[1]})"
    match = re.fullmatch(r"ppo_transfer_holdout_(.+)_seed(\d+)", name)
    if match:
        return f"UC[fr, s{int(match[2])}] (hold out {match[1]})"
    return None


def agent_display_name(raw_name_or_path: str | Path) -> str:
    """Return the canonical display name shared across GUI and Streamlit."""
    raw = str(raw_name_or_path).strip()
    if not raw:
        return raw
    target = raw.removeprefix("custom:")
    leaf = Path(target).name if ("/" in target or "\\" in target or isinstance(raw_name_or_path, Path)) else target

    seeded = seed_display_name(leaf)
    if seeded:
        return seeded

    lowered = leaf.lower()
    if lowered in CANONICAL_AGENT_NAMES:
        return CANONICAL_AGENT_NAMES[lowered]

    sp_match = re.fullmatch(r"ppo_sp_(.+)", lowered)
    if sp_match:
        return f"ppo[self] ({sp_match[1]})"

    if leaf == "UC" or leaf.startswith(("ppo[", "UC[")):
        return leaf

    if "fr" in lowered or "stack" in lowered:
        clean_name = leaf.replace("_", " ").lower()
        return f"ppo[fr,{clean_name}]"
    return f"ppo[{leaf}]"


def training_block_reason(path):
    """Do not offer a run whose checkpoints may still be written."""
    path = Path(path)
    files = [(path / "training_status.json", None)]
    if not files[0][0].is_file():
        files.extend((child, None) for child in path.glob("*/training_status.json"))
    match = re.fullmatch(r"(.+)_seed(\d+)", path.name)
    if match:
        files.append((path.parent / f"{match[1]}_multiseed_manifest.json", match[2]))
    for file, seed in files:
        if not file.is_file():
            continue
        try:
            data = json.loads(file.read_text())
            status = data.get("status", {})
            status = status.get(seed) if seed is not None else status
        except (OSError, ValueError, AttributeError):
            return "updating"
        if status in ("training", "running", "pending", "paused", "queued", "initializing", "interrupted"):
            return "training" if status == "running" else status
    return None

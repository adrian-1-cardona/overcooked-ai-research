"""Read-only display names and availability for training outputs."""
import json
import re
from pathlib import Path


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

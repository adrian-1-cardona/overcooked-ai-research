"""Read-only display names and availability for training outputs."""
import json
import re
from pathlib import Path


def seed_display_name(path):
    """Keep display seed numbers identical to the saved training seed."""
    name = Path(path).name
    families = {
        "ppo_fr_self_ms": "ppo[fr, new, s{}]",
        "uc_fr_self": "UC[fr, self, s{}]",
        "uc_fr_bc": "UC[fr, bc, s{}]",
    }
    for prefix, label in families.items():
        match = re.fullmatch(re.escape(prefix) + r"_seed(\d+)", name)
        if match:
            return label.format(int(match[1]))
    return None


def training_block_reason(path):
    """Do not offer a run whose checkpoints may still be written."""
    path = Path(path)
    files = [(path / "training_status.json", None)]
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
        if status in ("training", "running", "pending", "paused", "queued"):
            return "training" if status == "running" else status
    return None

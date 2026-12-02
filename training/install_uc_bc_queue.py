"""Install the one-off UC+BC dependency queue as a per-user launchd job."""
from __future__ import annotations

import os
from pathlib import Path
import plistlib
import subprocess

from training.queue_uc_bc import ROOT, DEFAULT_PLAN, configure, read_json, verify_sources

LABEL = "org.overcooked.uc-fr-bc-step2"


def agent_spec(root, plan_path):
    directory = plan_path.parent
    return {
        "Label": LABEL,
        "ProgramArguments": ["/usr/bin/caffeinate", "-i", str(root / "overcooked-agent-eval/.venv/bin/python"), "-u", "-m",
                             "training.queue_uc_bc", "--plan", str(plan_path)],
        "WorkingDirectory": str(root), "RunAtLoad": True, "KeepAlive": False,
        "StandardOutPath": str(directory / "queue.log"),
        "StandardErrorPath": str(directory / "queue.err.log"),
        "EnvironmentVariables": {
            "PATH": f"{root / 'overcooked-agent-eval/.venv/bin'}:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
            "TF_NUM_INTRAOP_THREADS": "1", "TF_NUM_INTEROP_THREADS": "1",
            "TF_USE_LEGACY_KERAS": "1", "TF_CPP_MIN_LOG_LEVEL": "3",
            "GRPC_ENABLE_FORK_SUPPORT": "0", "SDL_VIDEODRIVER": "dummy", "MPLBACKEND": "Agg",
        },
    }


def main():
    plan = read_json(DEFAULT_PLAN) if DEFAULT_PLAN.exists() else configure(ROOT, DEFAULT_PLAN)
    verify_sources(ROOT, plan)
    spec = agent_spec(ROOT, DEFAULT_PLAN)
    path = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"
    if path.exists() and plistlib.loads(path.read_bytes()) != spec:
        raise ValueError(f"A different queue configuration already exists at {path}")
    domain = f"gui/{os.getuid()}"
    active = subprocess.run(["/bin/launchctl", "print", f"{domain}/{LABEL}"], capture_output=True)
    if active.returncode == 0:
        print(f"Queue is already registered: {domain}/{LABEL}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_bytes(plistlib.dumps(spec))
    temporary.chmod(0o644)
    temporary.replace(path)
    subprocess.run(["/bin/launchctl", "bootstrap", domain, str(path)], check=True)
    print(f"Installed {domain}/{LABEL}; status: {DEFAULT_PLAN.parent / 'status.json'}")


if __name__ == "__main__":
    main()

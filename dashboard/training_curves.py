"""Read-only training traces. A seed, kitchen or resume is never joined to another."""
from __future__ import annotations
import csv
import math
from dataclasses import dataclass
from pathlib import Path
import re
from gui.model_catalog import seed_display_name

@dataclass
class Curve:
    label: str
    source: Path
    segments: list[list[tuple[float, float]]]
    x_label: str


def split_points(points):
    segments = []
    for x, y in points:
        if not segments or (segments[-1] and x <= segments[-1][-1][0]):
            segments.append([])
        segments[-1].append((x, y))
    return segments


def read_progress(path, label, *, steps=True):
    points = []
    with Path(path).open(newline='') as stream:
        for row in csv.DictReader(stream):
            try:
                reward = row.get('custom_metrics/sparse_reward_mean')
                x = row.get('num_env_steps_sampled') or row.get('timesteps_total') if steps else row.get('training_iteration')
                if reward is not None and x:
                    pair=(float(x),float(reward))
                    if all(math.isfinite(v) for v in pair):points.append(pair)
            except (ValueError, TypeError):
                continue  # Ignore a partially flushed CSV row, never invent a reward.
    return Curve(label, Path(path), split_points(points), 'Environment steps' if steps else 'Iteration')


def discover_progress(root, layout, *, steps=True):
    curves = []
    for run in sorted((Path(root) / 'models').iterdir()):
        if not run.is_dir() or run.name.startswith(('.', '_')):
            continue
        path = run / ('logs' if layout == 'all_layouts_padded' else layout + '/logs') / 'progress.csv'
        if not path.is_file():
            continue
        label = seed_display_name(run) or {'ppo_new_self_matched': 'ppo[new] (matched reference)',
                                           'ppo_new_self': 'ppo[new] (legacy)'}.get(run.name, run.name)
        curves.append(read_progress(path, label, steps=steps))
    return curves


def read_log(path, layout):
    """Legacy log fallback: retain seed identity and break at every counter reset."""
    groups = {}
    seed = 'unknown seed'
    pattern = re.compile(r'\[([a-z0-9_]+)\s+(\d+)/\d+\].*?Reward:\s*(-?[0-9.]+)')
    padded = re.compile(r'^\[(\d+)/\d+\].*?Reward:\s*(-?[0-9.]+)')
    for line in Path(path).read_text(errors='replace').splitlines():
        start = re.search(r'(?:Starting seed=|Starting/resuming seed\s+)(\d+)', line)
        if start:
            seed = 's' + start[1]
        match = pattern.search(line)
        if match and match[1] == layout:
            groups.setdefault(seed, []).append((float(match[2]), float(match[3])))
        elif layout == 'all_layouts_padded' and (match := padded.search(line.strip())):
            groups.setdefault(seed, []).append((float(match[1]), float(match[2])))
    return [Curve(f'{Path(path).stem} / {seed}', Path(path), split_points(points), 'Iteration')
            for seed, points in groups.items()]

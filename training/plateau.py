"""Validation-based stopping for ordinary self-play trainers, including resumed pilots."""
import json
import math
import os
import random
from pathlib import Path

from evaluation.checkpoint_selection import SelectionTracker, checkpoint_source, evaluate_checkpoint, game_seeds
from training.research_protocol import ROOT, digest, write_json

POLICY = ROOT / 'configs/training_plateau.json'


class PlateauController:
    def __init__(self, directory, layouts, *, policy=None):
        self.directory = Path(directory)
        self.policy = dict(policy if policy is not None else json.loads(POLICY.read_text()))
        for key in ('interval', 'min_iterations', 'patience', 'episodes', 'horizon'):
            if type(self.policy[key]) is not int or self.policy[key] < 1:
                raise ValueError(f'Invalid plateau {key}')
        if self.policy['interval'] != 50 or not math.isfinite(self.policy['min_delta']) or self.policy['min_delta'] < 0:
            raise ValueError('Plateau checks require the 50-update save interval and finite nonnegative delta')
        self.layouts = list(layouts)
        self.identity = {'policy': self.policy, 'validation_layouts': self.layouts}
        self.path = self.directory / 'plateau_state.json'
        previous = json.loads(self.path.read_text()) if self.path.exists() else None
        if previous and previous['identity'] != self.identity:
            raise ValueError('Plateau protocol changed; preserve the existing study and choose a new run directory')
        self.tracker = SelectionTracker(self.policy, previous['tracker'] if previous else None)
        self.history = previous['history'] if previous else []
        if previous and self.tracker.state['best']:
            best = self.tracker.state['best']['checkpoint']
            if checkpoint_source(best['path']) != best:
                raise ValueError('Previously selected checkpoint changed')

    @property
    def should_stop(self):
        state = self.tracker.state
        return (self.policy['early_stopping'] and state['last_iteration'] >= self.policy['min_iterations']
                and state['stale_checks'] >= self.policy['patience'])

    def scan(self, through):
        """Evaluate every retained checkpoint up to the restored training iteration.

        During retrospective adoption, finish the entire history before deciding to
        stop: a historical plateau may have been followed by real improvement.
        """
        if self.tracker.state['last_iteration'] > through:
            raise ValueError('Validation history is ahead of the restored checkpoint; refusing a stale resume')
        import numpy as np
        for directory in sorted(self.directory.glob('checkpoint_*')):
            if not directory.is_dir() or not directory.name.split('_')[-1].isdigit():
                continue
            iteration = int(directory.name.split('_')[-1])
            if not self.tracker.state['last_iteration'] < iteration <= through:
                continue
            source = checkpoint_source(directory / f'checkpoint-{iteration}')
            python_rng, numpy_rng = random.getstate(), np.random.get_state()
            try:
                scores = evaluate_checkpoint(source['path'], self.layouts,
                    game_seeds(self.policy['validation_seed'], self.policy['episodes']), self.policy['horizon'])
            finally:
                random.setstate(python_rng); np.random.set_state(numpy_rng)
            self.tracker.observe(iteration, scores['macro'], source)
            self.history.append({'iteration': iteration, 'checkpoint': source, 'validation': scores})
            write_json(self.path, {'identity': self.identity, 'tracker': self.tracker.state, 'history': self.history})
            self.publish(False)
            print(f"[Plateau] {self.directory.name} checkpoint {iteration}: validation={scores['macro']:.2f}; "
                  f"best={self.tracker.state['best']['score']:.2f}; stale={self.tracker.state['stale_checks']}/{self.policy['patience']}", flush=True)
        return self.should_stop

    def publish(self, frozen):
        best = self.tracker.state['best']
        if best is None:
            return
        # Recheck preserved weights before exposing them to the GUI/evaluation.
        if checkpoint_source(best['checkpoint']['path']) != best['checkpoint']:
            raise ValueError('Best checkpoint changed')
        write_json(self.directory / 'selection.json', {
            'frozen': frozen, 'scope': 'adaptive_stopping_pilot',
            'protocol_sha256': digest(self.identity), 'protocol': self.policy,
            'selected': {'checkpoint': best['checkpoint'], 'iteration': best['iteration'],
                         'validation': {'macro': best['score']}},
            'validation_layouts': self.layouts, 'test_layouts': self.layouts,
            'validation_seeds': game_seeds(self.policy['validation_seed'], self.policy['episodes']),
            'horizon': self.policy['horizon'], 'plateau_detected': self.should_stop,
            'rule': 'highest validation mean, earliest tie; repeated sub-threshold gains exhaust patience; no test-based tuning'})


def controller_for(directory, layout, partner_type, partner_prob):
    # Self-play validation would be the wrong objective for a BC/greedy recipe.
    if os.environ.get('OVERCOOKED_FIXED_BUDGET') == '1' or partner_type != 'ppo' or partner_prob != 0:
        return None
    policy = json.loads(POLICY.read_text())
    if not policy['enabled']:
        return None
    from training.research_protocol import LAYOUTS
    layouts = LAYOUTS if layout in ('all_layouts_padded', 'all_padded', 'padded_all') else [layout]
    return PlateauController(directory, layouts, policy=policy)

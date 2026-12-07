"""Validation-based stopping for ordinary self-play trainers, including resumed pilots."""
import json
import math
import os
import random
from pathlib import Path

from evaluation.checkpoint_selection import SelectionTracker, checkpoint_source, evaluate_checkpoint, game_seeds
from training.research_protocol import ROOT, digest, write_json
from training.statistical_stopping import METHOD, validate_statistics, confirmation_seeds, paired_evidence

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
        self.statistical = self.policy.get('method') == METHOD
        if self.policy.get('method') not in (None, METHOD):
            raise ValueError('Unknown plateau method')
        if self.statistical:
            validate_statistics(self.policy)
        self.layouts = list(layouts)
        self.identity = {'policy': self.policy, 'validation_layouts': self.layouts}
        self.path = self.directory / 'plateau_state.json'
        previous = json.loads(self.path.read_text()) if self.path.exists() else None
        self.migration_cache = {}
        if previous and previous['identity'] != self.identity:
            selection_path = self.directory / 'selection.json'
            selection = json.loads(selection_path.read_text()) if selection_path.exists() else {}
            old_policy = previous['identity']['policy']
            same_games = all(old_policy[k] == self.policy[k] for k in ('episodes', 'horizon', 'validation_seed'))
            if not (self.statistical and old_policy.get('method') is None and same_games
                    and previous['identity']['validation_layouts'] == self.layouts and not selection.get('frozen')):
                raise ValueError('Plateau protocol changed; preserve the existing study and choose a new run directory')
            archive = self.directory / 'plateau_legacy_archive.json'
            if archive.exists() and json.loads(archive.read_text()) != previous:
                raise ValueError('Legacy stopping archive already differs')
            if not archive.exists():
                write_json(archive, previous)
            if selection and not (self.directory / 'selection_legacy_archive.json').exists():
                write_json(self.directory / 'selection_legacy_archive.json', selection)
            self.migration_cache = {item['iteration']: item for item in previous['history']}
            previous = None
        self.tracker = SelectionTracker(self.policy, previous['tracker'] if previous else None)
        self.history = previous['history'] if previous else []
        self.confirmations = previous.get('confirmations', []) if previous else []
        self.confirmed_streak = previous.get('confirmed_streak', 0) if previous else 0
        if previous and self.tracker.state['best']:
            best = self.tracker.state['best']['checkpoint']
            if checkpoint_source(best['path']) != best:
                raise ValueError('Previously selected checkpoint changed')

    @property
    def should_stop(self):
        state = self.tracker.state
        return (self.policy['early_stopping'] and state['last_iteration'] >= self.policy['min_iterations']
                and state['stale_checks'] >= self.policy['patience']
                and (not self.statistical or self.confirmed_streak >= self.policy['confirmations_required']))

    def evaluate(self, source, seeds):
        import numpy as np
        if checkpoint_source(source['path']) != source:
            raise ValueError('Checkpoint weights changed before confirmation')
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        try:
            return evaluate_checkpoint(source['path'], self.layouts, seeds, self.policy['horizon'])
        finally:
            random.setstate(python_rng); np.random.set_state(numpy_rng)

    def confirm(self, iteration, reference, candidate):
        state = self.tracker.state
        eligible = (reference is not None and iteration >= self.policy['min_iterations']
                    and state['stale_checks'] >= self.policy['patience']
                    and reference['score'] >= self.policy['minimum_reference_return'])
        if not eligible:
            self.confirmed_streak = 0
            return
        # Choose the incumbent from selection history BEFORE drawing confirmation games.
        look = len(self.confirmations) + 1
        seeds = confirmation_seeds(self.policy, look)
        if set(seeds) & set(game_seeds(self.policy['validation_seed'], self.policy['episodes'])):
            raise ValueError('Selection and confirmation seeds overlap')
        baseline = self.evaluate(reference['checkpoint'], seeds)
        current = self.evaluate(candidate, seeds)
        evidence = paired_evidence(baseline, current, self.policy, look)
        self.confirmed_streak = self.confirmed_streak + 1 if evidence['supports_plateau'] else 0
        self.confirmations.append({'iteration': iteration, 'reference': reference['checkpoint'],
            'candidate': candidate, 'reference_scores': baseline, 'candidate_scores': current,
            'evidence': evidence, 'confirmed_streak': self.confirmed_streak})
        print(f"[Statistical stopping] {self.directory.name} look {look}: "
              f"supports_plateau={evidence['supports_plateau']}; streak={self.confirmed_streak}/{self.policy['confirmations_required']}", flush=True)

    def scan(self, through):
        """Evaluate every retained checkpoint up to the restored training iteration.

        During retrospective adoption, finish the entire history before deciding to
        stop: a historical plateau may have been followed by real improvement.
        """
        if self.tracker.state['last_iteration'] > through:
            raise ValueError('Validation history is ahead of the restored checkpoint; refusing a stale resume')
        for directory in sorted(self.directory.glob('checkpoint_*')):
            if not directory.is_dir() or not directory.name.split('_')[-1].isdigit():
                continue
            iteration = int(directory.name.split('_')[-1])
            if not self.tracker.state['last_iteration'] < iteration <= through:
                continue
            source = checkpoint_source(directory / f'checkpoint-{iteration}')
            cached = self.migration_cache.get(iteration)
            if cached and cached['checkpoint'] != source:
                raise ValueError('Legacy checkpoint changed during migration')
            scores = cached['validation'] if cached else self.evaluate(source,
                game_seeds(self.policy['validation_seed'], self.policy['episodes']))
            reference = self.tracker.state['best']
            self.tracker.observe(iteration, scores['macro'], source)
            if self.statistical:
                self.confirm(iteration, reference, source)
            self.history.append({'iteration': iteration, 'checkpoint': source, 'validation': scores})
            write_json(self.path, {'identity': self.identity, 'tracker': self.tracker.state, 'history': self.history,
                'confirmations': self.confirmations, 'confirmed_streak': self.confirmed_streak})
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
            'stopping_seeds': [seed for item in self.confirmations for seed in item['reference_scores']['game_seeds']],
            'horizon': self.policy['horizon'], 'plateau_detected': self.should_stop,
            'statistical_confirmations': self.confirmations,
            'rule': ('highest selection-validation mean, earliest tie; stale progress plus repeated fresh paired statistical confirmation'
                     if self.statistical else 'legacy mean-patience stopping; highest validation mean, earliest tie')})


def controller_for(directory, layout, partner_type, partner_prob):
    # Self-play validation would be the wrong objective for a BC/greedy recipe.
    if os.environ.get('OVERCOOKED_FIXED_BUDGET') == '1' or partner_type != 'ppo' or partner_prob != 0:
        return None
    policy = json.loads(POLICY.read_text())
    if not policy['enabled']:
        return None
    state_path = Path(directory) / 'plateau_state.json'
    metadata_path = Path(directory) / 'metadata.json'
    if state_path.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata.get('status') == 'early_stopped':
            # A new global default must not reopen or relabel an already stopped pilot.
            policy = json.loads(state_path.read_text())['identity']['policy']
    from training.research_protocol import LAYOUTS
    layouts = LAYOUTS if layout in ('all_layouts_padded', 'all_padded', 'padded_all') else [layout]
    return PlateauController(directory, layouts, policy=policy)

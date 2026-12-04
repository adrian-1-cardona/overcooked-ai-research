"""Explicit, inert experiment plans. Creating or validating a plan starts no jobs."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAYOUTS = ['cramped_room', 'asymmetric_advantages', 'coordination_ring', 'forced_coordination', 'counter_circuit_o_1order']


LEARNING = {'lr':0.000163,'gamma':0.964,'lambda':0.6,'clip_param':0.132,
            'vf_loss_coeff':0.01,'kl_coeff':0.2,'grad_clip':0.25,
            'num_sgd_iter':8,'rollout_fragment_length':400,
            'entropy_coeff_schedule':[[0,0.2],[300000,0.1]]}
SOURCE_FILES = ['training/train_agent.py','training/env_wrapper.py','training/frame_stacked_agent.py',
                'training/checkpoint_policy.py','training/research_runner.py','evaluation/checkpoint_selection.py',
                'external/overcooked_ai/src/human_aware_rl/rllib/rllib.py']


def source_hashes():
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def job_identity(plan,job):
    return {key:plan[key] for key in ('evaluation','selection','learning','source_sha256')} | {'job':job}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp'); temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n'); temp.replace(path)


def make_plan(suite='frames', seeds=range(10), repeated=False):
    jobs = []
    for seed in seeds:
        conditions = [('k1', 1, False), ('k4', 4, False)] if suite == 'frames' else []
        if repeated and suite == 'frames': conditions.append(('repeat4', 4, True))
        if suite == 'padding': conditions = [('native', 4, False), ('padded', 4, False)]
        if suite == 'transfer': conditions = [('holdout_' + l, 4, False) for l in LAYOUTS]
        for condition, frames, repeat in conditions:
            scopes = [condition.removeprefix('holdout_')] if suite == 'transfer' else LAYOUTS
            for scope in scopes:
                heldout = scope if suite == 'transfer' else None
                train_layouts = [l for l in LAYOUTS if l != heldout] if heldout else [scope]
                family = {'k1':'ppo_k1_matched', 'k4':'ppo_fr_k4_matched', 'repeat4':'ppo_repeat4_matched'}.get(condition, f'ppo_{suite}_{condition}')
                model_root = f'models/{family}_seed{seed}'
                output = model_root if heldout else f'{model_root}/{scope}'
                jobs.append({'id':f'{suite}:{condition}:s{seed}:{scope}', 'condition':condition,
                    'seed':seed, 'frame_stack':frames, 'repeat_current_frame':repeat,
                    'layout': 'all_layouts_padded' if heldout else scope,
                    'training_layouts':train_layouts, 'test_layouts':[heldout] if heldout else [scope],
                    'pad_single_layout': suite == 'padding' and condition == 'padded',
                    'out_dir':output, 'iterations':650, 'train_batch_size':12800,
                    'sgd_minibatch_size':2000, 'num_workers':4, 'profile':'custom',
                    'partner_type':'ppo', 'partner_prob':0.0, 'use_lstm':False})
    plan = {'schema':1, 'learning':json.loads(json.dumps(LEARNING)), 'source_sha256':source_hashes(), 'suite':suite, 'status':'planned_not_started', 'jobs':jobs,
        'evaluation':{'validation_seed':100000, 'test_seed':300000, 'seed_stride':37,
                      'validation_episodes':50, 'test_episodes':100, 'horizon':400},
        'selection':{'interval':50, 'min_delta':2.0, 'patience':4, 'min_iterations':200,
                     'early_stopping':False, 'metric':'macro_validation_sparse_return'},
        'notes':['Stopping thresholds are proposed pilot settings, not a paper-derived guarantee.',
                 'BC is excluded. Existing pilots are not silently imported into these new experiments.',
                 'One frame changes parameter count; repeat4 is the matched-input history control.']}
    validate_plan(plan)
    return plan


def validate_plan(plan):
    if plan.get('schema') != 1 or plan.get('suite') not in ('frames','padding','transfer') or not plan.get('jobs'):
        raise ValueError('Unknown or empty research plan')
    if plan.get('learning') != LEARNING:raise ValueError('This runner supports the declared frozen learner settings only; implement tuning as a separate protocol')
    if set(plan.get('source_sha256',{}))!=set(SOURCE_FILES):raise ValueError('Missing training source provenance')
    evaluation = plan['evaluation']; selection = plan['selection']
    for key in ('validation_episodes','test_episodes','horizon','seed_stride'):
        if not isinstance(evaluation[key], int) or evaluation[key] < 1: raise ValueError(key)
    v = {evaluation['validation_seed'] + i * evaluation['seed_stride'] for i in range(evaluation['validation_episodes'])}
    t = {evaluation['test_seed'] + i * evaluation['seed_stride'] for i in range(evaluation['test_episodes'])}
    if v & t: raise ValueError('Validation and test game seeds overlap')
    for key in ('interval','patience','min_iterations'):
        if not isinstance(selection[key], int) or selection[key] < 1: raise ValueError(key)
    if selection['min_delta'] < 0: raise ValueError('min_delta')
    ids, paths = set(), set()
    for job in plan['jobs']:
        if job['id'] in ids or job['out_dir'] in paths: raise ValueError('Duplicate job or output path')
        ids.add(job['id']); paths.add(job['out_dir'])
        target = Path(job['out_dir'])
        if target.is_absolute() or '..' in target.parts or target.parts[0] != 'models': raise ValueError('Unsafe output')
        if not target.parts[1].startswith(('ppo_k1_matched_', 'ppo_fr_k4_matched_', 'ppo_repeat4_matched_', 'ppo_padding_', 'ppo_transfer_')):
            raise ValueError('Output would overlap an existing pilot family')
        if job['frame_stack'] not in (1,4) or job['repeat_current_frame'] and job['frame_stack'] != 4: raise ValueError('Frames')
        if plan['suite']=='frames':
            expected={'k1':(1,False),'k4':(4,False),'repeat4':(4,True)}
            if expected.get(job['condition'])!=(job['frame_stack'],job['repeat_current_frame']) or job['pad_single_layout']:
                raise ValueError('Frame condition mislabeled')
        if plan['suite']=='padding' and (job['condition'] not in ('native','padded') or job['pad_single_layout']!=(job['condition']=='padded') or job['frame_stack']!=4 or job['repeat_current_frame']):
            raise ValueError('Padding conditions differ beyond padding')
        if job['profile'] != 'custom' or job['use_lstm'] or job['partner_type'] != 'ppo' or job['partner_prob'] != 0: raise ValueError('Unmatched learning condition / BC excluded')
        if not isinstance(job['seed'],int) or job['seed'] < 0: raise ValueError('seed')
        for key in ('iterations','train_batch_size','sgd_minibatch_size'):
            if not isinstance(job[key],int) or job[key] < 1: raise ValueError(key)
        if job['num_workers'] < 0 or job['sgd_minibatch_size'] > job['train_batch_size']: raise ValueError('Batch/workers')
        if job['train_batch_size'] % (max(1,job['num_workers']) * 400): raise ValueError('Batch must align with workers')
        if not job['training_layouts'] or not job['test_layouts']: raise ValueError('Missing kitchens')
        if len(set(job['training_layouts'])) != len(job['training_layouts']): raise ValueError('Duplicate kitchens')
        if set(job['training_layouts'] + job['test_layouts']) - set(LAYOUTS): raise ValueError('Unknown kitchen')
        if plan['suite'] == 'transfer':
            if len(job['training_layouts']) != 4 or len(job['test_layouts']) != 1 or set(job['training_layouts']) & set(job['test_layouts']):
                raise ValueError('Held-out kitchen leaked into training')
        elif job['training_layouts'] != [job['layout']] or job['test_layouts'] != [job['layout']]: raise ValueError('Specialist scope')
    # All conditions get identical budgets and learner settings within a suite.
    common = ['iterations','train_batch_size','sgd_minibatch_size','num_workers','profile','partner_type','partner_prob','use_lstm']
    if len({tuple(j[k] for k in common) for j in plan['jobs']}) != 1: raise ValueError('Unequal conditions')
    if plan['suite'] in ('frames','padding'):
        groups={}
        for job in plan['jobs']:groups.setdefault(job['condition'],set()).add((job['seed'],job['layout']))
        if len(groups)<2 or len({frozenset(v) for v in groups.values()})!=1:raise ValueError('Conditions require the same seeds and kitchens')
    return {'jobs':len(ids), 'networks':len(ids), 'total_environment_steps':sum(j['iterations']*j['train_batch_size'] for j in plan['jobs']),
            'plan_sha256':digest(plan), 'status':'valid_not_started'}


def load_plan(path):
    plan=json.loads(Path(path).read_text());validate_plan(plan);return plan


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['plan','validate']);p.add_argument('--suite',choices=['frames','padding','transfer'],default='frames');p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',nargs='+',type=int,default=list(range(10)));p.add_argument('--repeated-control',action='store_true');p.add_argument('--layouts',nargs='+',choices=LAYOUTS);a=p.parse_args()
    if a.action=='plan':
        if a.output.exists(): raise FileExistsError('Choose a new plan path; existing plans are immutable')
        plan=make_plan(a.suite,a.seeds,a.repeated_control)
        if a.layouts:
            plan['jobs']=[j for j in plan['jobs'] if (j['test_layouts'][0] if a.suite=='transfer' else j['layout']) in a.layouts]
            validate_plan(plan)
        write_json(a.output,plan)
    else: plan=load_plan(a.output)
    print(json.dumps(validate_plan(plan),indent=2))

if __name__=='__main__': main()

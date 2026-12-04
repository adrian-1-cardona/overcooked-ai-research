"""Resumable cross-play grid of frozen, validation-selected research checkpoints."""
from __future__ import annotations
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from training.research_protocol import ROOT, load_plan, digest, write_json, job_identity
from evaluation.checkpoint_selection import checkpoint_source, game_seeds, play_episode

FIELDS=['agent_0','agent_1','level','trial','score','dishes','collisions','seed','horizon','old_dynamics']


def grid_spec(plan, layout, *, root=ROOT):
    if plan['suite']!='frames':raise ValueError('The cross-frame grid requires the frames suite')
    from training.research_protocol import validate_plan
    validate_plan(plan)
    sources={};e=plan['evaluation'];seeds=game_seeds(e['test_seed'],e['test_episodes'],e['seed_stride'])
    for job in plan['jobs']:
        if job['layout']!=layout:continue
        directory=Path(root)/job['out_dir']
        status=json.loads((directory/'training_status.json').read_text())
        if status['status'] not in ('completed','early_stopped'):raise ValueError('A selected run is unfinished')
        identity=job_identity(plan,job)
        selection=json.loads((directory/'selection.json').read_text())
        if not selection.get('frozen') or selection['protocol_sha256']!=digest(identity):raise ValueError('Checkpoint selection is not frozen for this protocol')
        if set(seeds)&set(selection['validation_seeds']):raise ValueError('Grid leaks validation seeds')
        source=selection['selected']['checkpoint']
        if checkpoint_source(source['path'])!=source:raise ValueError('Frozen model weights changed')
        name=directory.parent.name
        if name in sources:raise ValueError('Duplicate grid model identity')
        sources[name]=source
    if not sources:raise ValueError('No runs for this kitchen')
    return {'layout':layout,'agents':list(sources),'checkpoints':sources,'episode_seeds':seeds,
            'horizon':e['horizon'],'plan_sha256':digest(plan),'old_dynamics':True,
            'selection':'frozen_validation_selected','score_metric':'team_sparse_return'}


def run_grid(plan, layout, output, *, root=ROOT, resume=False, loader=None, episode=play_episode):
    spec=grid_spec(plan,layout,root=root);output=Path(output);manifest_path=output.with_suffix('.manifest.json')
    expected={(a,b,t) for a,b in itertools.product(spec['agents'],repeat=2) for t in range(1,len(spec['episode_seeds'])+1)}
    seen=set()
    if output.exists():
        if not resume:raise FileExistsError('Use --resume for an existing grid')
        saved=json.loads(manifest_path.read_text())
        if saved['spec']!=spec:raise ValueError('Grid protocol or weights changed')
        with output.open(newline='') as stream:
            for row in csv.DictReader(stream):
                key=(row['agent_0'],row['agent_1'],int(row['trial']))
                if key not in expected or key in seen or row['level']!=layout:raise ValueError('Unexpected or duplicate grid game')
                if int(row['seed'])!=spec['episode_seeds'][key[2]-1] or int(row['horizon'])!=spec['horizon'] or row['old_dynamics']!='True':raise ValueError('Grid game rules changed')
                if any(not math.isfinite(float(row[k])) for k in ('score','dishes','collisions')):raise ValueError('Nonfinite grid metric')
                seen.add(key)
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(manifest_path,{'spec':spec,'complete':False,'expected_games':len(expected)})
    if loader is None:
        from training.checkpoint_policy import load_checkpoint_policy
        loader=load_checkpoint_policy
    policies={}
    try:
        with output.open('a' if output.exists() else 'w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=FIELDS)
            if stream.tell()==0:writer.writeheader()
            for a,b in itertools.product(spec['agents'],repeat=2):
                for trial,seed in enumerate(spec['episode_seeds'],1):
                    if (a,b,trial) in seen:continue
                    for name in (a,b):
                        if name not in policies:policies[name]=loader(spec['checkpoints'][name]['path'])
                    result=episode((policies[a],policies[b]),layout,seed,spec['horizon'],metrics=True)
                    if any(not math.isfinite(float(result[k])) for k in ('score','dishes','collisions')):raise ValueError('Nonfinite episode')
                    writer.writerow({'agent_0':a,'agent_1':b,'level':layout,'trial':trial,**result,
                                     'seed':seed,'horizon':spec['horizon'],'old_dynamics':True});stream.flush()
                    seen.add((a,b,trial));print(f'[{len(seen)}/{len(expected)}] {a} x {b}',flush=True)
    finally:
        for policy in policies.values():policy.get_session().close()
    if seen!=expected:raise RuntimeError('Incomplete grid')
    write_json(manifest_path,{'spec':spec,'complete':True,'expected_games':len(expected),'actual_games':len(seen)})
    return len(seen)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--layout',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
    print('Games verified:',run_grid(load_plan(a.plan),a.layout,a.output,resume=a.resume))

if __name__=='__main__':main()

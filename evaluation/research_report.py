"""Report selected-policy grids with training-seed, rather than game-only, uncertainty."""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import numpy as np
from training.research_protocol import load_plan, digest, write_json


def cluster_interval(matrix, row_ids, col_ids, *, self_play=False, same_family=False, draws=2000):
    """Percentile bootstrap over model identities; within-family identities stay shared."""
    if min(len(row_ids),len(col_ids))<2:return None
    rng=np.random.default_rng(20261204);values=[]
    for _ in range(draws):
        a=rng.integers(len(row_ids),size=len(row_ids))
        b=a if same_family else rng.integers(len(col_ids),size=len(col_ids))
        if self_play:
            value=float(np.mean(np.diag(matrix)[a]))
        else:
            sample=matrix[np.ix_(a,b)]
            if same_family:
                mask=np.asarray(row_ids)[a,None]!=np.asarray(col_ids)[None,b]
                if not mask.any():continue
                sample=sample[mask]
            value=float(np.mean(sample))
        values.append(value)
    return [float(v) for v in np.quantile(values,[.025,.975])] if values else None


def summarize(plan, paths, output, *, pilot=False):
    if Path(output).exists():raise FileExistsError('Choose a new immutable report output')
    from training.research_protocol import validate_plan
    validate_plan(plan)
    means={};sources={};expected_layouts={j['layout'] for j in plan['jobs']}
    names={Path(j['out_dir']).parent.name:(j['condition'],j['seed']) for j in plan['jobs']}
    for path in map(Path,paths):
        manifest_path=path.with_suffix('.manifest.json');manifest=json.loads(manifest_path.read_text());spec=manifest['spec']
        if not manifest['complete'] or spec['plan_sha256']!=digest(plan):raise ValueError('Incomplete or incompatible grid')
        layout=spec['layout']
        if layout in sources:raise ValueError('Duplicate kitchen input')
        expected={(a,b,t) for a,b in itertools.product(spec['agents'],repeat=2) for t in range(1,len(spec['episode_seeds'])+1)}
        seen=set();grouped=collections.defaultdict(list)
        for row in csv.DictReader(path.open(newline='')):
            key=(row['agent_0'],row['agent_1'],int(row['trial']))
            if key not in expected or key in seen or row['level']!=layout or int(row['horizon'])!=spec['horizon'] or row['old_dynamics']!='True' or int(row['seed'])!=spec['episode_seeds'][key[2]-1]:raise ValueError('Invalid grid coverage or protocol')
            value=float(row['score'])
            if not np.isfinite(value):raise ValueError('Nonfinite score')
            seen.add(key);grouped[key[:2]].append(value)
        if seen!=expected:raise ValueError('Missing grid games')
        means[layout]={key:statistics.mean(v) for key,v in grouped.items()}
        sources[layout]={'csv':str(path.resolve()),'csv_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                         'manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest()}
    if not means or not set(means)<=expected_layouts or (not pilot and set(means)!=expected_layouts):raise ValueError('Expected every planned kitchen; use --pilot to label a partial report')
    pairs=set(next(iter(means.values())))
    if any(set(values)!=pairs for values in means.values()):raise ValueError('Kitchens have different model pairs')
    means['MACRO']={pair:statistics.mean(values[pair] for values in means.values()) for pair in pairs}
    conditions=sorted({names[name][0] for pair in pairs for name in pair});rows=[]
    for layout,values in means.items():
        for row_condition,col_condition in itertools.product(conditions,repeat=2):
            left=sorted({a for a,b in pairs if names[a][0]==row_condition},key=lambda a:names[a][1])
            right=sorted({b for a,b in pairs if names[b][0]==col_condition},key=lambda b:names[b][1])
            matrix=np.array([[values[a,b] for b in right] for a in left])
            same=row_condition==col_condition
            for self_play in ([True,False] if same else [False]):
                sample=np.diag(matrix) if self_play else matrix[~np.eye(len(left),dtype=bool)] if same else matrix.ravel()
                if not len(sample):continue
                interval=cluster_interval(matrix,left,right,self_play=self_play,same_family=same)
                rows.append({'layout':layout,'row_condition':row_condition,'col_condition':col_condition,
                             'scope':'self_play' if self_play else 'independent_partner_cross_play',
                             'mean':float(np.mean(sample)),'training_seeds_row':len(left),'training_seeds_col':len(right),
                             'ci95':interval,'model_pairs':len(sample)})
    result={'scope':'pilot_partial_kitchens' if pilot else 'all_planned_kitchens','protocol_sha256':digest(plan),
        'uncertainty':'2000-draw percentile model-identity bootstrap; within-family row/column identities resampled together, cross-family identities separately; conditional on sampled kitchens; not game-level independence',
        'rows':rows,'sources':sources}
    write_json(output,result)
    csv_path=Path(output).with_suffix('.csv')
    with csv_path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['layout','row_condition','col_condition','scope','mean','training_seeds_row','training_seeds_col','model_pairs','ci95']);writer.writeheader();writer.writerows(rows)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--grids',nargs='+',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--pilot',action='store_true');a=p.parse_args()
    print(json.dumps(summarize(load_plan(a.plan),a.grids,a.output,pilot=a.pilot),indent=2))

if __name__=='__main__':main()

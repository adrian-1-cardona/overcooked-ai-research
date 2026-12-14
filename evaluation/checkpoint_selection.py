"""Validation-only checkpoint selection and a separate locked final test."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
from training.research_protocol import write_json, digest


def checkpoint_source(path):
    path=Path(path).resolve()
    return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def play_episode(policies, layout, seed, horizon=400, *, metrics=False):
    from training.checkpoint_policy import agent_from_policy
    from evaluation.policy_setup import seed_episode
    from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
    env=OvercookedEnv.from_mdp(OvercookedGridworld.from_layout_name(layout,old_dynamics=True),horizon=horizon)
    agents=[agent_from_policy(policy,seat,env) for seat,policy in enumerate(policies)]
    seed_episode(seed)
    from overcooked_ai_py.mdp.actions import Direction
    score=0.;dishes=collisions=0
    tiles=set(env.mdp.get_valid_player_positions())
    while not env.is_done():
        actions=tuple(agent.action(env.state)[0] for agent in agents)
        positions=[p.position for p in env.state.players]
        after,reward,_,_=env.step(actions);score+=float(reward);dishes+=int(round(reward/20.))
        for seat,action in enumerate(actions):
            before=positions[seat]
            if action in Direction.ALL_DIRECTIONS and before==after.players[seat].position:
                collisions+=int((before[0]+action[0],before[1]+action[1]) in tiles)
    return {'score':score,'dishes':dishes,'collisions':collisions} if metrics else score


def evaluate_policy(policy, layouts, seeds, horizon=400):
    scores={layout:[play_episode((policy,policy),layout,seed,horizon) for seed in seeds] for layout in layouts}
    if not scores or any(not values or any(not math.isfinite(v) for v in values) for values in scores.values()):
        raise ValueError('Empty or nonfinite evaluation')
    return {'per_layout':{layout:statistics.mean(v) for layout,v in scores.items()},
            'macro':statistics.mean(statistics.mean(v) for v in scores.values()),
            'episodes':scores,'game_seeds':list(seeds),'horizon':horizon,'old_dynamics':True}


def evaluate_checkpoint(path, layouts, seeds, horizon=400):
    from training.checkpoint_policy import load_checkpoint_policy
    policy=load_checkpoint_policy(path)
    try:return evaluate_policy(policy,layouts,seeds,horizon)
    finally:policy.get_session().close()


class SelectionTracker:
    def __init__(self, protocol, state=None):
        self.protocol=dict(protocol)
        self.state=dict(state or {'best':None,'stale_checks':0,'last_iteration':0})

    def observe(self, iteration, score, checkpoint):
        if iteration <= self.state['last_iteration'] or not math.isfinite(score):
            raise ValueError('Validation observations must be finite and advance in time')
        best=self.state['best']
        # Keep the actual best checkpoint; patience uses a separate significant-improvement anchor.
        anchor=self.state.get('patience_anchor')
        significant=anchor is None or (score > anchor and score-anchor >= self.protocol['min_delta'])
        self.state['stale_checks']=0 if significant else self.state['stale_checks']+1
        if significant:self.state['patience_anchor']=score
        if best is None or score > best['score']:
            self.state['best']={'iteration':iteration,'score':score,'checkpoint':checkpoint}
        self.state['last_iteration']=iteration
        return (self.protocol['early_stopping'] and iteration >= self.protocol['min_iterations']
                and self.state['stale_checks'] >= self.protocol['patience'])


def game_seeds(base, episodes, stride=37):
    if episodes < 1 or stride < 1:raise ValueError('Positive episode count and stride required')
    return [base+i*stride for i in range(episodes)]


def select_saved(run_dir, layouts, output, episodes=50, seed=100000, horizon=400):
    run_dir,output=Path(run_dir),Path(output)
    if output.exists(): raise FileExistsError('A selection is immutable; choose a new study output')
    checkpoints=sorted(run_dir.glob('checkpoint_*/checkpoint-*'))
    checkpoints=[p for p in checkpoints if p.is_file() and p.name.split('-')[-1].isdigit()]
    if not checkpoints:raise ValueError('No saved checkpoints')
    candidates=[]
    for checkpoint in checkpoints:
        evaluation=evaluate_checkpoint(checkpoint,layouts,game_seeds(seed,episodes),horizon)
        candidates.append({'checkpoint':checkpoint_source(checkpoint),'validation':evaluation})
    report={'scope':'retrospective_pilot_validation_only','candidates':candidates,
            'selected':max(candidates,key=lambda c:c['validation']['macro']),
            'validation_layouts':list(layouts),'validation_seeds':game_seeds(seed,episodes),
            'horizon':horizon,'selection_rule':'highest macro validation return; earliest checkpoint breaks ties'}
    write_json(output,report);return report


def test_selected(selection_path, output, layouts=None, episodes=100, seed=300000):
    output=Path(output)
    if output.exists():raise FileExistsError('Final test is immutable; do not retune on it')
    report=json.loads(Path(selection_path).read_text())
    if report.get('frozen') is False:raise ValueError('Training selection is not frozen yet')
    test_seeds=game_seeds(seed,episodes)
    if set(test_seeds)&(set(report['validation_seeds']) | set(report.get('stopping_seeds', []))):
        raise ValueError('Test seeds overlap selection or stopping validation')
    selected=report['selected']['checkpoint']
    if checkpoint_source(selected['path'])!=selected:raise ValueError('Selected checkpoint changed')
    result={'selection_sha256':digest(report),'checkpoint':selected,
            'test':evaluate_checkpoint(selected['path'],layouts or report.get('test_layouts',report['validation_layouts']),test_seeds,report['horizon'])}
    write_json(output,result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['select','test']);p.add_argument('--run-dir',type=Path);p.add_argument('--selection',type=Path);p.add_argument('--layouts',nargs='+');p.add_argument('--output',type=Path,required=True);p.add_argument('--episodes',type=int);p.add_argument('--seed',type=int);a=p.parse_args()
    if a.action=='select':
        if not a.run_dir or not a.layouts:p.error('select requires --run-dir and --layouts')
        result=select_saved(a.run_dir,a.layouts,a.output,a.episodes or 50,a.seed if a.seed is not None else 100000)
    else:
        if not a.selection:p.error('test requires --selection')
        result=test_selected(a.selection,a.output,a.layouts,a.episodes or 100,a.seed if a.seed is not None else 300000)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()

"""Stopping needs independent evidence, not just repeated small training rewards."""
import copy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from training.statistical_stopping import METHOD, confirmation_seeds, paired_evidence
from training.plateau import PlateauController
from training.research_protocol import ROOT


def protocol():
    return json.loads((ROOT/'configs/training_plateau.json').read_text())


def result(values, policy, look=1, layout='cramped_room'):
    return {'episodes':{layout:list(values)}, 'macro':sum(values)/len(values),
            'game_seeds':confirmation_seeds(policy,look), 'horizon':policy['horizon']}


def test_exact_upper_bound_and_alpha_spending():
    p=protocol();n=p['confirmation_episodes']
    proof=paired_evidence(result([100]*n,p),result([90]*n,p),p,1)
    evidence=proof['per_layout']['cramped_room']
    assert evidence['improvement_probability_upper_exact']==pytest.approx(1-proof['alpha_per_bound']**(1/n))
    assert evidence['mean_gain_upper_t_approx']==-10 and proof['supports_plateau']
    assert sum(p['alpha']/(k*(k+1)) for k in range(1,10000))<p['alpha']
    assert set(confirmation_seeds(p,1)).isdisjoint(confirmation_seeds(p,2))
    assert set(confirmation_seeds(p,1)).isdisjoint(range(100000,104000))
    assert paired_evidence(result([100]*n,p),result([100]*n,p),p,1)['supports_plateau']


@pytest.mark.parametrize('case',['clear_gain','noisy_flat','never_learned','rare_large_gain'])
def test_uncertain_or_improving_or_unlearned_agent_is_not_stopped(case):
    p=protocol();n=p['confirmation_episodes'];before=[100]*n
    after={'clear_gain':[120]*n, 'noisy_flat':[0,200]*(n//2),
           'never_learned':[0]*n, 'rare_large_gain':[100]*(n-1)+[1000]}[case]
    if case=='never_learned':before=[0]*n
    proof=paired_evidence(result(before,p),result(after,p),p,1)
    assert not proof['supports_plateau']


def test_every_kitchen_must_confirm_and_seeds_must_match():
    p=protocol();n=p['confirmation_episodes']
    before=result([100]*n,p);after=result([90]*n,p)
    before['episodes']['other']=[100]*n;after['episodes']['other']=[150]*n
    assert not paired_evidence(before,after,p,1)['supports_plateau']
    after['game_seeds'][0]+=1
    with pytest.raises(ValueError):paired_evidence(before,after,p,1)


def checkpoints(folder, iterations):
    for i in iterations:
        path=folder/f'checkpoint_{i:06d}'/f'checkpoint-{i}'
        path.parent.mkdir(parents=True);path.write_bytes(str(i).encode())


def fake_evaluator(path, layouts, seeds, horizon):
    iteration=int(Path(path).name.split('-')[-1])
    score=100 if iteration==50 else 90
    return {'macro':score, 'episodes':{layout:[score]*len(seeds) for layout in layouts},
            'game_seeds':list(seeds), 'horizon':horizon}


def test_statistical_controller_requires_two_fresh_confirmations_and_resumes(tmp_path,monkeypatch):
    checkpoints(tmp_path,range(50,351,50))
    evaluate=Mock(side_effect=fake_evaluator)
    monkeypatch.setattr('training.plateau.evaluate_checkpoint',evaluate)
    p=protocol();control=PlateauController(tmp_path,['cramped_room'],policy=p)
    assert not control.scan(250)
    assert control.confirmed_streak==1
    assert control.scan(300)
    assert control.confirmed_streak==2
    control.publish(True)
    published=json.loads((tmp_path/'selection.json').read_text())
    assert published['selected']['iteration']==50 and published['frozen']
    assert len(published['stopping_seeds'])==2*p['confirmation_episodes']
    assert len(set(published['stopping_seeds']))==len(published['stopping_seeds'])
    calls=evaluate.call_count
    resumed=PlateauController(tmp_path,['cramped_room'],policy=p)
    assert resumed.scan(300) and calls==evaluate.call_count
    assert set(control.confirmations[0]['reference_scores']['game_seeds']).isdisjoint(control.confirmations[1]['reference_scores']['game_seeds'])


@pytest.mark.parametrize('recovery',['selection_improves','confirmation_uncertain'])
def test_recovery_or_uncertainty_resets_confirmation_streak(tmp_path,monkeypatch,recovery):
    checkpoints(tmp_path,range(50,301,50));p=protocol()
    def evaluate(path,layouts,seeds,horizon):
        answer=fake_evaluator(path,layouts,seeds,horizon)
        if Path(path).name=='checkpoint-300':
            if recovery=='selection_improves':
                answer.update(macro=130,episodes={l:[130]*len(seeds) for l in layouts})
            elif seeds[0]>=p['confirmation_seed']:
                answer.update(macro=100,episodes={l:[0,200]*(len(seeds)//2) for l in layouts})
        return answer
    monkeypatch.setattr('training.plateau.evaluate_checkpoint',evaluate)
    control=PlateauController(tmp_path,['cramped_room'],policy=p)
    assert not control.scan(250) and control.confirmed_streak==1
    assert not control.scan(300) and control.confirmed_streak==0


def test_legacy_upgrade_archives_and_reuses_selection_but_not_stopping_claim(tmp_path,monkeypatch):
    p=protocol();old={k:v for k,v in p.items() if k not in ('method','confirmation_episodes','confirmations_required','confirmation_seed','alpha','max_improvement_probability','minimum_reference_return')}
    checkpoints(tmp_path,[50])
    evaluate=Mock(side_effect=fake_evaluator);monkeypatch.setattr('training.plateau.evaluate_checkpoint',evaluate)
    legacy=PlateauController(tmp_path,['cramped_room'],policy=old);legacy.scan(50)
    new=PlateauController(tmp_path,['cramped_room'],policy=p)
    assert not new.scan(50) and evaluate.call_count==1
    assert (tmp_path/'plateau_legacy_archive.json').exists()
    assert json.loads((tmp_path/'plateau_state.json').read_text())['identity']['policy']['method']==METHOD
    assert not new.confirmations


def test_legacy_frozen_run_is_not_silently_relabelled(tmp_path,monkeypatch):
    p=protocol();old={k:v for k,v in p.items() if k not in ('method','confirmation_episodes','confirmations_required','confirmation_seed','alpha','max_improvement_probability','minimum_reference_return')}
    checkpoints(tmp_path,[50])
    monkeypatch.setattr('training.plateau.evaluate_checkpoint',fake_evaluator)
    control=PlateauController(tmp_path,['cramped_room'],policy=old);control.scan(50);control.publish(True)
    with pytest.raises(ValueError):PlateauController(tmp_path,['cramped_room'],policy=p)


def test_final_test_rejects_confirmation_seed_leakage(tmp_path):
    from evaluation.checkpoint_selection import test_selected,checkpoint_source
    checkpoint=tmp_path/'checkpoint-1';checkpoint.write_bytes(b'weights')
    report={'frozen':True,'selected':{'checkpoint':checkpoint_source(checkpoint)},
            'validation_seeds':[100000], 'stopping_seeds':[10000000]}
    path=tmp_path/'selection.json';path.write_text(json.dumps(report))
    with pytest.raises(ValueError,match='overlap'):
        test_selected(path,tmp_path/'test.json',episodes=1,seed=10000000)


def test_insufficient_competence_does_not_spend_confirmation_games(tmp_path,monkeypatch):
    checkpoints(tmp_path,range(50,301,50))
    p=protocol();evaluate=Mock(side_effect=lambda path,layouts,seeds,horizon:{
        'macro':0.,'episodes':{l:[0.]*len(seeds) for l in layouts},'game_seeds':list(seeds),'horizon':horizon})
    monkeypatch.setattr('training.plateau.evaluate_checkpoint',evaluate)
    control=PlateauController(tmp_path,['cramped_room'],policy=p)
    assert not control.scan(300) and not control.confirmations and evaluate.call_count==6

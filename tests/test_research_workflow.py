"""Research controls must isolate conditions, seeds, checkpoints and test games."""
import copy
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest

from training.research_protocol import make_plan, validate_plan, digest, write_json, LAYOUTS, job_identity
from evaluation import checkpoint_selection as selection
from dashboard.training_curves import read_log, read_progress


def test_three_inert_suites_have_explicit_budgets_and_no_bc():
    frames=make_plan();assert len(frames['jobs'])==100
    assert validate_plan(frames)['total_environment_steps']==832000000
    assert len(make_plan(repeated=True)['jobs'])==150
    assert len(make_plan('transfer')['jobs'])==50
    assert len(make_plan('padding')['jobs'])==100
    for job in frames['jobs']:assert job['partner_type']=='ppo' and job['partner_prob']==0


@pytest.mark.parametrize('damage',['duplicate','leak','budget','seed_overlap','wrong_frame','unsafe_path'])
def test_bad_protocols_are_rejected(damage):
    plan=make_plan('transfer' if damage=='leak' else 'frames')
    if damage=='duplicate':plan['jobs'].append(copy.deepcopy(plan['jobs'][0]))
    if damage=='leak':plan['jobs'][0]['training_layouts'][0]=plan['jobs'][0]['test_layouts'][0]
    if damage=='budget':plan['jobs'][0]['iterations']=649
    if damage=='seed_overlap':plan['evaluation']['test_seed']=plan['evaluation']['validation_seed']
    if damage=='wrong_frame':plan['jobs'][0]['frame_stack']=4
    if damage=='unsafe_path':plan['jobs'][0]['out_dir']='models/ppo_fr_self_ms_seed2/cramped_room'
    with pytest.raises(ValueError):validate_plan(plan)


def test_plot_breaks_at_seed_and_resume_boundaries(tmp_path):
    log=tmp_path/'run.log';log.write_text('[MultiSeed] Starting seed=0\n[cramped_room 650/650] Reward: 231.0\n[MultiSeed] Starting seed=1\n[cramped_room 1/650] Reward: 0.0\n[cramped_room 50/650] Reward: 100.0\n[cramped_room 1/650] Reward: 1.0\n')
    curves=read_log(log,'cramped_room')
    assert len(curves)==2 and len(curves[1].segments)==2
    assert curves[0].segments==[[(650.,231.)]]
    assert 's1' in curves[1].label
    path=tmp_path/'progress.csv';path.write_text('training_iteration,num_env_steps_sampled,custom_metrics/sparse_reward_mean\n300,3840000,220\n301,3852800,221\n300,3840000,219\n')
    curve=read_progress(path,'s2')
    assert len(curve.segments)==2 and curve.x_label=='Environment steps'


def test_selection_uses_patience_and_preserves_actual_best():
    protocol={'early_stopping':True,'min_iterations':100,'patience':2,'min_delta':2.}
    tracker=selection.SelectionTracker(protocol)
    assert not tracker.observe(50,100.,'a')
    assert not tracker.observe(100,101.,'b')
    assert tracker.observe(150,100.5,'c')
    assert tracker.state['best']['checkpoint']=='b'
    with pytest.raises(ValueError):tracker.observe(150,200,'d')
    with pytest.raises(ValueError):tracker.observe(200,float('nan'),'e')
    fixed=selection.SelectionTracker({**protocol,'early_stopping':False})
    for i in range(1,10):assert not fixed.observe(i*50,0.,'a')


def test_offline_selection_and_final_test_are_separate_and_immutable(tmp_path,monkeypatch):
    run=tmp_path/'model'
    for i in (50,100):
        p=run/f'checkpoint_{i:06d}'/f'checkpoint-{i}';p.parent.mkdir(parents=True);p.write_bytes(str(i).encode())
    evaluate=Mock(side_effect=lambda path,layouts,seeds,horizon: {'macro':float(Path(path).name.split('-')[-1]),'game_seeds':seeds})
    monkeypatch.setattr(selection,'evaluate_checkpoint',evaluate)
    picked=tmp_path/'selection.json';report=selection.select_saved(run,['cramped_room'],picked,episodes=2)
    assert report['selected']['checkpoint']['path'].endswith('checkpoint-100')
    final=tmp_path/'test.json';selection.test_selected(picked,final,episodes=3)
    assert evaluate.call_args.args[2]==[300000,300037,300074]
    with pytest.raises(FileExistsError):selection.test_selected(picked,final)
    with pytest.raises(ValueError):selection.test_selected(picked,tmp_path/'leak.json',seed=100000)
    Path(report['selected']['checkpoint']['path']).write_bytes(b'changed')
    with pytest.raises(ValueError):selection.test_selected(picked,tmp_path/'tampered.json')


def test_heldout_test_defaults_to_heldout_kitchen(tmp_path,monkeypatch):
    ckpt=tmp_path/'checkpoint-1';ckpt.write_bytes(b'x')
    report={'selected':{'checkpoint':selection.checkpoint_source(ckpt)},'frozen':True,'validation_seeds':[100000],
            'validation_layouts':['cramped_room'],'test_layouts':['coordination_ring'],'horizon':400}
    path=tmp_path/'selection.json';write_json(path,report)
    evaluate=Mock(return_value={'macro':0.});monkeypatch.setattr(selection,'evaluate_checkpoint',evaluate)
    selection.test_selected(path,tmp_path/'test.json',episodes=1)
    assert evaluate.call_args.args[1]==['coordination_ring']


def test_repeated_current_frames_match_between_training_and_inference():
    from training.env_wrapper import OvercookedPartnerMultiAgent
    from training.frame_stacked_agent import FrameStackedRlLibAgent
    from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
    from overcooked_ai_py.mdp.actions import Action
    env=OvercookedPartnerMultiAgent(OvercookedEnv.from_mdp(OvercookedGridworld.from_layout_name('cramped_room',old_dynamics=True),horizon=8),
                                   partner_type='ppo',partner_prob=0.,frame_stack=4,repeat_current_frame=True)
    obs=env.reset();agent=FrameStackedRlLibAgent(SimpleNamespace(model=SimpleNamespace()),0,env.base_env.lossless_state_encoding_mdp,repeat_current_frame=True)
    for _ in range(5):
        frames=env.base_env.lossless_state_encoding_mdp(env.base_env.state)
        actual=agent.featurize(env.base_env.state)
        for seat,aid in enumerate(env.curr_agents):
            expected=np.concatenate([frames[seat]]*4,axis=-1)
            np.testing.assert_array_equal(actual[seat],expected);np.testing.assert_array_equal(obs[aid],expected)
        obs,_,_,_=env.step({aid:Action.ACTION_TO_INDEX[Action.STAY] for aid in env.curr_agents})


def test_heldout_sampler_never_emits_heldout_kitchen():
    from training.env_wrapper import create_padded_multi_layout_env
    from training.padded_layouts import get_padded_mdp
    allowed=LAYOUTS[:-1];heldout=tuple(map(tuple,get_padded_mdp(LAYOUTS[-1]).terrain_mtx))
    env=create_padded_multi_layout_env(layout_names=allowed)
    for _ in range(30):
        env.reset();assert tuple(map(tuple,env.base_env.mdp.terrain_mtx))!=heldout
    with pytest.raises(ValueError):create_padded_multi_layout_env(layout_names=[])


def grid_fixture(tmp_path):
    from evaluation.research_grid import grid_spec
    plan=make_plan(seeds=[0]);plan['jobs']=[j for j in plan['jobs'] if j['layout']=='cramped_room']
    plan['evaluation']['test_episodes']=2
    for job in plan['jobs']:
        d=tmp_path/job['out_dir'];c=d/'checkpoint_000001/checkpoint-1';c.parent.mkdir(parents=True);c.write_bytes(job['id'].encode())
        identity=job_identity(plan,job)
        write_json(d/'training_status.json',{'status':'completed'})
        write_json(d/'selection.json',{'frozen':True,'protocol_sha256':digest(identity),'validation_seeds':[100000],
                                    'selected':{'checkpoint':selection.checkpoint_source(c)}})
    return plan


def test_grid_resumes_without_replaying_and_rejects_duplicate_games(tmp_path):
    from evaluation.research_grid import run_grid
    plan=grid_fixture(tmp_path);out=tmp_path/'grid.csv';episode=Mock(return_value={'score':20.,'dishes':1,'collisions':0})
    loader=Mock(side_effect=lambda _:SimpleNamespace(get_session=lambda:SimpleNamespace(close=lambda:None)))
    assert run_grid(plan,'cramped_room',out,root=tmp_path,loader=loader,episode=episode)==8
    assert episode.call_count==8
    assert run_grid(plan,'cramped_room',out,root=tmp_path,resume=True,loader=loader,episode=episode)==8
    assert episode.call_count==8 and loader.call_count==2
    lines=out.read_text().splitlines();out.write_text('\n'.join(lines+[lines[1]])+'\n')
    with pytest.raises(ValueError):run_grid(plan,'cramped_room',out,root=tmp_path,resume=True,loader=loader,episode=episode)


def test_report_bootstraps_model_identities_and_checks_coverage(tmp_path):
    from evaluation.research_grid import run_grid
    from evaluation.research_report import summarize
    plan=grid_fixture(tmp_path);path=tmp_path/'grid.csv'
    loader=lambda _:SimpleNamespace(get_session=lambda:SimpleNamespace(close=lambda:None))
    episode=lambda *a,**kw:{'score':20.,'dishes':1,'collisions':0}
    run_grid(plan,'cramped_room',path,root=tmp_path,loader=loader,episode=episode)
    report=summarize(plan,[path],tmp_path/'summary.json')
    assert all(row['mean']==20. for row in report['rows'])
    assert all(row['ci95'] is None for row in report['rows']) # One training seed cannot estimate seed uncertainty.
    lines=path.read_text().splitlines();path.write_text('\n'.join(lines[:-1])+'\n')
    with pytest.raises(ValueError):summarize(plan,[path],tmp_path/'bad.json')


def test_bootstrap_keeps_within_family_self_pairs_out():
    from evaluation.research_report import cluster_interval
    matrix=np.array([[10000.,20.],[20.,10000.]])
    interval=cluster_interval(matrix,['s0','s1'],['s0','s1'],same_family=True,draws=100)
    assert interval==[20.,20.]


def test_zero_delta_plateau_does_not_reset_patience():
    tracker=selection.SelectionTracker({'early_stopping':True,'min_iterations':1,'patience':1,'min_delta':0})
    assert not tracker.observe(1,100.,'a')
    assert tracker.observe(2,100.,'b')


def test_padding_dynamics_and_history_parity():
    from evaluation.padding_audit import audit_layout
    assert audit_layout('cramped_room',horizon=400)['both_seat_encodings_match']


def test_new_controls_default_off_and_do_not_rewrite_existing_models(monkeypatch,tmp_path):
    from training import train_agent
    import ray
    from ray.tune.registry import _global_registry, ENV_CREATOR
    monkeypatch.setattr(ray,'is_initialized',lambda:True)
    configs=[]
    monkeypatch.setattr(train_agent,'PPOTrainer',lambda **kw:configs.append(kw['config']) or SimpleNamespace(config=kw['config']))
    train_agent.build_trainer(layout_name='cramped_room',frame_stack=4,use_lstm=False,profile='custom',out_dir=tmp_path/'normal')
    original=configs[-1]
    assert set(original['env_config'])=={'layout_name','partner_type','partner_prob','horizon','frame_stack'}
    train_agent.build_trainer(layout_name='cramped_room',frame_stack=4,use_lstm=False,profile='custom',out_dir=tmp_path/'padded',
                              research_options={'training_layouts':['cramped_room'],'pad_single_layout':True,'repeat_current_frame':True})
    padded=configs[-1];env=_global_registry.get(ENV_CREATOR,padded['env'])(padded['env_config'])
    assert env.ppo_observation_space.shape==(9,5,104)
    assert env.repeat_current_frame
    for key in ['lr','gamma','lambda','train_batch_size','sgd_minibatch_size','clip_param','num_sgd_iter']:
        assert original[key]==padded[key]


def test_runner_rejects_source_drift_before_creating_output(tmp_path,monkeypatch):
    from training import research_runner
    plan=make_plan(seeds=[0])
    monkeypatch.setattr(research_runner,'source_hashes',lambda:{})
    with pytest.raises(ValueError,match='implementation changed'):
        research_runner.run_job(plan,plan['jobs'][0]['id'],root=tmp_path)
    assert not (tmp_path/'models').exists()


def test_gui_uses_frozen_validation_choice_instead_of_last_checkpoint(tmp_path,monkeypatch):
    from gui import agent_manager
    from training import checkpoint_policy
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
    model=tmp_path/'model';model.mkdir();write_json(model/'metadata.json',{'recipe':'ppo_sp','layout_name':'cramped_room'})
    checkpoints=[]
    for i in (50,100):
        path=model/f'checkpoint_{i:06d}'/f'checkpoint-{i}';path.parent.mkdir();path.write_bytes(str(i).encode());checkpoints.append(path)
    write_json(model/'selection.json',{'frozen':True,'selected':{'checkpoint':selection.checkpoint_source(checkpoints[0])}})
    load=Mock(return_value=object());monkeypatch.setattr(checkpoint_policy,'load_checkpoint_policy',load)
    monkeypatch.setattr(checkpoint_policy,'agent_from_policy',lambda *args:Mock())
    monkeypatch.setattr(agent_manager,'_CHECKPOINT_POLICY_CACHE',{})
    _,warning=agent_manager.create_agent(f'custom:{model}',0,OvercookedGridworld.from_layout_name('cramped_room',old_dynamics=True),'cramped_room')
    assert warning is None
    load.assert_called_once_with(checkpoints[0].resolve())
    checkpoints[0].write_bytes(b'tampered')
    _,warning=agent_manager.create_agent(f'custom:{model}',0,OvercookedGridworld.from_layout_name('cramped_room',old_dynamics=True),'cramped_room')
    assert 'weights changed' in warning


def test_research_parent_checks_only_its_own_kitchen_jobs(tmp_path):
    from gui.model_catalog import training_block_reason
    root=tmp_path/'ppo_k1_matched_seed0';child=root/'cramped_room';child.mkdir(parents=True)
    write_json(child/'training_status.json',{'status':'training'})
    neighbor=tmp_path/'other_seed';neighbor.mkdir();write_json(neighbor/'training_status.json',{'status':'completed'})
    assert training_block_reason(root)=='training'
    assert training_block_reason(neighbor) is None
    write_json(child/'training_status.json',{'status':'completed'})
    assert training_block_reason(root) is None


def test_live_plateau_backfills_all_history_and_resumes_without_retesting(tmp_path, monkeypatch):
    from training.plateau import PlateauController
    policy={'enabled':True,'early_stopping':True,'interval':50,'min_iterations':200,
            'patience':2,'min_delta':2.,'episodes':2,'validation_seed':100000,'horizon':4}
    for i in (50,100,150,200,250):
        p=tmp_path/f'checkpoint_{i:06d}'/f'checkpoint-{i}';p.parent.mkdir();p.write_bytes(str(i).encode())
    scores={50:100,100:101,150:100,200:99,250:110}
    evaluate=Mock(side_effect=lambda path,*args:{'macro':scores[int(Path(path).name.split('-')[-1])]})
    monkeypatch.setattr('training.plateau.evaluate_checkpoint',evaluate)
    controller=PlateauController(tmp_path,['cramped_room'],policy=policy)
    assert not controller.scan(250)  # Do not stop at historical plateau before the recovery.
    assert len(controller.history)==5
    controller.publish(True)
    report=json.loads((tmp_path/'selection.json').read_text())
    assert report['frozen'] and report['selected']['iteration']==250
    again=PlateauController(tmp_path,['cramped_room'],policy=policy)
    assert not again.scan(250) and evaluate.call_count==5
    with pytest.raises(ValueError):again.scan(200)
    with pytest.raises(ValueError):PlateauController(tmp_path,['cramped_room'],policy={**policy,'min_delta':3.})
    Path(report['selected']['checkpoint']['path']).write_bytes(b'changed')
    with pytest.raises(ValueError):PlateauController(tmp_path,['cramped_room'],policy=policy)


def test_live_plateau_stops_only_after_patience_and_keeps_actual_best(tmp_path,monkeypatch):
    from training.plateau import PlateauController
    policy={'enabled':True,'early_stopping':True,'interval':50,'min_iterations':200,
            'patience':3,'min_delta':2.,'episodes':2,'validation_seed':100000,'horizon':4}
    for i in (50,100,150,200):
        p=tmp_path/f'checkpoint_{i:06d}'/f'checkpoint-{i}';p.parent.mkdir();p.write_bytes(b'x')
    values=iter([100,101,100.5,99])
    monkeypatch.setattr('training.plateau.evaluate_checkpoint',lambda *a:{'macro':next(values)})
    controller=PlateauController(tmp_path,['cramped_room'],policy=policy)
    assert not controller.scan(150)
    assert controller.scan(200)
    controller.publish(True)
    report=json.loads((tmp_path/'selection.json').read_text())
    assert report['selected']['iteration']==100 and report['plateau_detected']


def test_live_plateau_does_not_apply_selfplay_objective_to_bc_or_greedy(tmp_path):
    from training.plateau import controller_for
    assert controller_for(tmp_path,'cramped_room','bc',.5) is None
    assert controller_for(tmp_path,'cramped_room','greedy',1.) is None


def test_ordinary_trainer_stops_resumed_plateau_without_sampling_or_overwriting(tmp_path,monkeypatch):
    import training.train_agent as train
    from training.plateau import PlateauController
    directory=tmp_path/'run'
    directory.mkdir()
    settings,manifest,budget=train.resolve_run_settings('ppo_sp','cramped_room','ppo',0.,profile='custom',
        num_iters=650,num_workers=0,seed=0,use_lstm=False,frame_stack=4,train_batch_size=400,sgd_minibatch_size=200)
    train.write_run_config(directory,manifest,budget)
    for i in (50,100,150,200):
        p=directory/f'checkpoint_{i:06d}'/f'checkpoint-{i}';p.parent.mkdir();p.write_bytes(str(i).encode())
    policy={'enabled':True,'early_stopping':True,'interval':50,'min_iterations':200,
            'patience':3,'min_delta':2.,'episodes':1,'validation_seed':100000,'horizon':4}
    values=iter([100,101,100,99])
    monkeypatch.setattr('training.plateau.evaluate_checkpoint',lambda *a:{'macro':next(values)})
    monkeypatch.setattr('training.plateau.controller_for',lambda *a:PlateauController(directory,['cramped_room'],policy=policy))
    trainer=SimpleNamespace(iteration=200,_counters={'num_env_steps_sampled':80000},train=Mock(),stop=Mock())
    monkeypatch.setattr(train,'build_trainer',lambda **kwargs:(trainer,{}))
    monkeypatch.setattr(train,'restore_training_checkpoint',lambda *a:None)
    monkeypatch.setattr(train.TrainingCallbacks,'on_train_result',lambda *a,**kw:None)
    monkeypatch.setattr(train,'save_training_checkpoint',Mock(side_effect=AssertionError('Must not overwrite saved weights')))
    monkeypatch.setattr(train,'update_status',lambda *a:None)
    monkeypatch.setattr(train.ray,'is_initialized',lambda:False)
    chosen=train.train_single_layout(out_dir=directory,**{k:v for k,v in settings.items() if k!='profile'},profile='custom')
    assert chosen.name=='checkpoint_000200'
    trainer.train.assert_not_called();trainer.stop.assert_called_once()
    metadata=json.loads((directory/'metadata.json').read_text())
    assert metadata['status']=='early_stopped' and metadata['current_iter']==200
    assert metadata['total_iters']==650 and metadata['environment_steps']==80000
    assert json.loads((directory/'selection.json').read_text())['selected']['iteration']==100
    train.train_single_layout(out_dir=directory,**{k:v for k,v in settings.items() if k!='profile'},profile='custom')
    trainer.train.assert_not_called()  # A restart cannot silently resume a stopped run.


def test_multiseed_passes_explicit_fixed_budget_flag(tmp_path):
    from training.run_multiseed import parse_args,build_seed_command
    args=parse_args(['--name','example','--fixed-budget'])
    command=build_seed_command(python_bin='python',seed=0,out_dir=tmp_path,args=args)
    assert '--fixed-budget' in command


def test_fixed_budget_excludes_default_controller(tmp_path,monkeypatch):
    from training.plateau import controller_for
    monkeypatch.setenv('OVERCOOKED_FIXED_BUDGET','1')
    assert controller_for(tmp_path,'cramped_room','ppo',0.) is None

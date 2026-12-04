"""Run one explicitly requested, isolated research job; never attach to live training."""
from __future__ import annotations
import argparse
import fcntl
import json
from pathlib import Path
import tempfile
import time
from training.research_protocol import ROOT, load_plan, validate_plan, digest, write_json, job_identity, source_hashes
from evaluation.checkpoint_selection import SelectionTracker, evaluate_policy, game_seeds, checkpoint_source


def run_job(plan, job_id, *, root=ROOT):
    validate_plan(plan)
    if plan['source_sha256']!=source_hashes():raise ValueError('Training implementation changed after planning; review and create a new plan')
    jobs=[j for j in plan['jobs'] if j['id']==job_id]
    if len(jobs)!=1:raise ValueError('Select exactly one job ID from the validated plan')
    job=jobs[0];directory=(Path(root)/job['out_dir']).resolve()
    if not directory.is_relative_to((Path(root)/'models').resolve()):raise ValueError('Output escaped models')
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'research.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=job_identity(plan,job)
        identity_path=directory/'research_config.json'
        if identity_path.exists():
            if json.loads(identity_path.read_text())!=identity:raise ValueError('Existing research configuration differs; choose a new output family')
        elif list(directory.glob('checkpoint_*')):
            raise ValueError('Refusing to adopt checkpoints without research provenance')
        write_json(identity_path,identity)
        status_path=directory/'training_status.json'
        if status_path.exists() and json.loads(status_path.read_text()).get('status') in ('completed','early_stopped'):
            return json.loads(status_path.read_text())
        # Deliberately local status only: this runner never rewrites results/training_status.json.
        write_json(status_path,{'status':'initializing','job_id':job_id})
        from training.train_agent import build_trainer, save_training_checkpoint, restore_training_checkpoint
        from human_aware_rl.rllib.rllib import TrainingCallbacks
        import ray
        if ray.is_initialized():raise RuntimeError('Research runner requires a fresh process, not an existing training runtime')
        ray.init(address='local',num_cpus=max(1,job['num_workers']+1),num_gpus=0,include_dashboard=False,
                 log_to_driver=False,_temp_dir=tempfile.mkdtemp(prefix='oc-study-',dir='/tmp'))
        trainer=None
        try:
            options={'training_layouts':job['training_layouts'],'pad_single_layout':job['pad_single_layout'],
                     'repeat_current_frame':job['repeat_current_frame']}
            trainer,_=build_trainer(recipe='ppo_sp',layout_name=job['layout'],partner_type='ppo',partner_prob=0.,
                num_workers=job['num_workers'],out_dir=directory,use_lstm=False,frame_stack=job['frame_stack'],
                train_batch_size=job['train_batch_size'],sgd_minibatch_size=job['sgd_minibatch_size'],
                seed=job['seed'],profile='custom',research_options=options,
                reward_shaping_horizon=min(5000000,int(job['iterations']*job['train_batch_size']*.8)))
            for key,value in plan['learning'].items():
                if trainer.config[key]!=value:raise ValueError(f'Learner setting drifted: {key}')
            checkpoints=sorted(p for p in directory.glob('checkpoint_*') if p.is_dir())
            if checkpoints:restore_training_checkpoint(trainer,checkpoints[-1])
            TrainingCallbacks().on_train_result(trainer, {'timesteps_total': trainer._counters.get('num_env_steps_sampled',0)})
            state_path=directory/'selection_state.json'
            tracker=SelectionTracker(plan['selection'],json.loads(state_path.read_text()) if state_path.exists() else None)
            if tracker.state['last_iteration']>trainer.iteration:raise ValueError('Selection history is ahead of checkpoint')
            evaluation=plan['evaluation'];seeds=game_seeds(evaluation['validation_seed'],evaluation['validation_episodes'],evaluation['seed_stride'])
            def validate_checkpoint(checkpoint):
                # Evaluation must not consume the training driver's Python/NumPy RNG streams.
                import random
                import numpy as np
                python_rng,numpy_rng=random.getstate(),np.random.get_state()
                try:score=evaluate_policy(trainer.get_policy('ppo'),job['training_layouts'],seeds,evaluation['horizon'])
                finally:random.setstate(python_rng);np.random.set_state(numpy_rng)
                source=checkpoint_source(checkpoint/f'checkpoint-{trainer.iteration}')
                stop=tracker.observe(trainer.iteration,score['macro'],source)
                write_json(directory/f'validation_{trainer.iteration:06d}.json',{'checkpoint':source,'validation':score})
                write_json(state_path,tracker.state)
                publish(False)
                return stop
            def publish(frozen):
                best=tracker.state['best']
                write_json(directory/'selection.json',{'frozen':frozen,'protocol_sha256':digest(identity),
                    'selected':{'checkpoint':best['checkpoint'],'validation':{'macro':best['score']},'iteration':best['iteration']},
                    'validation_layouts':job['training_layouts'],'test_layouts':job['test_layouts'],'validation_seeds':seeds,'horizon':evaluation['horizon'],
                    'rule':'best macro validation return; patience anchor uses min_delta; earliest tie wins'})
            stop=(plan['selection']['early_stopping'] and tracker.state['last_iteration']>=plan['selection']['min_iterations'] and tracker.state['stale_checks']>=plan['selection']['patience'])
            if checkpoints and trainer.iteration>tracker.state['last_iteration']:
                stop=validate_checkpoint(checkpoints[-1])
            current=int(trainer.iteration)
            while current<job['iterations'] and not stop:
                started=time.monotonic();result=trainer.train();current=int(trainer.iteration)
                reward=float(result['custom_metrics']['sparse_reward_mean'])
                write_json(status_path,{'status':'training','job_id':job_id,'current_iter':current,
                    'total_iters':job['iterations'],'reward_mean':reward,'reward_metric':'sparse_reward_mean',
                    'environment_steps':int(trainer._counters['num_env_steps_sampled'])})
                print(f"[{job_id} {current}/{job['iterations']}] Reward: {reward:.2f} ({time.monotonic()-started:.1f}s)",flush=True)
                if current % plan['selection']['interval']==0 or current==job['iterations']:
                    stop=validate_checkpoint(save_training_checkpoint(trainer,directory))
            sampled=int(trainer._counters['num_env_steps_sampled'])
            if sampled!=current*job['train_batch_size']:raise RuntimeError('Actual sampling budget differs from declared batch budget')
            publish(True)
            state='early_stopped' if current<job['iterations'] else 'completed'
            metadata={'status':state,'recipe':'ppo_sp','layout_name':job['layout'],'training_layouts':job['training_layouts'],
                'test_layouts':job['test_layouts'],'current_iter':current,'total_iters':job['iterations'],
                'environment_steps':sampled,'frame_stack':job['frame_stack'],'use_lstm':False,
                'selected_checkpoint':tracker.state['best'],'selection_file':str(directory/'selection.json'),
                'profile':'custom','protocol_sha256':digest(identity),
                'parameter_count':int(trainer.get_policy('ppo').model.base_model.count_params()),
                'frozen_learning_settings':plan['learning'], 'source_sha256':plan['source_sha256']}
            write_json(directory/'metadata.json',metadata);write_json(status_path,metadata)
            return metadata
        except BaseException:
            write_json(status_path,{'status':'interrupted','job_id':job_id,'message':'Checkpoints retained; resume with the identical plan.'})
            raise
        finally:
            if trainer is not None:trainer.stop()
            ray.shutdown()  # This process owns only the private runtime created above.


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--job-id',required=True);a=p.parse_args()
    print(json.dumps(run_job(load_plan(a.plan),a.job_id),indent=2))

if __name__=='__main__':main()

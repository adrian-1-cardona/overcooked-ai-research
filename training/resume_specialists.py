"""Resume the existing specialist seeds after login/reboot; retain finished seeds."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'results/ppo_fr_self_ms_resume'
MANIFEST = ROOT / 'models/ppo_fr_self_ms_multiseed_manifest.json'


def main():
    with (DIRECTORY / 'runner.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Resume runner already active.', flush=True)
            return
        manifest = json.loads(MANIFEST.read_text())
        assert manifest['seeds'] == [0, 1, 2, 3, 4]
        assert manifest['recipe'] == 'ppo_sp' and manifest['layout'] == 'all_layouts'

        def save():
            temporary = MANIFEST.with_suffix('.resume.tmp')
            temporary.write_text(json.dumps(manifest, indent=2) + '\n')
            temporary.replace(MANIFEST)

        for seed in manifest['seeds']:
            directory = Path(manifest['seed_dirs'][str(seed)])
            expected = ROOT / 'models' / f'ppo_fr_self_ms_seed{seed}'
            assert directory == expected
            metadata_file = directory / 'metadata.json'
            metadata = json.loads(metadata_file.read_text()) if metadata_file.exists() else {}
            if metadata.get('status') == 'early_stopped':
                manifest['status'][str(seed)] = 'completed_adaptive_pilot'
                save()
                print(f'[ResumeRunner] Seed {seed} plateau-stopped; retained selected checkpoints.', flush=True)
                continue
            if (metadata.get('current_iter') == 3250 and metadata.get('total_iters') == 3250
                    and metadata.get('environment_steps') == 41600000):
                manifest['status'][str(seed)] = 'completed'
                save()
                print(f'[ResumeRunner] Seed {seed} already complete; left untouched.', flush=True)
                continue
            command = [sys.executable, '-u', '-m', 'training.train_agent',
                       '--recipe', 'ppo_sp', '--layout', 'all_layouts',
                       '--out-dir', str(directory), '--seed', str(seed),
                       '--profile', 'custom', '--no-lstm', '--frame-stack', '4',
                       '--iters', '650', '--num-workers', '4',
                       '--train-batch-size', '12800', '--sgd-minibatch-size', '2000']
            manifest['status'][str(seed)] = 'running'
            save()
            print(f'[ResumeRunner] Starting/resuming seed {seed}: {command}', flush=True)
            result = subprocess.run(command, cwd=ROOT)
            if result.returncode:
                manifest['status'][str(seed)] = f'failed ({result.returncode})'
                save()
                raise SystemExit(result.returncode)
            manifest['status'][str(seed)] = 'completed'
            save()
            print(f'[ResumeRunner] Seed {seed} completed.', flush=True)
        print('[ResumeRunner] All five seeds complete. BC remains cancelled; no further queue is launched.', flush=True)


if __name__ == '__main__':
    main()

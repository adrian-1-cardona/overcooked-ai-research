# Universal Companion (UC) — IEEE CoG 2027 Research & Publication Plan

Recorded December 1, 2026. Updated December 2, 2026 after the first two UC seed evaluations.

## 1. What Training Seeds Are (and Why 5 Seeds Matter)

- **Evaluation episodes (`--episodes 100`):** Play 100 games using **one** fixed trained model. This measures **game-to-game randomness** for a single trained policy.
- **Training seeds (`--seed 0 1 2 3 4`):** Train **5 separate models from scratch**, each with different random initial neural-network weights and different random exploration trajectories.
  - Why it matters: Two independent runs with identical hyperparameters can converge to different scores or different conventions (for example, on `counter_circuit_o_1order`, one seed may learn a rotating loop while another learns a lane-passing split).
  - What it gives you for a paper: **Mean ± standard deviation across 5 independent training runs**, providing evidence about reproducibility and sensitivity to training randomness; five seeds are not statistical proof or a universal venue requirement.

---

## 2. Honest Assessment: Is `UC (PPO + fr=4)` + `PPO (fr=4)` Enough for IEEE CoG 2027?

- **Why `UC (PPO + fr=4)` + `PPO (fr=4)` is a great starting pair:**
  - `PPO (fr=4)` (5 layout specialists with 4-frame stacking) tests whether temporal history (`k=4`) improves over the matched `ppo[new]` (`k=1`, `244.84`) and bundled `ppo[self]` (`249.12`) baselines.
  - `UC (PPO + fr=4)` (1 shared network across `all_layouts_padded`) tests whether a single generalist policy can match 5 separate specialists.
- **Honest verdict:** *No paper can be 100% guaranteed acceptance at a peer-reviewed venue*, and **just** running `UC (fr=4)` + `PPO (fr=4)` in pure self-play is **not enough on its own** for IEEE CoG 2027, because reviewers will immediately ask:
  1. **Where is the "Companion" (partner adaptation)?** Pure self-play `UC` only ever plays itself; it can still collapse in cross-play (like `forced_coordination` = `51.4` and `counter_circuit` = `0.0`).
  2. **Does `UC` generalize to *unseen* layouts?** Training on all 5 layouts measures performance on the training kitchens; it does not establish zero-shot transfer to a new kitchen.
  3. **Did `fr=4` actually cause the gain?** Without `UC (k=1)` vs. `UC (k=4)`, you cannot isolate frame stacking from padding/LSTM.
  4. **Statistical rigor:** Our protocol uses **5 independent training seeds** (mean ± std) to measure training variability.

---

## 3. What Makes It Strong & Competitive for IEEE CoG 2027

IEEE Conference on Games (CoG) is a great fit for Overcooked-AI if you include these 5 pillars:

1. **Verified Baseline Replication (already done):**
   - `ppo[new]` (`244.84`) vs. `ppo[self]` (`249.12`) over 100 episodes/layout supports reproduction of the bundled baseline; it does not prove the pipeline is bug-free or reproduce every result in the original paper.
2. **Specialist vs. Generalist (`PPO fr=4` vs. `UC fr=4`):**
   - Shows whether 1 shared padded network (`UC`) matches 5 separate specialists.
3. **Partner Diversity in `UC` (`UC + BC / 50-50`):**
   - Directly targets the original Overcooked paper's future work: a single companion that adapts to diverse/human-like partners without self-play convention collapse.
4. **Leave-One-Layout-Out Zero-Shot Transfer + `k=1` vs. `k=4` Ablation:**
   - Train `UC` on 4 layouts and test zero-shot on the unseen 5th layout; compare `k=1` vs. `k=4` with matched batches (`12,800` environment steps), feedforward architecture settings, and 5 seeds. Changing frame count changes input-channel parameter count, which must be disclosed.
5. **5 Training Seeds + Unseen Partner / Human Evaluation:**
   - Run **5 seeds** (`0, 1, 2, 3, 4`) per condition (`training.run_multiseed`), evaluate 100 episodes/pair (`evaluation.aggregate_seeds`), and test against unseen partners (`ppo[self]`, `greedy`, held-out `BC`, and ideally a small human-AI GUI study).

---

## 4. Current evidence and remaining completion criteria

The research question is: **Can one shared agent coordinate across multiple
kitchens and unfamiliar partners while approaching kitchen-specific specialists?**
No result or conference acceptance is guaranteed by completing training alone.

### Verified interim result (December 2, 2026)

Completed UC training seeds 0 and 1 were each evaluated for 100 games in each
of five kitchens (1,000 games total, 400 steps/game). Macro sparse return is
**130.12 ± 2.09 across two training seeds**. Mean kitchen returns are 211.3
(Cramped Room), 439.1 (Asymmetric Advantages), 0.1 (Coordination Ring), 0.1
(Forced Coordination), and 0.0 (Counter Circuit). UC is not yet reliable across
all five kitchens. These are self-play results, not unseen-partner results.

The raw episodes, summary, checkpoint hashes, and validation evidence are in
`results/uc_finished_seeds_self_play*`, `results/uc_batched_evaluation_parity.json`,
and `results/uc_padding_parity_check.json`. The corrected adapter preserves the
urgency plane on padded tiles during the final 39 steps. Ten reference games
(two training seeds × five kitchens) matched the original evaluator's action
sequences; the final batch also matched their scores and collision counts.

### Work after the current training finishes

| Stage | Completion criterion | Current state |
| --- | --- | --- |
| Step 1: self-play comparison | Both five-seed conditions finish; evaluate every kitchen, self-play and both seat orders with test partners; report per-kitchen and macro seed statistics | Training running; only UC seeds 0–1 evaluated |
| Step 2: partner diversity | Five fresh `uc_fr_bc` seeds finish with 50/50 self/BC episodes; evaluate with the same protocol; compare each kitchen and held-out partners against UC self-play | Kitchen-specific BC routing and logging fixed; real 800-step worker training check passed; full experiment queued behind both current experiments |
| Step 3: frame ablation | Five `uc_k1_bc` seeds finish with all other settings matched; compare k=1 and k=4 across kitchens/partners | Commands prepared; full experiment not started |
| Step 4: unseen kitchen | Implement explicit training-kitchen selection; for each of five held-out kitchens, train on the other four with five seeds and evaluate without further training on the held-out kitchen | Launcher support and experiments remain to be implemented |
| Step 5: companion evidence | Freeze test partner identities independently of training BC partners; test both seats; define human-study protocol, consent and applicable institutional review before recruiting | Held-out partner split and human study remain outstanding |

Before calling Step 2 successful, inspect per-kitchen rewards and kitchen/partner
sampling fractions in `logs/result.json`. The aggregate score must not conceal
continued failure on Coordination Ring, Forced Coordination, or Counter Circuit.
Evaluate completed BC seeds as a diagnostic before committing to further expensive
conditions; define any changes as new experiments rather than overwriting runs or
selecting only favorable seeds. Report negative results and all planned seeds.

The specialist set receives five separate training budgets; a UC seed receives
one shared budget. Report environment steps and learning-agent steps, elapsed
compute, parameter counts, and the total storage of five specialists versus one
UC. Include an equal-total-experience comparison before attributing any score
difference solely to sharing one model. Keep evaluation seeds, horizon, cooking
rules, and checkpoint selection consistent across conditions. Summaries must
verify complete episode/layout/seat coverage and report the actual training-seed
count; the aggregator now rejects incomplete or duplicate games, mixed rules, and
mismatched checkpoint identities before writing a summary. Checkpoint files are ignored by Git: preserve completed models
separately and verify their recorded hashes before later evaluations.

The current jobs remain running. A local dependency-gated Step 2 queue is now
configured to wait for all five seeds of both current experiments and their final
checkpoints, then train five UC+BC seeds sequentially and evaluate all 12,500
self-play/cross-play games. Installation and recovery details are in
`training/README.md`, under Automatic Step 2 queue. Runtime status is recorded in
`results/uc_fr_bc_pipeline/status.json`. Do not start the manual Step 2 command
alongside the queued job. The queue does not schedule the k=1 ablation, held-out
kitchen experiments, or a human study. Step 2 is complete only after its full
training and validated evaluation, not after the short check.

## 5. Copy-Pasteable Commands (5-Seed Runner & Aggregator)

### Train 5 seeds of `UC` (`all_layouts_padded`, `frame_stack=4`, `50/50 self+BC`)
```bash
overcooked-agent-eval/.venv/bin/python -u -m training.run_multiseed \
  --name uc_fr_bc \
  --seeds 0 1 2 3 4 \
  --recipe ppo_bc \
  --all-padded \
  --frame-stack 4 \
  --iters 650 \
  --profile custom --no-lstm \
  --train-batch-size 12800 \
  --sgd-minibatch-size 2000 \
  --num-workers 4
```

### Train 5 seeds of `UC` (`k=1` ablation, `50/50 self+BC`)
```bash
overcooked-agent-eval/.venv/bin/python -u -m training.run_multiseed \
  --name uc_k1_bc \
  --seeds 0 1 2 3 4 \
  --recipe ppo_bc \
  --all-padded \
  --frame-stack 1 \
  --iters 650 \
  --profile custom --no-lstm \
  --train-batch-size 12800 \
  --sgd-minibatch-size 2000 \
  --num-workers 4
```

### Train 5 seeds of `UC` (`frame_stack=4`, pure self-play baseline)
```bash
overcooked-agent-eval/.venv/bin/python -u -m training.run_multiseed \
  --name uc_fr_self \
  --seeds 0 1 2 3 4 \
  --recipe ppo_sp \
  --all-padded \
  --frame-stack 4 \
  --iters 650 \
  --profile custom --no-lstm \
  --train-batch-size 12800 \
  --sgd-minibatch-size 2000 \
  --num-workers 4
```

### Evaluate & aggregate across all 5 seeds (100 episodes/pair/layout)
```bash
overcooked-agent-eval/.venv/bin/python -u -m evaluation.aggregate_seeds \
  --name uc_fr_bc \
  --seeds 0 1 2 3 4 \
  --partners ppo_sp greedy \
  --episodes 100
```
Outputs per-layout and macro **mean ± std across seeds** to `results/<name>_multiseed_summary.csv`.

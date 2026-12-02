# Universal Companion (UC) — IEEE CoG 2027 Research & Publication Plan

Recorded December 1, 2026.

## 1. What Training Seeds Are (and Why 5 Seeds Matter)

- **Evaluation episodes (`--episodes 100`):** Play 100 games using **one** fixed trained model. This measures **game-to-game randomness** for a single trained policy.
- **Training seeds (`--seed 0 1 2 3 4`):** Train **5 separate models from scratch**, each with different random initial neural-network weights and different random exploration trajectories.
  - Why it matters: Two independent runs with identical hyperparameters can converge to different scores or different conventions (for example, on `counter_circuit_o_1order`, one seed may learn a rotating loop while another learns a lane-passing split).
  - What it gives you for a paper: **Mean ± standard deviation across 5 independent training runs**, proving your results are reproducible and not a single lucky seed.

---

## 2. Honest Assessment: Is `UC (PPO + fr=4)` + `PPO (fr=4)` Enough for IEEE CoG 2027?

- **Why `UC (PPO + fr=4)` + `PPO (fr=4)` is a great starting pair:**
  - `PPO (fr=4)` (5 layout specialists with 4-frame stacking) tests whether temporal history (`k=4`) improves over the matched `ppo[new]` (`k=1`, `244.84`) and bundled `ppo[self]` (`249.12`) baselines.
  - `UC (PPO + fr=4)` (1 shared network across `all_layouts_padded`) tests whether a single generalist policy can match 5 separate specialists.
- **Honest verdict:** *No paper can be 100% guaranteed acceptance at a peer-reviewed venue*, and **just** running `UC (fr=4)` + `PPO (fr=4)` in pure self-play is **not enough on its own** for IEEE CoG 2027, because reviewers will immediately ask:
  1. **Where is the "Companion" (partner adaptation)?** Pure self-play `UC` only ever plays itself; it can still collapse in cross-play (like `forced_coordination` = `51.4` and `counter_circuit` = `0.0`).
  2. **Does `UC` generalize to *unseen* layouts?** Training on all 5 layouts only tests multi-task memorization, not zero-shot transfer to a new kitchen.
  3. **Did `fr=4` actually cause the gain?** Without `UC (k=1)` vs. `UC (k=4)`, you cannot isolate frame stacking from padding/LSTM.
  4. **Statistical rigor:** Reviewers expect **5 independent training seeds** (mean ± std), not 1 seed.

---

## 3. What Makes It Strong & Competitive for IEEE CoG 2027

IEEE Conference on Games (CoG) is a great fit for Overcooked-AI if you include these 5 pillars:

1. **Verified Baseline Replication (already done):**
   - `ppo[new]` (`244.84`) vs. `ppo[self]` (`249.12`) over 100 episodes/layout proves the training/eval pipeline is bug-free.
2. **Specialist vs. Generalist (`PPO fr=4` vs. `UC fr=4`):**
   - Shows whether 1 shared padded network (`UC`) matches 5 separate specialists.
3. **Partner Diversity in `UC` (`UC + BC / 50-50`):**
   - Directly targets the original Overcooked paper's future work: a single companion that adapts to diverse/human-like partners without self-play convention collapse.
4. **Leave-One-Layout-Out Zero-Shot Transfer + `k=1` vs. `k=4` Ablation:**
   - Train `UC` on 4 layouts and test zero-shot on the unseen 5th layout; compare `k=1` vs. `k=4` with identical batch size (`12,000`), network, and 5 seeds.
5. **5 Training Seeds + Unseen Partner / Human Evaluation:**
   - Run **5 seeds** (`0, 1, 2, 3, 4`) per condition (`training.run_multiseed`), evaluate 100 episodes/pair (`evaluation.aggregate_seeds`), and test against unseen partners (`ppo[self]`, `greedy`, held-out `BC`, and ideally a small human-AI GUI study).

---

## 4. Copy-Pasteable Commands (5-Seed Runner & Aggregator)

### Train 5 seeds of `UC` (`all_layouts_padded`, `frame_stack=4`, `50/50 self+BC`)
```bash
overcooked-agent-eval/.venv/bin/python -u -m training.run_multiseed \
  --name uc_fr_bc \
  --seeds 0 1 2 3 4 \
  --recipe ppo_bc \
  --all-padded \
  --frame-stack 4 \
  --iters 650 \
  --train-batch-size 12000 \
  --sgd-minibatch-size 2000 \
  --num-workers 6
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
  --train-batch-size 12000 \
  --sgd-minibatch-size 2000 \
  --num-workers 6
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
  --train-batch-size 12000 \
  --sgd-minibatch-size 2000 \
  --num-workers 6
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

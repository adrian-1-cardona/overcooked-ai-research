# UC research plan and implementation - December 4, 2026

## Current boundaries

The existing PPO pilot retains its optimizer and observation settings, but now adopts the fresh paired statistical stopping policy described in `training/README.md` after a saved-checkpoint restart. Its original budget remains recorded as the maximum; actual steps and `early_stopped` are reported separately. BC training is cancelled; this workflow does not enable its service or queue. Creating a plan or opening Streamlit starts no training. All new experiments use separate output families. The large experiments below are planned, not running.

## Questions and evidence

- Matched baseline replication: `ppo[new]` 244.84 versus bundled `ppo[self]` 249.12 macro self-play points in the recorded 100-game-per-kitchen test. These are separately trained policies.
- All five UC self-play seeds were tested: 135.14 +/- 12.33 sample standard deviation across training seeds; best s2 = 157.08. See `results/uc_all_five_self_play_summary.json` for all kitchens, raw-source hashes and checkpoint identities.
- Independent PPO seeds may learn incompatible coordination conventions. We will test whether four-frame history helps with independently trained partners; the hypothesis is not established by self-play.
- Greedy tests have shown no clear frame-stacking benefit so far. Do not generalize this to every training setup or declare significance from a three-game pilot.
- UC is strong on Asymmetric Advantages, reasonable on Cramped Room, and weak on several other kitchens. Padding, unequal per-kitchen experience and shared-network interference are competing explanations.
- A held-out kitchen measures transfer to that particular kitchen. It does not prove universal generalization. Ten seeds are a compute-budget choice, not statistical proof or a venue requirement.

## 1. Names and honest curves

`dashboard/training_curves.py` reads per-model `logs/progress.csv`, labels each seed using `gui/model_catalog.py`, and breaks traces at duplicate/backward counters. Streamlit uses these model-local CSVs, including resumed runs, instead of stitching multiple seeds into a single line. The legacy log reader also separates seed boundaries and restarts.

The long diagonals in the old chart joined iteration 650 to iteration 1 of the next seed. They were plotting artifacts. A smaller within-run decline still needs independent evaluation. The dashed developer reference is labeled as a separate test mean, not a training target. Environment steps are the default horizontal axis; iteration remains available.

## 2. Saved checkpoints, validation and stopping

`evaluation/checkpoint_selection.py` evaluates saved policies on validation games, freezes the selected checkpoint's path and SHA-256, and performs a separate final test. It refuses overlapping validation/test seeds, changed weights and overwriting a final test. Retrospective checkpoint studies are explicitly labeled pilots.

```bash
# Example only: choose a completed pilot and a new output directory.
python -m evaluation.checkpoint_selection select \
  --run-dir models/ppo_fr_self_ms_seed0/cramped_room \
  --layouts cramped_room --episodes 50 \
  --output results/pilot_checkpoint_study/selection.json
python -m evaluation.checkpoint_selection test \
  --selection results/pilot_checkpoint_study/selection.json \
  --episodes 100 --output results/pilot_checkpoint_study/final_test.json
```

`training/research_runner.py` provides prospective validation every 50 updates. Proposed pilot settings are minimum 200 updates, patience of four validation checks, and a two-point meaningful-improvement threshold. These are configurable research choices, not validated recommendations. **Automatic stopping is off in the frozen matched research plans.** Ordinary self-play pilots now enable `paired_confirmation_v2` through `configs/training_plateau.json`: patience requests fresh paired comparisons, and two consecutive checks must support stopping with error spending across repeated looks. The exact meaningful-win bound and approximate paired-t mean-gain bound must both support the decision. See the training README for assumptions and papers. Selection retains the actual highest validation score even when a smaller improvement does not reset patience. Equal scores retain the earlier checkpoint.

The current ordinary PPO pilot adopts stopping at the user's request and is labeled an adaptive-stopping pilot. Its retained checkpoints are all validated through the restored iteration before deciding to stop. The frozen matched experiment plans remain separate and unchanged in stopping policy. Report both the fixed budget and actual steps, and distinguish a validation-selected checkpoint from the final checkpoint. Driver Python/NumPy RNG state is preserved around validation. Restored training counters restore the shaping schedule before collecting another rollout.

## 3. Matched one-frame / four-frame experiment

Validated template: `configs/research/frames_10_seeds.json`.

- Ten seeds per condition, five kitchen-specific networks per seed: **100 networks**, 832 million environment steps at the declared full budget.
- Both conditions use an explicit custom profile, feedforward CNN, 650 updates, 12,800 environment steps per update, 2,000-step minibatches, four workers, self-play and the same frozen PPO settings. The plan records learning settings and implementation hashes.
- The one-frame condition uses 26 channels; four-frame history uses 104. Parameter counts are recorded, not assumed equal.
- An optional `repeat4` condition supplies four copies of the current observation. It matches the four-frame input dimensions without supplying history. Generate a distinct plan with `--repeated-control` to include it.
- Existing pilots are not silently adopted into the main experiment. Their configuration and checkpoint-selection history must match, or they remain pilots.

```bash
python -m training.research_protocol validate --output configs/research/frames_10_seeds.json
# Explicitly runs one job only; never executed by plan/validate:
python -m training.research_runner --plan configs/research/frames_10_seeds.json \
  --job-id 'frames:k1:s0:cramped_room'
```

New model families are `ppo_k1_matched_seedN`, `ppo_fr_k4_matched_seedN` and optional `ppo_repeat4_matched_seedN`. Output collisions with existing pilot families are rejected. Changing a frozen plan or its training implementation requires a reviewed new protocol. Model-local locks prevent duplicate research jobs. Status updates stay model-local and do not overwrite the live pilot's global status.

## 4. Cross-play and reporting

After the selected runs are finished and their selections frozen:

```bash
python -m evaluation.research_grid --plan configs/research/frames_10_seeds.json \
  --layout cramped_room --output results/research_frames/cramped_room.csv
# Resume the same file only if rules and frozen weights match:
python -m evaluation.research_grid --plan configs/research/frames_10_seeds.json \
  --layout cramped_room --output results/research_frames/cramped_room.csv --resume
```

The full two-condition grid is 20 x 20 per kitchen, with both seat orders represented. At 100 episodes per cell across five kitchens, that is **200,000 games**. Bundled reference agents are separate benchmarks, not silently inserted into the 20-model count. Resume validates every saved game identity, seed, horizon and checkpoint before skipping it. A changed policy, incomplete source run or overlapping validation seeds blocks evaluation.

```bash
python -m evaluation.research_report --plan configs/research/frames_10_seeds.json \
  --grids results/research_frames/cramped_room.csv \
          results/research_frames/asymmetric_advantages.csv \
          results/research_frames/coordination_ring.csv \
          results/research_frames/forced_coordination.csv \
          results/research_frames/counter_circuit_o_1order.csv \
  --output results/research_frames/report.json
```

Reports separate self-play from independent-partner cross-play and compute equal-kitchen macro averages. Bootstrap intervals resample training model identities, preserving shared row/column identities within a condition and resampling the two families separately for cross-condition play. They are conditional on the sampled kitchens and partner pools; they are not a claim that all game rows or grid cells are independent. A one-seed pilot cannot estimate seed uncertainty. Partial-kitchen reports require `--pilot` and are labeled accordingly. Report each seed and kitchen, failures, actual compute, parameter counts and both checkpoint-selection rules alongside aggregate results.

## 5. Padding diagnosis

`evaluation/padding_audit.py` compares canonical and padded kitchens under identical actions: full state transitions, rewards, episode endings, both-seat observations and four-frame histories, including late-game urgency planes. It requires no model training or Ray cluster.

```bash
python -m evaluation.padding_audit --output results/research_padding_audit.json
```

Passing this audit establishes parity on the tested trajectories, not that padding has no effect on representation learning. `configs/research/padding_pilot.json` separately compares native versus padded single-kitchen specialists with matched settings. It declares two seeds and 20 networks; it is not running. Test kitchen sampling, practice per kitchen and interference before blaming padding alone.

## 6. Held-out kitchens

`configs/research/heldout_pilot.json` declares two pilot seeds and five folds (10 networks). Each UC network samples only its four declared training kitchens. The fifth kitchen appears only in the final test scope, not validation or early stopping. Canonical evaluation observations are adapted to the saved network's 9 x 5 input. The final-test command defaults to the held-out scope saved in the selection report.

Create another immutable plan for more seeds or different settings. The sampler rejects empty/duplicate kitchen lists, and regression tests confirm the held-out kitchen is never sampled. This tests transfer to these kitchens; a broader claim needs more varied unseen layouts.

## 7. BC and immediate order

The developers' imitation-model assets exist locally and remain available for future work. BC training and the old dependency queue remain cancelled. No BC condition appears in the new plans.

Immediate order: inspect the corrected curves; run a validation-only checkpoint pilot; review stopping thresholds; measure pilot runtime; audit padding; then explicitly launch the agreed matched-seed experiment. Do not use test scores to choose checkpoints, stopping thresholds or hyperparameters.

## References

- Henderson et al. (AAAI 2018), *Deep Reinforcement Learning that Matters*: https://arxiv.org/abs/1709.06560
- Patterson et al. (JMLR 2024), *Empirical Design in Reinforcement Learning*: https://www.jmlr.org/papers/v25/23-0183.html
- Agarwal et al. (NeurIPS 2021), *Deep Reinforcement Learning at the Edge of the Statistical Precipice*: https://arxiv.org/abs/2108.13264
- Cobbe et al. (ICML 2019), *Quantifying Generalization in Reinforcement Learning*: https://proceedings.mlr.press/v97/cobbe19a.html
- Validation checkpoint selection background: https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/additional-guidance

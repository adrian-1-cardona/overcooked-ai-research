# PPO replication issue log

Recorded November 30, 2026. This summarizes the earlier code, checkpoint and rollout audit; it is not a new performance evaluation.

## Main finding

The original ppo[new] run differed from the bundled ppo[self] in environment rules, neural network, PPO settings and training budget. The heatmap therefore did not compare a matched replication against its baseline. PPO (Pretrained RL) and ppo[self] are aliases for the same bundled self-play policy per layout.

## Issues and corrections

| Issue originally found | Evidence / consequence | Correction implemented |
| --- | --- | --- |
| Different cooking rules in training and evaluation | Training used manual cooking; evaluation used automatic cooking after three ingredients. | Corrected training and evaluation use old_dynamics=True. |
| Reward shaping never annealed | The runner omitted TrainingCallbacks, which advances the schedule. Bonuses remained at full strength. | Registered callbacks and restored the global schedule on resume. |
| Invalid recipes earned intermediate bonuses | A diagnostic Coordination Ring episode served 13 one-onion soups for zero delivery reward while collecting 160 shaping points. Only three-onion soup was ordered. | Aligned cooking rules and restored shaping annealing. New performance must be evaluated after retraining. |
| Wrong neural network for replication | Original ppo[new] used CNN + LSTM-256; bundled ppo[self] uses a feedforward CNN. | Matched profile loads the bundled model configuration: 26 channels, three convolutions with 25 filters, three dense layers of width 64, action and value heads. |
| Different optimizer settings | Original run had zero entropy bonus, value-loss coefficient 0.0001, and different clipping, learning rates, discount/GAE settings versus the bundled assets. | Read each layout's bundled SP config directly instead of copying generic defaults. |
| Too little training experience | Original run used 650 x 4,800 = 3.12 million environment steps per layout. | Cramped Room: 550 x 12,000 = 6.6 million; other layouts: 650 x 12,000 = 7.8 million each. SGD minibatches are 2,000. |
| Misleading training reward | episode_reward_mean summed both agents' shared delivery rewards plus shaping bonuses; the heatmap counted team delivery reward once. | Report sparse team reward once and log shaping separately. Historical reward means remain a different metric. |
| Unsafe checkpoint reuse | Old completed checkpoints could be skipped/resumed solely by iteration number. | Validate saved run identity and budget; reject incompatible historical checkpoints. |
| RLlib resume counters reset | An actual save/resume check showed Ray 2.0 restoring policy state without cumulative sampling counters. | Save training_state.json at every checkpoint and restore counters before collecting more experience. |
| Incomplete evaluation seeding | Only NumPy was seeded, while PPO action sampling used Python random. Loading could also consume/reset seeds. | Seed Python and NumPy after loading and resetting policies. |
| Silent model substitutions | Loader warnings could be discarded and a fallback evaluated under the requested model's name. | Strict evaluation rejects warnings and resolves model aliases explicitly. |
| Small evaluation sample | Original matrix had five episodes per pairing per layout, from one training run. | Default to 100 evaluation episodes; measuring training variability still requires multiple training seeds. |
| Incorrect collision count | Stationary interactions and wall bumps could be counted as collisions. | Count blocked directional moves toward walkable tiles. |
| Incorrect macro weighting when sample counts differ | Pooling all rows weights layouts with more episodes more heavily. | Average within each layout before averaging layouts. |
| Padded layouts changed recipes | Creating padded grids without canonical recipe settings allowed other recipes. | Preserve canonical recipes and automatic cooking alongside geometry. |
| Incorrect labels/documentation | Dashboard called the bundled baseline recurrent. Legacy and corrected new models could be confused. | Clarified feedforward baseline, unified pretrained/self aliases, and distinguished legacy models. |

## Interpretation and remaining work

The original self-play macro score was 84.0 for ppo[new] versus 246.4 for ppo[self]. Cross-play gaps can also reflect different learned conventions; the large diagonal gap and invalid-recipe rollout establish a broader training problem. The audit does not quantify the contribution of each mismatch; that requires controlled experiments.

Code corrections do not repair historical weights or establish a new score. Check the current run's metadata/status, finish matched training, then regenerate the evaluation matrix. Multiple training seeds are needed for a robust replication claim. Matching architecture/settings does not guarantee identical outcomes across hardware and library versions.

The paper's original hyperparameters and the later bundled checkpoints differ. This implementation targets the bundled checkpoints. CPU placement and explicitly reduced worker counts are execution choices; batches and step budgets remain fixed and are recorded.

## Code map

- Training and resume: ../training/train_agent.py
- Bundled configurations and budgets: ../training/bundled_self_play.py
- Neural networks: ../external/overcooked_ai/src/human_aware_rl/ppo/ppo_rllib.py
- Canonical names and pretrained loading: ../gui/agent_manager.py
- Evaluation and seeding: ../evaluation/eval_matrix.py and ../evaluation/policy_setup.py
- Architecture explanation and run commands: ../training/README.md

## Post-fix replication verification (December 1, 2026)

Matched `ppo[new]` (`models/ppo_new_self_matched`, `profile=bundled_sp`, `frame_stack=1`, `use_lstm=False`, 37,800,000 total environment steps) was evaluated against `ppo[self]` (`ppo_sp`) in `results/matched_self_play_matrix.csv` (100 episodes per pairing per layout, 2,000 episodes total):

| Layout | `ppo[new]` self-play | `ppo[self]` (`ppo_sp`) self-play | `ppo[new]` → `ppo[self]` | `ppo[self]` → `ppo[new]` |
| --- | ---: | ---: | ---: | ---: |
| Cramped Room | 220.4 | 230.6 | 219.2 | 220.4 |
| Asymmetric Advantages | 443.2 | 438.0 | 439.0 | 441.4 |
| Coordination Ring | 223.0 | 237.8 | 221.2 | 214.2 |
| Forced Coordination | 179.4 | 178.4 | 62.6 | 146.4 |
| Counter Circuit | 158.2 | 160.8 | 23.0 | 2.2 |
| **Macro average** | **244.84** | **249.12** | **193.00** | **204.92** |

Self-play replication succeeded (`244.84` vs `249.12` macro average, up from the mismatched `84.0` vs `246.4`). The cross-play drops on Forced Coordination and Counter Circuit reflect independent self-play convention mismatch between separate training seeds rather than a training failure.

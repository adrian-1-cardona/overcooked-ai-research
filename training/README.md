# PPO training and bundled self-play replication

Choose **Match Bundled Self-Play** in the training screen to train `ppo[new]`.
The command-line equivalent, from the repository root, is:

```bash
overcooked-agent-eval/.venv/bin/python -u -m training.train_agent \
  --recipe ppo_new --layout all_layouts --num-workers 6 --fixed-budget
```

This reads each `Rllib*SP/config.pkl` directly and starts from random weights.
It uses the same upstream RLlib trainer builder as the bundled baseline: a
single-frame 26-channel feedforward CNN, its per-layout optimizer settings,
entropy schedule, reward shaping, and training seed. It does not load pretrained
weights. `--vanilla` with `--recipe ppo_sp`, or `--profile bundled_sp`, selects
the same replication profile.

| Layout | Iterations | Environment steps | Seed | Shaping reaches zero |
| --- | ---: | ---: | ---: | ---: |
| Cramped Room | 550 | 6,600,000 | 40 | 4,500,000 |
| Asymmetric Advantages | 650 | 7,800,000 | 0 | 5,000,000 |
| Coordination Ring | 650 | 7,800,000 | 0 | 5,000,000 |
| Forced Coordination | 650 | 7,800,000 | 30 | 4,000,000 |
| Counter Circuit | 650 | 7,800,000 | 30 | 5,000,000 |

Every batch contains 12,000 environment steps, with 2,000-sample SGD minibatches
and 400-step rollout fragments. The default uses the bundled 30 rollout workers;
the example uses six workers to fit a desktop while preserving these sizes and
the full training budget. Other supported worker counts are 0 (local sampling),
1, 2, 3, 5, 10 and 15. Four workers would overrun these batches, so it is rejected.
Training runs on CPU; this changes hardware placement, not the specified optimizer.
Exact scores are not guaranteed across library versions or hardware.

All-layout replication outputs default to `models/ppo_new_self_matched`, separate from
historical `models/ppo_new_self` weights. `ppo[new]` resolves to the corrected
directory; historical models remain accessible with explicit custom paths and
are labeled legacy in the agent selector. Existing checkpoints cannot be resumed
or skipped unless their saved `run_config.json` agrees. Every checkpoint includes
sampling counters so restarting RLlib preserves the global shaping schedule.
`training_budget.json` records the target budget. An explicit `--iters` override
is allowed for checks, but is marked as not matching the bundled budget.

Both training and matrix evaluation use three-onion recipes and automatic cooking
(`old_dynamics=True`). Padded layouts preserve those rules and recipes too.
Training `reward_mean` now means **team sparse delivery score counted once**;
shaping bonuses are logged separately. Historical reward means used another metric.
Custom experiments anneal shaping to zero within the first 80% of their budget,
capped at five million environment steps; the bundled profile keeps its exact
per-layout shaping horizon.

## Universal companion with BC partners

For padded multi-kitchen training, each BC episode uses the frozen bundled BC
model for the kitchen sampled on reset. Both chef seats are randomized. PPO
keeps one shared policy across kitchens and is the only policy that learns.
The BC input uses the canonical kitchen's feature encoder and planner; PPO
receives the padded spatial encoding with the requested frame history.
Missing or ambiguous BC assets fail before training rather than substituting a
partner. Corrected BC runs have `bc_partner_routing: canonical_layout_v1` in
their configuration and cannot resume earlier BC runs.

The five-seed Step 2 experiment, matching the current self-play runs' explicit
feedforward architecture and 12,800-step batches, is:

```bash
overcooked-agent-eval/.venv/bin/python -u -m training.run_multiseed \
  --name uc_fr_bc --seeds 0 1 2 3 4 --recipe ppo_bc --all-padded \
  --profile custom --no-lstm --frame-stack 4 --partner-prob 0.5 \
  --iters 650 --train-batch-size 12800 --sgd-minibatch-size 2000 \
  --num-workers 4 --max-parallel 1
```

This command starts new training; a successful short validation does not
complete Step 2. Evaluate the finished five seeds separately. The bundled BC
partners used here are training partners and must not also be described as
held-out BC partners in the paper's unseen-partner evaluation.

UC+BC also records kitchen-specific sparse rewards, separate self-play/BC
scores, kitchen sampling fractions, BC episode fraction, and BC seat balance
in `logs/result.json`. Use these to check coverage and detect a kitchen being
masked by a strong overall average. Sparse reward and shaping annealing retain
the same definitions as the self-play comparison.

For the matched frame-history ablation, use a fresh `--name uc_k1_bc` and
`--frame-stack 1`, keeping `--profile custom --no-lstm` and all other settings
the same. The explicit custom profile prevents selecting the separate bundled
self-play replication recipe.

### Automatic Step 2 queue

The per-user macOS background job `org.overcooked.uc-fr-bc-step2` runs
`training.queue_uc_bc`. Install it once with:

```bash
overcooked-agent-eval/.venv/bin/python -m training.install_uc_bc_queue
```

It waits for **all five seeds of both** `uc_fr_self` and `ppo_fr_self_ms` to
finish and for their coordinator processes to exit. It verifies all 30 final
model records, the 650-iteration budgets, sampling/training counters, and final
checkpoint files before starting the five-seed UC+BC command above. Seeds run
sequentially, with four rollout workers. Current training is never terminated.

After all five UC+BC seeds finish and their checkpoints pass the same checks,
the queue runs:

```bash
overcooked-agent-eval/.venv/bin/python -u -m evaluation.aggregate_seeds \
  --name uc_fr_bc --seeds 0 1 2 3 4 --partners ppo_sp greedy \
  --episodes 100 --workers 1 --focus-target --reuse-validated
```

This evaluates five pairings per kitchen and seed: UC+BC self-play, and each
seat order with pretrained self-play PPO and greedy. It verifies all **12,500
games** before reporting per-kitchen and macro means and sample standard
deviations across five training seeds. The BC models used during training are
not labeled held-out partners. Held-out kitchens and human evaluation remain
separate research stages.

Local queue files live in `results/uc_fr_bc_pipeline/`: `plan.json`,
`status.json`, `queue.log`, `queue.err.log`, `training.log`, and `evaluation.log`.
Completed summaries go to `results/uc_fr_bc_multiseed_summary.csv` and its
companion manifest. The plan pins the reviewed source files and bundled BC/PPO
assets. Changed code/assets, failed dependencies, failed subprocesses, or
incomplete results stop the queue and record an error. Completed seed evaluations
are reused only when their rules, episode identities, and checkpoint hashes match.

The job survives closing Codex and runs again at user login; interrupted model
training resumes from verified checkpoints. A file lock and checks for active
coordinators prevent duplicate launches. A recorded failure stays stopped until
reviewed and explicitly retried with `training.queue_uc_bc --retry-failed`.
`caffeinate -i` prevents idle system sleep while the queue is active and releases
that assertion when it exits; manual sleep, shutdown, or closing a laptop lid
can still interrupt progress. The original prerequisites must themselves finish
successfully; this queue does not restart them after a reboot.

Inspect the gate without launching training:

```bash
overcooked-agent-eval/.venv/bin/python -m training.queue_uc_bc --inspect
```

For an interim **self-play-only** evaluation of the two completed feedforward
UC seeds, batch decisions across independent games in one process:

```bash
overcooked-agent-eval/.venv/bin/python -u -m evaluation.batched_self_play \
  --name uc_fr_self --seeds 0 1 --episodes 100 --batch-size 100 \
  --output results/uc_finished_seeds_self_play.csv
```

This preserves separate frame histories and Python action RNGs for each game,
records checkpoint hashes, and saves every completed game group. `--resume`
validates the saved episode identities and checkpoint hashes before continuing.
This is a two-training-seed interim result, not the final five-seed estimate or
an unseen-partner test. The general `evaluation.eval_matrix` runner remains
available for cross-play and recurrent policies.

After baseline replication training, evaluate with:

```bash
overcooked-agent-eval/.venv/bin/python -m evaluation.eval_matrix \
  --agents ppo_new_self_matched ppo_sp --episodes 100 \
  --output results/matched_self_play_matrix.csv
```

To speed up focused evaluations without a full square round-robin, pass
`--self-play-only` for main-diagonal self-play checks or `--row-agents` /
`--col-agents` for rectangular slices (such as `4x1` PPO variants vs `greedy`):

```bash
overcooked-agent-eval/.venv/bin/python -m evaluation.eval_matrix \
  --row-agents ppo_new_self_matched ppo_fr_self ppo_fr_bc ppo_sp \
  --col-agents greedy --episodes 100 \
  --output results/ppo_vs_greedy.csv
```

The benchmark evaluates both seat orders, seeds Python and NumPy after policy
loading/reset, and fails on missing models or loader warnings. CSV rows record
the episode seed, horizon and cooking rules; a companion manifest records the
evaluation settings. `collisions` counts blocked directional moves toward walkable
tiles, excluding interactions and wall bumps. The dashboard first averages within
each layout, then gives layouts equal weight. Repeated evaluation episodes measure
rollout variation for fixed trained policies; repeat training with `--seed` overrides
to measure training-seed variation. Existing result CSVs are historical and need
to be regenerated before drawing conclusions about corrected training.

## Policy names, neural networks, and code map

**`PPO (Pretrained RL)` and `ppo[self]` are the same bundled self-play policy.**
The GUI now calls it `ppo[self] (Pretrained RL)`. Its internal dropdown value is
`ppo`; benchmarks also accept `ppo_sp`. Both names, including literal bracketed
forms such as `ppo[pretrained RL]`, enter the same loader, select the same
`Rllib<Layout>SP` directory, and share the cached policy for that layout. Wrappers
remain separate for each chef's seat. The policy is stochastic, so identical
weights do not imply identical actions in different seats or unseeded games.

| Name | What it represents | Network |
| --- | --- | --- |
| `ppo[self]`, Pretrained RL | Bundled pretrained self-play weights, one model per layout | Feedforward CNN, 26 input channels |
| `ppo[new]` | Fresh replication using the bundled configuration, saved separately | Same feedforward CNN, 26 input channels |
| `ppo[new] (legacy)` | Earlier mismatched run in `models/ppo_new_self` | CNN + LSTM-256, 26 input channels |
| `ppo[fr,self]`, `ppo[fr,bc]` | Existing custom frame-stacked experiments | CNN + LSTM-256, 104 input channels |

PPO is the optimization algorithm. The neural network is an actor-critic CNN
implemented with TensorFlow/Keras as `RllibPPOModel`:

```text
Full kitchen state, encoded for the acting chef: W x H x 26
  -> Conv2D: 25 filters, 5 x 5 kernel, same padding, LeakyReLU
  -> Conv2D: 25 filters, 3 x 3 kernel, same padding, LeakyReLU
  -> Conv2D: 25 filters, 3 x 3 kernel, valid padding, LeakyReLU
  -> Flatten
  -> Dense(64) + LeakyReLU, repeated three times
     -> Dense(6): action logits -> softmax probabilities for sampling
     -> Dense(1): state-value estimate for PPO training
```

The six actions are up, down, left, right, stay, and interact. Both chefs share
the policy's weights during self-play, but receive separate encodings with their
own player features first. Width and height follow the layout; Cramped Room is
`(5, 4, 26)`. The 26 spatial channels encode player positions/orientations,
terrain, objects, pot contents/cooking state, and time urgency. The baseline and
corrected replication have no LSTM. Frame-stacking experiments concatenate four
encodings to 104 channels; the optional recurrent implementation is
`RllibLSTMPPOModel` with a 256-unit LSTM after the dense layers.

The PPO entry in the training screen identifies a policy type, not a warm start
from bundled weights. Fresh runs initialize their own network. A resume restores
only a compatible checkpoint from that run's output directory.

| Responsibility | Code location |
| --- | --- |
| GUI labels, canonical aliases, bundled model cache and SP loader | [`gui/agent_manager.py`](../gui/agent_manager.py), [`gui/app.py`](../gui/app.py) |
| Neural network layers | [`RllibPPOModel` and `RllibLSTMPPOModel`](../external/overcooked_ai/src/human_aware_rl/ppo/ppo_rllib.py) |
| 26-channel state encoder and game rules | [`overcooked_mdp.py`](../external/overcooked_ai/src/overcooked_ai_py/mdp/overcooked_mdp.py) |
| Bundled source paths, per-layout hyperparameters, seeds, budget and run guards | [`training/bundled_self_play.py`](bundled_self_play.py) |
| Training entry point, checkpoint/resume, progress and sparse reward reporting | [`training/train_agent.py`](train_agent.py) |
| Upstream trainer builder, shared policy and annealing callbacks | [`human_aware_rl/rllib/rllib.py`](../external/overcooked_ai/src/human_aware_rl/rllib/rllib.py) |
| Custom environment and four-frame histories | [`training/env_wrapper.py`](env_wrapper.py) |
| Checkpoint restoration and inference history adapter | [`training/checkpoint_policy.py`](checkpoint_policy.py), [`training/frame_stacked_agent.py`](frame_stacked_agent.py) |
| Matrix episodes, paired seeds and strict model loading | [`evaluation/eval_matrix.py`](../evaluation/eval_matrix.py), [`evaluation/policy_setup.py`](../evaluation/policy_setup.py) |
| Heatmap labels and macro averages | [`dashboard/coordination_matrix.py`](../dashboard/coordination_matrix.py) |

Bundled configs and weights live under
`external/overcooked_ai/src/overcooked_demo/server/static/assets/agents/Rllib<Layout>SP/`:
`config.pkl` holds the settings and `agent/checkpoint-*` holds trained weights.
For example, Cramped Room uses `RllibCrampedRoomSP/agent/checkpoint-550`.
Corrected all-layout runs save one checkpoint tree per layout under
`models/ppo_new_self_matched/<layout>/`. Config identity, budget and model metadata
are recorded alongside each run; sampling counters are saved inside each checkpoint.

## Custom frame-stacking experiments

`OvercookedPartnerMultiAgent` supplies a configurable number of PPO frames (default four),
concatenated along the last axis, oldest first. Each PPO seat owns a bounded
FIFO history. Reset discards the previous episode and repeats the initial
frame four times. The base encoder remains `(W, H, 26)`; PPO observations and
their Box bounds are `(W, H, 104)`. Greedy continues using the raw game state,
and BC continues using its 96-feature vector.

The convolutional model takes its shape from the observation space. Custom
checkpoint playback uses the same four-frame history, advancing once per
simulation timestep. Custom checkpoint loading restores each saved input specification, so older
26-channel checkpoints remain usable alongside new 104-channel checkpoints;
bundled pretrained PPO and BC agents use their existing loader.

From the repository root, using the project environment:

```bash
overcooked-agent-eval/.venv/bin/python -u -m training.train_agent \
  --recipe ppo_greedy --layout cramped_room --iters 650 --num-workers 4 \
  --out-dir results/frame_stacking/ppo_greedy
overcooked-agent-eval/.venv/bin/python -u -m training.train_agent \
  --recipe ppo_sp --layout cramped_room --iters 650 --num-workers 4 \
  --out-dir results/frame_stacking/ppo_sp
```

Each output directory contains RLlib metrics in `logs/`, its own
`training_status.json`, checkpoints every 50 iterations, and a final checkpoint
with `metadata.json`. The shared GUI status shows the latest reporting run.
Generated frame-stacking results are ignored by Git.

`./run_tests.sh` checks FIFO ordering, reset padding, all five benchmark maps,
independent seats and environments, unchanged partner inputs, and checkpoint
playback.

The history follows the temporal-input approach of
[Mnih et al. (2013)](https://arxiv.org/abs/1312.5602) and
[Mnih et al. (2015)](https://www.nature.com/articles/nature14236), with the
reset/FIFO/channel-concatenation pattern used in
[OpenAI Baselines](https://github.com/openai/baselines/blob/master/baselines/common/atari_wrappers.py).

## Reference map

- **Mnih et al. (Nature 2015)** — `training/env_wrapper.py` gives PPO four observations along the channel axis; this supplies recent movement context for the coordination experiment ([paper](https://www.nature.com/articles/nature14236), [free PDF](https://storage.googleapis.com/deepmind-media/dqn/DQNNaturePaper.pdf)).
- **Mnih et al. (2013)** — the same wrapper supplies a short history to the convolutional policy, letting this experiment study temporal inputs without adding recurrent layers ([paper](https://arxiv.org/abs/1312.5602)).
- **Daniel Takeshi (2016)** — the preprocessing discussion distinguishes frame stacking from frame skipping; this implementation keeps every Overcooked decision step and changes only observation history ([article](https://danieltakeshi.github.io/2016/11/25/frame-skipping-and-preprocessing-for-deep-q-networks-on-atari-2600-games/)).
- **OpenAI Baselines** — `training/env_wrapper.py` follows the `FrameStack` FIFO, repeated-reset-frame and channel-concatenation pattern, adapted to independent PPO agent histories ([code](https://github.com/openai/baselines/blob/master/baselines/common/atari_wrappers.py)).
- **DeepMind Acme** — its frame-history wrapper is a reference for bounded history, while this project's multi-agent adaptation stays in `training/env_wrapper.py` ([code](https://github.com/google-deepmind/acme/blob/master/acme/wrappers/frame_stacking.py)).
- **DeepMind Dopamine** — `NATURE_DQN_STACK_SIZE = 4` provides reference context for the fixed history length; its Atari resizing, frame skipping and color pooling are not used for Overcooked ([code](https://github.com/google/dopamine/blob/master/dopamine/discrete_domains/atari_lib.py)).
- **Farama Gymnasium** — `FrameStackObservation` is a reference for reset padding and history semantics; this legacy RLlib/Gym multi-agent environment uses its own small wrapper rather than importing a single-agent wrapper ([docs](https://gymnasium.farama.org/api/wrappers/observation_wrappers/#gymnasium.wrappers.FrameStackObservation)).
- **Stable-Baselines3** — `VecFrameStack` provides reference context for independent environment histories; `training/env_wrapper.py` keeps equivalent ownership boundaries per environment and PPO seat ([docs](https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html#vecframestack)).

These sources motivate the experiment; they do not establish that four frames
make Overcooked fully Markovian or guarantee better cooperation. A single encoded
frame already includes player orientation and pot state. Four frames add recent
position and object changes, which the policy may learn to use. Measure sparse
soup-delivery reward separately from shaped training reward, use both seats and
paired random seeds, and report recipe/checkpoint differences in comparisons.

## Final checkpoint evaluation

After both runs complete, run from the repository root:

```bash
TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=1 OMP_NUM_THREADS=1 \
  overcooked-agent-eval/.venv/bin/python -m evaluation.frame_stacking_eval
```

The experiment loads checkpoint specifications directly, with no trainer startup
or fallback policy. It evaluates the final frame-stacked PPO–Greedy and self-play
checkpoints, the existing 650-iteration single-frame PPO–Greedy and PPO mixed
partner checkpoints, and the exact GreedySymbolSearchAgent used during training.
Nine pairings × both seat orders × 20 seeds produce 360 episodes of 400 steps on
`cramped_room`. Other layouts are outside this training run's evaluation scope.

`results/frame_stacking/evaluation/episodes.csv` contains sparse delivery reward,
rewarded soups (score / 20), total soup deliveries, unrewarded deliveries,
blocked moves toward walkable tiles, blocked moves toward walls, and long
periods where both players remain stationary. Interactions are not counted as
blocked movement. `summary.json` includes per-pair means and paired-seed bootstrap
intervals for the key comparisons. Existing checkpoints are historical baselines;
a causal frame-stacking claim needs matched single-frame retraining across
multiple training seeds. The comparison with the mixed-partner PPO addresses
whether a new agent helps that fixed PPO partner more than plain Greedy does.

On `cramped_room`, only three-onion soups earn 20 points. Corrected evaluation uses
automatic cooking, which prevents starting smaller soups. The report distinguishes
rewarded soups from total delivery events and includes per-seat pickup, potting
and delivery counts. Historical evaluations with manual cooking could serve
smaller soups for zero reward and must be regenerated for this protocol.

## December 4 research workflow (BC cancelled)

The earlier UC+BC queue is currently cancelled and disabled. Installing it again
is an explicit future action, not part of the current research workflow.

For corrected per-seed curves, frozen checkpoint selection, optional early
stopping, matched frame-count protocols, padding controls, leave-one-kitchen-out
training and resumable cross-play reporting, see
[`docs/uc_research_notes.md`](../docs/uc_research_notes.md).
Creating/validating the plans in `configs/research/` starts no jobs. The existing
PPO pilot retains its settings and full training budget.

## Adaptive plateau stopping (December 4 update)

Think of saving a chef's best report card. More practice can make the newest
version worse, so we keep the best saved chef instead of blindly picking the last.
Ordinary self-play runs now use `configs/training_plateau.json`: check each saved
50-update checkpoint on the same 20 validation games per kitchen; wait at least
200 updates; stop after four checks without a gain of at least two points over
the last meaningful-improvement anchor. Even a smaller gain is retained if it
is the actual best score. Ties keep the earlier checkpoint. These thresholds
are our pilot choices, not values established by a paper or proof of convergence.

This applies to future self-play jobs and resumed ongoing jobs. A process already
in memory must restart from a saved checkpoint once to load the feature. Adoption
evaluates **all retained historical checkpoints through the restored iteration**
before making a stop decision, so an old plateau followed by recovery does not
cause an incorrect historical stop. Validation is cached in `plateau_state.json`;
resume does not repeat finished checks. Existing completed layouts stay intact.
No deleted checkpoint can be recovered. Evaluation costs extra time.

After stopping, `selection.json` freezes the best checkpoint and its weight hash.
The GUI and matrix loader use that selected checkpoint. Optimizer state is not
rewound to repeatedly train the same updates: training ends for that kitchen,
then the normal pipeline advances. All weights and the last checkpoint remain.
Metadata records `early_stopped`, actual iterations/steps, and the original target
budget. Current runs switched midstream are **adaptive-stopping pilots**, never
silently presented as matched full-budget experiments. Validation uses seeds
100000 + 37*i; final tests must use disjoint games (default 300000 + 37*i), and
must not choose stopping thresholds or checkpoints.

Use `--fixed-budget` for a **new** ordinary training run that must reproduce the
entire declared budget. That flag propagates to child kitchen jobs. Frozen
`training.research_runner` plans retain their explicit stopping policy (currently
off) and do not consult this ordinary-run default. BC/greedy recipes are excluded:
self-play validation would be the wrong objective for them. The cancelled BC
queue stays cancelled.

Research basis: [Patterson et al., *Empirical Design in Reinforcement Learning*,
JMLR 2024](https://www.jmlr.org/papers/v25/23-0183.html) discusses performance
variation, stability, hyperparameters and experimenter bias. [Henderson et al.,
*Deep Reinforcement Learning that Matters*, AAAI 2018](https://arxiv.org/abs/1709.06560)
explains why noisy RL scores require careful comparisons and reporting. We use
these principles to separate validation from final testing, keep seeds explicit,
and report the changed stopping protocol; neither paper prescribes our patience
or guarantees that a detected plateau will never improve later.

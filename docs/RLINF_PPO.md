# RLinf PPO and GRPO on SmolVLA (LIBERO-10 tasks 2, 5, 0): the RLinf arms of the method comparison

Branch `features/rlinf_ppo`, built on `feature/qc-best-of-n`. This is RLinf's published LIBERO PPO recipe ported to SmolVLA. It runs on the same tasks, budget and paired evaluation as QC best-of-N ([QC_BEST_OF_N.md](./QC_BEST_OF_N.md)), so the two can be compared as methods. RLinf's LIBERO GRPO recipe runs from the same entry point; see [GRPO](#grpo). PPO runs started 2026-12-12; no results yet.

## What it does

SmolVLA (`HuggingFaceVLA/smolvla_libero`, revision 6721902b, the checkpoint QC used) gets a value head and trains on one LIBERO task.

**Each update:**

- **Rollout.** Collects 64 complete episodes, as 16 simulator workers × 4 rounds.
- **Sampling.** At each decision the policy samples one 50-action chunk. One randomly chosen integration step of the 10 is stochastic: a Gaussian with noise level 0.5 (`flow_sde`). The first 10 actions are executed.
- **Stored per decision:**
  - the sampling chain;
  - that step's log-probability, summed over the 10 executed actions × 7 dimensions (RLinf's `chunk_level`);
  - the critic's value.
- **Reward.** 1 on the decision during which the task is solved, 0 otherwise.
- **Advantages.** GAE per decision (γ 0.99, λ 0.95, no bootstrap after an episode ends), normalised over the batch.
- **Optimisation.** As in RLinf, every episode has 52 decision slots (520 steps / 10), and the slots after it ends stay in the batch, masked. Each epoch shuffles all 64 × 52 slots into 13 global batches of 256 and takes one AdamW step per global batch, so 52 steps per update whatever the success rate. The loss is the clipped PPO surrogate plus a clipped Huber value loss, unweighted, averaged over the slots. Each decision is weighted by 520 over its episode's length in env steps, so every episode counts the same whether it ended early in success or ran to the time limit (RLinf's `masked_mean_ratio`). Masked slots cost no compute; only the real decisions are recomputed, in micro batches of at most 64. The gradient norm is clipped to 2.
- **Trainable parameters:** the action expert and its action, time and output projections (97.4M), plus the value head (0.3M). The vision and language backbone stays frozen, as in RLinf's `train_expert_only`.

## Settings

| Setting | Value | Source |
|---|---|---|
| Task | `libero_10` task 2, 5 or 0, one run each | QC three-task plan |
| Checkpoint | `HuggingFaceVLA/smolvla_libero` 6721902b (`model.safetensors` sha256 71d9563c…) | QC |
| Chunk executed per decision | 10 | QC; RLinf `num_action_chunks: 10` |
| Episode length | 520 env steps | QC (RLinf: 480) |
| Denoising steps | 10 | QC and the deterministic base policy (RLinf's π0: 4) |
| Initial states | all 50, cycled by worker stride | QC |
| Budget | 800 training episodes; seed 0 continues to 3200, with a full evaluation and a kept checkpoint at exactly 800 | QC (801) |
| Episodes per update | 64 | RLinf quickstart (32 envs × 2 rollout epochs) |
| Global / micro batch | 256 / 64 decision slots (masked slots after an episode's end included) | RLinf quickstart |
| Loss weighting | each episode weighted equally (`masked_mean_ratio`, reference length 520) | RLinf (`add_loss_weights`) |
| Update epochs | 4 | RLinf |
| Actor lr / value lr | 1e-6 / 1e-4 | RLinf quickstart / RLinf |
| AdamW | betas (0.9, 0.95), eps 1e-8, weight decay 0.01, constant lr | RLinf |
| Gradient clip | 2.0 (total norm, actor and critic together) | RLinf |
| PPO clip / value clip / Huber δ | 0.2 / 0.2 / 10 | RLinf |
| γ / λ | 0.99 per decision / 0.95 | RLinf (`chunk_level`) |
| Noise | `flow_sde`, level 0.5, one random step per chunk | RLinf |
| Critic input | expert features averaged over the chunk, detached | RLinf (`detach_critic_input: True`) |
| Seed | 0, 1, 2 (training); evaluation episodes fixed by `--eval_seed 0` in every run | QC (seed 0) |

The RLinf column follows `examples/embodiment/config/libero_spatial_ppo_openpi_quickstart.yaml` at RLinf commit 5f0fa979. That is RLinf's own small configuration, and its documentation reports it matching the standard one at equal wall-clock time on 4 H100s. Its algorithm block is identical to `libero_10_ppo_openpi.yaml`. It differs only in four things:
- 64 episodes per update instead of 512;
- global batch 256 instead of 2048;
- micro batch 64 instead of 128;
- actor lr 1e-6 instead of 5e-6.

## Where this differs from RLinf

- **Policy and starting point.** RLinf runs π0 or π0.5 from a few-shot SFT checkpoint. Here it is SmolVLA, with no SFT step.
- **One task per run.** RLinf trains all ten LIBERO-10 tasks in one run. Each run here trains one task, as QC does.
- **`state_proj` stays frozen.** π0 feeds the robot state into the action expert. SmolVLA embeds it in the backbone's prefix, so training it would mean backpropagating through the whole frozen backbone. The rest of RLinf's expert-only surface trains.
- **10 denoising steps, not 4.** With 10 steps, the deterministic base policy is exactly the one QC selects from. Fewer steps would also make each stochastic step noisier, because its standard deviation scales with √Δt.
- **Episode length 520, not 480.** This matches QC.
- **Batch statistics.** Advantages are normalised with an unbiased standard deviation plus 1e-5, over complete episodes only. RLinf masks the steps after an episode's end, which gives the same set of decisions.
- **Masked slots are not stored.** RLinf keeps them as rows; here they are only counted, in the shuffle and in each global batch's denominator. The gradient is the same; the micro batches hold real decisions only.
- **One process.** There is no Ray or FSDP. The rollout and the update share one model, so rollout and recompute can differ in bf16 batch composition. The first micro batch's mean ratio is checked before any step and must lie within 0.15 of 1. It was 1.009 on a 64-row micro batch and 0.956 on an 8-row one, because each row's log ratio is a sum over 70 dimensions computed under different bf16 kernels. A real mismatch (noise method, chunk crop, denoising index) moves that sum by tens of nats, so it fails by far more than 0.15.

**Discounting differs from QC.** QC discounts with γ = 0.99 per environment step, which is 0.904 per decision. This recipe uses 0.99 per decision, as RLinf does. Both follow their own source.

## GRPO

`--recipe grpo` or `--recipe grpo_standard` runs RLinf's `libero_10_grpo_openpi.yaml` recipe. Everything above holds except:

- **Groups.** Episodes come in groups of 8 that start from one initial state, as RLinf repeats one reset state id over a group's envs. A round of 16 workers is two groups. Group g of round r starts from state r × (groups per round) + g, set before every round, so the groups walk through all 50 states in order where RLinf draws them at random. The trainer stops if a group's workers ever start from different states.
- **Advantage.** Each episode's score is its success (RLinf's `calculate_scores`: the summed reward up to its end). Its advantage is (score − group mean) / (group sample std + 1e-6), given to every decision of the episode (`compute_grpo_advantages`). There is no further normalisation.
- **Filter.** Groups whose mean score lies outside [0.1, 0.9] are dropped (`filter_rewards`). With groups of 8 that is exactly the groups that all failed or all succeeded. Their slots stay in the loss denominator, as RLinf's masked rows do; if every group is dropped, the update still takes its steps on a zero gradient, as RLinf does.
- **No critic.** The loss is the clipped surrogate alone (`loss_type: actor`). RLinf's GRPO model has no value head; ours keeps the module (the model code builds it) but freezes it, keeps it out of the optimiser and skips it in the recompute.
- **2 update epochs.** 64 episodes × 52 slots make 13 global batches, so 26 optimiser steps per update.

| Recipe | Episodes per update | Global / micro batch | Actor lr | Source |
|---|---|---|---|---|
| `grpo_standard` | 512 | 2048 / 128 | 5e-6 | `libero_10_grpo_openpi.yaml` |
| `grpo` | 64 | 256 / 64 | 1e-6 | ours: `grpo_standard` shrunk as RLinf's quickstart shrinks PPO |
| `ppo_standard` | 512 | 2048 / 128 | 5e-6 | `libero_10_ppo_openpi.yaml` |
| `ppo` (default) | 64 | 256 / 64 | 1e-6 | `libero_spatial_ppo_openpi_quickstart.yaml` |

RLinf publishes no small GRPO configuration. `grpo` applies the quickstart's PPO scaling (8× fewer episodes, 8× smaller global batch, 2× smaller micro batch, 5× lower lr) to the GRPO file, so its batch size is ours, not RLinf's. `grpo_standard` is RLinf's own configuration, but at 512 episodes per update a 3200-episode budget is only 6.25 updates. `tests/test_rlinf_grpo.py` checks every recipe against RLinf's configuration files.

## Evaluation

The evaluation is QC's paired evaluation. Both arms go through `qc_eval.run_eval` in single-candidate mode with the deterministic flow. Each episode id fixes the initial state, the reset seed and the initial noise at every decision. The pretrained arm is therefore QC's base arm exactly, and the fine-tuned arm differs only in its weights.

`summarize` reports the fine-tuned arm under `steered`, with `trained` as an alias. The final evaluation is 100 episodes (50 states × 2 noise draws). Interim evaluations use 48 episodes and are too noisy to quote alone, as QC found.

## Running

On the lab machine, where EGL lists the two cards in reverse:

```bash
# GPU 0 (use CUDA_DEVICES=1,0 EGL_DEVICE=0 for GPU 1)
PY=/path/to/envs/smolvla-flow-rl/bin/python BASE_POLICY=/path/to/smolvla \
CUDA_DEVICES=0,1 EGL_DEVICE=1 \
scripts/rlinf_supervisor.sh 0 runs/rlinf_ppo/task2 12 --task_id 2 --eval_every_episodes 256
```

`scripts/rlinf_supervisor.sh` waits for free GPU memory, resumes after a crash (a checkpoint is written after every update) and stops when the trainer prints `DONE`. `scripts/rlinf_queue.sh` runs the nine-run plan below, one worker per GPU, each run through the supervisor.

**Milestones.** `--milestones 800` makes the run stop an update short if it would cross 800 episodes, run the full 100-episode evaluation there (`eval/milestone_000800.json`) and keep that checkpoint as `ckpt_ep000800.pt`. A run to 3200 therefore also gives the 800-episode result, on the same footing as an 800-episode run.

**Resume.** A checkpoint holds the model, the optimiser, every random state and the counters; `--resume` continues from it. An evaluation interrupted by a crash is rerun. Resumed runs are not bit-identical to uninterrupted ones (bf16 and asynchronous simulators).

**The plan (2026-12-12).** Tasks 0, 2 and 5:
- seed 0 to 3200 episodes, milestone 800, interim evaluations every 400;
- seeds 1 and 2 to 800 episodes, interim evaluations every 400.

About 4 minutes per update with 16 workers, so roughly 1.1 h per 800 episodes.

**Outputs:**
- `metrics.jsonl`: one record per episode, one per update, and one per evaluation;
- `eval/`: the paired evaluations with every episode's record;
- `summary.json`;
- `ckpt/`: the latest checkpoint;
- `ckpt_ep000800.pt`: the milestone checkpoint, when `--milestones` is given.

To re-evaluate a checkpoint:

```bash
python src/rlinf_eval.py --task_id 2 --base_policy ... --checkpoint_dir runs/rlinf_ppo/task2/ckpt --output_dir ...
```

## Code

- `src/rlinf_ppo.py`: RLinf's losses, GAE, normalisation, global-batch plan, AdamW groups and update loop. It is a second PPO implementation beside `src/ppo_step.py`, kept separate on purpose: this one is the compared method as RLinf runs it.
- `src/rlinf_rollout.py`: complete-episode collection, host-side observation storage, and the likelihood recompute for the update.
- `src/rlinf_eval.py`: model construction (the trainable surface) and the paired evaluation, with a CLI for checkpoints.
- `src/rlinf_grpo.py`: RLinf's GRPO scores, advantages, group filter and group initial states.
- `src/train_rlinf_ppo.py`: the entry point for every recipe.
- `tests/test_rlinf_ppo.py`: CPU checks. They include parity with RLinf's own `compute_ppo_actor_loss`, `compute_ppo_critic_loss` and `compute_gae_advantages_and_returns`, read out of an RLinf checkout (`RLINF_PATH`, default `../RLinf`), and skipped when none is found.
- `tests/test_rlinf_grpo.py`: the same for GRPO: parity with `calculate_scores` and `compute_grpo_advantages`, and the recipes against RLinf's YAML files.

**Reused unchanged:**
- `flow_sde.py` (the sampler and recompute, already adapted from RLinf's openpi code);
- `action_model.py`, `value_head.py`, `env_libero.py`;
- QC's `qc_eval.py` (stepping a chunk, the paired evaluation), `init_states.py` and `qc_wandb.py`.

## Not done

**First launch (superseded).** The runs started at 21:19 on 2026-12-12 averaged the loss over real decisions only and batched only those (36 to 44 steps per update). That is not RLinf's weighting, so they were stopped after about 1,300 episodes and restarted with the fix. Their 800-episode evaluations, kept in `runs/rlinf_ppo_v0_tokenmean/`, were task 0 35 → 49 / 100 (p = 0.03) and task 2 59 → 75 / 100 (p = 0.004).

No GRPO runs yet. No results yet. QC has one seed on task 2 only; a three-seed comparison needs QC runs on seeds 1 and 2 and on tasks 0 and 5.

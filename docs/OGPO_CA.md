# OGPO+CA on SmolVLA

The matrix covers LIBERO-10 tasks 2 (KITCHEN_SCENE3), 5 (STUDY_SCENE1), and 0 (LIVING_ROOM_SCENE2), each with seeds 0, 1, and 2. It uses 800 training episodes per run and 100 paired episodes per evaluation arm. The queue dispatches tasks 2, 5, and 0 for each seed before dispatching the next seed.

The base checkpoint is `HuggingFaceVLA/smolvla_libero` at revision `6721902bc4d61e50a3bfdb11dfb4cb626f05d102`. The VLM and projections are frozen. OGPO updates all 96.7M action expert parameters with float32 master weights and bfloat16 autocast. [OGPO paper](https://arxiv.org/abs/2605.03065) · [Reference implementation](https://github.com/simchowitzlabpublic/OGPO_public)

## Settings

| Setting | OGPO+CA | QC comparison |
|---|---|---|
| Acting | EMA expert, best of 8, 10 SDE denoising steps, select using the minimum of two sampled target critic members | Frozen expert, best of 16, 10 ODE denoising steps, critic argmax |
| Noise | Tapered SDE scale 0.05 with score correction, no action clipping | Deterministic ODE from sampled initial noise |
| Chunk, horizon, reward, discount | 10 actions, 520-step horizon, sparse terminal success, per-step γ 0.99 | Same |
| Critic | 10 members, 5 × 512 LayerNorm MLPs, batch 256, target EMA 0.05, AdamW decay 1e-5 | 5 members, 4 × 512 LayerNorm MLPs, batch 256, target EMA 0.005 |
| Critic target | Mean over target members and the 8 replayed next-state candidates | Argmax over the 16 replayed next-state candidates |
| Critic learning rate | 4.5e-5, repeating warm-up cosine (warm-up 500, period 5,000, end 1e-8) | 3e-4 |
| Actor | PPO clip 0.01, conservative group advantages, success-buffer flow-matching BC weight 1.0, EMA 0.025 for the shared-GPU pilot | Frozen |
| Actor learning rate | 2.25e-6 for the shared-GPU pilot, repeating warm-up cosine (warm-up 2,000, period 50,000, end 1e-6), grad clip 1,000 | — |
| Updates per decision batch | Four critic updates on ordinary replay with an extra success-buffer critic update per ordinary update when available. One actor update per 16 environment decisions in production, realized every four decision batches with four simulators. | Four critic updates |
| Warm-up | 20,000 environment steps using one unsteered EMA SDE sample. Updates also require 1,000 replay rows. | 100 episodes with a single unsteered frozen ODE sample |
| Collection | Four, eight, or sixteen simulators according to GPU headroom and restart profile. Actor batch 4 and group size 16 across tasks and seeds. | Simulator count varied with free memory. QC task 2 seed 0 used 3 simulators and 801 episodes. |
| Evaluation | Original expert ODE, finetuned EMA expert ODE, and EMA SDE best-of-8 with critic | Original expert ODE and frozen expert ODE best-of-16 with critic |

Departures from the reference OGPO implementation include the SmolVLA expert, smaller actor batches, the per-decision update cadence, cached next-state candidates, and sparse LIBERO rewards. Replay stores raw observations in a memory-mapped ring. Finetuned ODE evaluation isolates the EMA expert’s behavior. The steered arm changes both candidate sampling and critic selection relative to EMA ODE.

## Gated launch

For standalone runs, use the commands in the [README](../README.md). The optional matrix scheduler takes a list of eligible GPU indices. Activate the project environment first.

```bash
python scripts/ogpo_queue.py scripts/ogpo_matrix.jobs 0 --fast-profiles --wandb-mode disabled
```

The published experiment used the optional `--qc-root` gate. With that flag the runner waits for the existing QC queue to drain and validates all nine evaluations against their raw records. It recovers incomplete evaluations from their finished QC checkpoints, with prior artifacts retained. QC seed 0 on task 2 uses its 801-episode checkpoint and reconstructs initial states as episode ID modulo 50 because those records predate the explicit field.

The original scheduler pilot hit the 6,500 MiB process memory cap. After the higher cap and SDPA restored actor updates, the first 10 updates of the (4, 16) pilot averaged 0.64 over their second likelihood-ratio window, with 100% clipping. The shared-GPU retry uses a 20× lower actor learning rate, a faster EMA, and an actor update every fourth decision batch. The critic settings are the same. The smoke gate still applies before the matrix.

The task-2 pilots use four environments, W&B disabled, actor batch and group pairs (4, 16), (8, 32), (16, 32), and (32, 16), and up to 15 minutes each. The training time estimate uses 20,000 warm-up steps plus 220,000 steps at the median online throughput. Among pilots projected within 7.2 hours, the largest batch times group wins, with group size 32 preferred on ties. If all measured options exceed that target, select the fastest feasible pilot. The queue can stop pilot comparisons when the smallest configuration clears the stability screen but already exceeds the target. Each pilot requires 11,500 MiB free and caps its PyTorch allocator at 9,000 MiB. Pilot actor gradients accumulate over groups of up to four candidates per backward pass. The candidate count and advantage calculation use the full group. OGPO uses PyTorch scaled dot-product attention during training and for the fine-tuned evaluation arms. The original QC base arm uses the pretrained model’s existing attention path. Production dispatch keeps additional headroom based on the pilot’s measured peak. The 7.2-hour target is advisory under shared GPU contention.

The smoke trains through 60 fully steered episodes after warm-up, restores the critic, actor, optimizer and replay checkpoint, then runs to 62 fully steered episodes. It checks finite losses, nonzero weight movement in the live and EMA actor, mean ratios in [0.95, 1.05], clipping, conservative advantages, BC, critic updates, and memory. It evaluates all three arms for six paired episodes to exercise the checkpoint and evaluator. These six episodes are a launch gate. The matrix reports only the 100-episode evaluations.

The runner stops on a failed smoke or terminal matrix failure. It monitors numerical metrics, sustained PPO ratio or clipping saturation, and a sharp absolute and relative success drop over 30 fully steered episodes. It restarts recoverable memory/time failures from the committed checkpoint generation and retries failed evaluations from the finished training checkpoint. GPU eligibility and the existing CUDA/EGL mapping are checked before each launch.

## Fast production restart on 13 December 2026

For the published experiment, the fast restart used GPUs 1, 2, and 5 with `--fast-profiles`. GPU 1 can take a 16-environment trainer with actor microbatch 8 and a second four-environment trainer with microbatch 4. GPU 5 can take 16 environments with microbatch 4 when enough memory is free. GPU 2 uses four environments. The scheduler checks headroom before each launch and reserves memory for the renderers and the other jobs.

The training path batches likelihood scoring across already-sampled denoising steps. It preserves the loss, conservative advantage grouping, actor settings and update counts per environment step. At 16 environments the actor updates every decision batch and the critic runs 16 ordinary replay updates, each with its existing success-buffer update when available. At four environments the actor updates every fourth batch and the critic runs four ordinary replay updates per batch. The larger simulator batch changes rollout and replay timing. Training before this restart used four environments and the original scoring implementation.

In short benchmarks with success-buffer cloning active, one 16-environment worker on GPU 1 reached 46.2 environment steps/s. Two four-environment workers on that card reached 57.8 combined. GPU 5 reached 31.2 with 16 environments under shared contention, and GPU 2 reached 25.8 with four. The mixed 16-plus-4 layout on GPU 1 combines the measured worker sizes. It is checked for headroom at dispatch.

## Simulator profiles used for the reported runs

All seeds began with four training simulators and actor microbatch 4. Task 0 seeds 0 and 2 resumed with sixteen simulators and microbatch 8. Task 2 seed 1 resumed with sixteen and microbatch 4. The other seeds finished with four. The standalone launcher uses timestep batching from the start, while the early experiment attempts scored denoising steps separately.

The first eight evaluations used three simulators. The task 0 seed 2 evaluation launched with sixteen. All final evaluations use 100 paired episodes per arm. Changing the simulator batch size changes the stochastic steering draws tied to each batch.

## Artifacts and status

- Each scheduler run has a `t{task}_s{seed}` directory for raw training metrics, checkpoint generations, and replay, plus a matching `_eval` result. The scheduler writes figures and status under the configured run root.
- `queue/queue.log` reports gate transitions, GPU assignments, and failures. `queue/calibration.json` records the pilot timings, selected batch/group, and memory thresholds. `queue/smoke_pass.json` records the restoration and diagnostic checks. `queue/status.json` tracks the active matrix, warm-up success and training ETAs. W&B project `smolvla-ogpo` uses stable training and eval run IDs across retries.
- Training figures discard warm-up before calculating rolling statistics. Each success point averages a complete window of 50 fully steered episodes and is plotted at the environment step of the last episode in that window. Evaluation retains all pinned state and noise pairs.

## Training curves and evaluations

- Task 0 · [seed 0](figures/ogpo_t0_s0.png), [seed 1](figures/ogpo_t0_s1.png)
- Task 2 · [seed 0](figures/ogpo_t2_s0.png), [seed 1](figures/ogpo_t2_s1.png), [seed 2](figures/ogpo_t2_s2.png)
- Task 5 · [seed 0](figures/ogpo_t5_s0.png), [seed 1](figures/ogpo_t5_s1.png), [seed 2](figures/ogpo_t5_s2.png)

## Caveats

The final evaluations reuse the initial-state pool used during collection. OGPO and QC use different policy samplers and simulator batch sizes, and their separately measured base rates can differ. Compare each method against its own paired base evaluation. The intervals describe individual arm rates and the sign tests describe paired episode flips within a seed. Two noise draws share each initial state, and the nine seed/task comparisons are reported individually. Environment throughput changes with GPU availability, simulator speed, and task episode length. The pilot projects task 2 only.

<!-- BEGIN GENERATED MATRIX -->

## Task-2 calibration

| Actor batch | Group | Env steps/s | GPU memory peak (MiB) | Projected training (hours) | Eligible |
|---:|---:|---:|---:|---:|---|
| 4 | 16 | 8.0 | 6678 | 7.75 | Yes |

The selected pilot uses actor batch 4, group 16, and 4 environments. Pilot dispatch requires 11,500 MiB free for training and 7,500 MiB free for evaluation.

Smoke warm-up success was 37/57. Across 60 fully steered episodes and the restoration continuation, mean ratios ranged from 0.995 to 1.000, clipping from 0.0% to 10.9%, and zero conservative advantages from 54.7% to 100.0%. All three evaluation arms passed validation.

## Three-task matrix

Each arm uses the same 100 initial state and noise pairs within its run. Parentheses show 95% Wilson intervals. Each comparison gives fail-to-success and success-to-fail flips and the two-sided exact sign-test p-value. Warm-up success includes episodes completed by environment step 20,000.

| Task | Seed | Warm-up | Base | EMA ODE | EMA + critic | EMA ODE vs base | EMA + critic vs base | EMA + critic vs EMA ODE | QC base → steered |
|---|---:|---:|---|---|---|---|---|---|---|
| 2 | 0 | 43/61 | 62/100 (52%–71%) | 91/100 (84%–95%) | 91/100 (84%–95%) | 32/3, p=4.18e-07 | 36/7, p=8.96e-06 | 9/9, p=1 | 62 → 96 |
| 2 | 1 | 29/53 | 58/100 (48%–67%) | 79/100 (70%–86%) | 95/100 (89%–98%) | 27/6, p=0.000324 | 40/3, p=3.02e-09 | 19/3, p=0.000855 | 63 → 84 |
| 2 | 2 | 33/54 | 62/100 (52%–71%) | 77/100 (68%–84%) | 90/100 (83%–94%) | 22/7, p=0.00813 | 32/4, p=1.94e-06 | 18/5, p=0.0106 | 57 → 79 |
| 5 | 0 | 48/66 | 72/100 (63%–80%) | 80/100 (71%–87%) | 94/100 (88%–97%) | 10/2, p=0.0386 | 25/3, p=2.74e-05 | 17/3, p=0.00258 | 72 → 74 |
| 5 | 1 | 47/64 | 71/100 (61%–79%) | 81/100 (72%–87%) | 92/100 (85%–96%) | 17/7, p=0.0639 | 28/7, p=0.000508 | 17/6, p=0.0347 | 72 → 76 |
| 5 | 2 | 45/64 | 73/100 (64%–81%) | 78/100 (69%–85%) | 82/100 (73%–88%) | 10/5, p=0.302 | 17/8, p=0.108 | 10/6, p=0.454 | 75 → 82 |
| 0 | 0 | 10/41 | 35/100 (26%–45%) | 49/100 (39%–59%) | 68/100 (58%–76%) | 25/11, p=0.0288 | 38/5, p=2.5e-07 | 27/8, p=0.00188 | 35 → 36 |
| 0 | 1 | 17/41 | 39/100 (30%–49%) | 47/100 (38%–57%) | 59/100 (49%–68%) | 23/15, p=0.256 | 32/12, p=0.00366 | 21/9, p=0.0428 | 39 → 57 |
| 0 | 2 | 7/39 | Pending | — | — | — | — | — | — |

### Mean success over validated seeds

Each line shows base → EMA ODE → EMA with critic, with the final gain in percentage points.

- Task 0 (2/3 seeds) · 37.0% → 48.0% → 63.5% (+26.5 pp)
- Task 2 (3/3 seeds) · 60.7% → 82.3% → 92.0% (+31.3 pp)
- Task 5 (3/3 seeds) · 72.0% → 79.7% → 89.3% (+17.3 pp)

Validated evaluations: **8/9**.

<!-- END GENERATED MATRIX -->

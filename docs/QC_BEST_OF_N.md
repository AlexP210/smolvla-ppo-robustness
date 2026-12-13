# Q-chunking with a frozen SmolVLA on LIBERO-10

Date of the run: 12 Dec 2026. Branch `feature/qc-best-of-n`. Raw outputs: `/user_data/akram/smolvla-ppo-robustness/runs/qc_bon/full_gpu2_utd4/` (metrics, eval JSONs, `critic.pt`, `buffer.pt`) and `.../final_eval_ep801/`. Weights and Biases project `smolvla-qc-bon`, runs `full_gpu2_utd4_a1` and `final_eval_ep801`.

## What was run

SmolVLA (`HuggingFaceVLA/smolvla_libero`, revision 6721902b) stays frozen. At each decision the backbone runs once, N=16 chunks are sampled with the deterministic flow (`flow_ode`) from one shared prefix cache, and a critic picks the argmax. The first h=10 actions of the chosen chunk are executed. The critic is an ensemble of K=5 MLPs on [pooled prefix features, state, flattened chunk], trained off-policy by h-step TD on one replay buffer, with the argmax over the stored next-state candidates in the target. Reward is the sparse terminal success flag. No PPO, no policy-weight updates.

| Setting | Value |
|---|---|
| Task | `libero_10` task 2 (stove and moka pot), horizon 520 |
| Chunk h / candidates N | 10 / 16 (candidate 0 is the pinned base draw) |
| Critic | K=5, 4x512, LayerNorm, lr 3e-4, batch 256, tau 0.005, gamma 0.99 per env step |
| UTD | 4 critic updates per decision batch |
| Envs | 3 simulator processes (GPU 2 was shared; only 4.9 GB was free at launch) |
| Warm-up | first 100 episodes act as the base policy (uniform candidate), then steer; epsilon 0.1 random candidate while steering |
| Evaluation | every 240 episodes, 48 fixed initial states, pinned noise; final 100 episodes (50 states x 2 noise draws) |
| Seed | 0 (one run only) |
| Size of the run | 801 episodes, 219,870 env steps, 7,329 decisions, 2.4 h of training, about 32 env steps/s |

The run was stopped at episode 801 on request (the 8.5 h budget was not used). Its checkpoint at that point is `critic.pt`/`buffer.pt` in the run folder; `metrics.jsonl` has 803 episodes because two more finished before the process was stopped.

## Results

Paired evaluation, base = candidate 0 with the same initial state and noise, steered = critic argmax:

| Episodes trained | Eval episodes | Base | Steered | Fail to success / success to fail | Sign test p |
|---|---|---|---|---|---|
| 240 | 48 | 0.667 | 0.792 | 10 / 4 | 0.18 |
| 480 | 48 | 0.667 | 0.854 | 14 / 5 | 0.064 |
| 720 | 48 | 0.667 | 0.896 | 14 / 3 | 0.013 |
| 801 (final) | 100 | 0.62 (62/100, Wilson 52-71%) | 0.96 (96/100, Wilson 90-98%) | 36 / 2 | 5e-9 |

Success of the training episodes (these include 10% random-candidate exploration, so they run below the deterministic evaluation): warm-up 0.63 (n=100); steered episodes 1-100 0.65, 101-200 0.84, 201-300 0.83, 301-400 0.79, 401-500 0.84, 501-600 0.85, 601-700 0.92.

Training success figures exclude warm-up. Each point averages a complete window of 50 steered episodes and is plotted at the environment step of the last episode in that window.

## Caveats (read before citing any number)

- **Same initial states.** The evaluation states 0-49 are the states the training episodes start from. Noise differs between training and evaluation, but the critic may have learned state-specific preferences. The held-out run below shows a smaller but significant gain (72 to 89) on states never trained on.
- **A steered policy, not a better VLA.** The weights are unchanged. The gain belongs to SmolVLA plus the critic.
- **Initial experiment.** This section describes the earlier task-2 seed-0 run. The matrix below includes the other seeds and tasks.
- **The base number moves with the sample.** 0.667 (48 states) and 0.62 (100 episodes) are both this task's base rate under this evaluator. Do not compare with the docs' 4-5 out of 10 screens without matching the sample.

## Diagnostics on the saved buffer (episode-490 snapshot; CPU, in `runs/qc_bon/diag/`)

- Q varies 0.258 across states but 0.011-0.016 across the 16 candidates at a state: the action explains 0.2-0.4% of Q's variance. The within-state candidate spread (0.0106) is about the ensemble std (0.0097); on 63% of decisions the best candidate beats the base draw by less than that std.
- Q predicts episode success over all rows with AUC 0.88 (decision position alone: 0.79, in-sample); on the first 15 decisions it is at chance (0.54).
- Three alternative critic designs (64-d feature bottleneck, candidate residuals centered on the row mean, both) raised the action share to 2.5-11%, but none predicted outcomes better on an episode-level split (warm-up correlation -0.08 to +0.07 on 630 rows; standard error about 0.04), and held-out MSE got worse (0.0167 to 0.0175-0.0227).
- Reading: selection worked with a very small action signal. The diagnostics were repeated on the episode-801 critic; see the section below.

## Held-out initial states (UTD 4, trained on 40 of the 50 states)

Run `runs/qc_bon/heldout_40`, evaluation `runs/qc_bon/final_eval_heldout_on_heldout`. Same settings as the table above except 16 envs instead of 3 (the supervisor sized it to free memory) and a 4 h wall-clock deadline instead of an episode count, which gave about 1,800 training episodes. Seed 0, one run.

- Training states: 0, 1, 3-15, 17, 18, 20-23, 27-29, 33-47, 49 (40 states). Held-out states: 2, 16, 19, 24, 25, 26, 30, 31, 32, 48 (10 states, a seed-0 random draw). Flags: `--train_states` and `--eval_states` in `train_qc_bon.py`, `--init_states` in `qc_eval.py`, helper `src/init_states.py`. They replace each worker's `_init_states` table, so `env_libero.py` is untouched.
- Final eval, 100 episodes on the 10 held-out states only (10 episodes each): base 72/100 (Wilson 63-80%), steered 89/100 (81-94%), 25 fail-to-success against 8 success-to-fail, sign test p = 0.005.
- Periodic evals during training (48 held-out-state episodes, base 0.729): 0.604, 0.833, 0.792, 0.812, 0.875, 0.896, 0.792 at episodes 240, 483, 723, 963, 1204, 1444, 1686.
- Reading: steering transfers to initial states the critic never saw (+17 points), less than the +34 points on the states it trained on (62 to 96). The two runs differ in length and env count, so the gap is only partly comparable. Not done: evaluating this model on its 40 training states for a direct train-versus-held-out gap.
- The critic used for the final eval is the last checkpoint, up to 20 minutes older than the final episode.

## UTD 1 (16 envs): negative result

Run `runs/qc_bon/utd1_16env`, evaluation `runs/qc_bon/final_eval_utd1_16env`. All 50 states, 4 h deadline, about 1,600 episodes, seed 0.

- Final eval, 100 episodes (50 states x 2 noise draws): base 61/100, steered 50/100 (Wilson 40-60%), 14 fail-to-success against 25 success-to-fail, sign test p = 0.11. Steering was not better than base.
- Periodic evals (48 episodes, base 0.542): 0.333, 0.521, 0.521, 0.729, 0.750, 0.625 at episodes 242, 482, 723, 963, 1203, 1443. They looked like a gain from episode 963 and the final 100-episode eval did not confirm it, so the 48-episode evals are too noisy to trust alone.
- Against UTD 4 on the same 50 states (96/100 after 801 episodes at 3 envs) UTD 4 is clearly better even with half the episodes. One seed, and the env count differs (16 vs 3), so this is supporting evidence for UTD 4, not a clean ablation. Decision for the next phase: stay with UTD 4.

## Diagnostics on the episode-801 critic

Offline CPU analysis (`runs/qc_bon/diag/`; the episode-490 outputs are in `diag/ep490/`).

- Episode-801 diagnostics: Q varies 0.264 across states but 0.010 across the 16 candidates at a state (action share of Q variance 0.1%). The best candidate beats the base draw by more than the ensemble std on 38% of decisions. Q predicts success over all rows with AUC 0.879 (decision position alone 0.795); on the first 15 decisions the AUC is 0.538.
- Candidate and critic checks: candidates are diverse (mean pairwise RMS distance 0.5 in normalised units), the five members agree on within-state ranking (pairwise correlation 0.72), and a state-plus-chunk refit beats a state-only refit on held-out episodes by about 4% in 3 of 3 seeds. The action signal is real but small and concentrated in a few rows.

## Not done

Evaluation of the held-out model on its 40 training states, a clean UTD ablation at matched env count, and distillation into the weights.

## Three-task results at roughly 800 training episodes

Each mean weights three seeds equally. Each seed contributes 100 paired evaluation episodes. Task 2 seed 0 used the episode-801 checkpoint. Gains are calculated from the original counts and expressed in percentage points.

| Task | Mean base | Mean critic-steered | Mean gain | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 34.0% | 51.7% | +17.7 | +1 | +18 | +34 |
| 2 | 60.7% | 86.3% | +25.7 | +34 | +21 | +22 |
| 5 | 73.0% | 77.3% | +4.3 | +2 | +4 | +7 |

Task 0 seeds 1 and 2 show nominal paired gains (p = 0.0247 and p = 3.1 × 10⁻⁷). All task 2 gains are nominally significant (p ≤ 0.0013). All task 5 gains are positive (p = 0.856, 0.585 and 0.281, respectively). After Holm correction across the nine seed-level sign tests, task 0 seed 2 and all task 2 seeds remain below 0.05. These are within-seed tests on paired episode outcomes with two draws per initial state.

We tuned Q-chunking on task 2 and used those hyperparameters unchanged on tasks 0 and 5. The weaker task 5 gains and the spread across task 0 seeds suggest sensitivity to task-specific tuning. A per-task tuning ablation would be needed to isolate that effect.

Mean training success over seeds increased between episodes 401–500 and 701–800 on task 0 (38.0% → 52.7%), task 2 (79.3% → 86.0%) and task 5 (60.3% → 76.0%). The late improvement was uneven. For example, task 0 seed 1 increased from 63% to 70% across the last two 100-episode blocks, while task 5 seed 2 moved from 81% to 78%. The curves suggest room for further improvement in some runs. The roughly 800-episode limit leaves performance beyond that point unmeasured.

<!-- BEGIN GENERATED MATRIX -->

## Three-task matrix

Each final evaluation uses 50 initial states with two noise draws per state. Parentheses show 95% Wilson intervals. Flips count fail-to-success and success-to-fail pairs, followed by the two-sided exact sign-test p-value. The warm-up column is the observed training baseline over the first 100 episodes.

| Task | Seed | Episodes trained | Warm-up | Base | Steered | Flips and p |
|---|---:|---:|---:|---|---|---|
| 2 | 0 | 801 | 63/100 | 62/100 (52%–71%) | 96/100 (90%–98%) | 36/2, p=5.4e-09 |
| 2 | 1 | 800 | 62/100 | 63/100 (53%–72%) | 84/100 (76%–90%) | 28/7, p=0.000508 |
| 2 | 2 | 800 | 57/100 | 57/100 (47%–66%) | 79/100 (70%–86%) | 33/11, p=0.00126 |
| 5 | 0 | 800 | 80/100 | 72/100 (63%–80%) | 74/100 (65%–82%) | 16/14, p=0.856 |
| 5 | 1 | 800 | 77/100 | 72/100 (63%–80%) | 76/100 (67%–83%) | 17/13, p=0.585 |
| 5 | 2 | 800 | 75/100 | 75/100 (66%–82%) | 82/100 (73%–88%) | 19/12, p=0.281 |
| 0 | 0 | 800 | 36/100 | 35/100 (26%–45%) | 36/100 (27%–46%) | 19/18, p=1 |
| 0 | 1 | 800 | 48/100 | 39/100 (30%–49%) | 57/100 (47%–66%) | 38/20, p=0.0247 |
| 0 | 2 | 800 | 40/100 | 28/100 (20%–37%) | 62/100 (52%–71%) | 40/6, p=3.1e-07 |

Validated evaluations: **9/9**.

Raw artifacts are under `/user_data/akram/smolvla-ppo-robustness/runs/qc_bon`. Figures are under `/user_data/akram/smolvla-ppo-robustness/runs/qc_bon/figures`.
<!-- END GENERATED MATRIX -->

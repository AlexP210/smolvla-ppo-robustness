# QC best-of-N steering of a frozen SmolVLA: GPU 2 run (LIBERO-10 task 2)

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

## Caveats (read before citing any number)

- **Same initial states.** The evaluation states 0-49 are the states the training episodes start from. Noise differs between training and evaluation, but the critic may have learned state-specific preferences. This is not evidence of generalization to unseen initial states.
- **A steered policy, not a better VLA.** The weights are unchanged. The gain belongs to SmolVLA plus the critic.
- **One seed, one task, one run.** No replication, no UTD comparison, no other task.
- **The base number moves with the sample.** 0.667 (48 states) and 0.62 (100 episodes) are both this task's base rate under this evaluator. Do not compare with the docs' 4-5 out of 10 screens without matching the sample.

## Diagnostics on the saved buffer (episode-490 snapshot; CPU, in `runs/qc_bon/diag/`)

Run to decide whether an edit policy could help before spending a long run.
- Q varies 0.258 across states but 0.011-0.016 across the 16 candidates at a state: the action explains 0.2-0.4% of Q's variance. The within-state candidate spread (0.0106) is about the ensemble std (0.0097); on 63% of decisions the best candidate beats the base draw by less than that std.
- Q predicts episode success over all rows with AUC 0.88 (decision position alone: 0.79, in-sample); on the first 15 decisions it is at chance (0.54).
- An EXPO-style edit policy trained against that critic (edit scales 0.1, 0.2, 0.4) found no gain: claimed Q gain between -0.0009 and 0.0000, all five members agreed the edit was better on only 23-25% of held-out rows.
- Three alternative critic designs (64-d feature bottleneck, candidate residuals centered on the row mean, both) raised the action share to 2.5-11%, but none predicted outcomes better on an episode-level split (warm-up correlation -0.08 to +0.07 on 630 rows; standard error about 0.04), and held-out MSE got worse (0.0167 to 0.0175-0.0227).
- Reading: selection worked with a very small action signal. The same signal gives an edit policy nothing to climb at episode 490. Those diagnostics were not repeated on the episode-801 critic, whose eval is 0.96, so they may no longer hold.

## Not done

UTD comparison (a UTD 1 / 16-env run was never started: another user's jobs held the cards), EXPO-FT-style edit-policy run (code exists, never run online), held-out initial states, other tasks, a second seed, distillation into the weights.

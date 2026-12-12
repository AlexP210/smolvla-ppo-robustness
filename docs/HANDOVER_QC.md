# Handover: QC best-of-N on a frozen SmolVLA (state at 12 Dec 2026, about 16:00 local)

Read first: `docs/QC_BEST_OF_N.md` (all results, settings and caveats). The repo rules (commits, pushing, code, experiments, docs) are in `AGENTS.md` under "Working rules" (`CLAUDE.md` is a symlink to it); read them before touching anything. In short: plain one-sentence commit messages with no Claude attribution, never push or open a PR unless asked, do not edit the upstream PPO files or `rollout.py`/`env_libero.py`, and de-risk before any long run. Nothing here is pushed.

## Findings in one page

- **Method.** SmolVLA stays frozen. Each decision samples N=16 chunks from one shared prefix cache, an off-policy critic ensemble (K=5) picks the argmax, and the first 10 actions run. Reward is the sparse success flag. This is a steered policy, not new VLA weights.
- **Task trained: `libero_10` task 2, "turn on the stove and put the moka pot on it" (scene KITCHEN_SCENE3).** Only this task was ever trained.
- **It works on the training states:** base 62/100, steered 96/100 (36 fail-to-success, 2 success-to-fail, p = 5e-9), UTD 4, 3 envs, 801 episodes, 2.4 h.
- **It transfers to unseen initial states, less strongly:** trained on 40 of the 50 states, evaluated on the other 10: base 72/100, steered 89/100 (p = 0.005). UTD 4, 16 envs, about 1,800 episodes in 4 h.
- **UTD 1 did not work:** 16 envs, about 1,600 episodes: base 61, steered 50 (p = 0.11, not better than base). Decision: stay with UTD 4.
- **Edit policy (EXPO-style): dropped by decision on 12 Dec.** It did not learn because the SAC entropy term swamped the Q gradient (about 500 times); a fixed small temperature plus per-state Q scaling fixes it offline (`--edit_temp 1e-3 --edit_q_norm`, scale 0.2). It was never tested online. Details in `docs/QC_BEST_OF_N.md`.
- Caveats: one seed, one task, single runs; 48-episode periodic evals swing by 10-20 points, so only the 100-episode finals are worth citing.

## Settings that work (use these as the starting point)

| Setting | Value |
|---|---|
| UTD | 4 critic updates per decision batch (do not use 1) |
| Candidates N / chunk h | 16 (candidate 0 is the pinned base draw) / 10 |
| Critic | K=5 MLP ensemble, 4x512, LayerNorm, lr 3e-4, batch 256, tau 0.005, gamma 0.99 per env step |
| Exploration | first 100 episodes act as the base policy; then steer with epsilon 0.1 (random candidate) |
| Other | `--denoise_steps 10`, `--episode_length 520`, `--seed 0`, deterministic `flow_ode` candidates |
| Envs | 3 worked (2.4 h for 801 episodes); 16 worked too (about 63 env steps/s, about 1,800 episodes in 4 h) |
| Budget | about 800 episodes already reached 96% on the training states; the held-out run kept improving to about 1,400 episodes then fluctuated |
| Eval | pair base against steered with the same state and noise; 100 episodes for any number you cite |

## The task set for the comparison of RL fine-tuning methods

The plan: decide on 2-3 tasks from `libero_10` (including the one where QC is known to work) and compare RL fine-tuning methods on them. The user asked for one task from each of the three scene families. `libero_10` has three: KITCHEN (tasks 2, 3, 8, 9), LIVING_ROOM (tasks 0, 1, 4, 6, 7) and STUDY (task 5 only). Proposed set:

| Task | Scene | Instruction | Why |
|---|---|---|---|
| **2** (known to work) | KITCHEN_SCENE3 | turn on the stove and put the moka pot on it | QC gave 62 to 96 here, 72 to 89 on held-out states |
| **5** | STUDY_SCENE1 | pick up the book and place it in the back compartment of the caddy | the only STUDY task; base is high (about 7/10), so the headroom is smaller |
| **0** | LIVING_ROOM_SCENE2 | put both the alphabet soup and the tomato sauce in the basket | base is nonzero and mid-range (about 4/10), a different object set and skill from the other two |

Alternatives to swap in: for the LIVING_ROOM slot, task 6 (white mug and pudding, base about 6/10) or task 7 (soup and cream cheese in the basket, base only about 1/10, so very sparse). Avoid task 4 (two mugs, 0/10 in every screen, so there is no success signal) and tasks 3, 8, 9 (same KITCHEN family as task 2; task 8, both moka pots on the stove, is nearly a duplicate of task 2).

Per-task base success, out of 10 episodes, from `docs/PRETRAINED_BASELINE_VALIDATION.md` (flow-RL sampler, 10 executed actions, bf16; tasks 0 to 9): 4, 7, 4, 6, 0, 7, 6, 1, 4, 2. These are 10-episode screens and noisy: task 2 reads 4/10 there but measured 62/100 with the QC evaluator. Measure each chosen task's base rate with the project evaluator (50 states x 2 noise draws) before fixing the set. For task 5 and task 0 the QC run needs only `--task_id 5` or `--task_id 0`; nothing else in the code is task-specific.

## Where things are

- Branch `feature/qc-best-of-n` in `/home/akram/projects/smolvla-ppo-robustness` (off `main`): `src/qc_sampler.py`, `qc_critic.py`, `qc_buffer.py`, `qc_eval.py`, `qc_wandb.py`, `train_qc_bon.py`, `init_states.py`, `scripts/qc_supervisor.sh`, tests `tests/test_qc_*.py` and `tests/test_init_states.py` (67 pass on CPU with `python -m pytest tests -q`), and these docs.
- Branch `feature/qc-edit-policy` in worktree `/home/akram/projects/smolvla-ppo-robustness-edit` (off `feature/qc-best-of-n` before the held-out flags): the edit policy (`src/qc_edit.py`), `--init_from <run dir>` (start a run from a finished run's critic and buffer), `--edit_temp`, `--edit_q_norm`, and extra logging of the ensemble std on base versus edited candidates. 72 tests pass. `--edit` off was checked to match the QC branch bit for bit over 10 decisions, at UTD 0 only. Not merged into the QC branch.
- Run outputs in `/user_data/akram/smolvla-ppo-robustness/runs/qc_bon/`:
  - `full_gpu2_utd4` (the 801-episode UTD 4 run on all 50 states; `critic.pt`, `buffer.pt`) and `final_eval_ep801` (96/100).
  - `heldout_40` and `final_eval_heldout_on_heldout` (89/100 on held-out states).
  - `utd1_16env` and `final_eval_utd1_16env` (50/100).
  - `diag` (offline scripts and JSONs; `diag/ep490` is the old snapshot; `diag/why_edit` holds the edit-policy analysis, `results.md` first; `diag/why_edit/fix` holds the offline sweep).
  - `expo_smoke`, `heldout_smoke`, `expo_pilot_fix_*`, `t0t1`, `pilot_*`, `full_gpu3_utd1`: smoke tests or failed or never-started runs; ignore.
- Env: `source /user_data/akram/smolvla-ppo-robustness/env.sh`, conda env `/user_data/akram/miniforge3/envs/smolvla-flow-rl/bin` on PATH. Do not set `PYTHONNOUSERSITE=1` and do not run the QC code with `python -I` (torch needs `typing_extensions` from `~/.local`). Checkpoint: the snapshot under `/user_data/akram/surprise_vla_replan/cache/hf/hub/models--HuggingFaceVLA--smolvla_libero/snapshots/6721902b...` (the docs' path under `/user_data/Mozhgan/` is permission denied).
- Weights and Biases: logged in, so mode `auto` goes online. Project `smolvla-qc-bon`. Stray online runs from smoke tests can be deleted; I did not check in the web UI that every run uploaded.

## What was not done

1. The held-out model evaluated on its 40 training states (to get a direct train-versus-held-out gap).
2. A clean UTD ablation (matched env count, matched episodes, a second seed). UTD 1 had 16 envs, UTD 4 had 3 envs in the original comparison.
3. Any task other than task 2, and a second seed.
4. The fixed edit policy tested online (dropped by decision). If revisited: pilot with `--edit --epsilon 0 --edit_scale 0.2 --edit_temp 1e-3 --edit_q_norm --edit_no_gripper --init_from <run dir>`, and compare by a 100-episode `qc_eval.py --edit_policy` against 96/100. The offline gain is gain under the critic, not return; 27% of edit elements still saturate at the scale limit.
5. Distilling the steered policy into the SmolVLA weights.
6. The edit branch is not merged, and nothing is pushed or opened as a PR.

## Next steps (for the next session)

1. Confirm the three tasks (proposal above), measure the base rate of each with the project evaluator, and note how many episodes and states you can afford per task.
2. Run QC best-of-N (the settings above, UTD 4) on the two new tasks so that all three have a QC number. Use `scripts/qc_supervisor.sh GPU OUT_DIR 4 DEADLINE_HOURS --task_id N --suite libero_10 ...` with `--warmup_episodes 100 --epsilon 0.1`. Pick one GPU per run (see the pitfalls) and stage the launches.
3. Define the other RL fine-tuning methods for the comparison (the repo's PPO paths, `src/train_flow_rl.py`; the project plan compares pretrained, nominal PPO and perturbation-aware PPO) and the matched budget per method and task (env steps, wall clock, evaluation protocol: 100 episodes, 50 states x 2 noise draws).
4. Only then decide on seeds and the train-state eval of the held-out model.

## Operating notes (hard-won)

- shannon's GPUs are shared and fill up; free memory changes within minutes (at 10:30 GPU 5 had 32 GB free, at 15:30 GPUs 1 and 2 did). Use `scripts/qc_supervisor.sh GPU OUT_DIR UTD DEADLINE_HOURS <train flags>`: it waits for free memory, sizes envs to it (16 envs needs 12 GB), and resumes with `--resume` after a crash. Runs that end at the deadline exit with code 124 and no `DONE` line; that is normal. The checkpoint can be up to 20 minutes older than the last episode.
- Envs fail to start (renderer `con` error, or a hang with zero worker processes) when a card has under about 3.5 GB free, and also when two 16-env runs start on the same GPU at the same moment: both EXPO pilots launched together on GPU 1 died at worker start-up (one hung the full 30 minutes with no workers, the other retried 17 times). Stagger launches by a minute or more, or use separate GPUs, and check the log for a `[train]` line a few minutes in.
- Two 16-env runs sharing one GPU did run for hours (the held-out and UTD 1 runs on GPU 5), at 44-78 env steps/s each.
- Each simulator worker is spawned: any script that builds envs needs an `if __name__ == "__main__":` guard.
- Do not use `pkill -f <pattern>` in a shell whose own command line contains the pattern (it kills the shell). Kill by PID.
- The `MjRenderContextOffscreen ... no attribute 'con'` traceback at env close is harmless noise.
- Monitor tool calls expire after 30 minutes and need re-arming; filter on `[eval]`, `attempt`, `DONE`, `FAIL`.
- A final 100-episode eval takes 19-25 minutes at 8-12 envs.
- `train_qc_bon.py --eval_every` works only as an argparse abbreviation of `--eval_every_episodes`; write the full name.
- Throughput for planning: 16 envs about 44-78 env steps/s, 3 envs about 32 env steps/s (shared cards). Inference with N=16 is the larger cost per decision.

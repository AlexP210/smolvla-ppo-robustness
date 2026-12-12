# Handover: QC best-of-N on a frozen SmolVLA (state at 12 Dec 2026, about 10:15 local)

Read first: `docs/QC_BEST_OF_N.md` (results and caveats). Rules that apply: commit messages are one plain capitalized sentence, no area prefix, no Claude attribution; do not edit `src/flow_sde.py`, `action_model.py`, `ppo_step.py`, `gae.py`, `value_head.py`, `reference_ops.py`, `rollout.py`, `env_libero.py`; before any long run do cheap de-risking tests first (LEAF guide in the memory notes).

## Where things are

- Branch `feature/qc-best-of-n` in `/home/akram/projects/smolvla-ppo-robustness` (off `main`): `src/qc_sampler.py`, `qc_critic.py`, `qc_buffer.py`, `qc_eval.py`, `qc_wandb.py`, `train_qc_bon.py`, `scripts/qc_supervisor.sh`, tests `tests/test_qc_*.py` (20 pass), and these docs. Local only, not pushed, no PR.
- Branch `feature/qc-edit-policy` in worktree `/home/akram/projects/smolvla-ppo-robustness-edit`: `--edit` adds an EXPO-style edit policy (`src/qc_edit.py`, flags `--edit --edit_samples 8 --edit_scale 0.2 --edit_lr --edit_utd --edit_warmup_rows --edit_no_gripper`; `qc_eval.py --edit_policy edit.pt`). 26 tests pass on CPU. Never run with the simulator; the claim that behaviour is bit-identical with `--edit` off is unverified.
- Outputs: `/user_data/akram/smolvla-ppo-robustness/runs/qc_bon/`: `full_gpu2_utd4` (the run), `final_eval_ep801`, `diag` (offline scripts and JSONs), `t0t1` (T0 pass, T1 only the 16-env point), `pilot_*` and `full_gpu3_utd1` (failed or never started; ignore).
- Env: `source /user_data/akram/smolvla-ppo-robustness/env.sh`, conda env `/user_data/akram/miniforge3/envs/smolvla-flow-rl/bin` on PATH. Do not set `PYTHONNOUSERSITE=1` for the QC code (torch needs `typing_extensions` from `~/.local`). Checkpoint: the snapshot under `/user_data/akram/surprise_vla_replan/cache/hf/hub/models--HuggingFaceVLA--smolvla_libero/snapshots/6721902b...` (the docs' path under `/user_data/Mozhgan/` is permission denied).
- Weights and Biases: logged in (`~/.netrc`), so mode `auto` goes online. Project `smolvla-qc-bon`. One stray online run from the subagent's smoke test can be deleted. I did not check in the web UI that every run uploaded.

## What was not done (requested or planned)

1. UTD comparison: only UTD 4 with 3 envs ran. The UTD 1 / 16-env run on GPU 3 never started (its supervisor waited all night for memory; its deadline is 10:19 on 12 Dec, and it exits by itself).
2. EXPO-FT-style run: not launched. Offline tests said the edit policy had no gradient at episode 490; re-test against the episode-801 critic first (see below).
3. Held-out-initial-state test, second seed, other tasks.

## Next steps, in order of information per minute

1. Offline, minutes, CPU: rerun the diagnostics in `runs/qc_bon/diag/` (`offline_critic.py`, `offline_edit.py`, `action_dependence.py`) against `full_gpu2_utd4/buffer.pt` and `critic.pt` (episode 801). Decides whether the edit policy has anything to learn now.
2. Held-out initial states (key assumption for claiming improvement): train on 40 of the 50 initial states and evaluate on the other 10. Needs a small change to how `train_qc_bon.py` picks initial states (currently `set_initial_states(..., "train", n_envs, per_task=1, ...)` cycles all 50) plus `qc_eval.py` episode ids. About 2 h at 16 envs.
3. Replication and UTD: same config, seed 1, UTD 1 vs 4, with 16 envs. The 16-env run collects about 5x more data per hour than the 3-env run, so match env steps, not episodes, when comparing.
4. Edit-policy run only if step 1 shows a usable signal. Launch with `--edit --epsilon 0` (the edit policy explores through its own entropy); run a 30-minute pilot at edit scales 0.1 and 0.3 first and kill early if the ensemble std on edited actions blows up.
5. Write the final comparison page, or a short note for the course project: this is a steered policy; distilling it into SmolVLA's weights is a separate step.

## Operating notes (hard-won)

- shannon's GPUs are shared and fill up. At 10:10 on 12 Dec: GPU 5 was idle (32 GB free, 0% util), GPU 2 had 12 GB free at 61% util from others, GPU 3 was full. Use `scripts/qc_supervisor.sh GPU OUT_DIR UTD DEADLINE_HOURS <train flags>`: it waits for free memory, sizes envs to it (16 envs needs 12 GB), and resumes with `--resume` after a crash. The envs fail to start (renderer `con` error, or a hang with zero worker processes) when the card has under about 3.5 GB free.
- Each simulator worker is spawned: any script that builds envs needs an `if __name__ == "__main__":` guard.
- Do not use `pkill -f <pattern>` in a shell whose own command line contains the pattern (it kills the shell). Kill by PID.
- The `MjRenderContextOffscreen ... no attribute 'con'` traceback at env close is harmless noise.
- Monitor tool calls expire after 30 minutes and need re-arming; filter on `[eval]`, `attempt`, `DONE`, `FAIL`.
- Throughput for planning: 16 envs about 57 env steps/s, 3 envs about 32 env steps/s (shared cards). Inference with N=16 is the larger cost per decision.

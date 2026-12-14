# Robustness of Vision-Language-Action Models through Reinforcement Learning Post-Training

## OGPO+CA on LIBERO

OGPO with conservative advantages fine-tunes the SmolVLA action expert and trains a critic to select action chunks. The reference experiment covers LIBERO-10 tasks 0, 2, and 5 with three seeds each. Each run trains for 800 episodes and evaluates the original policy, fine-tuned EMA policy, and critic-steered EMA policy on 100 paired episodes per arm. See the [experiment report](docs/OGPO_CA.md) for results, figures, and settings.

Create and activate the separate Python 3.10 environment. The requirements install LeRobot 0.4.x and the LIBERO simulator.

```bash
conda create -n smolvla-flow-rl python=3.10
conda activate smolvla-flow-rl
python -m pip install -r requirements.txt
```

On first use, complete the LIBERO setup prompt for its asset and dataset paths. For instance, run `python -c "import libero.libero"` in the activated environment. A CUDA GPU with bfloat16 support and working MuJoCo EGL is required for the reference configuration. The launcher downloads the pinned SmolVLA snapshot on first use. Pass `--base_policy /path/to/snapshot` to use a local copy. On multi-GPU hosts, select a CUDA device with `CUDA_VISIBLE_DEVICES` and set `MUJOCO_EGL_DEVICE_ID` to the corresponding EGL index when the device orders differ.

Train and evaluate task 2 with seed 0:

```bash
python scripts/run_ogpo.py train --task_id 2 --seed 0
python scripts/run_ogpo.py eval --task_id 2 --seed 0 \
  --checkpoint_dir runs/ogpo_ca/libero_10/t2_s0
```

Use `--suite`, `--task_id`, and `--seed` to select a run. Training defaults to four simulators. Use `--num_envs 8` or `--num_envs 16` when memory allows. Use `--resume` with the original training directory to continue from a saved generation. Evaluation accepts local `actor.pt` and `critic.pt` files from the same generation and defaults to three simulators. Both commands accept `--output_dir` and optional `--wandb_mode offline` or `online`. Keep task, seed, and simulator count consistent when reproducing a specific evaluation.

### Training under perturbation

`train` accepts `--perturb_prob P` (default 0, no perturbation) and `--perturb_band seen1|seen2|seen3` (default `seen1`). Each training episode is perturbed with probability `P`. A perturbed episode gets one of three perturbations, chosen uniformly: darker images (`brightness`, always negative), `color_shift`, or stiffer arm joints (`joint_damping`). Its severity is chosen uniformly from seen 1 up to the band given, and its magnitude is drawn inside that severity's range in `src/perturbation_spec.py`. Evaluation stays unperturbed. A run with `P` above 0 is named `t{task}_s{seed}_p{P}_{band}`, so it does not share a directory with the nominal run.

```bash
python scripts/run_ogpo.py train --task_id 2 --seed 0 --perturb_prob 0.5 --perturb_band seen2
```

The two image perturbations are applied to the raw camera frames before they enter the replay buffer, so the policy, the critic, and later actor updates all see the same perturbed frames. Damping is applied by each simulator worker when it resets, and each worker holds its next episode's draw ahead of time because a new episode starts inside the step that ends the previous one. Every episode record in `metrics.jsonl` names its perturbation, severity, and value. The draws come from one seeded stream that is saved with the checkpoint, so `--resume` continues it. The code is in `src/ogpo_perturb.py`.

## Integrating LIBERO perturbations

The trainer and evaluator accept an optional `env_factory` keyword in their Python `main` functions. The factory takes the same `(tasks, episode_length, seed)` arguments and returns the same vector-environment tuple as `src/env_libero.py:build_env`. A perturbation branch can supply its own factory or retain its existing hooks in the shared LIBERO environment. For evaluation with custom processors, call `ogpo_eval.evaluate_arms` with a caller-owned environment, processors, prompts, and pretrained model. It runs all three arms with the same state and base-noise assignments and loads the EMA action expert after the base arm. The caller owns environment cleanup. Keep perturbation resets reproducible across arms by seeding them through the environment.

## RLinf PPO and GRPO on the same tasks (in progress)

The PPO arm of the method comparison is RLinf's published LIBERO PPO recipe (its 64-episode quickstart configuration), ported to SmolVLA. It runs on QC's tasks (`libero_10` 2, 5 and 0), with QC's 800-episode budget and QC's paired evaluation. RLinf's LIBERO GRPO recipe is available from the same entry point, `src/train_rlinf_ppo.py --recipe grpo` (or `grpo_standard`). Settings, deviations from RLinf and how to run it: [docs/RLINF_PPO.md](./docs/RLINF_PPO.md). No results yet.


This repository is a course research project on reinforcement-learning post-training for vision-language-action (VLA) policies. The training code is the history of [smolvla_flow_rl](https://github.com/mturan33/smolvla_flow_rl) (Mehmet Turan Yardimci). The upstream README is preserved, unmodified, in [README_UPSTREAM.md](./README_UPSTREAM.md). The tag `flow-rl-baseline` is that upstream commit, `c161af2100610cf9f411bce23ad57180eb771d44`, before the documentation and CI added for this project.

The previous LeRobot 0.7.1 line is not in this branch. It is `archive/lerobot-0.7.1`, the same commit as GitHub's current `main` (`462e4571`). The tag `original-baseline` (`b07adcc5e3ce42c26a248236dbb3571f84c28c43`) marks the LeRobot commit that line started from. The two histories are not merged.

A passing CI check is not evidence that training works. The measurements that do exist are separated below. Robustness perturbations are still not implemented.

## What has been measured

Reports: [docs/BASELINE_REPRODUCTION.md](./docs/BASELINE_REPRODUCTION.md), [docs/NOMINAL_PPO_PILOT.md](./docs/NOMINAL_PPO_PILOT.md), and [docs/PRETRAINED_BASELINE_VALIDATION.md](./docs/PRETRAINED_BASELINE_VALIDATION.md). The policy predicts 50 actions per call. Upstream training and evaluation execute one of them (`--action_steps 1`, and `n_action_steps` is 1 in the checkpoint). That training default was not changed.

These four statements are different, and only the first three have been observed:

| Claim | Status |
| --- | --- |
| Pretrained inference runs | One deterministic `libero_10` task 0 episode succeeded, at environment step 369 of a 520-step cap. A 10-episode native LeRobot 0.4.4 evaluation of every LIBERO-Long task then scored 53/100 with one executed action and 46/100 with ten. Details are in the validation report. |
| PPO optimization runs | One stored-versus-recomputed update had ratio 1.0 before any parameter moved. Gradients reached the action expert, action head, and critic. Frozen parameters, including the vision tower, did not change. |
| Multi-cycle training collects reward | Twenty upstream updates on four copies of task 0 finished. The first-step ratio was 1.0. Three collection windows each contained one sparse success. |
| PPO improves task success | Not established. On the same eight seeds, the initialization succeeded twice and the checkpoint after 20 updates succeeded zero times. Eight episodes do not measure a change in success. |

The upstream execution path is unchanged: each policy call is a new flow sample, and positions 1–49 of the chunk are discarded. Likelihood, reward, and GAE are computed per executed action, so with the default they see one simulator step per decision.

### Published benchmark and our measurement

The [LIBERO VLA leaderboard](https://huggingface.co/spaces/HuggingFaceVLA/libero-vla-leaderboard) lists 0.60 for `HuggingFaceVLA/smolvla_libero` on LIBERO-Long. That entry is a published table value. The space does not record the episode count, seeds, MuJoCo version, or action horizon behind it. Its contribution example executes 10 actions for one `libero_spatial` episode from a different local directory. The checkpoint config sets `n_action_steps` to 1. The exact leaderboard evaluation protocol is not fully established. [docs/PRETRAINED_BASELINE_VALIDATION.md](./docs/PRETRAINED_BASELINE_VALIDATION.md) is our measurement, on LeRobot 0.4.4, with 10 episodes of each LIBERO-Long task.

| Setting | Measured success |
| --- | --- |
| Native LeRobot, 1 executed action | 53/100 |
| Native LeRobot, 10 executed actions | 46/100 |
| Flow RL, bfloat16, horizons 1, 5, 10, 25, 50 | 46, 44, 41, 47, and 30 out of 100 |
| Flow RL, float32, horizons 1 and 10 | 42/100 and 40/100 |

On one shared observation and one shared standard-normal noise tensor, float32 Flow RL integration matches the native sampler exactly. Bfloat16 autocast, which the project evaluator uses, moves that executed action by at most 0.0025. Executing all 50 predicted actions is the lowest of the rates above, 30/100. The trainer default remains one executed action. A 95% Wilson interval for the native 53/100 sample contains the published 0.60. The interval for the native 46/100 sample does not. Those intervals describe this episode sample. They do not identify the unpublished leaderboard job.

## Project Title

Robustness of Vision-Language-Action Models through Reinforcement Learning Post-Training

## Overview

Supervised VLA policies imitate demonstration data. A policy that succeeds on the nominal training distribution can still fail when appearance, object placement, or physical conditions shift. Task success on the original distribution does not, by itself, measure that sensitivity.

This project studies reinforcement-learning post-training as a way to improve both nominal task performance and robustness under those shifts. The testbed is a pretrained SmolVLA policy in simulation on LIBERO. The trainer in this tree is proximal policy optimization on a flow-matching action head: one integration step is stochastic, the log-probability is restricted to the executed part of the action chunk, advantages come from generalized advantage estimation on a sparse success reward, and the critic is a separate value head. That code is upstream. The runs in [docs/BASELINE_REPRODUCTION.md](./docs/BASELINE_REPRODUCTION.md) and [docs/NOMINAL_PPO_PILOT.md](./docs/NOMINAL_PPO_PILOT.md) show that this trainer can be executed and can observe a sparse reward. They do not show that PPO improves success. The upstream README reports no success rate of its own, and the clip in that README is footage rather than a measurement.

## Research Questions

- Does nominal RL post-training improve robustness beyond nominal task success?
- Does exposure to perturbations during RL training improve robustness?
- Do robustness improvements generalize to unseen perturbations?
- What are the trade-offs between nominal performance, robustness, and learning efficiency?

## Methodology

The planned comparison uses three policy configurations on LIBERO:

- **Pretrained supervised SmolVLA without RL.** Load `HuggingFaceVLA/smolvla_libero` and evaluate with deterministic integration (`mode="eval"` in `src/flow_sde.py`). No reinforcement-learning update. A 10-episode LIBERO-Long rate has been measured with the native LeRobot evaluator and is reported in [docs/PRETRAINED_BASELINE_VALIDATION.md](./docs/PRETRAINED_BASELINE_VALIDATION.md).
- **Nominal PPO post-training.** The same initialization, then the upstream trainer (`src/train_flow_rl.py`) on unperturbed LIBERO tasks. A 20-update pilot on one task has been run. It collected reward. It did not establish a gain in success.
- **Perturbation-aware PPO post-training.** The same initialization, then PPO while training episodes include the perturbations below. Not implemented. The upstream rollout has no perturbation hook.

The upstream reward is sparse and terminal (`terminal_success` in `src/env_libero.py`): 1 when the task is solved on that step, otherwise 0. There is no shaping term. `src/gae.py` computes advantages over fixed-length segments and uses a bootstrap value when a segment ends before the episode does. `src/ppo_step.py` applies a clipped policy surrogate, a dual clip, and a clipped Huber value loss to the stored trajectory. `src/horizon_gate.py` refuses a run whose training horizon and evaluation horizon disagree.

SmolVLA itself is not copied into this repository. It is imported from LeRobot at the version pinned in `requirements.txt` (`lerobot[smolvla]>=0.4.4,<0.5`). Four files are derivative works of RLinf and, for two of them, of LeRobot 0.4.4. Their headers, `NOTICE`, and `CHANGES_FROM_UPSTREAM.md` record that. Those files are unchanged in the migration commit.

## Environment Perturbations

Perturbations are planned and are not implemented. The intended families are:

- **Visual.** Changes to appearance, such as color, texture, or lighting. Appearance changes are a first priority.
- **Spatial.** Changes to the initial object position. Initial-position changes are a first priority.
- **Physical.** Changes to dynamics or object properties. These are in scope after the appearance and initial-position perturbations.

Each family is meant to be split later into perturbations used during training ("seen") and perturbations held out for testing ("unseen"). Visual changes apply to the image after the LIBERO processor and before the policy resize. An initial-position change is a reset hook in the simulator worker. Neither change goes inside `src/flow_sde.py`, `src/gae.py`, or `src/ppo_step.py`.

### Workstream B status

The shared perturbation specification and the seeded sampler are on `feature/b-perturbation-spec`, the image perturbations are on `feature/b-visual`, and the scene perturbations are on `feature/b-spatial`. `feature/b-combined` holds the visual and scene branches together. None of them is merged into the main line. The image perturbations are brightness, contrast, color shift, Gaussian noise, and a short distractor burst. The scene perturbations move the target object, the receptacle, an obstacle, and the scene camera inside the simulator worker at reset, and they were checked once on the real simulator for LIBERO-Long task 0. Nothing calls either kind from the rollout or the evaluator yet, and no policy has been measured under any of them. Each perturbation has a seen range, the mild middle of its scale, and an unseen range, the extreme end beyond it. The details are in [docs/PERTURBATIONS.md](./docs/PERTURBATIONS.md).

### Perturbation screenshots

These frames come from the real LIBERO simulator, LIBERO-Long task 0, stored initial state 0. Each image is one perturbation. The top row is the main camera and the bottom row is the wrist camera. From left to right the columns are severity 0 (nominal), seen severity 1, 2, and 3, and unseen severity 1, 2, and 3. Every frame uses the sampler's draw for episode 0 and base seed 0, so the images are reproducible. The image perturbations are applied with `perturb_images` to the nominal frame. The scene perturbations are real simulator resets with the drawn parameters. This shows that each perturbation runs and looks as intended on one task. It does not show how a policy behaves under it.

**Brightness**

![Brightness at severity 0 to 3, seen and unseen](./docs/images/perturbations/brightness.png)

**Contrast**

![Contrast at severity 0 to 3, seen and unseen](./docs/images/perturbations/contrast.png)

**Color shift**

![Color shift at severity 0 to 3, seen and unseen](./docs/images/perturbations/color_shift.png)

**Gaussian noise**

![Gaussian noise at severity 0 to 3, seen and unseen](./docs/images/perturbations/gaussian_noise.png)

**Distractor burst.** Each frame is taken on a decision inside that draw's burst window, and the start decision differs between draws.

![Distractor burst at severity 0 to 3, seen and unseen](./docs/images/perturbations/distractor_burst.png)

**Camera pose**

![Camera pose at severity 0 to 3, seen and unseen](./docs/images/perturbations/camera_pose.png)

**Target shift.** The alphabet soup moves 1.3 cm at seen severity 1 and 9.2 cm at unseen severity 3.

![Target shift at severity 0 to 3, seen and unseen](./docs/images/perturbations/target_shift.png)

**Receptacle shift.** The basket moves 1.5 cm at seen severity 1 and 8.3 cm at unseen severity 3.

![Receptacle shift at severity 0 to 3, seen and unseen](./docs/images/perturbations/receptacle_shift.png)

**Obstacle.** The milk carton is the object that was placed.

![Obstacle at severity 0 to 3, seen and unseen](./docs/images/perturbations/obstacle.png)

What the frames show, including the weak spots:

- Seen noise at severity 1 to 3 is hard to see by eye, which fits its small sigma. Unseen noise is clearly visible.
- Unseen contrast at severity 3 and unseen brightness at severity 3 wash the scene out heavily. Whether a policy can still act on such frames is not measured.
- The obstacle is not visible in the main camera at seen severity 1, and at seen severity 2 it sits at the very edge of the frame. It is clearly visible at seen severity 3 and at every unseen severity. I have not yet checked why the low seen levels place it out of view, so the seen obstacle may need a different range.
- All of this is one task and one episode seed. Other tasks have other layouts.

## Evaluation

Evaluation of the three configurations is planned. The intended protocol is:

- **Nominal.** Success on unperturbed LIBERO tasks, deterministic sampling, the same horizon as training.
- **Seen perturbations.** Success under perturbations that perturbation-aware training was allowed to use.
- **Unseen perturbations.** Success under held-out perturbations.

Reported quantities, once the robustness experiments exist, will be task success rate, robustness degradation relative to the nominal evaluation, learning curves, and training efficiency. The numbers recorded so far are the execution checks and the pretrained LIBERO-Long rates in the three reports linked above. They are not those robustness results. The upstream README does not report success rates either.

The upstream scoring entry point is `src/eval_cli.py`. It refuses a success rate until `src/completeness_gate.py` accepts the log, and it refuses a budget longer than the horizon that was actually run. `scripts/run_gates.sh` is the upstream mechanical check. It is not the robustness protocol above. On the `smolvla-flow-rl` environment it has been run, including the invariant file, and it passed. That pass is a software check. It is not a LIBERO result.

## Checkpoint

The trainer's download helper defaults to `HuggingFaceVLA/smolvla_libero`, revision `6721902bc4d61e50a3bfdb11dfb4cb626f05d102` (`scripts/download_base_policy.py`). The harness requires image keys `observation.images.image` and `observation.images.image2`, an 8-dimensional state, and 7-dimensional actions (`REQUIRED_IMAGE_KEYS`, `REQUIRED_STATE_DIM`, and `REQUIRED_ACTION_DIM` in `src/action_model.py`).

`lerobot/smolvla_libero` is a different Hub repository. Its config declares `camera1` and `camera2`. `src/action_model.py` refuses that checkpoint. `lerobot/smolvla_base` is also refused: the helper's own comments say the base checkpoint declares different cameras and different widths. Do not use either as the initialization for this trainer.

No weights are stored in this repository. The first download also fetches the backbone named in the policy config. See `NOTICE` for the license statements recorded for those Hub revisions.

## Installation and Getting Started

Use a new environment. Do not install these pins into the existing LeRobot 0.7.1 environment (`conda` env `lerobot`): that environment is Python 3.12 and LeRobot 0.7.1, and this trainer imports `lerobot.envs.libero`, which that release moved.

`environment.yml` is the upstream resolved set (Python 3.10.20, LeRobot 0.4.4, and the simulator packages listed there). `requirements.txt` is the constraint file (`lerobot[smolvla]>=0.4.4,<0.5`, `hf-libero>=0.1.3,<0.2.0`, `peft>=0.19,<0.20`). Both are unchanged. A course environment was created separately as the conda env `smolvla-flow-rl` (Python 3.10) and installed from `requirements.txt` without editing those pins. That install is not a claim that training runs.

Upstream install, from [README_UPSTREAM.md](./README_UPSTREAM.md):

```bash
conda env create -f environment.yml
conda activate smolvla-flow-rl

# or, into an environment you already have:
# pip install -r requirements.txt
python -c "import libero.libero"          # answer the prompt once
python scripts/download_base_policy.py --out /path/to/base
bash examples/single_task_contact.sh /path/to/base
```

The contact script is the upstream setup check. It needs a CUDA GPU, bf16, a downloaded checkpoint, and LIBERO. That script itself has not been launched. The pilot in [docs/NOMINAL_PPO_PILOT.md](./docs/NOMINAL_PPO_PILOT.md) calls `src/train_flow_rl.py` directly, with the contact example's noise, learning rates, discount, and rollout length, and with the recommended `expert_full_vlm_lora` regime rather than the example's illustrative `full` regime. Training requires fourteen arguments with no defaults (`python src/train_flow_rl.py --help`). Evaluation is `python src/eval_cli.py --help`. For headless rendering the upstream README sets `MUJOCO_GL=egl` and `PYOPENGL_PLATFORM=egl`. On this machine, robosuite's default file log at `/tmp/robosuite.log` is owned by another account. The conda environment sets `FILE_LOGGING_LEVEL = None` so that handler is not opened. The workaround is local to the environment and is written up in the baseline report.

Perturbation generation and the robustness comparison are not implemented.

## Repository branches

The research branch is `flow-rl`. Pull requests for this project target `flow-rl`. GitHub's default branch is still `main`, the LeRobot 0.7.1 history, at the same commit as `archive/lerobot-0.7.1` (`462e4571`). Renaming `flow-rl` to `main` is a later admin step. It is not done. Do not merge `main` or `archive/lerobot-0.7.1` into `flow-rl`, and do not force-push.

Remotes:

| Remote | URL |
| --- | --- |
| `origin` | `git@github.com:AlexP210/smolvla-ppo-robustness.git` |
| `upstream` | `https://github.com/mturan33/smolvla_flow_rl` |
| `upstream-lerobot` | `https://github.com/huggingface/lerobot` |

## Continuous Integration

[`.github/workflows/ci.yml`](./.github/workflows/ci.yml) runs on pull requests and pushes to `flow-rl` and to `main`, and on manual runs. A newer commit cancels the older run for that branch or pull request. The job installs no packages. It runs the two upstream gates that need only the Python 3.10 standard library:

```bash
PYTHONDONTWRITEBYTECODE=1 python scripts/check_syntax.py
PYTHONDONTWRITEBYTECODE=1 python scripts/check_import_closure.py
```

`scripts/check_syntax.py` parses every text file and fails on a syntax error, a carriage return, or a compiled artefact. Do not run `compileall` as a substitute: it writes bytecode, and this gate then fails. Ruff is not run. The PPO sources are upstream code and are not reformatted to satisfy a linter.

### Checks that are not in CI

These need dependencies or hardware this job does not install. None of them has been accepted as a project result.

| Check | Why it is outside CI |
| --- | --- |
| `python tests/test_invariants.py` | Imports `train_flow_rl`, which imports LeRobot (`lerobot.policies.smolvla`, `lerobot.envs.libero`) and the LIBERO package. Also needs PyTorch, NumPy, and `peft` for the surface-gate tests. CPU is enough for the arithmetic tests; the import is not. |
| `bash scripts/run_gates.sh` | Runs the two commands above, then the invariant file. If `~/.libero/config.yaml` is missing it skips the invariants and exits non-zero. The first `import libero.libero` is interactive. |
| `bash examples/single_task_contact.sh` | GPU, bf16, a downloaded `HuggingFaceVLA/smolvla_libero` checkpoint, and LIBERO. The script itself has not been launched. A separate 20-update call to the trainer has. |
| `python src/train_flow_rl.py`, `python src/eval_cli.py` | Same simulator, checkpoint, and (for training) bf16 GPU requirements. The trainer has been run for 20 updates. `eval_cli.py` has not been the entry point; `src/evaluate.py` has. |

## Development Roadmap

Completed work is on `flow-rl`. Ongoing work is the uncommitted tree on `feature/a-nominal-rl` and is not merged. Pending work has not been started.

### Completed, on `flow-rl`

- [x] Adopt `smolvla_flow_rl` as the training history (`flow-rl`, tag `flow-rl-baseline`)
- [x] Pretrained inference on one LIBERO episode, and a ten-task screen that is not a success rate
- [x] Pretrained baseline validation: native LeRobot 0.4.4 versus Flow RL on LIBERO-Long, including action parity and execution horizons ([docs/PRETRAINED_BASELINE_VALIDATION.md](./docs/PRETRAINED_BASELINE_VALIDATION.md))
- [x] One PPO update on one LIBERO task, with peak memory recorded
- [x] A 20-update nominal pilot that collects sparse reward and does not establish learning ([docs/NOMINAL_PPO_PILOT.md](./docs/NOMINAL_PPO_PILOT.md))
- [x] PPO training diagnostics that do not change the loss ([docs/PPO_DIAGNOSTICS.md](./docs/PPO_DIAGNOSTICS.md))
- [x] Reproducible environment and policy sampling ([docs/REPRODUCIBLE_EVAL.md](./docs/REPRODUCIBLE_EVAL.md))

### Ongoing, not merged

`feature/a-nominal-rl` holds uncommitted work toward the nominal learning run and the fixed nominal scenarios. That draft includes a scenario loader, two training configs, and a reproduction note. The ten-episode paired comparison in the note has empty result cells, and the moderate-task config was not launched. Those files stay uncommitted until that comparison is filled in.

- [ ] Nominal PPO learning experiments
- [ ] A checked-in hyperparameter file for a finished learning run
- [ ] Fixed nominal evaluation scenarios, and the ten-episode paired comparison

### Pending

Workstream A:

- [ ] Reward and advantage analysis

Workstream B, perturbation framework:

- [x] Shared perturbation specifications (`feature/b-perturbation-spec`, not merged)
- [x] Visual perturbations: brightness, contrast, and observation noise (`feature/b-visual`, not merged; also color shift and a distractor burst)
- [x] Spatial perturbations: initial object position (`feature/b-spatial`, not merged; also an obstacle and a camera move)
- [x] Reproducible perturbation sampling (`feature/b-perturbation-spec`, not merged)
- [ ] One integration hook for training and evaluation

Workstream C, beyond the seeds already on `flow-rl`:

- [ ] Seen, unseen, and severity-based evaluation
- [ ] Per-task metrics and robustness curves

- [ ] Perturbation-aware PPO, after A and B have both landed
- [ ] Generalization and failure analysis

## Repository Structure

| Path | Role |
| --- | --- |
| `src/flow_sde.py` | Stochastic flow sampling and log-probability. Derivative of RLinf and LeRobot. |
| `src/ppo_step.py`, `src/reference_ops.py`, `src/gae.py` | PPO update, reference loss operators, GAE |
| `src/value_head.py` | Critic, outside the action head. Derivative of RLinf. |
| `src/action_model.py` | Wrapper around LeRobot's SmolVLA policy. Derivative of RLinf and LeRobot. |
| `src/rollout.py`, `src/env_libero.py` | Rollout buffer and LIBERO process harness |
| `src/train_flow_rl.py`, `src/eval_cli.py`, `src/evaluate.py` | Training and deterministic evaluation entry points |
| `src/model_setup.py`, `src/lora_utils.py` | Trainable-surface regimes and LoRA |
| `src/horizon_gate.py`, `src/completeness_gate.py` | Single-horizon rule and evaluation completeness |
| `tests/test_invariants.py` | Upstream invariant tests. Not all of them run without LeRobot and LIBERO. |
| `scripts/check_syntax.py`, `scripts/check_import_closure.py` | Gates the active CI runs |
| `requirements.txt`, `environment.yml` | Upstream dependency constraints, unchanged |
| `protocol/VERIFICATION_PROTOCOL.md` | Upstream verification rules |
| `NOTICE`, `LICENSE`, `THIRD_PARTY_LICENSES/`, `CHANGES_FROM_UPSTREAM.md` | Apache-2.0, attribution, and the record of what was adapted |
| `README_UPSTREAM.md` | Preserved upstream README |
| `docs/PPO_DIAGNOSTICS.md` | Cycle-wide PPO logs. The loss and the optimizer are unchanged |
| `src/ppo_diagnostics.py` | Detached summaries of advantages, rewards, values, and optimizer steps |
| `tests/test_ppo_diagnostics.py` | CPU checks for those summaries |
| `docs/BASELINE_REPRODUCTION.md` | Invariants, one deterministic episode, and one PPO update |
| `docs/NOMINAL_PPO_PILOT.md` | Twenty-update nominal pilot, diagnostics, and the matched checkpoint comparison |
| `docs/PRETRAINED_BASELINE_VALIDATION.md` | Native LeRobot evaluation of the pretrained checkpoint, and the horizon comparison |
| `scripts/pretrained_baseline_validation.py` | Measurement harness for that validation |
| `scripts/baseline_reproduction.py` | Measurement harness for the baseline report |
| `scripts/matched_checkpoint_eval.py` | Same evaluator for the pretrained initialization and a saved checkpoint. It does not yet pass the separate eval seeds |
| `docs/REPRODUCIBLE_EVAL.md` | Separate environment and policy seeds for evaluation |
| `src/eval_noise.py` | Reset seeds and float32 flow noise keyed by episode id |
| `tests/test_eval_noise.py` | CPU checks that those draws ignore batch layout |
| `src/perturbation_spec.py` | The `perturbation_v1` document, its seen and unseen ranges, validation, and the identity rule |
| `src/perturbation_sample.py` | Seeded draws of perturbation parameters, independent of environment and policy randomness |
| `tests/test_perturbation_spec.py`, `tests/test_perturbation_sample.py` | CPU checks for the spec and the sampler |
| `src/perturbation_visual.py` | Brightness, contrast, color shift, Gaussian noise, and a distractor burst on the camera tensors, and `perturb_images` for an observation dictionary |
| `tests/test_perturbation_visual.py` | CPU checks for those image functions |
| `src/perturbation_scene.py` | Target and receptacle shifts, an obstacle, and a camera move, applied to the live simulator at reset |
| `tests/test_perturbation_scene.py` | CPU checks for those edits on a fake simulator, and for the worker reset callback in `src/env_libero.py` |
| `docs/PERTURBATIONS.md` | The spec, the ranges, the sampling keys, the visual perturbations, and the scene perturbations |
| `.github/workflows/ci.yml` | Active project CI |

Planned project components, which are not in the tree yet: a perturbation framework, wiring those perturbations into the rollout, fixed evaluation scenarios, and the robustness comparison across nominal, seen, and unseen conditions. Evaluation can now pin its reset seed and its initial flow noise. The default, with those seeds unset, is still the historical path.

## Acknowledgments and License

The training code is `smolvla_flow_rl` by Mehmet Turan Yardimci, Apache License 2.0: [github.com/mturan33/smolvla_flow_rl](https://github.com/mturan33/smolvla_flow_rl). Cite it and the works it cites; see [CITATION.cff](./CITATION.cff). Upstream documentation, copyright lines, and license text are preserved. See [README_UPSTREAM.md](./README_UPSTREAM.md), [LICENSE](./LICENSE), and [NOTICE](./NOTICE).

- **RLinf.** The sampler, critic, PPO step, and action-model wrapper derive from RLinf commit `832db3f5c7aa6c61d72f20aaf43b7ce0f4ad2b03`. Apache-2.0. <https://github.com/RLinf/RLinf>
- **LeRobot.** Dependency and, for `src/flow_sde.py` and `src/action_model.py`, an upstream at version 0.4.4. Apache-2.0. <https://github.com/huggingface/lerobot>
- **SmolVLA.** Shukor et al., "SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics," arXiv:2506.01844, 2025.
- **LIBERO.** Liu et al., "LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning," arXiv:2306.03310, 2023. No LIBERO source is vendored. The MIT notices for LIBERO and robosuite are in `THIRD_PARTY_LICENSES/`.
- **PPO.** Schulman et al., "Proximal Policy Optimization Algorithms," arXiv:1707.06347, 2017. The implementation in this tree follows the RLinf operators named in `src/reference_ops.py`. This project has checked that one update reproduces its stored likelihood and that a short run can apply further updates. It has not shown that those updates improve LIBERO success.

Copyright for the upstream files remains with their authors, as stated in those files and in `NOTICE`. This repository is distributed under the Apache License, Version 2.0. See [LICENSE](./LICENSE).

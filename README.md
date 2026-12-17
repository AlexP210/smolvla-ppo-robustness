<h1 align="center">Robustness of Vision-Language-Action Models through Reinforcement Learning Post-Training</h1>

<p align="center">
  <a href="https://mpourkeshavarz.github.io/RL-Project/"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-168f83?style=flat-square"></a>
  <img alt="Python 3.10" src="https://img.shields.io/badge/Python-3.10-365f91?style=flat-square&logo=python&logoColor=white">
  <img alt="LIBERO-10" src="https://img.shields.io/badge/Benchmark-LIBERO--10-365f91?style=flat-square">
  <img alt="SmolVLA" src="https://img.shields.io/badge/Policy-SmolVLA-365f91?style=flat-square">
  <a href="./LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-9ca3af?style=flat-square"></a>
</p>

<p align="center">
  <img src="./docs/images/rollouts/task2_nominal.gif" alt="Task 2 under nominal conditions: base VLA, RL post-trained VLA and perturbation-exposed RL" width="90%">
  <br>
  <img src="./docs/images/rollouts/task2_colour_shift.gif" alt="Task 2 under colour shift (level 3): base VLA, RL post-trained VLA and perturbation-exposed RL" width="90%">
</p>

This repository contains code for the Don't Stop BeLEAFing Team's ECE1508 course project submission. See our [project page](https://mpourkeshavarz.github.io/RL-Project/).

The code contains everything needed to replicate our results, including:
1. Applying RL post-training to fine-tune the LIBERO-pretrained SmolVLA checkpoint, on select Libero-10 tasks. Our code supports post-training with PPO, GRPO, Q-Chunking, and OGPO.
2. Applying test-time visual and dynamics perturbations to the environments, to assess generalization of fine-tuned models to out-of-distribution (OOD) conditions.
3. Applying training-time visual and dynamics perturbations to the environments, to assess how training-time domain randomization can improve performance robustness under OOD conditions.

This repository is forked from [smolvla_flow_rl](https://github.com/mturan33/smolvla_flow_rl).

### Research Questions

- Does nominal RL post-training improve robustness beyond nominal task success?
- Does exposure to perturbations during RL training improve robustness?
- Do robustness improvements generalize to unseen perturbations?
- What are the trade-offs between nominal performance, robustness, and learning efficiency?

<p align="center">
  <img src="./docs/images/results/robustness_by_level.png" alt="Success rate vs perturbation level for the pretrained SmolVLA, nominal OGPO and perturbation-trained OGPO (DR p=0.5, levels up to 2), mean over LIBERO-10 tasks 0, 2 and 5" width="100%">
</p>

**Contents:** [Set-Up](#set-up) · [Running Training](#running-training) · [Running Evaluation](#running-evaluation) · [Perturbations](#perturbations)

---

## Set-Up

### Requirements

> [!IMPORTANT]
> A CUDA GPU with bfloat16 support and working MuJoCo EGL is required for the reference configuration.

### Instructions

Create and activate the separate Python 3.10 environment.

```bash
conda create -n smolvla-flow-rl python=3.10
conda activate smolvla-flow-rl
python -m pip install -r requirements.txt
```

> [!NOTE]
> On first use, run `python -c "import libero.libero"` in the activated environment to complete the Libero set-up prompt.

---

## Running Training

The following examples show how to run training with each method on task 2, with training seed 0:

### PPO

```bash
python src/train_rlinf_ppo.py --recipe ppo --task_id 2 --seed 0 --num_envs 16 \
  --base_policy /path/to/smolvla_snapshot --output_dir runs/rlinf_ppo/task2_seed0
```

### GRPO

```bash
python src/train_rlinf_ppo.py --recipe grpo --task_id 2 --seed 0 --num_envs 16 \
  --base_policy /path/to/smolvla_snapshot --output_dir runs/rlinf_grpo/task2_seed0
```

### Q-Chunking

```bash
python src/train_qc_bon.py --task_id 2 --seed 0 --num_envs 10 --utd 4 --max_episodes 800 \
  --base_policy /path/to/smolvla_snapshot --output_dir runs/qc_bon/t2_s0
```

### OGPO

```bash
python scripts/run_ogpo.py train --task_id 2 --seed 0
```

For OGPO, `train` accepts `--perturb_prob P` (default 0, no perturbation) and `--perturb_band seen1|seen2|seen3` (default `seen1`). Each training episode is perturbed with probability `P`. A perturbed episode gets one of three perturbations at random: darker images (`brightness`), altered lighting colour (`color_shift`), or stiffer arm joints (`joint_damping`). Its severity is chosen uniformly from level 1 up to the band given.

---

## Running Evaluation

`scripts/run_evaluation.sh` evaluates every method on identical episodes, using the same initial states, reset seeds, initial flow noise and perturbation draws. By default it runs 50 episodes. To evaluate the OGPO run from above:

```bash
bash scripts/run_evaluation.sh --method ogpo \
  --checkpoint runs/ogpo_ca/libero_10/t2_s0 \
  --base_policy /path/to/smolvla_snapshot \
  --output_dir runs/eval/ogpo/t2_s0
```

`--method` is one of `base`, `ogpo`, `qc`, `ppo` or `grpo`. For the pretrained policy, use `--method base --tasks libero_10:2` in place of `--checkpoint`. To evaluate under a perturbation, add `--perturbation brightness|color_shift|joint_damping` with `--perturb_at L` (every episode at level `L`) and `--perturb_split seen|unseen`. Results are written to `<output_dir>/<condition>/libero_10_task<N>/summary.json`.

---

## Perturbations

Our perturbations are applied at 6 possible severity levels. Levels 1, 2, and 3 are calibrated to decrease the base VLA success rate to 90%, 75%, and 60% respectively, on average across our three tasks.

### Brightness

<p align="center">
  <img src="./docs/images/perturbations/brightness.png" alt="Brightness at severity 0 to 6" width="100%">
</p>

### Color shift

<p align="center">
  <img src="./docs/images/perturbations/colour_shift.png" alt="Color shift at severity 0 to 3, seen and unseen" width="100%">
</p>

### Joint Damping

Our `Joint Damping` perturbation scales the viscous damping factor on each robot joint by a multiplicative factor.

| Level | Split | Damping factor (× default) | Joints 1–5 damping (N·m·s/rad) | Joints 6–7 damping (N·m·s/rad) |
|---|---|---|---|---|
| 0 | Nominal | 1 | 0.1 | 0.01 |
| 1 | Seen | 1.5 – 50 | 0.15 – 5 | 0.015 – 0.5 |
| 2 | Seen | 50 – 75 | 5 – 7.5 | 0.5 – 0.75 |
| 3 | Seen | 75 – 135 | 7.5 – 13.5 | 0.75 – 1.35 |
| 4 | **Unseen** | 135 – 250 | 13.5 – 25 | 1.35 – 2.5 |
| 5 | **Unseen** | 250 – 500 | 25 – 50 | 2.5 – 5 |
| 6 | **Unseen** | 500 – 1000 | 50 – 100 | 5 – 10 |

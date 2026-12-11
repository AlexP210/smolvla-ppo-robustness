# Environment perturbations

Branch `feature/environment-perturbations`. Ten perturbations of the LIBERO environments, each with a severity
slider. Perturbations that can go two ways take [-1, 1], the rest [0, 1]. Zero is the unperturbed environment; the
ends are meant to break the pretrained policy. Nothing in the PPO update, the sampler or the reward changes.

| Family | Perturbation | Range | At -1 | At +1 | Per episode draw |
| --- | --- | --- | --- | --- | --- |
| Visual, pixel | `brightness` | [-1, 1] | pixels ×0.1 | pixels ×3 | none |
| Visual, pixel | `blur` | [0, 1] | | Gaussian blur, σ = 2 px on the 256 px images | none |
| Visual, render | `light_temperature` | [-1, 1] | every light a 1500 K blackbody colour (orange) | 40000 K (blue), departure from white ×2.5 | none |
| Visual, render | `object_color` | [0, 1] | | each movable object's colour shifted by 1.0 along a random unit direction in RGB | direction per object |
| Visual, render | `camera_pose` | [-1, 1] | main camera orbited 45° clockwise (seen from above) | 45° counter-clockwise | none |
| Dynamics | `object_mass` | [-1, 1] | movable objects' mass and inertia ×0.0001 | ×40 | none |
| Dynamics | `object_friction` | [-1, 1] | movable objects' sliding friction ×0.003 | ×1.8 | none |
| Dynamics | `joint_damping` | [-1, 1] | the seven arm joints' damping ×0.01 | ×1000 | none |
| Task | `object_position` | [0, 1] | | each movable object's start shifted 10 cm, redrawn if it would collide | direction per object |
| Task | `language` | [0, 1] | | paraphrase tier 4 of 4: the goal with no object names | which variant |

The values are `SEVERITY_ONE` in `src/perturbations.py`. Positive always means more of the named quantity. Severity
scales the distance from nominal: linearly for blur, colour shift, orbit angle and position shift;
geometrically for brightness, mass, friction and damping (factor = end ^ |s|); in mireds (1e6 / K, roughly perceptually even)
for light temperature; and as tier ⌈4 s⌉ for language. Signed perturbations draw nothing: the sign is the direction.
The others draw only a direction or variant, so episodes at one severity are equally far from nominal.

The ends are guesses. The task 3 sweep below calibrated the earlier definitions; light temperature, the camera orbit
and every negative side are new and have not been swept.

### Camera pose keeps the scene in frame

The main camera orbits about the vertical axis through the point it looks at (where its optical axis meets the plane
at the objects' mean height), so it stays aimed at the same spot, at the same height and distance. Every robot body,
object and fixture whose origin the unperturbed camera sees, inside a 5% margin, must stay in frame. When the orbit
loses one, the camera is pulled straight back along its axis, 1 cm at a time, until all are in again (at most 1 m).
The pull-back is recorded as `dolly_m`; anything still out at the limit as `lost_points`.

A single orbit angle without the pull-back would not do: several libero_10 scenes already have an object at the
frame's edge (task 4's plate, task 9's microwave), so any orbit loses it, and the largest angle that kept every task
in frame was 5°. With the pull-back, ±45° keeps every point in frame on all ten tasks, initial states 0 to 4, at
severities ±0.5 and ±1. The largest pull-back is 18 cm (tasks 0 and 1); most tasks need none.
`scripts/render_perturbations.py` repeats the check on every render.

## Use

```bash
# one perturbation, all ten libero_10 tasks, 50 episodes each, 10 copies per task in parallel
bash scripts/run_evaluation.sh --checkpoint base --base_policy <dir> --output_dir runs/eval/blur05 \
  --parallel 10 --perturb blur=0.5
# several at once
bash scripts/run_evaluation.sh ... --perturb object_mass=0.5 --perturb light_temperature=-0.25
# severity against success on one task, policy and environments built once
python scripts/perturbation_sweep.py --base_policy <dir> --checkpoint base --output_dir runs/sweep/task3
# what the visual perturbations look like
python scripts/render_perturbations.py --output_dir runs/renders
```

`eval_cli.py` writes `perturbation.json` next to the episode records. Without `--perturb` no wrapper is built.

## Design

One `PerturbationWrapper` (`src/perturbations.py`) applies every perturbation, inside each environment's worker
process, between LeRobot's `LiberoEnv` and the episode cap (`src/env_libero.py`). It has to be in the worker: mass,
friction, damping, lights, colours and the camera are fields of the MuJoCo model, which exists only there.

LIBERO resets with a hard reset that reloads the model from XML, so every edit is applied again after every reset, in
a fixed order: model edits, then start-position shifts, then settle steps, then one re-render, then pixel edits. A
stack of one wrapper per perturbation would make that order depend on the stacking order.

Severity is set at construction (`severities={...}`) and can be changed with `set_severities`, through
`ve.call("set_severities", {...})`, without rebuilding the environments. It takes effect at the next reset. Unknown
names and values outside a perturbation's range are refused, since a misspelled perturbation that silently did nothing would read as
robustness. A perturbation at severity 0 is not instantiated: severity 0 renders bit for bit like the unperturbed
environment, which `scripts/render_perturbations.py` checks for every task.

Seeding: each perturbation draws from its own stream keyed on (perturbation seed, perturbation, suite, task, initial
state, split, repeat). In the `eval` split the repeat is 0, so an episode's perturbation depends only on its task and
initial state, and two checkpoints see the same one. In the `train` split the repeat counts a worker's visits to an
initial state, so revisits get fresh draws. Training does not take perturbations yet; `train_flow_rl.py` would pass
`perturbation=` to `build_env` with `split="train"`.

`eval_cli.py --parallel N` runs N copies of a task side by side. Episode e still starts from initial state e % 50,
and with `--policy_seed` the flow noise is keyed on (task index, episode, decision), so it does not depend on N, on
which other tasks are listed, or where. For `libero_10:0..9` in order that is the key the earlier evaluations used.

## Limits

- `language` covers `libero_10` only and is refused elsewhere. The instruction is fixed per environment rather than per
  episode, because the evaluator and the rollout read the prompts once.
- `camera_pose` moves the main camera only; the wrist camera rides on the gripper. It checks the origins of bodies,
  not their extents, so a large fixture can be partly cut off while its origin stays in frame.
- `object_position` keeps an object at its stored position when all 20 drawn directions collide, and records that in
  the episode's `perturbation` info (`unshifted_bodies`). It does not check that a shifted object stays on the table.
- `object_color` shifts the material colour, which MuJoCo multiplies the texture by; every libero_10 object is
  textured with a white material, so the shift is a per-channel gain and the texture keeps its pattern.
  Material colours above 1 do brighten the render; channels are clipped only at 0.

## First calibration: task 3, earlier definitions

Run before the sliders became signed. At that time brightness drew its direction per episode, `light_color` (since
replaced by `light_temperature`) tinted the lights a random saturated hue, and `camera_pose` moved the camera 10 cm
and turned it 15° in random directions. Those three rows do not describe the current perturbations. object_friction
was the slippery direction only, which is now its negative side (the 0.25 column is today's -0.25, and so on). The
remaining rows are the current definitions' positive side.

`scripts/perturbation_sweep.py`, base policy (pretrained, zero-initialised adapters), `libero_10:3` ("put the black
bowl in the bottom drawer of the cabinet and close it"), 10 episodes per point on initial states 0 to 9, 10 copies in
parallel, `--policy_seed 0`, horizon 520. Severity 0 is not rerun: it is episodes 0 to 9 of task 3 in the 500 episode
base evaluation (`runs/eval/base`), which drew the same flow noise from the same initial states, 9/10. That pairing is
not exact: the batch held ten different tasks there and ten copies of task 3 here, so bf16 batching and LIBERO's
fixture placement (below) differ.

Successes out of 10:

| Perturbation | 0 | 0.25 | 0.5 | 0.75 | 1 |
| --- | --- | --- | --- | --- | --- |
| brightness | 9 | 10 | 8 | 7 | 0 |
| blur | 9 | 5 | 0 | 0 | 0 |
| light_color (retired) | 9 | 9 | 6 | 3 | 1 |
| object_color | 9 | 10 | 9 | 9 | 10 |
| camera_pose | 9 | 6 | 5 | 4 | 4 |
| object_mass | 9 | 8 | 1 | 0 | 0 |
| object_friction | 9 | 10 | 8 | 9 | 0 |
| joint_damping | 9 | 7 | 10 | 9 | 8 |
| object_position | 9 | 9 | 5 | 2 | 1 |
| language | 9 | 3 | 0 | 0 | 0 |

Ten episodes per point resolve only large differences: a 95% interval on 5/10 is roughly 24% to 76%, so the dips and
rebounds within 2 of each other (brightness 0.25, friction 0.5 to 0.75, damping 0.25 to 0.5) are noise.

What it says about the severity 1 guesses, for this task:

- Severity 1 breaks the policy (at most 1/10) for brightness, blur, light_color, object_mass, object_friction,
  object_position and language.
- object_color does not: 10/10 at full tint. Recolouring the black bowl and the bottle does not disturb the policy on
  this task. Either the guess is too weak or the policy does not use object colour here; a sweep on a task whose
  objects are told apart by colour (task 4, the white and yellow mugs) separates the two.
- joint_damping does not: 8/10 at ×100. The operational space controller appears to compensate. The maximum needs
  to be much larger, or the perturbation changed (controller gains instead of passive damping).
- camera_pose levels off at 4/10. The direction is drawn per episode and scaled by severity, and episodes 1, 3, 5 and
  7 succeed at every severity, so some directions are harmless even at 10 cm and 15°. A larger maximum would help.
- blur, object_mass and language fall off by 0.25 to 0.5, which leaves little range above. Blur's maximum could come
  down (σ 1.25 px already halves success), and mass's (×32 at 0.5 is already 1/10). For language, tier 1, synonyms
  only, is 3/10: the policy is sensitive to the exact wording of the instruction even when nothing about the task
  changes.
- object_friction is a cliff between ×0.03 (0.75, 9/10) and ×0.01 (1, 0/10).

## Found while building this: fixtures move between resets

LIBERO places its fixtures (cabinets, racks, stoves) with a random draw at every hard reset. The stored initial state
restores joint positions only, and fixtures have no joints, so it does not undo this. The draw is seeded by the reset
seed, but LIBERO also appends one entry to `object_property_initializers` on every hard reset, and each entry draws
once before the fixtures are placed. An environment's k-th reset therefore places its fixtures differently from its
(k+1)-th, about 0.4 to 1.2 cm on task 3's cabinet and wine rack, even with the same seed.

This predates the branch and affects every evaluation so far. It is deterministic given the sequence of resets, so
rerunning the same command reproduces it. But two runs whose environments reset a different number of times (a
different `--tasks` layout or `--parallel`) see different fixture placements for the same episode. The x1 noise is
then paired and the fixtures are not. `scripts/render_perturbations.py` works around it for its own figures by
trimming that list before each reset. Fixing it for training and evaluation is a separate change, and it would move
fixtures relative to the runs recorded so far.

## Second calibration: task 3, current definitions (2026-12-10)

Base policy, `libero_10` task 3, 10 episodes per point, matched to the base eval as before. Severity 0 is that base
eval's episodes 0 to 9 (9/10). object_position was not rerun; its row is the first calibration's, whose definition is
unchanged. Outputs: `runs/sweep/cal2/` (`combined_summary.json`, `sweep.png`, one directory per process).

| Perturbation | -1 | -0.75 | -0.5 | -0.25 | 0 | 0.25 | 0.5 | 0.75 | 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| brightness | 0 | 1 | 4 | 9 | 9 | 9 | 7 | 6 | 4 |
| blur | | | | | 9 | 9 | 7 | 4 | 0 |
| light_temperature | 2 | 3 | 4 | 7 | 9 | 8 | 9 | 8 | 7 |
| object_color | | | | | 9 | 10 | 10 | 9 | 9 |
| camera_pose | 2 | 1 | 3 | 7 | 9 | 8 | 6 | 8 | 1 |
| object_mass | 7 | 10 | 9 | 9 | 9 | 9 | 5 | 5 | 1 |
| object_friction | 0 | 0 | 9 | 9 | 9 | 3 | 5 | 1 | 3 |
| joint_damping | 7 | 8 | 9 | 8 | 9 | 9 | 8 | 4 | 0 |
| object_position | | | | | 9 | 9 | 5 | 2 | 1 |
| language | | | | | 9 | 6 | 2 | 0 | 0 |

- Graded from near base to near zero: blur, brightness's dark side, mass's heavy side, damping's high side,
  object_position, language, camera_pose's clockwise side, light_temperature's warm side (ends at 2/10).
- Too weak: object_color (9/10 at 1, under both definitions), light_temperature's cool side (7/10 at 20000 K),
  mass's light side (7/10 at x0.01), damping's low side (7/10 at x0.01), brightness's bright side (4/10 at x1.8).
- Cliffs: object_friction's slippery side (9/10 at x0.055, 0/10 at x0.013); camera_pose's counter-clockwise side
  (8/10 at 34 deg, 1/10 at 45 deg). Raising friction at all costs most of the success (3/10 at x1.8) and then
  stays flat, so its positive side is a step, not a slope.
- Reruns are noisy. Brightness x1.8 failed on episodes 1, 2, 4, 7 and 8 in the first calibration and succeeded on
  2 and 4 in this one: same episode, factor and flow noise. Near a breaking point the fixture jitter and bf16 batch
  effects flip individual episodes, so differences of about 2/10 between points are not meaningful.

## Third calibration: the weak and cliff sides (2026-12-10)

Only the slider sides that were too weak or had a cliff in calibration 2 were changed and rerun, 10 episodes each on
task 3 (`runs/sweep/cal3/`). Each side keeps whichever calibration grades better; calibration 2's definitions are
kept in `runs/sweep/cal2/definitions/`.

| Side | Calibration 2 end: 0.25 / 0.5 / 0.75 / 1 | Calibration 3 end: 0.25 / 0.5 / 0.75 / 1 | Kept |
| --- | --- | --- | --- |
| brightness + | ×1.8: 9 / 7 / 6 / 4 | ×3: 7 / 4 / 0 / 0 | 3 |
| light_temperature + | 20000 K: 8 / 9 / 8 / 7 | 40000 K, gain 2.5: 9 / 8 / 6 / 5 | 3 |
| object_mass - | ×0.01: 9 / 9 / 10 / 7 | ×0.0001: 10 / 6 / 0 / 0 | 3 |
| object_friction + | ×10: 3 / 5 / 1 / 3 | ×1.8: 9 / 3 / 4 / 2 | 3 |
| object_friction - | ×0.003: 9 / 9 / 0 / 0 | ×0.013: 10 / 10 / 10 / 0 | 2 |
| camera_pose + | 45°: 8 / 6 / 8 / 1 | 60°: 8 / 9 / 1 / 6 | 2 |
| object_color | shift 1.0: 10 / 10 / 9 / 9 | shift 2.0: 10 / 10 / 9 / 8 | 2 |

- object_friction's slippery side is a threshold, not a slope: x0.038 kept 10/10 and x0.013 dropped to 0/10 in
  calibration 3, so narrowing the range only moves where the step falls. Its grippy side is a step between x1.16
  and x1.34.
- camera_pose's counter-clockwise side is not monotone in the orbit angle: 45° gave 1/10 in both calibrations, 60°
  gave 6/10.
- object_color stays weak on task 3 because the shift multiplies the texture and the target bowl is black. It needs
  a task whose objects are light or told apart by colour (task 4) before its scale can be judged.
- joint_damping's low side (7/10 at x0.01) was not changed: damping is already near zero there, so no smaller factor
  can do more. A stronger version would need another mechanism, such as the controller gains.

### Current definitions on task 3

| Perturbation | -1 | -0.75 | -0.5 | -0.25 | 0 | 0.25 | 0.5 | 0.75 | 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| brightness | 0 | 1 | 4 | 9 | 9 | 7 | 4 | 0 | 0 |
| blur | | | | | 9 | 9 | 7 | 4 | 0 |
| light_temperature | 2 | 3 | 4 | 7 | 9 | 9 | 8 | 6 | 5 |
| object_color | | | | | 9 | 10 | 10 | 9 | 9 |
| camera_pose | 2 | 1 | 3 | 7 | 9 | 8 | 6 | 8 | 1 |
| object_mass | 0 | 0 | 6 | 10 | 9 | 9 | 5 | 5 | 1 |
| object_friction | 0 | 0 | 9 | 9 | 9 | 9 | 3 | 4 | 2 |
| joint_damping | 7 | 8 | 9 | 8 | 9 | 9 | 8 | 4 | 0 |
| object_position | | | | | 9 | 9 | 5 | 2 | 1 |
| language | | | | | 9 | 6 | 2 | 0 | 0 |

Collected in `runs/sweep/final_definitions/summary.json`, with the calibration each point comes from.

# Perturbation framework (Workstream B)

This note describes the shared perturbation specification, the seeded sampler, the image perturbations, and the scene perturbations. They are written for the contract in [PROJECT_PLAN.md](./PROJECT_PLAN.md). Nothing here is wired into `collect_rollout` or `evaluate` yet, and nothing here has been measured on a policy.

## What is on this branch

This is the combined branch. The spec and sampler files come from `feature/b-perturbation-spec`, the image files from `feature/b-visual`, and the scene files from `feature/b-spatial`.

| File | Role |
| --- | --- |
| `src/perturbation_spec.py` | The `perturbation_v1` document: the registry of ranges, validation, load, save, and the identity rule |
| `src/perturbation_sample.py` | Seeded draws of the parameters that one episode or one decision uses |
| `tests/test_perturbation_spec.py` | CPU checks for the registry, validation, identity, and combined specs |
| `tests/test_perturbation_sample.py` | CPU checks for reproducibility, ranges, probability, and temporal consistency |
| `src/perturbation_visual.py`, `tests/test_perturbation_visual.py` | The image perturbations and their CPU checks |
| `src/perturbation_scene.py`, `tests/test_perturbation_scene.py` | The scene perturbations and their CPU checks on a fake simulator |

The spec and sampler modules import no PPO, evaluation, simulator, LeRobot, or PyTorch code and need only the standard library and NumPy. The image module also uses PyTorch, and the scene module reaches the simulator only through the object it is given. The tests run with `python tests/test_perturbation_spec.py` and `python tests/test_perturbation_sample.py`.

The modules are flat files in `src/`, not a `src/perturbations/` package as the plan sketches. `scripts/check_import_closure.py` indexes only top-level files in `src/`, `scripts/`, and `tests/`, so an import from a package would be reported as an undeclared third-party dependency.

## The spec

```json
{
  "schema": "perturbation_v1",
  "name": "brightness",
  "family": "visual",
  "split": "seen",
  "severity": 2,
  "probability": 1.0,
  "randomness": "episode",
  "params": {}
}
```

The contract fields are unchanged. `family` is `visual` or `spatial`, `split` is `nominal`, `seen`, or `unseen`, and a document that names more than one split is rejected. Two fields are added, and both have defaults so a contract document still loads:

- `probability` is the chance that the perturbation fires, from 0 to 1. The default is 1.
- `randomness` is `episode` or `observation`. An episode level spec draws its magnitudes once and holds them for the whole episode. An observation level spec draws again on every decision. Only the image perturbations `brightness`, `contrast`, `color_shift`, and `gaussian_noise` can be observation level, because the others act once at reset. Gaussian noise defaults to observation level and the rest default to episode level.

`params` is empty when the sampler should draw the values. A key that is present fixes that value, and it must lie in the range of its own split and severity. The contract example sets `delta` to 0.2 under `seen` at severity 2. That value is in the unseen range here, so it is rejected, and a fixed seen value is accepted only inside the seen range.

A combined condition has `name` and `family` set to `combined` and a list of `components`, each an ordinary spec. Every component must use the split of the combined spec, so a combined spec cannot hold both seen and unseen parts. It adds one value to the family field, which Workstream C should expect in suite files.

### Identity

Severity 0 and the nominal split are both the identity, whatever the probability. `normalized(spec)` maps every identity spec to the same canonical document, so they compare equal, and the sampler returns `active: false` for them without drawing anything. A combined spec is the identity when every component is.

## Seen and unseen ranges

Each perturbation has one magnitude scale that starts at nominal. The seen part is the mild middle of the scale, in both directions around nominal where a direction exists. The unseen part is the extreme end beyond it. Each part has three severity bands, and the six bands form one increasing ladder, so seen 3 ends where unseen 1 begins. The seen and unseen ranges do not overlap. The reason for the split is to test whether a policy trained on mild perturbations holds up at the extreme end of the same perturbation.

Lengths are in meters, angles are in degrees, and image values use the [0, 1] scale that the policy preprocessor receives. A signed parameter can go in either direction, and the table shows its absolute value. For the obstacle a smaller offset from the approach line is a stronger perturbation, so its ladder decreases. No object is shifted more than 0.10 m.

| Name | Parameter | Split | Applied at | Severity 1 / 2 / 3 |
| --- | --- | --- | --- | --- |
| brightness | delta | seen | image | 0.02 to 0.05 / 0.05 to 0.08 / 0.08 to 0.12 |
| brightness | delta | unseen | image | 0.12 to 0.2 / 0.2 to 0.3 / 0.3 to 0.4 |
| contrast | delta | seen | image | 0.03 to 0.08 / 0.08 to 0.14 / 0.14 to 0.2 |
| contrast | delta | unseen | image | 0.2 to 0.35 / 0.35 to 0.5 / 0.5 to 0.65 |
| color_shift | spread | seen | image | 0.02 to 0.04 / 0.04 to 0.06 / 0.06 to 0.08 |
| color_shift | spread | unseen | image | 0.08 to 0.14 / 0.14 to 0.2 / 0.2 to 0.28 |
| gaussian_noise | sigma | seen | image | 0.005 to 0.01 / 0.01 to 0.02 / 0.02 to 0.03 |
| gaussian_noise | sigma | unseen | image | 0.03 to 0.05 / 0.05 to 0.08 / 0.08 to 0.12 |
| distractor_burst | area_fraction | seen | image | 0.01 to 0.02 / 0.02 to 0.03 / 0.03 to 0.05 |
| distractor_burst | area_fraction | unseen | image | 0.05 to 0.08 / 0.08 to 0.12 / 0.12 to 0.16 |
| distractor_burst | burst_length | seen | image | 2 to 2 / 3 to 3 / 4 to 4 |
| distractor_burst | burst_length | unseen | image | 5 to 5 / 6 to 6 / 8 to 8 |
| camera_pose | offset_m | seen | reset | 0.005 to 0.01 / 0.01 to 0.02 / 0.02 to 0.03 |
| camera_pose | offset_m | unseen | reset | 0.03 to 0.04 / 0.04 to 0.05 / 0.05 to 0.06 |
| camera_pose | yaw_deg | seen | reset | 1 to 2 / 2 to 4 / 4 to 6 |
| camera_pose | yaw_deg | unseen | reset | 6 to 9 / 9 to 12 / 12 to 16 |
| target_shift | distance_m | seen | reset | 0.005 to 0.015 / 0.015 to 0.025 / 0.025 to 0.04 |
| target_shift | distance_m | unseen | reset | 0.04 to 0.06 / 0.06 to 0.08 / 0.08 to 0.1 |
| receptacle_shift | distance_m | seen | reset | 0.005 to 0.015 / 0.015 to 0.025 / 0.025 to 0.04 |
| receptacle_shift | distance_m | unseen | reset | 0.04 to 0.06 / 0.06 to 0.08 / 0.08 to 0.1 |
| obstacle | lateral_offset_m | seen | reset | 0.08 to 0.1 / 0.06 to 0.08 / 0.04 to 0.06 |
| obstacle | lateral_offset_m | unseen | reset | 0.02 to 0.04 / 0.01 to 0.02 / 0 to 0.01 |

These numbers are first choices for a course project. They are not yet checked against rendered frames or against the pretrained policy. The seen ranges have to stay mild enough that the policy still succeeds sometimes, or PPO has no reward to learn from, so they may change before the severity ladder is used in a reported run.

## Seeded sampling

`episode_params(spec, episode_id, base_seed)` returns the parameters of one episode, and `observation_params(spec, episode_id, decision, base_seed)` returns the parameters of one decision. Both return plain dictionaries that can be written into an episode record, including the values they drew, such as the sign of a brightness change or the direction of a shift.

Every draw comes from a `SeedSequence` keyed by the perturbation seed, a domain tag, a purpose tag, the name, the severity, the split, the episode id, a component index for combined specs, and for observation level draws the decision index. This gives the properties the plan asks for:

- The same key gives the same values, so two checkpoints evaluated on one scenario see the same perturbation.
- A seen draw and an unseen draw at the same severity differ, because the split is in the key.
- The stream is independent of environment resets and policy noise. `eval_noise.py` uses domain tags 1 and 2. Perturbations use 3 for episode draws and 4 for observation draws, and no draw touches the global NumPy or PyTorch generators.
- The episode id is the identity that `eval_noise.py` already uses, so an episode gets the same perturbation whatever the batch layout is.
- Whether a perturbation fires has its own purpose tag, so changing the probability never changes the values a fired draw would have had. Fixing one parameter in `params` does not move the draw of the others.

With episode level randomness the magnitudes are the same on every decision of an episode, which is the temporal consistency that a lighting change needs. Every observation draw also carries a `pixel_seed` that is new for each decision. The image functions on the visual branch use it for per-pixel noise, so noise changes from one decision to the next while the shape of the perturbation stays fixed.

The distractor burst is an episode level perturbation. Its start decision, patch position, color, and length are drawn once per episode, and the burst covers a fixed window of consecutive decisions.

## Visual perturbations

`src/perturbation_visual.py` applies the image perturbations. It works on the camera tensors after the LIBERO processor and before the policy preprocessor resizes them: float values on the [0, 1] scale, channel first, either one image or a batch. Every function returns a new tensor with the same shape and dtype, clamps back to [0, 1], never writes into its input, and is the identity at a parameter of zero.

| Function | What it does |
| --- | --- |
| `adjust_brightness(image, delta)` | Adds `delta` to every value |
| `adjust_contrast(image, delta)` | Scales each value's distance from its own image mean by `1 + delta` |
| `shift_color(image, gains)` | Multiplies the red, green, and blue channels by one gain each. The sampler draws gains that average 1 |
| `add_gaussian_noise(image, sigma, seed)` | Adds zero-mean noise from a private CPU generator, so the same seed gives bitwise identical noise and the global generator is not used |
| `add_distractor_burst(image, params, decision)` | Paints one solid square patch of the sampled area, position, and color for the decisions inside the burst window |
| `perturb_images(env_obs, spec, episode_ids, decision, base_seed)` | Applies a spec to the `main_images` and `wrist_images` of an observation dictionary and returns a new dictionary |

`perturb_images` changes only those two keys. The states and the task text are left alone, and the input dictionary and tensors are not written into. Each row of the batch is perturbed from its own episode id, so an episode gets the same result whatever the other rows are. The two cameras share the spec but get different noise patterns, because the camera index is part of the noise seed. An identity spec, a probability draw that does not fire, and the scene perturbations (`camera_pose`, `target_shift`, `receptacle_shift`, `obstacle`) all return images equal to the input. The scene perturbations act inside the simulator worker, not on the image.

Temporal consistency follows from the sampler. An episode level brightness, contrast, or color shift holds the same magnitude on every decision. Noise keeps its strength but its pattern changes on every decision, because each decision has its own `pixel_seed`. A distractor patch stays in place for the whole burst.

The tests are in `tests/test_perturbation_visual.py`. They check brightness and contrast against closed-form values on a 2 by 2 image, bitwise reproducible noise for a fixed seed and a changed pattern for a new episode id or decision, values staying in [0, 1], shapes and dtypes, and that only the two image keys change.

## Scene perturbations

`src/perturbation_scene.py` applies the perturbations that change the scene. They run inside the simulator worker, on the live simulation, after a stored initial state has been loaded. They never edit the task files or the scene description and they never add a body, so the task and its success check are the benchmark's own.

The worker hook is in `src/env_libero.py`. The library resets by loading a stored state and then stepping the simulator with a zero action so that objects settle, and it offers no hook between the two. `install_reset_callback` wraps the call that loads the state, so the scene edit runs after the state is loaded and before the settle steps. A moved object therefore lands on the table before the policy sees the first frame. The drawn parameters are written into the worker with `set_attr("reset_params", ...)`, which `EpisodeCapWrapper` forwards to the inner environment like the initial state selector. `reset_params` is None by default, and with None and nothing edited the hook reads and changes nothing, so every existing reset is unchanged. What the hook did on the latest reset is kept in `last_reset_report`.

| Perturbation | What changes |
| --- | --- |
| `target_shift` | The first object named by the task goal moves in the table plane by the drawn distance and direction. Its height and orientation are kept and its velocity is zeroed |
| `receptacle_shift` | The object that owns the goal's region name, such as `basket_1` for `basket_1_contain_region`, moves the same way. A fixture without a free joint is moved through its body position instead |
| `obstacle` | One existing free object that is not part of the task is placed on the line from the gripper to the target, a sideways distance from the line that depends on the severity. A smaller offset blocks more |
| `camera_pose` | The `agentview` camera moves sideways and turns about the vertical axis, so it keeps its tilt |

Safeguards, all checked by the tests on a fake simulator:

- No object moves farther than 0.10 m, and no shifted object starts within 0.06 m of another or past 0.45 m from the table center. A blocked draw is tried again in a direction turned by a multiple of 45 degrees at the same distance, which needs no second random number. If every turn is blocked the shift is skipped and the report says so.
- An obstacle starts at least 0.10 m from the target. It is never a task object. If no point on the line is free, it is skipped and reported.
- The original body position of a moved fixture and the original pose of the camera are cached and restored at the start of every reset, so one episode's edit never carries into the next.
- A nominal reset, an identity spec, a probability draw that does not fire, and the image perturbations all leave the simulator untouched.
- A combined draw applies its scene parts in a fixed order, target, receptacle, obstacle, camera, and updates the simulator once.

### What the LIBERO check showed

The scene functions were run once on the real simulator, on LIBERO-Long task 0 (put both the alphabet soup and the tomato sauce in the basket), stored initial state 0, with the seen and unseen severity 3 draws from the sampler. This was a check that the edits work, and not a measurement of any policy.

- A nominal reset is pixel identical when repeated, and a nominal reset after any of the perturbed resets is pixel identical to the first one, so nothing carries over.
- The target and receptacle moved by the requested distance and the other objects stayed. The simulator stepped 20 zero actions after a perturbed reset without error.
- The camera move changes the main image a lot, by a mean of about 23 of 255 at seen severity 3 and about 37 at unseen severity 3, and leaves the wrist image unchanged. A rendered frame at unseen severity 3 shows a turn of about 15 degrees that puts some objects near the frame edge.
- Three things to know about the obstacle on this task. First, at callback time every object is near table height, but ketchup, orange juice, and milk rise to 0.9 to 1.05 m while settling, so the height test cannot tell which surface an object will end on. The nearest free object here is the milk, and moving it brings it down onto the table. Second, a first version that placed the obstacle 0.08 m from the can pushed the can about 0.1 m while the carton settled, which is why the clearance from the target is 0.10 m. Third, with that clearance the obstacle left the target in place at unseen severity 3 and nudged it by 3.8 cm at seen severity 3. An obstacle can therefore disturb the target slightly, and the report does not record that.

Only task 0 was checked. Other tasks have other layouts, and objects that are stacked or inside a container were not examined. The ranges have not been compared against policy success.

## What is not done

- Any change to `src/rollout.py` or `src/evaluate.py`. `perturb_images` is not called from either, nothing calls `apply_reset_params` or sets `reset_params`, and that hook waits for agreement with Workstreams A and C.
- Any measurement of how a policy behaves under these perturbations, or any check of the image ranges on rendered frames. The scene functions were checked once on LIBERO-Long task 0 only.

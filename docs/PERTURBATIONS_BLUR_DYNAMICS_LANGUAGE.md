# Blur, dynamics, and language perturbations

Branch `feature/b-blur-dynamics-language`, built on `feature/b-combined`. It adds four perturbations from
`feature/environment-perturbations` to the framework in [PERTURBATIONS.md](./PERTURBATIONS.md), following its
conventions: a registry entry with seen and unseen bands, draws from `perturbation_sample`, and an apply function at
one stage. Nothing here is wired into `collect_rollout` or `evaluate`, as for the rest of the framework.

## Files

| File | Role |
| --- | --- |
| `src/perturbation_blur.py`, `tests/test_perturbation_blur.py` | The blur image function, which `perturbation_visual.apply_params` calls, and its CPU checks |
| `src/perturbation_dynamics.py`, `tests/test_perturbation_dynamics.py` | Object mass and arm joint damping, run through the scene reset hook, and their CPU checks on a fake simulator |
| `src/perturbation_language.py`, `src/paraphrases.py`, `tests/test_perturbation_language.py` | The language perturbation, the LIBERO-10 paraphrase table, and their CPU checks |

The changes to the shared modules are kept to what the framework needs to know the new names:

- `perturbation_spec.py`: the five registry entries, the families `dynamics` and `language`, and the stage
  `instruction`. The two families are an addition to the `perturbation_v1` contract in PROJECT_PLAN, which lists only
  `visual` and `spatial`, so Workstream C should expect them in suite files.
- `perturbation_sample.py`: one branch that draws the paraphrase variant for `language`.
- `perturbation_scene.py`: the dynamics handlers in `HANDLERS` and at the front of `SCENE_ORDER`, and one branch in
  `_restore_edits` that puts back a cached model field.
- `perturbation_visual.py`: the import of `gaussian_blur` and one branch in `apply_params`.

The tests run with `python tests/test_perturbation_blur.py`, `python tests/test_perturbation_dynamics.py`, and
`python tests/test_perturbation_language.py`. The existing spec, sample, visual, and scene tests are unchanged and
also cover the new registry entries (bands, ladder, identity).

## Ranges

| Name | Parameter | Split | Applied at | Severity 1 / 2 / 3 |
| --- | --- | --- | --- | --- |
| blur | sigma_px | seen | image | 0.15 to 0.3 / 0.3 to 0.45 / 0.45 to 0.6 |
| blur | sigma_px | unseen | image | 0.6 to 1 / 1 to 1.5 / 1.5 to 2 |
| object_mass_heavy | factor | seen | reset | 1.1 to 1.4 / 1.4 to 1.8 / 1.8 to 2.5 |
| object_mass_heavy | factor | unseen | reset | 2.5 to 6 / 6 to 15 / 15 to 40 |
| object_mass_light | factor | seen | reset | 0.5 to 0.8 / 0.3 to 0.5 / 0.1 to 0.3 |
| object_mass_light | factor | unseen | reset | 0.03 to 0.1 / 0.01 to 0.03 / 0.001 to 0.01 |
| joint_damping | factor | seen | reset | 1.5 to 50 / 50 to 75 / 75 to 135 |
| joint_damping | factor | unseen | reset | 135 to 250 / 250 to 500 / 500 to 1000 |
| language | tier | seen | instruction | 1 / 2 / 3 |
| language | tier | unseen | instruction | 4 / 5 / 6 |

Blur is in pixels of the 256 by 256 camera images, and mass and damping are factors on the simulator's own values, so
nominal is 1. Mass has two names because its two directions break the policy at different points and the sampler's
random sign would draw both from one band; the lighter one's ladder decreases, like the obstacle's. Damping keeps only
its stiffer side, since lowering an already small damping barely changed the policy (7 of 10 at x0.01). Language has six
tiers, one per severity.

Joint damping and language were re-cut on 2026-12-13, together with Akram's brightness and color_shift, from a
severity sweep of the pretrained policy on LIBERO-10 tasks 0, 2 and 5 (25 to 50 paired episodes per point and task).
Seen 1, 2 and 3 end where the success rate, relative to the same episodes unperturbed and averaged over the three
tasks, falls to about 90%, 75% and 60%; unseen covers the rest, down to failure. Object mass and blur keep the
earlier cut.

The earlier cut, from the calibration below: seen runs up to the strongest measured value at which the
pretrained policy still kept its unperturbed rate (9 of 10), and unseen runs from there to where it fails, with the
boundaries between unseen severities on measured values. The seen bands between nominal and that limit were not
measured and are spaced evenly (geometrically for factors). Language does not fit that rule, since even tier 1 costs
the policy, so its split is by the kind of change: seen keeps the sentence and swaps words (tiers 1 and 2), unseen
restructures it or drops the object names (tiers 3 and 4).

## Blur

`gaussian_blur(image, sigma)` blurs each channel with a Gaussian of `sigma` pixels, separably, reflecting at the
borders, with a kernel that reaches three standard deviations on each side. Like the other image perturbations it
applies to both cameras.

## Dynamics perturbations

`src/perturbation_dynamics.py` changes the physics of the scene. Its handlers run inside `apply_reset_params`, before the scene perturbations, so they share the worker hook, the cache, and the report, and an object that a scene perturbation moves settles under the changed physics.

| Perturbation | What changes |
| --- | --- |
| `object_mass_heavy`, `object_mass_light` | The mass and the inertia of every movable object, and of every body under it, are multiplied by the drawn factor. Fixtures and the robot are not changed |
| `joint_damping` | The damping of the seven arm joints (`robot0_joint*`) is multiplied by the drawn factor. The gripper fingers and the controller are not changed |

Every edit starts from the original value, which is cached the first time it is touched and put back at the start of the next reset, so factors never compound across episodes. If a combined spec holds both mass perturbations, the later one in the order (light) wins.

Checked once on the real simulator, LIBERO-10 task 3, stored initial state 0, with an unseen severity 3 draw of heavy mass and damping combined: the bowl and the wine bottle (the two movable objects) were scaled by the drawn factor and nothing else was, the seven arm joints' damping was scaled, a step ran, and the next nominal reset put back every original value.

## Language perturbation

`src/perturbation_language.py` replaces the instruction the policy reads with a paraphrase from `src/paraphrases.py`. `perturb_instructions(env_obs, spec, episode_ids, base_seed)` works like `perturb_images`: it returns a copy of the observation dictionary from `adapt_observation` in which only `task_descriptions` is replaced, row by row from each row's episode id.

Each task has six tiers of two or three hand-written variants: function word, one content word, synonyms, formatting (capitalised, with or without a full stop), restructured, and minimal (the goal with no object names). The docstring of `src/paraphrases.py` describes each tier and the success rate that placed it. Every paraphrase keeps the task the same, so the simulator, the reward, and the success check are untouched. The tier comes from the severity band and the variant from a seeded draw, so an episode reads the same paraphrase on every decision. The perturbation is episode level only.

The instruction is matched to its task through the table of LIBERO-10 instructions in `paraphrases.ORIGINALS`. An instruction outside that table raises, because passing it through unchanged would read as a policy that is robust to language. Only LIBERO-10 is covered.

Language is the strongest perturbation here: a single changed verb ("grab" for "pick up") took task 5 from 76% to 0%, and capitalising the instruction alone cut all three tasks to under a third of their rate. Seen 3 (synonyms) keeps only about 45% of the base rate, below the 60% the other perturbations use, because no tier was measured between one word and synonyms.

## Calibration behind the new ranges

The pretrained policy (`HuggingFaceVLA/smolvla_libero`) on LIBERO-10 task 3, 10 episodes per point on initial states 0 to 9, from the sweep on `feature/environment-perturbations`. The unperturbed rate is 9 of 10. Ten episodes resolve only large differences: a 95% interval on 5 of 10 runs from about 24% to 76%.

| Perturbation | Value: successes of 10 |
| --- | --- |
| blur | 0.5 px: 9, 1 px: 7, 1.5 px: 4, 2 px: 0 |
| object mass, heavier | x2.5: 9, x6.3: 5, x16: 5, x40: 1 |
| object mass, lighter | x0.1: 10, x0.01: 6, x0.001: 0, x0.0001: 0 |
| joint damping, stiffer | x5.6: 9, x32: 8, x180: 4, x1000: 0 |
| joint damping, looser | x0.01: 7 |
| language | tier 1: 6, tier 2: 2 (3 in an earlier sweep), tiers 3 and 4: 0 |

One task cannot set ranges for all ten, so these are a starting point that a sweep on more tasks should check.

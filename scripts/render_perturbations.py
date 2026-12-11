#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""Render what the policy sees for each LIBERO task: unperturbed, then each visual perturbation at two severities.

One figure per task, written to `<output_dir>/<suite>_task<k>.png`. Columns: the unperturbed environment, then for
each visual perturbation the image at each end of its slider and at zero: -1, 0 and +1 for the signed ones
(brightness, light temperature, camera pose), 0 and 1 for the others. Rows: the main camera and
the wrist camera, the two images the policy reads, shown rotated 180 degrees as the policy receives them. All
images are the first observation after reset, from the same stored initial state.

LIBERO places its fixtures (cabinets, racks) with a random draw at every hard reset, and the draw shifts by one
position per reset because LIBERO appends to `object_property_initializers` on each one. For these figures that
list is trimmed back before every reset, so every column is drawn from the same fixture placement and the columns
differ only by the perturbation. The script also checks that severity zero renders bit for bit like the
unperturbed environment, and that the camera perturbation kept every robot and object point in frame
(`lost_points` empty), and says so.

Usage, from the repository root:

  python scripts/render_perturbations.py --output_dir runs/renders [--suite libero_10] [--tasks 0,1,2]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from env_libero import make_wrapped_env  # noqa: E402
from perturbations import RANGES, SEVERITY_ONE  # noqa: E402

VISUAL = ("brightness", "blur", "light_temperature", "object_color", "camera_pose")


def _pin_fixtures(env):
    """Make every later reset place the fixtures as the first one did; see the module docstring."""
    renv = env.unwrapped._env.env
    base = len(renv.object_property_initializers)

    def reset(seed):
        del renv.object_property_initializers[base:]
        env.set_wrapper_attr("init_state_id", 0)
        env.set_wrapper_attr("_reset_stride", 0)
        return env.reset(seed=seed)
    return reset


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--tasks", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--perturbation_seed", type=int, default=0)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(args.output_dir, exist_ok=True)
    report = {}
    for tid in [int(t) for t in args.tasks.split(",") if t.strip()]:
        env = make_wrapped_env(args.suite, tid, 520,
                               perturbation={"severities": {}, "seed": args.perturbation_seed, "split": "eval"})
        reset = _pin_fixtures(env)
        set_sev = env.get_wrapper_attr("set_severities")
        instruction = env.get_wrapper_attr("task_description")

        set_sev({})
        default, _ = reset(seed=0)
        columns = [("unperturbed", default["pixels"])]
        identical = {}
        params = {}
        for fam in VISUAL:
            lo, hi = RANGES[fam]
            for sev in ((lo, 0.0, hi) if lo < 0 else (0.0, hi)):
                set_sev({fam: sev})
                obs, info = reset(seed=0)
                columns.append(("%s\ns=%+g" % (fam.replace("_", " "), sev) if sev else
                                "%s\ns=0" % fam.replace("_", " "), obs["pixels"]))
                if sev == 0.0:
                    identical[fam] = all(np.array_equal(obs["pixels"][c], default["pixels"][c])
                                         for c in default["pixels"])
                else:
                    params["%s@%+g" % (fam, sev)] = info.get("perturbation", {}).get("params", {}).get(fam)
        env.close()

        cams = [("main camera", "image"), ("wrist camera", "image2")]
        fig, axes = plt.subplots(len(cams), len(columns), figsize=(1.9 * len(columns), 2.1 * len(cams) + 0.6))
        for c, (title, pix) in enumerate(columns):
            for r, (cam_title, cam) in enumerate(cams):
                ax = axes[r, c]
                # Rotated 180 degrees, as LeRobot's LIBERO processor does before the policy sees the image.
                ax.imshow(pix[cam][::-1, ::-1])
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(title, fontsize=8)
                if c == 0:
                    ax.set_ylabel(cam_title, fontsize=8)
        fig.suptitle("%s task %d: %s" % (args.suite, tid, instruction), fontsize=10)
        fig.tight_layout()
        path = os.path.join(args.output_dir, "%s_task%d.png" % (args.suite, tid))
        fig.savefig(path, dpi=110)
        plt.close(fig)
        lost = {k: v["lost_points"] for k, v in params.items() if k.startswith("camera_pose") and v["lost_points"]}
        report[tid] = {"instruction": instruction, "figure": os.path.abspath(path),
                       "severity_zero_identical": identical, "end_params": params, "camera_lost_points": lost}
        print("task %d: %s  severity 0 identical: %s  camera lost points: %s  dolly: %s"
              % (tid, path, all(identical.values()), lost or "none",
                 {k: v["dolly_m"] for k, v in params.items() if k.startswith("camera_pose")}), flush=True)

    with open(os.path.join(args.output_dir, "render_report.json"), "w") as fh:
        json.dump({"severity_one": {k: SEVERITY_ONE[k] for k in VISUAL}, "tasks": report}, fh, indent=2)


if __name__ == "__main__":
    main()

"""Validate the paired records and refresh QC and OGPO matrix reports."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import stat
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qc_eval import summarize

MATRIX = [(task, seed) for seed in range(3) for task in (2, 5, 0)]


def load(path):
    return json.loads(path.read_text())


def rows(path, *, live=False):
    with path.open() as stream:
        for line in stream:
            if live and not line.endswith("\n"):
                break
            yield json.loads(line)


def replace(path, content):
    if path.exists() and path.read_text() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        stream.write(content)
    tmp = Path(stream.name)
    tmp.chmod(stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o644)
    tmp.replace(path)


def run_paths(root, task, seed, kind):
    if kind == "qc" and (task, seed) == (2, 0):
        return root / "full_gpu2_utd4", root / "final_eval_ep801"
    name = f"t{task}_s{seed}"
    return root / name, root / f"{name}_eval"


def available_eval(directory, task, seed, kind, *, legacy=False):
    """Prefer the original valid result. Recovery never overwrites its artifacts."""
    try:
        result = validate_eval(directory, task, seed, kind, legacy=legacy)
    except (OSError, ValueError, KeyError, TypeError):
        directory = directory.with_name(directory.name + "_recovered")
        result = validate_eval(directory, task, seed, kind)
    return directory, result


def check(expected, recorded, field):
    if isinstance(expected, dict):
        if not isinstance(recorded, dict) or recorded.keys() != expected.keys():
            raise ValueError(f"{field} keys differ")
        for key in expected:
            check(expected[key], recorded[key], f"{field}.{key}")
    elif isinstance(expected, list):
        if not isinstance(recorded, list) or len(recorded) != len(expected):
            raise ValueError(f"{field} length differs")
        for index, (a, b) in enumerate(zip(expected, recorded)):
            check(a, b, f"{field}[{index}]")
    elif isinstance(expected, float):
        if type(recorded) not in (int, float) or not math.isclose(expected, recorded, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"{field} differs ({recorded!r}, expected {expected!r})")
    elif type(expected) is not type(recorded) or expected != recorded:
        raise ValueError(f"{field} differs ({recorded!r}, expected {expected!r})")


def validate_eval(directory, task, seed, kind, episodes=100, *, legacy=False):
    summary = load(directory / "summary.json")
    args = summary["args"]
    for field, value in {"task_id": task, "seed": seed, "episodes": episodes,
                         "suite": "libero_10", "episode_length": 520, "chunk_h": 10,
                         "denoise_steps": 10, "n_candidates": 16 if kind == "qc" else 8}.items():
        check(value, args[field], f"args.{field}")
    if args.get("init_states") is not None or args.get("skip_base"):
        raise ValueError("evaluation must use the standard paired states and base arm")

    arms = {"base": {}, "steered": {}}
    if kind == "ogpo":
        arms["finetuned"] = {}
    for row in rows(directory / "eval_records.jsonl"):
        arm, eid = row["mode"], row["episode_id"]
        if arm not in arms or type(eid) is not int or not 0 <= eid < episodes:
            raise ValueError(f"unexpected arm or episode id {arm!r}/{eid!r}")
        if eid in arms[arm]:
            raise ValueError(f"duplicate {arm} episode {eid}")
        if type(row["success"]) is not bool:
            raise ValueError(f"{arm} episode {eid} has invalid success")
        step = row["succ_step"]
        if type(step) is not int or not (1 <= step <= 520 if row["success"] else step == -1):
            raise ValueError(f"{arm} episode {eid} has invalid success step")
        if not legacy or "init_state" in row:
            check(eid % 50, row["init_state"], f"{arm} episode {eid} initial state")
        arms[arm][eid] = row

    for arm, records in arms.items():
        if len(records) != episodes:
            raise ValueError(f"{arm} has {len(records)}/{episodes} episodes")
    base = list(arms["base"].values())
    steered = list(arms["steered"].values())
    result = summarize(base, steered)
    for field, expected in result.items():
        check(expected, summary[field], field)
    if kind == "ogpo":
        finetuned = list(arms["finetuned"].values())
        result["finetuned_vs_base"] = summarize(base, finetuned)
        expected = {k: v for k, v in result["finetuned_vs_base"].items() if k != "per_init_state"}
        check(expected, summary["finetuned_vs_base"], "finetuned_vs_base")
        result["steered_vs_finetuned"] = summarize(finetuned, steered)
    result["seconds"] = summary.get("seconds")
    return result


def metrics(run, cap=None, *, live=False):
    episodes, training = {}, {}
    for row in rows(run / "metrics.jsonl", live=live):
        if row["type"] == "episode" and (cap is None or row["episode"] <= cap):
            episodes[row["episode"]] = row
        elif row["type"] == "train":
            training[row["decisions"]] = row
    last_step = episodes[max(episodes)]["env_steps"] if episodes else 0
    return (sorted(episodes.values(), key=lambda row: row["episode"]),
            [row for _, row in sorted(training.items()) if cap is None or row["env_steps"] <= last_step])


def arm_text(arm):
    lo, hi = arm["wilson95"]
    return f'{arm["successes"]}/100 ({lo:.0%}–{hi:.0%})'


def comparison(result):
    flips = result["flips"]
    return f'{flips["fail_to_success"]}/{flips["success_to_fail"]}, p={result["sign_test_p"]:.3g}'


def warmup(episodes, kind):
    warm = episodes[:100] if kind == "qc" else [r for r in episodes if r["env_steps"] <= 20_000]
    return f'{sum(r["success"] for r in warm)}/{len(warm)}' if warm else "—"


REPORT_TOP = "\n<!-- BEGIN GENERATED MATRIX -->\n"
REPORT_END = "<!-- END GENERATED MATRIX -->"


def refresh(kind, root, doc, figures, *, qc_root=None):
    from plot_qc_results import plot

    if kind == "qc":
        lines = ["", "## Three-task matrix", "",
                 "Each final evaluation uses 50 initial states with two noise draws per state. Parentheses show 95% Wilson intervals. "
                 "Flips count fail-to-success and success-to-fail pairs, followed by the two-sided exact sign-test p-value. "
                 "The warm-up column is the observed training baseline over the first 100 episodes.", "",
                 "| Task | Seed | Episodes trained | Warm-up | Base | Steered | Flips and p |",
                 "|---|---:|---:|---:|---|---|---|"]
    else:
        lines = [""]
        calibration = root / "queue" / "calibration.json"
        smoke = root / "queue" / "smoke_pass.json"
        if calibration.is_file():
            chosen = load(calibration)
            lines.extend(["## Task-2 calibration", "",
                          "| Actor batch | Group | Env steps/s | GPU memory peak (MiB) | Projected training (hours) | Eligible |",
                          "|---:|---:|---:|---:|---:|---|"])
            for pilot in chosen["pilots"]:
                speed = f'{pilot["env_steps_per_s"]:.1f}' if "env_steps_per_s" in pilot else "—"
                hours = f'{pilot["estimated_hours"]:.2f}' if "estimated_hours" in pilot else "—"
                lines.append(f'| {pilot["actor_batch"]} | {pilot["group"]} | {speed} | '
                             f'{pilot.get("peak_mib", pilot["device_peak_mib"])} | {hours} | '
                             f'{"Yes" if pilot["eligible"] else "No"} |')
            lines.extend(["", f'The selected pilot uses actor batch {chosen["actor_batch"]}, group {chosen["group"]}, and '
                          f'{chosen["num_envs"]} environments. Pilot dispatch requires {chosen["train_min_mib"]:,} MiB free '
                          f'for training and {chosen["eval_min_mib"]:,} MiB free for evaluation.', ""])
        if smoke.is_file():
            observed = load(smoke)
            lo_ratio, hi_ratio = observed["metrics"]["ratio_mean"]
            lo_clip, hi_clip = observed["metrics"]["clip_frac"]
            lo_ca, hi_ca = observed["metrics"]["adv_zero_frac"]
            lines.extend([f'Smoke warm-up success was {observed["warm_successes"]}/{observed["warm_episodes"]}. '
                          f'Across {observed["smoke_steered_episodes"]} fully steered episodes and the restoration '
                          f'continuation, mean ratios ranged from {lo_ratio:.3f} to {hi_ratio:.3f}, clipping from '
                          f'{lo_clip:.1%} to {hi_clip:.1%}, and zero conservative advantages from {lo_ca:.1%} '
                          f'to {hi_ca:.1%}. All three evaluation arms passed validation.', ""])
        lines.extend(["## Three-task matrix", "",
                 "Each arm uses the same 100 initial state and noise pairs within its run. Parentheses show 95% Wilson intervals. "
                 "Each comparison gives fail-to-success and success-to-fail flips and the two-sided exact sign-test p-value. "
                 "Warm-up success includes episodes completed by environment step 20,000.", "",
                 "| Task | Seed | Warm-up | Base | EMA ODE | EMA + critic | EMA ODE vs base | EMA + critic vs base | EMA + critic vs EMA ODE | QC base → steered |",
                 "|---|---:|---:|---|---|---|---|---|---|---|"])
    count = 0
    task_results = {0: [], 2: [], 5: []}
    for task in (2, 5, 0):
        for seed in range(3):
            run, evaluation = run_paths(root, task, seed, kind)
            legacy = kind == "qc" and (task, seed) == (2, 0) and evaluation.name == "final_eval_ep801"
            cap = 801 if legacy else 800
            eps, train = metrics(run, cap, live=True) if (run / "metrics.jsonl").is_file() else ([], [])
            warm = warmup(eps, kind)
            try:
                evaluation, result = available_eval(evaluation, task, seed, kind, legacy=legacy)
            except (OSError, ValueError, KeyError, TypeError):
                prefix = f"| {task} | {seed} | {len(eps) or '—' } | {warm}" if kind == "qc" else f"| {task} | {seed} | {warm}"
                lines.append(prefix + (" | Pending | — | — |" if kind == "qc" else " | Pending | — | — | — | — | — | — |"))
                continue
            count += 1
            if kind == "qc":
                lines.append(f'| {task} | {seed} | {cap} | {warm} | {arm_text(result["base"])} | '
                             f'{arm_text(result["steered"])} | {comparison(result)} |')
            else:
                qc_comparison = "—"
                if qc_root is not None:
                    _, qc_eval = run_paths(qc_root, task, seed, "qc")
                    try:
                        _, qc = available_eval(qc_eval, task, seed, "qc", legacy=(task, seed) == (2, 0))
                    except (OSError, ValueError, KeyError, TypeError):
                        pass
                    else:
                        qc_comparison = f'{qc["base"]["successes"]} → {qc["steered"]["successes"]}'
                fine = result["finetuned_vs_base"]
                task_results[task].append((result["base"]["successes"], fine["steered"]["successes"],
                                           result["steered"]["successes"]))
                lines.append(f'| {task} | {seed} | {warm} | {arm_text(result["base"])} | {arm_text(fine["steered"])} | '
                             f'{arm_text(result["steered"])} | {comparison(fine)} | {comparison(result)} | '
                             f'{comparison(result["steered_vs_finetuned"])} | {qc_comparison} |')
            fig = figures / f"t{task}_s{seed}.png"
            inputs = (evaluation / "summary.json", evaluation / "eval_records.jsonl", Path(__file__),
                      Path(sys.modules[plot.__module__].__file__))
            if not fig.exists() or fig.stat().st_mtime < max(p.stat().st_mtime for p in inputs):
                plot(eps, train, result, fig, kind, task, seed)
    if kind == "ogpo":
        lines.extend(["", "### Mean success over validated seeds", "",
                      "Each line shows base → EMA ODE → EMA with critic, with the final gain in percentage points.", ""])
        for task, results in task_results.items():
            if results:
                base, ema, steered = (sum(arm) / len(results) for arm in zip(*results))
                lines.append(f"- Task {task} ({len(results)}/3 seeds) · "
                             f"{base:.1f}% → {ema:.1f}% → {steered:.1f}% ({steered - base:+.1f} pp)")
    lines.extend(["", f"Validated evaluations: **{count}/9**.", "",
                  ""])
    existing = doc.read_text()
    head, marker, rest = existing.partition(REPORT_TOP)
    tail = rest.partition(REPORT_END)[2] if marker else "\n"
    replace(doc, head.rstrip() + "\n" + REPORT_TOP + "\n".join(lines) + REPORT_END + tail)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("qc", "ogpo"))
    parser.add_argument("root", type=Path)
    parser.add_argument("doc", type=Path)
    parser.add_argument("figures", type=Path)
    parser.add_argument("--qc-root", type=Path)
    args = parser.parse_args()
    print(f"{refresh(args.kind, args.root, args.doc, args.figures, qc_root=args.qc_root)}/9 validated")


if __name__ == "__main__":
    main()

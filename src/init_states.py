# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""Choose which stored LIBERO initial states a run trains on or evaluates on.

The simulator wrapper picks a worker's start configuration as `_init_states[init_state_id % len(_init_states)]`
and then adds `_reset_stride` to `init_state_id`. A stride cannot walk an arbitrary subset, so a training
restriction replaces each worker's `_init_states` table by the chosen rows; the same modulo and stride then cycle
through exactly those rows. Evaluation instead maps episode i to `states[i % len(states)]` and writes that id
directly, with the full table in place. Nothing here touches env_libero.py.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

N_INIT_STATES = 50


def parse_states(spec: Optional[str], n_total: int = N_INIT_STATES) -> Optional[List[int]]:
    """'0,3,10-14' becomes [0, 3, 10, 11, 12, 13, 14] (order kept, duplicates rejected). None or '' gives None."""
    if spec is None or not str(spec).strip():
        return None
    out: List[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            lo, hi = int(a), int(b)
            if hi < lo:
                raise ValueError("empty range %r" % part)
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(part))
    if not out:
        return None
    if len(set(out)) != len(out):
        raise ValueError("duplicate init states in %r" % spec)
    bad = [s for s in out if not 0 <= s < n_total]
    if bad:
        raise ValueError("init states %s outside [0, %d)" % (bad, n_total))
    return out


def restrict_train_states(ve, full_tables: Sequence, ids: Optional[Sequence[int]]) -> None:
    """Make every worker's wrapper cycle only through `ids` (None restores the full table).

    `full_tables` is the per-worker full table read once with `ve.get_attr("_init_states")`. Call before
    `set_initial_states(ve, "train", ...)`; that call sets the starting ids and the stride.
    """
    if ids is None:
        ve.set_attr("_init_states", list(full_tables))
    else:
        sel = list(ids)
        ve.set_attr("_init_states", [t[sel] for t in full_tables])

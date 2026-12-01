"""Exit flags in PySORTD ConstructRashomonSet, commit d987ddfa.

This is a direct reading of src/solver/solver.cpp lines 1276-1287.
is_exhausted starts true. It becomes false only when a bundle is added
and the running size then meets max_num_trees, or the one-second clock
is already outside the time limit. A bundle whose objective exceeds the
Rashomon bound stops the loop and leaves is_exhausted true. The size is
increased by GetNumSolutions() before the cap is tested, so one bundle
can pass the cap.

is_complete_enumaration is not this flag. solver.cpp line 250 sets it
from stopwatch.IsWithinTimeLimit() after the loop.
"""

from __future__ import annotations

SOLUTION_PRECISION = 1e-4


def rashomon_loop_exit(bundles, bound, cap, time_inside_limit):
    """Return (is_exhausted, reported_size) for one Rashomon scan.

    bundles: (objective, n_solutions) in the order the tracker yields them.
    time_inside_limit: one boolean per bundle, read when that bundle is visited.
    """
    if len(bundles) != len(time_inside_limit):
        raise ValueError("time flags must align with bundles")
    if cap < 1:
        raise ValueError("max_num_trees is at least 1")
    size = 0
    exhausted = True
    for (objective, n_solutions), inside in zip(bundles, time_inside_limit):
        if n_solutions < 1:
            raise ValueError("a bundle contains at least one tree")
        if objective > bound + SOLUTION_PRECISION:
            break
        size += int(n_solutions)
        if size >= cap or not inside:
            exhausted = False
            break
    return exhausted, size

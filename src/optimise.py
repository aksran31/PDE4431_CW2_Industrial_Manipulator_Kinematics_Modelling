# Pick-order optimiser: try every order of the three cubes and every way of matching
# cubes to shelves (3! x 3! = 36 plans), and keep the fastest one that is reachable.
# Orders are compared with plan_duration (IK only at the key poses); only the winner is
# planned in full, frame by frame.
from itertools import permutations
from config.robot_parameters import OBJECTS, SHELVES
from src.planner import plan_task, plan_duration


def all_timings(progress=None):
    combos = [list(zip(c, s)) for c in permutations(OBJECTS) for s in permutations(SHELVES)]
    results = []
    for i, jobs in enumerate(combos, 1):
        try:
            results.append((plan_duration(jobs), jobs))
        except ValueError:            # a target or swing outside the joint limits
            pass
        if progress:
            progress(i, len(combos))
    return sorted(results, key=lambda r: r[0])


def all_plans(progress=None):
    # (time, jobs, frames) for every reachable order, fastest first; frames only for the fastest
    timings = all_timings(progress)
    if not timings:
        return []
    best_t, best_jobs = timings[0]
    return [(best_t, best_jobs, plan_task(best_jobs))] + [(t, j, None) for t, j in timings[1:]]


def describe(jobs):
    return ", ".join(f"{c}->{s}" for c, s in jobs)

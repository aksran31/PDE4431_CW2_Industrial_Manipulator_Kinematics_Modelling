# Pick-order optimiser: try every order of the three cubes and every way of matching
# cubes to shelves (3! x 3! = 36 plans), and keep the fastest one that is reachable.
from itertools import permutations
from config.robot_parameters import OBJECTS, SHELVES
from src.planner import plan_task, FPS


def all_plans():
    results = []
    for cubes in permutations(OBJECTS):
        for shelves in permutations(SHELVES):
            jobs = list(zip(cubes, shelves))
            try:
                frames = plan_task(jobs)
            except ValueError:            # a target or swing outside the joint limits
                continue
            results.append((len(frames) / FPS, jobs, frames))
    return sorted(results, key=lambda r: r[0])


def describe(jobs):
    return ", ".join(f"{c}->{s}" for c, s in jobs)

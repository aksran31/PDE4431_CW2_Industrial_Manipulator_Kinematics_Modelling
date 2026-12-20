# Stage 8: compare all 36 plans, check the best one for collisions, plot its joint profiles
import os
import matplotlib
matplotlib.use("Agg")
from src.optimise import all_plans, describe
from src.collision import check
from src.plots import joint_profiles
from src.planner import DEFAULT_JOBS

os.makedirs("results", exist_ok=True)
plans = all_plans()
print(f"{len(plans)} reachable plans (of 36). Fastest first:\n")
lines = []
for t, jobs, _ in plans:
    tag = "  <- default" if jobs == DEFAULT_JOBS else ""
    lines.append(f"  {t:5.1f} s   {describe(jobs)}{tag}")
print("\n".join(lines[:8]), "\n  ...\n", "\n".join(lines[-2:]))

best_t, best_jobs, best_frames = plans[0]
print(f"\nbest: {describe(best_jobs)} in {best_t:.1f} s")
w = check(best_frames)
wt = check(best_frames, travel_only=True)
print(f"closest approach overall : {w['clearance'] * 1000:.0f} mm to {w['what']} during '{w['label']}'"
      f"  ->  {'NO COLLISION' if w['clearance'] > 0 else 'COLLISION!'}")
print(f"closest approach in travel: {wt['clearance'] * 1000:.0f} mm to {wt['what']} during '{wt['label']}'")
joint_profiles(best_frames, "results/joint_profiles.png", f"best plan: {describe(best_jobs)}, {best_t:.1f} s")

with open("results/plan_comparison.txt", "w") as fh:
    fh.write("\n".join(lines) + f"\n\nbest plan closest approach: {w['clearance'] * 1000:.0f} mm to {w['what']}"
             f" (in travel moves: {wt['clearance'] * 1000:.0f} mm)\n")
print("saved results/joint_profiles.png and results/plan_comparison.txt")

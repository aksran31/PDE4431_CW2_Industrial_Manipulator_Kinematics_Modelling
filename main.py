# Front panel: single-target buttons + the full pick-and-place task
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, CheckButtons
from config.robot_parameters import OBJECTS, OBJECT_YAW, SHELVES, place_point, shelf_yaw
from src.kinematics import dh_table
from src.planner import plan_task, move_to, HOME, OPEN, FPS
from src.scene import Scene, BG, LINE

fig = plt.figure(figsize=(13, 8), facecolor=BG)
ax = fig.add_axes([0.0, 0.08, 0.66, 0.86], projection="3d")
scene = Scene(ax)
info = fig.text(0.67, 0.93, "", va="top", family="monospace", fontsize=10, color=LINE)
title = fig.text(0.33, 0.95, "", ha="center", fontsize=13, color="white")

st = dict(q=HOME.copy(), queue=[], label="home", paused=False,
          cubes={k: (p.copy(), OBJECT_YAW[k]) for k, p in OBJECTS.items()}, grip=OPEN, holding=None, last=time.time())


def show():
    q = st["q"]
    tcp = scene.update(q, None, st["cubes"], st["grip"])
    rows = "\n".join(f"  {i}  {np.degrees(t):7.1f}  {d:5.3f}  {a:3.1f}  {np.degrees(al):5.0f}"
                     for i, (t, d, a, al) in enumerate(dh_table(q), 1))
    title.set_text(st["label"] + ("   [paused]" if st["paused"] else ""))
    info.set_text(f"q1 base yaw   {np.degrees(q[0]):7.1f} deg\n"
                  f"q2 lift       {q[1]:7.3f} m\n"
                  f"q3 telescope  {q[2]:7.3f} m\n"
                  f"q4 wrist roll {np.degrees(q[3]):7.1f} deg\n\n"
                  f"TCP  x {tcp[0]:6.3f}  y {tcp[1]:6.3f}  z {tcp[2]:6.3f}\n"
                  f"holding: {st['holding'] or '-'}\n\n"
                  f"DH (theta deg, d m, a, alpha deg)\n{rows}")
    fig.canvas.draw_idle()


def tick():
    now = time.time()
    lag, st["last"] = now - st["last"], now
    if not st["queue"] or st["paused"]:
        return
    for _ in range(min(int(np.clip(round(lag * FPS), 1, 4)), len(st["queue"]))):   # skip frames if drawing is slow
        f = st["queue"].pop(0)
        st["q"], st["label"] = f["q"], f["label"]
        if f["cubes"] is not None:
            st["cubes"], st["grip"], st["holding"] = f["cubes"], f["grip"], f["holding"]
    show()


def target(p, label, yaw=0.0):
    if st["holding"]:
        return
    try:
        st["queue"] = move_to(st["q"], p, label, yaw)
    except ValueError as e:
        st["label"] = str(e); show()


def run_task(_=None):
    st["cubes"] = {k: (p.copy(), OBJECT_YAW[k]) for k, p in OBJECTS.items()}
    scene.trail_pts = []
    st["queue"] = move_to(st["q"], scene_start(), "moving to start", 0.0, 1.2) + plan_task()


best = {}


def run_best(_=None):
    # plans all 36 orders once (about 3 s), then replays the fastest
    if not best:
        from src.optimise import all_plans, describe
        t, jobs, frames = all_plans()[0]
        best.update(frames=frames, name=f"best order {describe(jobs)} ({t:.1f} s)")
    st["cubes"] = {k: (p.copy(), OBJECT_YAW[k]) for k, p in OBJECTS.items()}
    scene.trail_pts = []
    frames = [dict(f, label=f"{best['name']} | {f['label']}") for f in best["frames"]]
    st["queue"] = move_to(st["q"], scene_start(), "moving to start", 0.0, 1.2) + frames


def scene_start():
    from src.kinematics import tcp_position
    return tcp_position(HOME)


def pause(_=None):
    st["paused"] = not st["paused"]; show()


def reset(_=None):
    st.update(q=HOME.copy(), queue=[], label="home", paused=False, holding=None, grip=OPEN,
              cubes={k: (p.copy(), OBJECT_YAW[k]) for k, p in OBJECTS.items()})
    scene.trail_pts = []
    show()


buttons = [("Home", lambda e: target(scene_start(), "home"))]
buttons += [(f"Floor {k}", (lambda k: lambda e: target(OBJECTS[k], f"floor cube {k}", OBJECT_YAW[k]))(k)) for k in OBJECTS]
buttons += [(f"Shelf {k}", (lambda k: lambda e: target(place_point(k), f"shelf {k}", shelf_yaw(k)))(k)) for k in SHELVES]
buttons += [("RUN TASK", run_task), ("BEST ORDER", run_best), ("Pause", pause), ("Reset", reset)]
widgets = []
for i, (name, cb) in enumerate(buttons):
    b = Button(fig.add_axes([0.67 + (i % 4) * 0.08, 0.20 - (i // 4) * 0.065, 0.075, 0.052]), name,
               color="#7a4b00" if name in ("RUN TASK", "BEST ORDER") else "#1f3b57", hovercolor="#3d5a80")
    b.label.set_color("white")
    b.on_clicked(cb)
    widgets.append(b)

VIEWS = [("DH frames", "frames"), ("Trail", "trail"), ("Robot shell", "shell"), ("Reach rings", "rings")]
chk = CheckButtons(fig.add_axes([0.67, 0.27, 0.13, 0.13], facecolor=BG), [v[0] for v in VIEWS],
                   [scene.show[k] for _, k in VIEWS])
for lbl in chk.labels:
    lbl.set_color(LINE)


def toggle(label):
    key = dict(VIEWS)[label]
    scene.show[key] = not scene.show[key]
    show()


chk.on_clicked(toggle)
widgets.append(chk)


def clear_trail(_=None):
    scene.trail_pts = []
    show()


b_clear = Button(fig.add_axes([0.81, 0.35, 0.09, 0.05]), "Clear trail", color="#1f3b57", hovercolor="#3d5a80")
b_clear.label.set_color("white")
b_clear.on_clicked(clear_trail)
widgets.append(b_clear)

timer = fig.canvas.new_timer(interval=int(1000 / FPS))
timer.add_callback(tick)
timer.start()
show()

if __name__ == "__main__":
    plt.show()

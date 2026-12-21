# R-P-P-R control station: target buttons, full task, optimised order, live shelf editing,
# extra links after J4, view toggles, top-down mini-map and joint gauges.
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle, Circle
from matplotlib.widgets import Button, CheckButtons, TextBox
from config import robot_parameters as cfg
from config.robot_parameters import OBJECTS, OBJECT_YAW, SHELVES, place_point, shelf_yaw, CUBE
from src import robot_model as rm
from src.planner import plan_task, move_to, OPEN, FPS
from src.collision import check
from src.scene import Scene, BG, PANEL, LINE, SLIDE, EXTRA, CUBE_COL

AMBER, WHITE, DIM = "#ffb347", "#e8eef5", "#5f7f9f"
DEFAULT_SHELVES = {k: tuple(v) for k, v in SHELVES.items()}

fig = plt.figure(figsize=(16, 9), facecolor=BG)
try:
    fig.canvas.manager.set_window_title("RPPR control station")
except AttributeError:
    pass

# ---------------- layout: sidebar | 3D view | mini-map + gauges + DH table ----------------
fig.add_artist(Rectangle((0, 0), 0.205, 1, transform=fig.transFigure, facecolor=PANEL, zorder=-1))
fig.add_artist(Rectangle((0.705, 0), 0.295, 1, transform=fig.transFigure, facecolor=PANEL, zorder=-1))
fig.text(0.012, 0.968, "RPPR", fontsize=20, fontweight="bold", color=AMBER, family="monospace")
fig.text(0.075, 0.972, "cylindrical manipulator", fontsize=9.5, color=LINE)
fig.text(0.075, 0.956, "control station  |  PDE4431 CW2", fontsize=8, color=DIM)


def header(y, text):
    fig.text(0.012, y, text, fontsize=8.5, color=AMBER, family="monospace", fontweight="bold")
    fig.add_artist(Line2D([0.012, 0.195], [y - 0.006, y - 0.006], transform=fig.transFigure, color="#2b4566", lw=0.8))


ax = fig.add_axes([0.205, 0.05, 0.50, 0.90], projection="3d")
scene = Scene(ax)
phase = fig.text(0.455, 0.955, "", ha="center", fontsize=12, color=WHITE)
status = fig.text(0.215, 0.018, "", fontsize=9, color=AMBER, family="monospace")

st = dict(q=rm.home(), queue=[], label="home", paused=False, holding=None, grip=OPEN,
          cubes={k: (p.copy(), OBJECT_YAW[k]) for k, p in OBJECTS.items()}, last=time.time(), best=None)
widgets = []


def btn(rect, label, cb, colour="#1f3b57"):
    b = Button(fig.add_axes(rect), label, color=colour, hovercolor="#3d5a80")
    b.label.set_color("white"); b.label.set_fontsize(9)
    b.on_clicked(cb); widgets.append(b)
    return b


def say(msg):
    status.set_text(msg)
    fig.canvas.draw_idle()


# ---------------- mini-map (top-down view of the workcell) ----------------
mm = fig.add_axes([0.725, 0.56, 0.255, 0.37], facecolor=BG)
mm.set_aspect("equal"); mm.set_xlim(-1.3, 1.3); mm.set_ylim(-1.3, 1.3)
mm.tick_params(colors=DIM, labelsize=7)
for s in mm.spines.values():
    s.set_color("#2b4566")
mm.set_title("TOP VIEW", color=AMBER, fontsize=8.5, family="monospace", loc="left")
for r in (0.40, 1.20):
    mm.add_patch(Circle((0, 0), r, fill=False, ec=LINE, ls="--", lw=0.6, alpha=0.5))
mm.add_patch(Circle((0, 0), 0.11, fc="#1f3b57", ec=LINE, lw=0.6))
mm_shelves, mm_cubes = [], {}
for k in OBJECTS:
    mm_cubes[k] = mm.add_patch(Polygon(np.zeros((4, 2)), fc=CUBE_COL[k], ec="k", lw=0.4, zorder=4))
mm_arm, = mm.plot([], [], color=LINE, lw=4, solid_capstyle="round", zorder=5)
mm_tele, = mm.plot([], [], color=SLIDE, lw=2.5, zorder=5)
mm_extra, = mm.plot([], [], color=EXTRA, lw=2, zorder=5)
mm_tcp, = mm.plot([], [], "o", ms=5, color="#ff6b6b", zorder=6)
mm_trail, = mm.plot([], [], color="#ff6b6b", lw=0.6, alpha=0.5, zorder=3)


def square(c, size, yaw):
    s = size / 2
    pts = np.array([[-s, -s], [s, -s], [s, s], [-s, s]])
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return pts @ R.T + c[:2]


def draw_mm_shelves():
    for p in mm_shelves:
        p.remove()
    mm_shelves.clear()
    for name, (x, y, h) in SHELVES.items():
        mm_shelves.append(mm.add_patch(Polygon(square(np.array([x, y]), 0.30, shelf_yaw(name)),
                                               fc="#3d5a80", ec=LINE, lw=0.5, zorder=2)))
        mm_shelves.append(mm.text(x, y, f"S{name}\n{h:.2f}", color=WHITE, fontsize=7, ha="center", va="center", zorder=7))


# ---------------- joint gauges ----------------
gauge_ax = fig.add_axes([0.765, 0.305, 0.215, 0.19], facecolor=BG)
gauge = {}


def build_gauges():
    gauge_ax.cla()
    gauge_ax.set_facecolor(BG)
    gauge_ax.set_title("JOINTS", color=AMBER, fontsize=8.5, family="monospace", loc="left")
    n = rm.n()
    gauge_ax.set_xlim(0, 1); gauge_ax.set_ylim(-0.6, n - 0.4); gauge_ax.invert_yaxis()
    gauge_ax.set_xticks([]); gauge_ax.set_yticks(range(n))
    gauge_ax.set_yticklabels([f"J{i + 1} {j.kind}" for i, j in enumerate(rm.joints())], color=LINE, fontsize=8)
    for s in gauge_ax.spines.values():
        s.set_visible(False)
    gauge_ax.tick_params(length=0)
    cols = [SLIDE if j.kind == "P" else "#5fa8ff" for j in rm.joints()]
    cols = [EXTRA if i >= 4 else c for i, c in enumerate(cols)]
    gauge_ax.barh(range(n), [1] * n, height=0.55, color="#1f3b57")
    gauge["bars"] = gauge_ax.barh(range(n), [0] * n, height=0.55, color=cols)
    gauge["text"] = [gauge_ax.text(0.98, i, "", ha="right", va="center", color=WHITE, fontsize=7.5,
                                   family="monospace") for i in range(n)]


def update_gauges(q):
    lo, hi = rm.limits()
    frac = np.clip((q - lo) / (hi - lo), 0, 1)
    for i, (bar, txt, j) in enumerate(zip(gauge["bars"], gauge["text"], rm.joints())):
        bar.set_width(frac[i])
        txt.set_text(f"{np.degrees(q[i]) + 0.0:7.1f} deg" if j.kind == "R" else f"{q[i] + 0.0:6.3f} m")


dh_text = fig.text(0.722, 0.272, "", va="top", family="monospace", fontsize=8.2, color=LINE)


# ---------------- drawing ----------------
def show():
    q = st["q"]
    tcp = scene.update(q, None, st["cubes"], st["grip"])
    F = rm.fk(q)
    P = np.array([T[:3, 3] for T in F])
    fixed_end = P[2] + cfg.ARM_BASE * F[2][:3, 2]
    mm_arm.set_data([0, fixed_end[0]], [0, fixed_end[1]])
    mm_tele.set_data([fixed_end[0], P[3][0]], [fixed_end[1], P[3][1]])
    mm_extra.set_data(P[3:, 0], P[3:, 1]) if rm.n() > 4 else mm_extra.set_data([], [])
    mm_tcp.set_data([tcp[0]], [tcp[1]])
    T = np.array(scene.trail_pts)
    mm_trail.set_data(T[:, 0], T[:, 1]) if scene.show["trail"] else mm_trail.set_data([], [])
    for k, (c, yaw) in st["cubes"].items():
        mm_cubes[k].set_xy(square(c, CUBE * 1.6, yaw))
    update_gauges(q)
    rows = []
    for i, (j, qi) in enumerate(zip(rm.joints(), q), 1):
        th, d, a, al = j.row(qi)
        rows.append(f" {i}  {j.kind}  {np.degrees(th) + 0.0:7.1f}{'*' if j.kind == 'R' else ' '} {d:6.3f}{'*' if j.kind == 'P' else ' '}"
                    f" {a:5.2f} {np.degrees(al):5.0f}{'  +' if i > 4 else ''}")
    dh_text.set_text("DH TABLE (live)        * variable, + added\n"
                     " i  T  theta(deg)    d(m)   a(m) alpha\n " + "-" * 40 + "\n" + "\n".join(rows) +
                     f"\n\n TCP  x {tcp[0]:6.3f}  y {tcp[1]:6.3f}  z {tcp[2]:6.3f}\n holding: {st['holding'] or '-'}")
    phase.set_text(st["label"] + ("   [paused]" if st["paused"] else ""))
    fig.canvas.draw_idle()


def tick():
    now = time.time()
    lag, st["last"] = now - st["last"], now
    if not st["queue"] or st["paused"]:
        return
    for _ in range(min(int(np.clip(round(lag * FPS), 1, 4)), len(st["queue"]))):
        f = st["queue"].pop(0)
        st["q"], st["label"] = f["q"], f["label"]
        if f["cubes"] is not None:
            st["cubes"], st["grip"], st["holding"] = f["cubes"], f["grip"], f["holding"]
    show()


def fresh_cubes():
    return {k: (p.copy(), OBJECT_YAW[k]) for k, p in OBJECTS.items()}


# ---------------- actions ----------------
def target(p, label, yaw=0.0):
    if st["holding"] or st["queue"]:
        return say("wait for the current move to finish")
    try:
        st["queue"] = move_to(st["q"], p, label, yaw)
        say(label)
    except ValueError as e:
        say(str(e))


def start(frames, name):
    st["cubes"] = fresh_cubes()
    scene.trail_pts = []
    lead = move_to(st["q"], rm.tcp(rm.home()), "moving to start", 0.0, 1.2)
    st["queue"] = lead + [dict(f, label=f"{name} | {f['label']}") for f in frames]


def run_task(_=None):
    try:
        start(plan_task(), "task A->1, B->2, C->3")
        say("running the full pick-and-place task")
    except ValueError as e:
        say("can't run the task: " + str(e))


def run_best(_=None):
    if st["best"] is None:
        say("planning all 36 orders ..."); plt.pause(0.01)
        from src.optimise import all_plans, describe
        plans = all_plans()
        if not plans:
            return say("no order works with this setup")
        t, jobs, frames = plans[0]
        st["best"] = (frames, f"best order {describe(jobs)} ({t:.1f} s, {len(plans)} plans tried)")
    start(*st["best"])
    say(st["best"][1])


def pause(_=None):
    st["paused"] = not st["paused"]; show()


def reset(_=None):
    st.update(q=rm.home(), queue=[], label="home", paused=False, holding=None, grip=OPEN, cubes=fresh_cubes())
    scene.trail_pts = []
    show()


def chain_changed(msg):
    reset()
    st["best"] = None
    build_gauges()
    try:
        frames = plan_task()
        w = check(frames)
        ok = f"task OK ({len(frames) / FPS:.1f} s, closest {w['clearance'] * 1000:.0f} mm)" if w["clearance"] > 0 \
            else f"task would hit {w['what']}"
    except ValueError as e:
        ok = f"can't do the task: {e}"
    show()
    say(f"{msg}  ->  {ok}")


def extra(action):
    def cb(_):
        try:
            {"R": lambda: rm.add_extra("R"), "P": lambda: rm.add_extra("P"), "twist": rm.twist_last,
             "remove": rm.remove_extra, "longer": lambda: rm.resize_last(0.05),
             "shorter": lambda: rm.resize_last(-0.05)}[action]()
        except ValueError as e:
            return say(str(e))
        j = rm.joints()[-1]
        desc = (f"J{rm.n()} {j.kind}: a={j.a:.2f} d={j.d:.2f} alpha={np.degrees(j.alpha):.0f}"
                if rm.n() > 4 else "base R-P-P-R only")
        chain_changed(desc)
    return cb


# ---------------- shelf editor ----------------
def shelf_problem(new):
    names = list(new)
    for k, (x, y, h) in new.items():
        r, ang = np.hypot(x, y), np.degrees(np.arctan2(y, x))
        if not 0.50 <= r <= 1.10:
            return f"S{k}: distance from the robot must be 0.50-1.10 m (is {r:.2f})"
        if not 0.10 <= h <= 1.45:
            return f"S{k}: height must be 0.10-1.45 m (is {h:.2f})"
        if abs(ang) > 165:
            return f"S{k}: angle {ang:.0f} deg is too close to the base's +-170 deg limit"
        for c, p in OBJECTS.items():
            if np.hypot(x - p[0], y - p[1]) < 0.28:
                return f"S{k}: too close to floor cube {c}"
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if np.hypot(new[a][0] - new[b][0], new[a][1] - new[b][1]) < 0.42:
                return f"S{a} and S{b} overlap - keep their centres 0.42 m apart"
    return None


def apply_shelves(_=None, values=None):
    old = dict(SHELVES)
    try:
        new = values or {k: tuple(float(v) for v in tb.text.replace(";", ",").split(",")) for k, tb in shelf_boxes.items()}
        assert all(len(v) == 3 for v in new.values())
    except (ValueError, AssertionError):
        return say("type each shelf as  x, y, h  (metres)")
    problem = shelf_problem(new)
    if not problem:
        SHELVES.update(new)
        try:
            w = check(plan_task())
            if w["clearance"] <= 0:
                problem = f"the arm would hit {w['what']} during '{w['label']}'"
        except ValueError as e:
            problem = str(e)
        if problem:
            SHELVES.update(old)
    if problem:
        for k, tb in shelf_boxes.items():           # put the boxes back to the shelves actually in use
            tb.set_val(", ".join(f"{v:.2f}" for v in SHELVES[k]))
        return say("shelves NOT changed: " + problem)
    st["best"] = None
    scene.draw_shelves(); draw_mm_shelves(); reset()
    say("shelves moved - full task re-planned and collision-checked: OK")


def default_shelves(_=None):
    for k, tb in shelf_boxes.items():
        tb.set_val(", ".join(f"{v:.2f}" for v in DEFAULT_SHELVES[k]))
    apply_shelves(values=dict(DEFAULT_SHELVES))


# ---------------- sidebar widgets ----------------
W, H2, X1, X2 = 0.088, 0.036, 0.012, 0.107
header(0.925, "TARGETS")
grid = [("Home", lambda e: target(rm.tcp(rm.home()), "home"))]
grid += [(f"Floor {k}", (lambda k: lambda e: target(OBJECTS[k], f"floor cube {k}", OBJECT_YAW[k]))(k)) for k in OBJECTS]
grid += [(f"Shelf {k}", (lambda k: lambda e: target(place_point(k), f"shelf {k}", shelf_yaw(k)))(k)) for k in SHELVES]
for i, (name, cb) in enumerate(grid):
    btn([X1 if i % 2 == 0 else X2, 0.875 - (i // 2) * 0.044, W, H2], name, cb)

header(0.70, "TASK")
btn([X1, 0.65, W, H2], "RUN TASK", run_task, "#7a4b00")
btn([X2, 0.65, W, H2], "BEST ORDER", run_best, "#7a4b00")
btn([X1, 0.606, W, H2], "Pause", pause)
btn([X2, 0.606, W, H2], "Reset", reset)

header(0.575, "VIEW")
VIEWS = [("DH frames", "frames"), ("Trail", "trail"), ("Robot shell", "shell"), ("Reach rings", "rings")]
chk = CheckButtons(fig.add_axes([X1, 0.455, 0.105, 0.105], facecolor=PANEL), [v[0] for v in VIEWS],
                   [scene.show[k] for _, k in VIEWS])
for lbl in chk.labels:
    lbl.set_color(LINE); lbl.set_fontsize(9)
chk.on_clicked(lambda label: (scene.show.__setitem__(dict(VIEWS)[label], not scene.show[dict(VIEWS)[label]]), show()))
widgets.append(chk)
btn([0.122, 0.52, 0.073, H2], "Clear trail", lambda e: (scene.trail_pts.clear(), show()))

header(0.425, "SHELVES   x, y, h (m)")
shelf_boxes = {}
for i, k in enumerate(SHELVES):
    tb = TextBox(fig.add_axes([0.042, 0.378 - i * 0.042, 0.153, 0.032]), f"S{k} ",
                 initial=", ".join(f"{v:.2f}" for v in SHELVES[k]), color="#0e1a2b", hovercolor="#1f3b57")
    tb.label.set_color(LINE); tb.text_disp.set_color(WHITE); tb.text_disp.set_fontsize(9)
    shelf_boxes[k] = tb; widgets.append(tb)
btn([X1, 0.247, W, H2], "Apply", apply_shelves, "#2d6a4f")
btn([X2, 0.247, W, H2], "Defaults", default_shelves)

header(0.215, "EXTRA LINKS after J4")
btn([X1, 0.165, W, H2], "+ revolute", extra("R"))
btn([X2, 0.165, W, H2], "+ prismatic", extra("P"))
btn([X1, 0.121, W, H2], "twist last", extra("twist"))
btn([X2, 0.121, W, H2], "remove last", extra("remove"))
btn([X1, 0.077, W, H2], "longer", extra("longer"))
btn([X2, 0.077, W, H2], "shorter", extra("shorter"))
fig.text(0.012, 0.045, "green = added links (IK switches to DLS)", fontsize=7.5, color=EXTRA)

draw_mm_shelves()
build_gauges()
timer = fig.canvas.new_timer(interval=int(1000 / FPS))
timer.add_callback(tick)
timer.start()
show()
say("ready - pick a target, run the task, move the shelves or add links")

if __name__ == "__main__":
    plt.show()

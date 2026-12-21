# R-P-P-R control station
#   CONTROL tab : target buttons, full task, optimised order, view layers
#   SHELVES tab : move any shelf with angle / distance / height sliders (ranges shown), re-planned on Apply
#   JOINTS tab  : add joints after J4 (type, axis, length), with an instant "can it still do the task?" check
#   view buttons: 3D, TOP, FRONT, SIDE        right panel: top-view map, joint gauges, live DH table
import time
import textwrap
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle, Circle
from matplotlib.widgets import Button, CheckButtons, Slider
from config import robot_parameters as cfg
from config.robot_parameters import OBJECTS, OBJECT_YAW, SHELVES, place_point, shelf_yaw, CUBE
from src import robot_model as rm
from src.planner import plan_task, move_to, OPEN, FPS
from src.collision import check
from src.scene import Scene, BG, PANEL, LINE, SLIDE, EXTRA, CUBE_COL

AMBER, WHITE, DIM, GOOD, BAD = "#ffb347", "#e8eef5", "#5f7f9f", "#7bd389", "#ff6b6b"
BTN, BTN_ON, BTN_HOT = "#1f3b57", "#3d6a99", "#7a4b00"
DEFAULT_SHELVES = {k: tuple(v) for k, v in SHELVES.items()}
RANGES = {"angle": (-165, 165), "dist": (0.50, 1.10), "height": (0.10, 1.45)}

fig = plt.figure(figsize=(16, 9), facecolor=BG)
try:
    fig.canvas.manager.set_window_title("RPPR control station")
except AttributeError:
    pass

fig.add_artist(Rectangle((0, 0), 0.205, 1, transform=fig.transFigure, facecolor=PANEL, zorder=-1))
fig.add_artist(Rectangle((0.705, 0), 0.295, 1, transform=fig.transFigure, facecolor=PANEL, zorder=-1))
fig.text(0.012, 0.962, "RPPR", fontsize=20, fontweight="bold", color=AMBER, family="monospace")
fig.text(0.075, 0.966, "cylindrical manipulator", fontsize=9.5, color=LINE)
fig.text(0.075, 0.950, "control station  |  PDE4431 CW2", fontsize=8, color=DIM)

ax = fig.add_axes([0.205, 0.05, 0.50, 0.85], projection="3d")
scene = Scene(ax)
phase = fig.text(0.455, 0.962, "", ha="center", fontsize=12, color=WHITE)
status = fig.text(0.215, 0.018, "", fontsize=9, color=AMBER, family="monospace")
timer_text = fig.text(0.698, 0.912, "", ha="right", fontsize=13, color=AMBER, family="monospace", fontweight="bold")
timer_sub = fig.text(0.698, 0.893, "", ha="right", fontsize=8, color=DIM, family="monospace")

st = dict(q=rm.home(), queue=[], label="home", paused=False, holding=None, grip=OPEN, syncing=False,
          cubes={k: (p.copy(), OBJECT_YAW[k]) for k, p in OBJECTS.items()}, last=time.time(), best=None,
          sel="1", draft=dict(SHELVES), jtype="R", tilted=False, run=None, log=[])
widgets, pages, tab_buttons = [], {"CONTROL": [], "SHELVES": [], "JOINTS": []}, {}
page_widgets = {"CONTROL": [], "SHELVES": [], "JOINTS": []}   # widgets switched OFF when their tab is hidden
page_now = ["CONTROL"]


def on_page(artist, widget=None):
    pages[page_now[0]].append(artist)
    if widget is not None:
        page_widgets[page_now[0]].append(widget)
    return artist


def btn(rect, label, cb, colour=BTN, page=True):
    b = Button(fig.add_axes(rect), label, color=colour, hovercolor="#4b7fb3")
    b.label.set_color("white"); b.label.set_fontsize(9)
    b.on_clicked(cb); widgets.append(b)
    if page:
        on_page(b.ax, b)
    return b


def paint(b, on):
    c = BTN_ON if on else BTN
    b.color = c
    b.ax.set_facecolor(c)


def header(y, text):
    on_page(fig.text(0.012, y, text, fontsize=8.5, color=AMBER, family="monospace", fontweight="bold"))
    on_page(fig.add_artist(Line2D([0.012, 0.195], [y - 0.006, y - 0.006], transform=fig.transFigure,
                                  color="#2b4566", lw=0.8)))


def label(y, text, colour=LINE, size=8.2, x=0.012, **kw):
    return on_page(fig.text(x, y, text, fontsize=size, color=colour, **kw))


def say(msg):
    status.set_text(msg)
    fig.canvas.draw_idle()


def show_page(name):
    # hiding a widget is not enough - matplotlib still sends it clicks - so the widgets
    # on the hidden tabs are also switched off, or a click could press a button underneath
    for p, items in pages.items():
        for a in items:
            a.set_visible(p == name)
        for w in page_widgets[p]:
            w.active = (p == name)          # (CheckButtons.set_active means "tick box N", so use .active)
    for p, b in tab_buttons.items():
        paint(b, p == name)
    fig.canvas.draw_idle()


# ---------------- right panel: map, gauges, DH table ----------------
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
mm_tcp, = mm.plot([], [], "o", ms=5, color=BAD, zorder=6)
mm_trail, = mm.plot([], [], color=BAD, lw=0.6, alpha=0.5, zorder=3)


def deg(v):
    return round(float(np.degrees(v)), 1) + 0.0          # no "-0.0" from tiny rounding errors


def square(c, size, yaw):
    s = size / 2
    pts = np.array([[-s, -s], [s, -s], [s, s], [-s, s]])
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return pts @ R.T + np.asarray(c)[:2]


def draw_mm_shelves(shelves=None):
    for p in mm_shelves:
        p.remove()
    mm_shelves.clear()
    for name, (x, y, h) in (shelves or SHELVES).items():
        edge = AMBER if name == st["sel"] and page_now[0] == "SHELVES" else LINE
        mm_shelves.append(mm.add_patch(Polygon(square((x, y), 0.30, np.arctan2(y, x)),
                                               fc="#3d5a80", ec=edge, lw=1.2 if edge == AMBER else 0.5, zorder=2)))
        mm_shelves.append(mm.text(x, y, f"S{name}\n{h:.2f}", color=WHITE, fontsize=7, ha="center", va="center", zorder=7))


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
    cols = [EXTRA if i >= 4 else (SLIDE if j.kind == "P" else "#5fa8ff") for i, j in enumerate(rm.joints())]
    gauge_ax.barh(range(n), [1] * n, height=0.55, color="#1f3b57")
    gauge["bars"] = gauge_ax.barh(range(n), [0] * n, height=0.55, color=cols)
    gauge["text"] = [gauge_ax.text(0.98, i, "", ha="right", va="center", color=WHITE, fontsize=7.5,
                                   family="monospace") for i in range(n)]


def update_gauges(q):
    lo, hi = rm.limits()
    frac = np.clip((q - lo) / np.maximum(hi - lo, 1e-9), 0, 1)
    for i, (bar, txt, j) in enumerate(zip(gauge["bars"], gauge["text"], rm.joints())):
        bar.set_width(frac[i])
        txt.set_text(f"{deg(q[i]):7.1f} deg" if j.kind == "R" else f"{round(float(q[i]), 3) + 0.0:6.3f} m")


dh_text = fig.text(0.722, 0.272, "", va="top", family="monospace", fontsize=8.2, color=LINE)


def run_elapsed():
    r = st["run"]
    return max(0, r["done"] - r["lead"]) / FPS


def update_timer():
    r = st["run"]
    if r:
        timer_text.set_text(f"RUN {run_elapsed():5.1f} s / {r['planned']:.1f} s")
        timer_sub.set_text(r["name"] + ("   [paused]" if st["paused"] else ""))
    elif st["log"]:
        last = st["log"][-1]
        timer_text.set_text(f"LAST RUN {last['sim']:.1f} s")
        timer_sub.set_text(f"#{last['n']} {last['name']}  ({last['status']})")
    else:
        timer_text.set_text(""); timer_sub.set_text("")


def finish_run(status_word):
    r = st["run"]
    if not r:
        return
    real = time.time() - r["wall0"] - r["paused"] - (time.time() - r["pause_t"] if r["pause_t"] else 0)
    st["log"].append(dict(n=len(st["log"]) + 1, name=r["name"], sim=run_elapsed(), planned=r["planned"],
                          real=real, status=status_word))
    st["run"] = None
    lines = [f"#{e['n']:<2} {e['name']:<14} {e['sim']:5.1f} s" +
             ("" if e["status"] == "done" else "  stopped") for e in st["log"][-7:]]
    log_text.set_text("\n".join(lines))
    say(f"run #{st['log'][-1]['n']} {status_word}: {st['log'][-1]['sim']:.1f} s of motion "
        f"(took {real:.1f} s on screen)")


def show():
    q = st["q"]
    tcp = scene.update(q, None, st["cubes"], st["grip"])
    F = rm.fk(q)
    P = np.array([T[:3, 3] for T in F])
    fixed_end = P[2] + cfg.ARM_BASE * F[2][:3, 2]
    mm_arm.set_data([0, fixed_end[0]], [0, fixed_end[1]])
    mm_tele.set_data([fixed_end[0], P[3][0]], [fixed_end[1], P[3][1]])
    mm_extra.set_data(P[4:, 0], P[4:, 1]) if rm.n() > 4 else mm_extra.set_data([], [])
    mm_tcp.set_data([tcp[0]], [tcp[1]])
    T = np.array(scene.trail_pts)
    mm_trail.set_data(T[:, 0], T[:, 1]) if scene.show["trail"] else mm_trail.set_data([], [])
    for k, (c, yaw) in st["cubes"].items():
        mm_cubes[k].set_xy(square(c, CUBE * 1.6, yaw))
    update_gauges(q)
    rows = []
    for i, (j, qi) in enumerate(zip(rm.joints(), q), 1):
        th, d, a, al = j.row(qi)
        rows.append(f" {i}  {j.kind}  {deg(th):7.1f}{'*' if j.kind == 'R' else ' '} {d:6.3f}{'*' if j.kind == 'P' else ' '}"
                    f" {a:5.2f} {np.degrees(al):5.0f}{'  +' if i > 4 else ''}")
    dh_text.set_text("DH TABLE (live)     * variable  + added\n"
                     " i  T  theta(deg)    d(m)   a(m) alpha\n " + "-" * 40 + "\n" + "\n".join(rows) +
                     f"\n\n TCP  x {tcp[0]:6.3f}  y {tcp[1]:6.3f}  z {tcp[2]:6.3f}\n holding: {st['holding'] or '-'}")
    phase.set_text(st["label"] + ("   [paused]" if st["paused"] else ""))
    update_timer()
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
        if st["run"]:
            st["run"]["done"] += 1
    if st["run"] and not st["queue"]:
        finish_run("done")
    show()


def fresh_cubes():
    return {k: (p.copy(), OBJECT_YAW[k]) for k, p in OBJECTS.items()}


def reset(_=None):
    if st["run"]:
        finish_run("stopped")
    st.update(q=rm.home(), queue=[], label="home", paused=False, holding=None, grip=OPEN, cubes=fresh_cubes())
    scene.trail_pts = []
    show()


def task_check():
    # plan the whole task with the current shelves + chain and collision-check it
    try:
        frames = plan_task()
        w = check(frames)
        if w["clearance"] <= 0:
            where = "at the home position" if w["label"] == "home" else f"during '{w['label']}'"
            return False, f"the arm would hit {w['what']} {where}"
        return True, f"task re-planned ({len(frames) / FPS:.1f} s), no collisions"
    except ValueError as e:
        return False, str(e)


# ---------------- CONTROL tab ----------------
def target(p, label_, yaw=0.0):
    if st["holding"] or st["queue"]:
        return say("wait for the current move to finish")
    try:
        st["queue"] = move_to(st["q"], p, label_, yaw)
        say(label_)
    except ValueError as e:
        say(str(e))


def start(frames, name, short):
    if st["run"]:
        finish_run("stopped")
    st["cubes"] = fresh_cubes()
    scene.trail_pts = []
    lead = move_to(st["q"], rm.tcp(rm.home()), "moving to start", 0.0, 1.2)
    st["queue"] = lead + [dict(f, label=f"{name} | {f['label']}") for f in frames]
    st["paused"] = False
    # the clock covers the task itself (not the short move back to the start pose)
    st["run"] = dict(name=short, planned=len(frames) / FPS, lead=len(lead), done=0,
                     wall0=time.time() + len(lead) / FPS, paused=0.0, pause_t=None)


def run_task(_=None):
    say("planning the task ..."); plt.pause(0.001)
    try:
        start(plan_task(), "task A->1, B->2, C->3", "A1 B2 C3")
        say("running the full pick-and-place task")
    except ValueError as e:
        say("can't run the task: " + str(e))


def run_best(_=None):
    if st["best"] is None:
        from src.optimise import all_plans, describe

        def progress(i, n):                  # keep the window alive and show progress while planning
            if i % 4 == 0 or i == n:
                say(f"timing order {i}/{n} ..." if i < n else "building the full plan for the fastest order ...")
                plt.pause(0.001)

        progress(0, 36)
        plans = all_plans(progress)
        if not plans:
            return say("no order works with this setup")
        t, jobs, frames = plans[0]
        short = "best " + " ".join(c + s for c, s in jobs)
        st["best"] = (frames, f"best order {describe(jobs)} ({t:.1f} s, {len(plans)} plans tried)", short)
    start(*st["best"])
    say(st["best"][1])


def pause(_=None):
    st["paused"] = not st["paused"]
    r = st["run"]
    if r:                                   # keep paused time out of the on-screen run time
        if st["paused"]:
            r["pause_t"] = time.time()
        elif r["pause_t"]:
            r["paused"] += time.time() - r["pause_t"]; r["pause_t"] = None
    show()


W, H2, X1, X2 = 0.088, 0.036, 0.012, 0.107
page_now[0] = "CONTROL"
header(0.865, "TARGETS")
grid = [("Home", lambda e: target(rm.tcp(rm.home()), "home"))]
grid += [(f"Floor {k}", (lambda k: lambda e: target(OBJECTS[k], f"floor cube {k}", OBJECT_YAW[k]))(k)) for k in OBJECTS]
grid += [(f"Shelf {k}", (lambda k: lambda e: target(place_point(k), f"shelf {k}", shelf_yaw(k)))(k)) for k in SHELVES]
for i, (name, cb) in enumerate(grid):
    btn([X1 if i % 2 == 0 else X2, 0.815 - (i // 2) * 0.044, W, H2], name, cb)
header(0.645, "TASK")
btn([X1, 0.597, W, H2], "RUN TASK", run_task, BTN_HOT)
btn([X2, 0.597, W, H2], "BEST ORDER", run_best, BTN_HOT)
btn([X1, 0.553, W, H2], "Pause", pause)
btn([X2, 0.553, W, H2], "Reset", reset)
header(0.515, "VIEW LAYERS")
LAYERS = [("DH frames", "frames"), ("Trail", "trail"), ("Robot shell", "shell"), ("Reach rings", "rings")]
chk = CheckButtons(fig.add_axes([X1, 0.39, 0.105, 0.11], facecolor=PANEL), [v[0] for v in LAYERS],
                   [scene.show[k] for _, k in LAYERS])
for lbl in chk.labels:
    lbl.set_color(LINE); lbl.set_fontsize(9)
chk.on_clicked(lambda name: (scene.show.__setitem__(dict(LAYERS)[name], not scene.show[dict(LAYERS)[name]]), show()))
widgets.append(chk); on_page(chk.ax, chk)
btn([0.122, 0.462, 0.073, H2], "Clear trail", lambda e: (scene.trail_pts.clear(), show()))
header(0.365, "RUN LOG   (motion time per run)")
log_text = label(0.345, "no runs yet", LINE, 8, family="monospace", va="top")
label(0.08, "Time = how long the robot's motion\ntakes, set by the joint speed limits.", DIM, 7.8, va="top")


# ---------------- SHELVES tab ----------------
def polar(x, y):
    return np.degrees(np.arctan2(y, x)), np.hypot(x, y)


def layout_text():
    lines = []
    for k, (x, y, h) in SHELVES.items():
        a, r = polar(x, y)
        lines.append(f"S{k}  {a:6.0f} deg  {r:4.2f} m  h {h:4.2f} m")
    shelf_list.set_text("\n".join(lines))


def load_sliders():
    x, y, h = st["draft"][st["sel"]]
    a, r = polar(x, y)
    st["syncing"] = True
    for key, v in (("angle", a), ("dist", r), ("height", h)):
        sl[key].set_val(float(np.clip(v, *RANGES[key])))
    st["syncing"] = False


def select_shelf(k):
    st["sel"] = k
    for kk, b in shelf_sel.items():
        paint(b, kk == k)
    load_sliders()
    draw_mm_shelves(st["draft"])
    fig.canvas.draw_idle()


def slider_moved(_=None):
    if st["syncing"]:
        return
    a, r, h = np.radians(sl["angle"].val), sl["dist"].val, sl["height"].val
    st["draft"][st["sel"]] = (round(float(r * np.cos(a)), 3), round(float(r * np.sin(a)), 3), round(float(h), 2))
    scene.draw_shelves(st["draft"]); draw_mm_shelves(st["draft"])
    shelf_result.set_text("preview - press Apply to re-plan the task"); shelf_result.set_color(LINE)
    fig.canvas.draw_idle()


def layout_problem(new):
    names = list(new)
    for k, (x, y, h) in new.items():
        for c, p in OBJECTS.items():
            if np.hypot(x - p[0], y - p[1]) < 0.28:
                return f"S{k} is on top of floor cube {c} (keep 0.28 m away)"
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if np.hypot(new[a][0] - new[b][0], new[a][1] - new[b][1]) < 0.42:
                return f"S{a} and S{b} overlap (keep them 0.42 m apart)"
    return None


def apply_shelves(_=None, layout=None):
    new = dict(layout or st["draft"])
    old = dict(SHELVES)
    problem = layout_problem(new)
    if not problem:
        SHELVES.update(new)
        ok, msg = task_check()
        if not ok:
            problem = msg
            SHELVES.update(old)
    if problem:
        shelf_result.set_text(textwrap.fill("REFUSED - " + problem, 40)); shelf_result.set_color(BAD)
    else:
        shelf_result.set_text(textwrap.fill("ACCEPTED - " + msg, 40)); shelf_result.set_color(GOOD)
    st["draft"] = dict(SHELVES)
    st["best"] = None
    load_sliders(); scene.draw_shelves(); draw_mm_shelves(st["draft"]); layout_text(); reset()


def default_shelves(_=None):
    apply_shelves(layout=dict(DEFAULT_SHELVES))


page_now[0] = "SHELVES"
header(0.865, "EDIT A SHELF")
shelf_sel = {}
for i, k in enumerate(SHELVES):
    shelf_sel[k] = btn([0.012 + i * 0.062, 0.815, 0.058, H2], f"S{k}", (lambda k: lambda e: select_shelf(k))(k))
sl = {}
for i, (key, title, fmt) in enumerate((("angle", "ANGLE   -165 to 165 deg", "%.0f deg"),
                                       ("dist", "DISTANCE   0.50 to 1.10 m", "%.2f m"),
                                       ("height", "HEIGHT   0.10 to 1.45 m", "%.2f m"))):
    y = 0.765 - i * 0.06
    label(y, title, WHITE, 8.2)
    s = Slider(fig.add_axes([0.012, y - 0.032, 0.13, 0.022], facecolor="#0e1a2b"), "", *RANGES[key],
               valinit=RANGES[key][0], valstep=1 if key == "angle" else 0.01, valfmt=fmt, color="#3d5a80",
               initcolor="none")
    s.valtext.set_color(WHITE); s.valtext.set_fontsize(8.5)
    s.on_changed(slider_moved)
    sl[key] = s; widgets.append(s); on_page(s.ax, s)
btn([X1, 0.548, W, H2], "Apply", apply_shelves, "#2d6a4f")
btn([X2, 0.548, W, H2], "Defaults", default_shelves)
shelf_result = label(0.528, "", LINE, 7.8, va="top")
header(0.44, "CURRENT LAYOUT")
shelf_list = label(0.425, "", LINE, 7.8, family="monospace", va="top")
label(0.33, "Angle is measured from the x-axis,\ndistance from the robot's centre.\n"
            "Shelves must stay 0.42 m apart and\n0.28 m from the floor cubes. Apply\n"
            "re-plans the whole task and\ncollision-checks it before use.", DIM, 7.8, va="top")


# ---------------- JOINTS tab ----------------
def refresh_chain(msg, ok):
    lines = ["J1  R  base yaw", "J2  P  lift", "J3  P  telescope", "J4  R  wrist roll"]
    lines += [f"J{i + 5}  {j.kind}  + {rm.describe(j)}" for i, j in enumerate(rm.extras())]
    chain_list.set_text("\n".join(lines))
    joint_result.set_text(textwrap.fill(("OK - " if ok else "NOT POSSIBLE - ") + msg, 40))
    joint_result.set_color(GOOD if ok else BAD)
    st["best"] = None
    build_gauges(); reset()


def joint_action(action):
    def cb(_):
        try:
            length = round(length_sl.val, 2)
            if action == "add":
                rm.add_joint(st["jtype"], length, st["tilted"])
            elif action == "update":
                rm.update_last(st["jtype"], length, st["tilted"])
            elif action == "remove":
                rm.remove_last()
            else:
                while rm.extras():
                    rm.remove_last()
        except ValueError as e:
            joint_result.set_text(str(e)); joint_result.set_color(BAD); fig.canvas.draw_idle()
            return
        joint_result.set_text("checking the task with this chain ..."); joint_result.set_color(LINE)
        plt.pause(0.01)
        ok, msg = task_check()
        refresh_chain(msg, ok)
        say(f"chain: {'-'.join(j.kind for j in rm.joints())}  ({rm.n()} joints)")
    return cb


def choose(kind=None, tilted=None):
    if kind is not None:
        st["jtype"] = kind
    if tilted is not None:
        st["tilted"] = tilted
    paint(type_btn["R"], st["jtype"] == "R"); paint(type_btn["P"], st["jtype"] == "P")
    paint(axis_btn[False], not st["tilted"]); paint(axis_btn[True], st["tilted"])
    length_title.set_text("LINK LENGTH   0.05 to 0.40 m" if st["jtype"] == "R" else "STROKE   0.05 to 0.40 m")
    fig.canvas.draw_idle()


page_now[0] = "JOINTS"
header(0.865, "ADD A JOINT after J4")
label(0.835, "TYPE", WHITE)
type_btn = {"R": btn([X1, 0.795, W, H2], "Revolute", lambda e: choose(kind="R")),
            "P": btn([X2, 0.795, W, H2], "Prismatic", lambda e: choose(kind="P"))}
label(0.765, "AXIS", WHITE)
axis_btn = {False: btn([X1, 0.725, W, H2], "Vertical", lambda e: choose(tilted=False)),
            True: btn([X2, 0.725, W, H2], "Tilted 90 deg", lambda e: choose(tilted=True))}
length_title = label(0.695, "", WHITE)
length_sl = Slider(fig.add_axes([0.012, 0.663, 0.13, 0.022], facecolor="#0e1a2b"), "", *rm.LENGTH_RANGE,
                   valinit=0.15, valstep=0.01, valfmt="%.2f m", color=EXTRA, initcolor="none")
length_sl.valtext.set_color(WHITE); length_sl.valtext.set_fontsize(8.5)
widgets.append(length_sl); on_page(length_sl.ax, length_sl)
btn([X1, 0.605, W, H2], "Add joint", joint_action("add"), "#2d6a4f")
btn([X2, 0.605, W, H2], "Update last", joint_action("update"))
btn([X1, 0.561, W, H2], "Remove last", joint_action("remove"))
btn([X2, 0.561, W, H2], "Remove all", joint_action("clear"))
joint_result = label(0.535, "", LINE, 7.8, va="top")
header(0.44, "CHAIN")
chain_list = label(0.425, "", LINE, 7.8, family="monospace", va="top")
label(0.25, "Revolute: the link swings around the\ntool axis. Prismatic: slides along it\n"
            "(lowers the gripper). Vertical joints\nkeep the gripper pointing down; a\n"
            "tilted joint usually can't, and the\ncheck will say so. Added joints use\n"
            "damped least-squares IK.", DIM, 7.8, va="top")

# ---------------- tabs + view buttons ----------------
for i, name in enumerate(pages):
    tab_buttons[name] = btn([0.012 + i * 0.062, 0.905, 0.058, 0.034], name, (lambda n: lambda e: switch(n))(name),
                            page=False)
    tab_buttons[name].label.set_fontsize(8)


def switch(name):
    page_now[0] = name
    show_page(name)
    if name == "SHELVES":
        select_shelf(st["sel"])
    else:
        draw_mm_shelves()
    fig.canvas.draw_idle()


fig.text(0.215, 0.917, "VIEW", fontsize=8, color=AMBER, family="monospace", fontweight="bold")
for i, v in enumerate(Scene.VIEWS):
    btn([0.245 + i * 0.047, 0.905, 0.044, 0.032], v, (lambda v: lambda e: (scene.set_view(v), show()))(v), page=False)

layout_text()
choose("R", False)
refresh_chain("base robot only - the task works", True)
draw_mm_shelves()
build_gauges()
switch("CONTROL")
timer = fig.canvas.new_timer(interval=int(1000 / FPS))
timer.add_callback(tick)
timer.start()
show()
say("ready - CONTROL to run the task, SHELVES to move shelves, JOINTS to add joints")

if __name__ == "__main__":
    plt.show()

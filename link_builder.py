# Link Builder: start from my R-P-P-R robot, then add / remove / reshape links and watch the
# DH table, the 3D model and the inverse kinematics adapt. Sliders are rebuilt for every chain.
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider, TextBox
from src.dh_robot import DHRobot, Joint, rppr
from src.scene import style_axes, BG, LINE, SLIDE

TWISTS = [0.0, np.pi / 2, -np.pi / 2]

fig = plt.figure(figsize=(14, 8.5), facecolor=BG)
ax = fig.add_axes([0.0, 0.30, 0.58, 0.68], projection="3d")
style_axes(ax)
ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5); ax.set_zlim(0, 2.5); ax.set_box_aspect((3, 3, 2.5))
info = fig.text(0.60, 0.95, "", va="top", family="monospace", fontsize=9.5, color=LINE)
status = fig.text(0.02, 0.02, "", fontsize=10, color="#ffcf87")

st = dict(robot=rppr(), q=None, path=[], sliders=[], syncing=False, cloud=None, target=None)
st["q"] = np.array([0.0, 0.9, 0.2, 0.0])
links = ax.plot([], [], [], "-", color="#9cc2e5", lw=4, zorder=5)[0]
rev = ax.plot([], [], [], "o", ms=9, mfc=BG, mec="white", mew=1.6, zorder=6)[0]
pri = ax.plot([], [], [], "s", ms=9, mfc=SLIDE, mec="white", mew=1.0, zorder=6)[0]
tip = ax.plot([], [], [], "v", ms=10, color="#ff6b6b", zorder=7)[0]
goal = ax.plot([], [], [], "x", ms=12, mew=2.5, color="#7bd389", zorder=7)[0]
triads = []


def draw():
    r, q = st["robot"], st["q"]
    F = r.fk(q)
    P = np.array([T[:3, 3] for T in F])
    links.set_data_3d(P[:, 0], P[:, 1], P[:, 2])
    R = np.array([P[i] for i, j in enumerate(r.joints) if j.kind == "R"]).reshape(-1, 3)
    Pr = np.array([P[i] for i, j in enumerate(r.joints) if j.kind == "P"]).reshape(-1, 3)
    rev.set_data_3d(R[:, 0], R[:, 1], R[:, 2])
    pri.set_data_3d(Pr[:, 0], Pr[:, 1], Pr[:, 2])
    tip.set_data_3d([P[-1, 0]], [P[-1, 1]], [P[-1, 2]])
    while len(triads) < 3 * len(F):
        triads.append(ax.plot([], [], [], color=("#ff6b6b", "#7bd389", "#5fa8ff")[len(triads) % 3], lw=1.3, zorder=8)[0])
    for i, ln in enumerate(triads):
        k, c = divmod(i, 3)
        if k < len(F):
            e = F[k][:3, 3] + 0.12 * F[k][:3, c]
            ln.set_data_3d([F[k][0, 3], e[0]], [F[k][1, 3], e[1]], [F[k][2, 3], e[2]])
        else:
            ln.set_data_3d([], [], [])
    code = "".join(j.kind for j in r.joints)
    rows = []
    for i, (j, qi) in enumerate(zip(r.joints, q), 1):
        th, d, a, al = j.row(qi)
        rows.append(f" {i}  {j.kind}  {np.degrees(th):7.1f}{'*' if j.kind == 'R' else ' '}"
                    f" {d:6.3f}{'*' if j.kind == 'P' else ' '} {a:5.2f} {np.degrees(al):6.0f}")
    info.set_text(f"CHAIN: {'-'.join(code)}   ({r.n} joints)\n\n"
                  " i  type theta(deg)   d(m)   a(m) alpha\n " + "-" * 40 + "\n" + "\n".join(rows) +
                  "\n   * = joint variable\n\n"
                  f"tip  x {P[-1, 0]:6.3f}  y {P[-1, 1]:6.3f}  z {P[-1, 2]:6.3f}")
    fig.canvas.draw_idle()


def build_sliders():
    for s in st["sliders"]:
        s.ax.remove()
    st["sliders"] = []
    r = st["robot"]
    for i, j in enumerate(r.joints):
        conv = np.degrees if j.kind == "R" else (lambda v: v)
        sax = fig.add_axes([0.08, 0.26 - i * 0.028, 0.42, 0.02], facecolor="#16314d")
        s = Slider(sax, f"J{i + 1} {j.kind} [{'deg' if j.kind == 'R' else 'm'}]", conv(j.lo), conv(j.hi),
                   valinit=conv(st["q"][i]), color=SLIDE if j.kind == "P" else "#5fa8ff")
        s.label.set_color(LINE); s.valtext.set_color(LINE)
        s.on_changed(lambda v, i=i: slider_moved(i))
        st["sliders"].append(s)


def sync_sliders():
    st["syncing"] = True
    for s, j, qi in zip(st["sliders"], st["robot"].joints, st["q"]):
        s.set_val(np.degrees(qi) if j.kind == "R" else qi)
    st["syncing"] = False


def slider_moved(i):
    if st["syncing"]:
        return
    j, v = st["robot"].joints[i], st["sliders"][i].val
    st["q"][i] = np.radians(v) if j.kind == "R" else v
    st["path"] = []
    draw()


def chain_changed(msg):
    st["cloud"] = None if st["cloud"] is None else (st["cloud"].remove() or None)
    build_sliders(); draw(); status.set_text(msg)


def add(kind):
    r = st["robot"]
    if r.n >= 8:
        return status.set_text("8 joints max")
    r.joints.append(Joint("R", 0, 0, 0.25, 0) if kind == "R" else Joint("P", 0, 0.10, 0, 0))
    st["q"] = np.append(st["q"], 0.0 if kind == "R" else 0.1)
    chain_changed(f"added a {'revolute' if kind == 'R' else 'prismatic'} link")


def remove(_):
    r = st["robot"]
    if r.n <= 1:
        return
    r.joints.pop(); st["q"] = st["q"][:-1]
    chain_changed("removed the last link")


def twist(_):
    j = st["robot"].joints[-1]
    k = int(np.argmin([abs(j.alpha - t) for t in TWISTS]))
    j.alpha = TWISTS[(k + 1) % 3]
    chain_changed(f"last link twist alpha = {np.degrees(j.alpha):.0f} deg")


def length(dl):
    j = st["robot"].joints[-1]
    if j.kind == "R":
        j.a = max(0.0, j.a + dl); msg = f"last link a = {j.a:.2f} m"
    else:
        j.d = max(0.0, j.d + dl); msg = f"last link fixed d = {j.d:.2f} m"
    chain_changed(msg)


def reset(_):
    st["robot"], st["q"] = rppr(), np.array([0.0, 0.9, 0.2, 0.0])
    goal.set_data_3d([], [], [])
    chain_changed("back to my R-P-P-R robot")


def solve(_):
    try:
        p = np.array([float(v) for v in tb.text.replace(";", ",").split(",")])
        assert p.size == 3
    except (ValueError, AssertionError):
        return status.set_text("enter the target as x, y, z")
    q, err, it = st["robot"].ik_dls(p, st["q"])
    goal.set_data_3d([p[0]], [p[1]], [p[2]])
    st["path"] = list(np.linspace(st["q"], q, 40))
    status.set_text(f"DLS IK: {'reached' if err < 1e-3 else 'closest reachable point,'} error {err * 1000:.2f} mm "
                    f"after {it} iterations")


def workspace(_):
    if st["cloud"] is not None:
        st["cloud"].remove(); st["cloud"] = None; draw(); return
    r = st["robot"]; lo, hi = r.limits()
    Q = lo + np.random.default_rng(0).random((2500, r.n)) * (hi - lo)
    T = np.array([r.tip(q) for q in Q])
    st["cloud"] = ax.scatter(T[:, 0], T[:, 1], T[:, 2], s=1.5, c=T[:, 2], cmap="cool", alpha=0.35, zorder=1)
    status.set_text(f"workspace: 2500 random poses of this {r.n}-joint chain")
    draw()


def tick():
    if st["path"]:
        st["q"] = st["path"].pop(0)
        sync_sliders() if not st["path"] else None
        draw()


specs = [("+ revolute", lambda e: add("R")), ("+ prismatic", lambda e: add("P")), ("remove last", remove),
         ("twist last", twist), ("longer", lambda e: length(0.05)), ("shorter", lambda e: length(-0.05)),
         ("workspace", workspace), ("reset R-P-P-R", reset)]
widgets = []
for i, (name, cb) in enumerate(specs):
    b = Button(fig.add_axes([0.60 + (i % 4) * 0.095, 0.30 - (i // 4) * 0.065, 0.09, 0.052]), name,
               color="#1f3b57", hovercolor="#3d5a80")
    b.label.set_color("white"); b.on_clicked(cb); widgets.append(b)
tb = TextBox(fig.add_axes([0.70, 0.12, 0.15, 0.045]), "IK target x,y,z ", initial="0.6, 0.4, 0.9",
             color="#16314d", hovercolor="#1f3b57")
tb.label.set_color(LINE); tb.text_disp.set_color("white")
b_ik = Button(fig.add_axes([0.86, 0.12, 0.10, 0.045]), "solve IK (DLS)", color="#7a4b00", hovercolor="#a86a00")
b_ik.label.set_color("white"); b_ik.on_clicked(solve); widgets += [tb, b_ik]

timer = fig.canvas.new_timer(interval=30)
timer.add_callback(tick); timer.start()
build_sliders(); draw()
status.set_text("Link Builder - add links, change their twist and length, then solve IK for any chain")

if __name__ == "__main__":
    plt.show()

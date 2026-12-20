# Stage 5: front panel - one button per target, the robot moves there using IK
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, CheckButtons
from config.robot_parameters import OBJECTS, SHELVES, place_point
from src.kinematics import inverse_kinematics, dh_table
from src.scene import Scene, BG, LINE

HOME = np.array([0.0, 0.90, 0.20, 0.0])
STEPS = 40                          # frames per move

fig = plt.figure(figsize=(13, 8), facecolor=BG)
ax = fig.add_axes([0.0, 0.08, 0.66, 0.9], projection="3d")
scene = Scene(ax)
info = fig.text(0.67, 0.93, "", va="top", family="monospace", fontsize=10, color=LINE)
title = fig.text(0.33, 0.95, "R-P-P-R cylindrical robot", ha="center", fontsize=14, color="white")

state = {"q": HOME.copy(), "path": [], "frames": True, "label": "home"}


def show():
    q = state["q"]
    tcp = scene.update(q, state["frames"])
    rows = "\n".join(f"  {i}  {np.degrees(t):7.1f}  {d:5.3f}  {a:3.1f}  {np.degrees(al):5.0f}"
                     for i, (t, d, a, al) in enumerate(dh_table(q), 1))
    info.set_text(f"TARGET: {state['label']}\n\n"
                  f"q1 base yaw   {np.degrees(q[0]):7.1f} deg\n"
                  f"q2 lift       {q[1]:7.3f} m\n"
                  f"q3 telescope  {q[2]:7.3f} m\n"
                  f"q4 wrist roll {np.degrees(q[3]):7.1f} deg\n\n"
                  f"TCP  x {tcp[0]:6.3f}  y {tcp[1]:6.3f}  z {tcp[2]:6.3f}\n\n"
                  f"DH (theta deg, d m, a, alpha deg)\n{rows}")
    fig.canvas.draw_idle()


def go(target, label):
    q_goal = inverse_kinematics(target)
    q_goal[0] = state["q"][0] + np.arctan2(np.sin(q_goal[0] - state["q"][0]),
                                           np.cos(q_goal[0] - state["q"][0]))   # turn the short way
    state["path"] = list(np.linspace(state["q"], q_goal, STEPS))
    state["label"] = label


def tick():
    if state["path"]:
        state["q"] = state["path"].pop(0)
        show()


buttons = [("Home", lambda e: (state.update(path=list(np.linspace(state["q"], HOME, STEPS)), label="home")))]
buttons += [(f"Floor {k}", (lambda k: lambda e: go(OBJECTS[k], f"floor cube {k}"))(k)) for k in OBJECTS]
buttons += [(f"Shelf {k}", (lambda k: lambda e: go(place_point(k), f"shelf {k}"))(k)) for k in SHELVES]
widgets = []
for i, (name, cb) in enumerate(buttons):
    b = Button(fig.add_axes([0.67 + (i % 4) * 0.08, 0.16 - (i // 4) * 0.07, 0.075, 0.055]), name,
               color="#1f3b57", hovercolor="#3d5a80")
    b.label.set_color("white")
    b.on_clicked(cb)
    widgets.append(b)

chk = CheckButtons(fig.add_axes([0.67, 0.25, 0.12, 0.05], facecolor=BG), ["DH frames"], [True])
chk.labels[0].set_color(LINE)
chk.on_clicked(lambda _: (state.update(frames=not state["frames"]), show()))
widgets.append(chk)

timer = fig.canvas.new_timer(interval=30)
timer.add_callback(tick)
timer.start()
show()

if __name__ == "__main__":
    plt.show()

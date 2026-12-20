# Joint position / velocity / acceleration plots - shows the quintic profiles are smooth
import numpy as np
import matplotlib.pyplot as plt
from src.planner import FPS, V_MAX
from src.scene import BG, LINE

NAMES = ["q1 base yaw (deg)", "q2 lift (m)", "q3 telescope (m)", "q4 wrist roll (deg)"]
COLS = ["#5fa8ff", "#ffb347", "#ffb347", "#c3a6ff"]


def joint_profiles(frames, path, title):
    Q = np.array([f["q"] for f in frames])
    Q[:, [0, 3]] = np.degrees(Q[:, [0, 3]])
    t = np.arange(len(Q)) / FPS
    V = np.gradient(Q, 1 / FPS, axis=0)
    A = np.gradient(V, 1 / FPS, axis=0)
    vmax = V_MAX.copy(); vmax[[0, 3]] = np.degrees(vmax[[0, 3]])
    fig, axs = plt.subplots(4, 3, figsize=(14, 9), sharex=True, facecolor=BG)
    for j in range(4):
        for k, (data, kind) in enumerate(((Q, "position"), (V, "velocity"), (A, "acceleration"))):
            ax = axs[j, k]
            ax.set_facecolor(BG)
            ax.plot(t, data[:, j], color=COLS[j], lw=1.3)
            if kind == "velocity":
                ax.axhline(vmax[j], color="#ff6b6b", ls=":", lw=0.8)
                ax.axhline(-vmax[j], color="#ff6b6b", ls=":", lw=0.8)
            ax.tick_params(colors=LINE, labelsize=7)
            for s in ax.spines.values():
                s.set_color("#2b4566")
            ax.grid(color="#2b4566", lw=0.4)
            if j == 0:
                ax.set_title(kind, color="white", fontsize=10)
            if k == 0:
                ax.set_ylabel(NAMES[j], color=LINE, fontsize=8)
    for ax in axs[-1]:
        ax.set_xlabel("time (s)", color=LINE, fontsize=8)
    fig.suptitle(title + "   (dotted red = joint speed limit)", color="white")
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor=BG)
    plt.close(fig)

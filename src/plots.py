# Joint position / velocity / acceleration plots - shows the quintic profiles are smooth
import numpy as np
import matplotlib.pyplot as plt
from src.planner import FPS
from src.robot_model import v_max, joints
from src.scene import BG, LINE



def joint_profiles(frames, path, title):
    Q = np.array([f["q"] for f in frames])
    kinds = [j.kind for j in joints()]
    rev = [i for i, k in enumerate(kinds) if k == "R"]
    names = [f"q{i + 1} {'(deg)' if k == 'R' else '(m)'}" for i, k in enumerate(kinds)]
    cols = ["#5fa8ff" if k == "R" else "#ffb347" for k in kinds]
    Q[:, rev] = np.degrees(Q[:, rev])
    t = np.arange(len(Q)) / FPS
    V = np.gradient(Q, 1 / FPS, axis=0)
    A = np.gradient(V, 1 / FPS, axis=0)
    vmax = v_max(); vmax[rev] = np.degrees(vmax[rev])
    nj = len(kinds)
    fig, axs = plt.subplots(nj, 3, figsize=(14, 2.25 * nj), sharex=True, facecolor=BG, squeeze=False)
    for j in range(nj):
        for k, (data, kind) in enumerate(((Q, "position"), (V, "velocity"), (A, "acceleration"))):
            ax = axs[j, k]
            ax.set_facecolor(BG)
            ax.plot(t, data[:, j], color=cols[j], lw=1.3)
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
                ax.set_ylabel(names[j], color=LINE, fontsize=8)
    for ax in axs[-1]:
        ax.set_xlabel("time (s)", color=LINE, fontsize=8)
    fig.suptitle(title + "   (dotted red = joint speed limit)", color="white")
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor=BG)
    plt.close(fig)

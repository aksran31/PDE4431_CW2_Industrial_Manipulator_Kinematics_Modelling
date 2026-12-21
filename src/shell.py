# Solid "shell" for the R-P-P-R robot, built from the DH frames every frame.
# All faces live in ONE Poly3DCollection, so matplotlib depth-sorts them against each other.
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from config.robot_parameters import PEDESTAL, ARM_BASE, CUBE, Q_MAX
from src.kinematics import forward_kinematics

FACES = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
COL = {"base": "#22405f", "mast": "#2c5378", "carriage": "#ffb347", "arm": "#9cc2e5",
       "tele": "#ffcf87", "wrist": "#c9d8e8", "cap": "#16314d"}
MAST_TOP = PEDESTAL + Q_MAX[1] + 0.10


def _box(c, axes, size):
    h = np.asarray(size) / 2
    v = [c + i * h[0] * axes[0] + j * h[1] * axes[1] + k * h[2] * axes[2]
         for k in (-1, 1) for j in (-1, 1) for i in (-1, 1)]
    return [[v[i] for i in f] for f in FACES]


def _cylinder(c, r, h, n=20):
    # vertical prism with n sides: side panels + top and bottom
    t = np.linspace(0, 2 * np.pi, n + 1)
    ring = lambda z: [c + np.array([r * np.cos(a), r * np.sin(a), z]) for a in t]
    lo, hi = ring(-h / 2), ring(h / 2)
    sides = [[lo[i], lo[i + 1], hi[i + 1], hi[i]] for i in range(n)]
    return sides + [lo[:-1], hi[:-1]]


class Shell:
    def __init__(self, ax):
        self.pc = Poly3DCollection([], edgecolor="#0e1a2b", linewidths=0.3, zorder=5.2)
        ax.add_collection3d(self.pc)

    def update(self, q, visible=True, post_end=None):
        self.pc.set_visible(visible)
        if not visible:
            return
        F = forward_kinematics(q)
        up = np.array([0, 0, 1.0])
        x1, y1 = F[1][:3, 0], F[1][:3, 1]               # turns with the base
        root, wrist, tcp = F[2][:3, 3], F[3][:3, 3], F[4][:3, 3]
        along, side = F[2][:3, 2], F[2][:3, 0]           # z2 = along the arm, x2 = sideways
        faces, cols = [], []

        def add(fs, colour):
            faces.extend(fs); cols.extend([colour] * len(fs))

        add(_cylinder(np.array([0, 0, PEDESTAL / 2]), 0.16, PEDESTAL), COL["base"])        # pedestal
        add(_cylinder(np.array([0, 0, PEDESTAL + 0.015]), 0.13, 0.03, 16), COL["cap"])     # turntable
        add(_box(np.array([0, 0, (PEDESTAL + MAST_TOP) / 2]) - 0.07 * x1, (x1, y1, up),
                 (0.08, 0.10, MAST_TOP - PEDESTAL)), COL["mast"])                          # mast
        add(_box(root, (x1, y1, up), (0.20, 0.16, 0.14)), COL["carriage"])                 # carriage (J2)
        add(_box(root + along * (0.10 + ARM_BASE) / 2, (along, side, up),
                 (ARM_BASE - 0.10 + 0.02, 0.10, 0.08)), COL["arm"])                        # arm housing
        tele_start = root + along * ARM_BASE
        add(_box((tele_start + wrist) / 2, (along, side, up),
                 (np.linalg.norm(wrist - tele_start) + 0.04, 0.06, 0.05)), COL["tele"])    # telescope (J3)
        end = tcp + (CUBE / 2 + 0.028) * up if post_end is None else post_end
        add(_box(wrist + 0.02 * up, (along, side, up), (0.08, 0.08, 0.06)), COL["cap"])    # wrist head
        add(_cylinder((wrist + end) / 2, 0.025, np.linalg.norm(wrist - end), 12), COL["wrist"])
        self.pc.set_verts(faces)
        self.pc.set_facecolor(cols)

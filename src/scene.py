# 3D drawing of the robot, shelves and cubes - "blueprint" look
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from config.robot_parameters import PEDESTAL, ARM_BASE, CUBE, OBJECTS, SHELVES
from src.kinematics import forward_kinematics

BG = "#0e1a2b"          # navy background
LINE = "#8fb8de"        # pale blue for fixed parts
SLIDE = "#ffb347"       # amber = prismatic parts
CUBE_COL = {"A": "#ff6b6b", "B": "#4ecdc4", "C": "#c3a6ff"}


def box(c, size):
    (x, y, z), (sx, sy, sz) = c, np.asarray(size) / 2
    v = [[x + i * sx, y + j * sy, z + k * sz] for k in (-1, 1) for j in (-1, 1) for i in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    return [[v[i] for i in face] for face in f]


def style_axes(ax):
    ax.set_facecolor(BG)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.06, 0.12, 0.2, 1.0))
        axis._axinfo["grid"]["color"] = (0.4, 0.6, 0.8, 0.15)
        axis.label.set_color(LINE)
        axis.set_tick_params(colors=LINE, labelsize=8)
    ax.set_xlim(-0.8, 1.2); ax.set_ylim(-0.8, 1.2); ax.set_zlim(0, 2.0)
    ax.set_box_aspect((2, 2, 2))
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.view_init(elev=22, azim=-50)
    ax.computed_zorder = False     # draw in zorder: shelves, cubes, then the robot on top


class Scene:
    def __init__(self, ax):
        self.ax = ax
        style_axes(ax)
        # floor grid ring = reach limits (0.40 m to 1.20 m)
        t = np.linspace(0, 2 * np.pi, 120)
        for r in (0.40, 1.20):
            ax.plot(r * np.cos(t), r * np.sin(t), 0 * t, color=LINE, lw=0.6, ls="--", alpha=0.4)
        # shelves: board + one post
        for name, (x, y, h) in SHELVES.items():
            ax.add_collection3d(Poly3DCollection(box((x, y, h - 0.02), (0.30, 0.30, 0.04)),
                                                 facecolor="#3d5a80", edgecolor=LINE, lw=0.5, alpha=0.9, zorder=1))
            ax.plot([x, x], [y, y], [0, h - 0.04], color="#3d5a80", lw=3, zorder=1)
            ax.text(x, y, h + 0.10, f"shelf {name}\n{h:.2f} m", color=LINE, fontsize=8, ha="center")
        self.cubes = {}
        for k, p in OBJECTS.items():
            pc = Poly3DCollection(box(p, [CUBE] * 3), facecolor=CUBE_COL[k], edgecolor="k", lw=0.4, zorder=6)
            ax.add_collection3d(pc)
            self.cubes[k] = pc
            ax.text(p[0], p[1] - 0.12, 0.0, k, color=CUBE_COL[k], fontsize=9, ha="center")
        ax.add_collection3d(Poly3DCollection(box((0, 0, PEDESTAL / 2), (0.22, 0.22, PEDESTAL)),
                                             facecolor="#1f3b57", edgecolor=LINE, lw=0.6))
        # moving parts
        self.column = ax.plot([], [], [], color=SLIDE, lw=7, solid_capstyle="butt", zorder=5)[0]
        self.arm = ax.plot([], [], [], color=LINE, lw=9, solid_capstyle="butt", zorder=5)[0]
        self.tele = ax.plot([], [], [], color=SLIDE, lw=5, solid_capstyle="butt", zorder=5)[0]
        self.post = ax.plot([], [], [], color=LINE, lw=3, zorder=5)[0]
        self.joints = ax.plot([], [], [], "o", ms=7, mfc=BG, mec="white", mew=1.5, zorder=6)[0]
        self.tcp = ax.plot([], [], [], "v", ms=9, color="#ff6b6b", zorder=7)[0]
        self.palm = ax.plot([], [], [], color="white", lw=4, zorder=7)[0]
        self.fingers = [ax.plot([], [], [], color="white", lw=3, zorder=7)[0] for _ in range(2)]
        self.trail = ax.plot([], [], [], color="#ff6b6b", lw=0.8, alpha=0.5, zorder=4)[0]
        self.trail_pts = []
        self.axes_lines = [ax.plot([], [], [], color=c, lw=1.4, zorder=8)[0] for c in ("#ff6b6b", "#7bd389", "#5fa8ff") * 5]

    def update(self, q, show_frames=True, cubes=None, grip=0.12):
        F = forward_kinematics(q)
        P = [T[:3, 3] for T in F]                    # P[2] = arm root, P[3] = wrist, P[4] = TCP
        arm_dir = F[2][:3, 2]                         # z2 points along the arm
        fixed_end = P[2] + ARM_BASE * arm_dir
        self.column.set_data_3d(*np.column_stack([P[1], P[2]]))
        self.arm.set_data_3d(*np.column_stack([P[2], fixed_end]))
        self.tele.set_data_3d(*np.column_stack([fixed_end, P[3]]))
        self.post.set_data_3d(*np.column_stack([P[3], P[4]]))
        J = np.array([P[1], P[2], fixed_end, P[3]])
        self.joints.set_data_3d(J[:, 0], J[:, 1], J[:, 2])
        self.tcp.set_data_3d([P[4][0]], [P[4][1]], [P[4][2] + 0.03])
        # gripper: palm 7 cm above the TCP, two fingers opening along x4
        x4, down = F[4][:3, 0], F[4][:3, 2]
        palm = P[4] - 0.07 * down
        self.palm.set_data_3d(*np.column_stack([palm - 0.08 * x4, palm + 0.08 * x4]))
        for side, ln in zip((-1, 1), self.fingers):
            top = palm + side * grip / 2 * x4
            ln.set_data_3d(*np.column_stack([top, top + 0.11 * down]))
        self.trail_pts = (self.trail_pts + [P[4]])[-400:]
        T = np.array(self.trail_pts)
        self.trail.set_data_3d(T[:, 0], T[:, 1], T[:, 2])
        if cubes is not None:
            for k, c in cubes.items():
                self.cubes[k].set_verts(box(c, [CUBE] * 3))
        for i, T in enumerate(F):                     # little x/y/z triads on every frame
            for j in range(3):
                ln = self.axes_lines[3 * i + j]
                if show_frames:
                    e = T[:3, 3] + 0.12 * T[:3, j]
                    ln.set_data_3d([T[0, 3], e[0]], [T[1, 3], e[1]], [T[2, 3], e[2]])
                else:
                    ln.set_data_3d([], [], [])
        return P[4]

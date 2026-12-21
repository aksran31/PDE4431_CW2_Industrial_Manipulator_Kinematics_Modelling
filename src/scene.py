# 3D drawing: robot (stick figure or solid shell), added joints, gripper, shelves, cubes
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from config.robot_parameters import PEDESTAL, ARM_BASE, CUBE, OBJECTS, OBJECT_YAW, SHELVES, shelf_yaw
from src.robot_model import fk
from src.shell import Shell

BG = "#0e1a2b"          # navy background
PANEL = "#13243a"       # sidebar / panels
LINE = "#8fb8de"        # pale blue for fixed parts
SLIDE = "#ffb347"       # amber = prismatic parts
EXTRA = "#7bd389"       # green = joints the user added
CUBE_COL = {"A": "#ff6b6b", "B": "#4ecdc4", "C": "#c3a6ff"}
FACES = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]


def oriented_box(centre, axes, size):
    h = np.asarray(size) / 2
    v = [centre + i * h[0] * axes[0] + j * h[1] * axes[1] + k * h[2] * axes[2]
         for k in (-1, 1) for j in (-1, 1) for i in (-1, 1)]
    return [[v[i] for i in f] for f in FACES]


def box(centre, size, yaw=0.0):
    c, s = np.cos(yaw), np.sin(yaw)
    return oriented_box(np.asarray(centre, float), (np.array([c, s, 0]), np.array([-s, c, 0]), np.array([0, 0, 1])), size)


def style_axes(ax):
    ax.set_facecolor(BG)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.06, 0.12, 0.2, 1.0))
        axis._axinfo["grid"]["color"] = (0.4, 0.6, 0.8, 0.12)
        axis.label.set_color(LINE)
        axis.set_tick_params(colors=LINE, labelsize=7)
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_zlim(0, 2.1)
    ax.set_box_aspect((2.4, 2.4, 2.1))
    ax.set_xlabel("x (m)", fontsize=8); ax.set_ylabel("y (m)", fontsize=8); ax.set_zlabel("z (m)", fontsize=8)
    ax.view_init(elev=24, azim=-55)
    ax.computed_zorder = False     # draw in zorder: shelves, cubes, then the robot on top


class Scene:
    def __init__(self, ax):
        self.ax = ax
        style_axes(ax)
        t = np.linspace(0, 2 * np.pi, 120)
        self.rings = [ax.plot(r * np.cos(t), r * np.sin(t), 0 * t, color=LINE, lw=0.6, ls="--", alpha=0.4)[0]
                      for r in (0.40, 1.20)]          # reach limits on the floor
        ax.add_collection3d(Poly3DCollection(box((0, 0, PEDESTAL / 2), (0.22, 0.22, PEDESTAL)),
                                             facecolor="#1f3b57", edgecolor=LINE, lw=0.6, zorder=2))
        self.shelf_artists = []
        self.draw_shelves()
        self.cubes = {}
        for k, p in OBJECTS.items():
            pc = Poly3DCollection(box(p, [CUBE] * 3, OBJECT_YAW[k]), facecolor=CUBE_COL[k], edgecolor="k", lw=0.4, zorder=6)
            ax.add_collection3d(pc)
            self.cubes[k] = pc
            ax.text(p[0], p[1] - 0.13, 0.0, k, color=CUBE_COL[k], fontsize=9, ha="center")

        self.column = ax.plot([], [], [], color=SLIDE, lw=7, solid_capstyle="butt", zorder=5)[0]
        self.arm = ax.plot([], [], [], color=LINE, lw=9, solid_capstyle="butt", zorder=5)[0]
        self.tele = ax.plot([], [], [], color=SLIDE, lw=5, solid_capstyle="butt", zorder=5)[0]
        self.post = ax.plot([], [], [], color=LINE, lw=3, zorder=5)[0]
        self.extra = ax.plot([], [], [], color=EXTRA, lw=4, solid_capstyle="round", zorder=5.5)[0]
        self.extra_j = ax.plot([], [], [], "D", ms=7, mfc=BG, mec=EXTRA, mew=1.6, zorder=8)[0]
        self.joints = ax.plot([], [], [], "o", ms=7, mfc=BG, mec="white", mew=1.5, zorder=8)[0]
        self.trail = ax.plot([], [], [], color="#ff6b6b", lw=0.8, alpha=0.5, zorder=4)[0]
        self.trail_pts = []
        self.shell = Shell(ax)
        self.show = dict(frames=True, trail=True, shell=False, rings=True)
        self.palm = Poly3DCollection([], facecolor="#e8eef5", edgecolor="#5b6b7d", lw=0.4, zorder=7)
        self.fingers = [Poly3DCollection([], facecolor="#e8eef5", edgecolor="#5b6b7d", lw=0.4, zorder=7) for _ in range(2)]
        for pc in [self.palm] + self.fingers:
            ax.add_collection3d(pc)
        self.axes_lines = [ax.plot([], [], [], color=c, lw=1.3, zorder=9)[0] for c in ("#ff6b6b", "#7bd389", "#5fa8ff") * 9]

    def draw_shelves(self, shelves=None):
        # shelves=None draws the layout in use; a dict draws a preview (e.g. while a slider moves)
        for a in self.shelf_artists:
            a.remove()
        self.shelf_artists = []
        ax = self.ax
        for name, (x, y, h) in (shelves or SHELVES).items():
            pc = Poly3DCollection(box((x, y, h - 0.02), (0.30, 0.30, 0.04), shelf_yaw(name)),
                                  facecolor="#3d5a80", edgecolor=LINE, lw=0.5, alpha=0.9, zorder=1)
            ax.add_collection3d(pc)
            post = ax.plot([x, x], [y, y], [0, h - 0.04], color="#3d5a80", lw=3, zorder=1)[0]
            r = max(np.hypot(x, y), 1e-6)
            txt = ax.text(x + 0.25 * x / r, y + 0.25 * y / r, h + 0.05, f"S{name}\n{h:.2f} m",
                          color=LINE, fontsize=8, ha="center")
            self.shelf_artists += [pc, post, txt]

    def _gripper(self, T, gap):
        tcp, x4, y4, down = T[:3, 3], T[:3, 0], T[:3, 1], T[:3, 2]
        palm_c = tcp - (CUBE / 2 + 0.017) * down                   # palm sits just above the cube's top
        self.palm.set_verts(oriented_box(palm_c, (x4, y4, down), (gap + 0.05, 0.05, 0.022)))
        el, az = np.radians(self.ax.elev), np.radians(self.ax.azim)
        view = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        for side, pc in zip((-1, 1), self.fingers):
            c = tcp + side * (gap / 2 + 0.006) * x4 - 0.005 * down
            pc.set_verts(oriented_box(c, (x4, y4, down), (0.012, 0.035, 0.07)))
            pc.set_zorder(7 if side * x4 @ view > 0 else 5.5)       # far finger behind the cube
        return palm_c - 0.011 * down

    VIEWS = {"3D": (24, -55, "persp"), "TOP": (90, -90, "ortho"), "FRONT": (0, -90, "ortho"), "SIDE": (0, 0, "ortho")}

    def set_view(self, name):
        el, az, proj = self.VIEWS[name]
        self.ax.view_init(elev=el, azim=az)
        self.ax.set_proj_type(proj)

    def update(self, q, show_frames=None, cubes=None, grip=0.13):
        show_frames = self.show["frames"] if show_frames is None else show_frames
        F = fk(q)
        P = [T[:3, 3] for T in F]                    # P[2] arm root, P[3] wrist, P[4] J4 frame, P[-1] TCP
        fixed_end = P[2] + ARM_BASE * F[2][:3, 2]
        palm_top = self._gripper(F[-1], grip)
        has_extra = len(F) > 5
        post_end = P[4] if has_extra else palm_top
        if has_extra:                                 # added joints: green links, diamonds at the joints
            E = np.array(P[4:-1] + [palm_top])
            self.extra.set_data_3d(E[:, 0], E[:, 1], E[:, 2])
            Ej = np.array(P[4:-1])
            self.extra_j.set_data_3d(Ej[:, 0], Ej[:, 1], Ej[:, 2])
        else:
            self.extra.set_data_3d([], [], []); self.extra_j.set_data_3d([], [], [])
        self.column.set_data_3d(*np.column_stack([P[1], P[2]]))
        self.arm.set_data_3d(*np.column_stack([P[2], fixed_end]))
        self.tele.set_data_3d(*np.column_stack([fixed_end, P[3]]))
        self.post.set_data_3d(*np.column_stack([P[3], post_end]))
        J = np.array([P[1], P[2], fixed_end, P[3]])
        self.joints.set_data_3d(J[:, 0], J[:, 1], J[:, 2])
        stick = not self.show["shell"]
        for ln in (self.column, self.arm, self.tele, self.post, self.joints):
            ln.set_visible(stick)
        self.shell.update(q[:4], self.show["shell"], post_end)
        for r in self.rings:
            r.set_visible(self.show["rings"])
        self.trail_pts = (self.trail_pts + [P[-1]])[-400:]
        T = np.array(self.trail_pts)
        self.trail.set_data_3d(T[:, 0], T[:, 1], T[:, 2])
        self.trail.set_visible(self.show["trail"])
        if cubes is not None:
            for k, (c, yaw) in cubes.items():
                self.cubes[k].set_verts(box(c, [CUBE] * 3, yaw))
        for i, ln in enumerate(self.axes_lines):
            k, j = divmod(i, 3)
            if show_frames and k < len(F):
                e = F[k][:3, 3] + 0.12 * F[k][:3, j]
                ln.set_data_3d([F[k][0, 3], e[0]], [F[k][1, 3], e[1]], [F[k][2, 3], e[2]])
            else:
                ln.set_data_3d([], [], [])
        return P[-1]

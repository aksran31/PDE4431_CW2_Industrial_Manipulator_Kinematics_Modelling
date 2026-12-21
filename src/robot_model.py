# The live robot: my R-P-P-R base (joints 1-4) plus any joints the user adds after J4.
# With no added joints, IK is my closed form. With added joints, the closed form gives a starting
# guess and damped least squares (DLS) refines it, holding position, tool-down AND gripper yaw.
import numpy as np
from src.dh_robot import Joint, rppr
from src import kinematics as base_k

BASE_HOME = np.array([0.0, 0.90, 0.20, 0.0])
BASE_V = np.array([np.radians(75), 0.6, 0.5, np.radians(120)])   # yaw, lift, telescope, roll speed limits
EXTRA_V = {"R": np.radians(120), "P": 0.3}
MAX_EXTRAS = 4
LENGTH_RANGE = (0.05, 0.40)

_robot = rppr()


def joints():
    return _robot.joints


def n():
    return _robot.n


def extras():
    return _robot.joints[4:]


def limits():
    return _robot.limits()


def home():
    return np.r_[BASE_HOME, np.zeros(n() - 4)]


def v_max():
    return np.r_[BASE_V, [EXTRA_V[j.kind] for j in extras()]]


def fk(q):
    return _robot.fk(q)


def tcp(q):
    return fk(q)[-1][:3, 3]


def gripper_yaw(q):
    # seen from above the fingers close along the last x-axis; the cube yaw is that angle - 90 deg
    x = fk(q)[-1][:3, 0]
    return np.arctan2(x[1], x[0]) - np.pi / 2


# ---------------- adding joints ----------------
def make_joint(kind, length, tilted):
    alpha = np.pi / 2 if tilted else 0.0
    if kind == "R":   # turns about the current tool axis, carrying a sideways link of this length
        return Joint("R", 0.0, 0.0, length, alpha, -np.pi, np.pi)
    # slides along the current tool axis: 0.05 m fixed housing, stroke 0 .. length
    return Joint("P", 0.0, 0.05, 0.0, alpha, 0.0, length)


def add_joint(kind, length, tilted):
    if len(extras()) >= MAX_EXTRAS:
        raise ValueError(f"at most {MAX_EXTRAS} added joints")
    _robot.joints.append(make_joint(kind, length, tilted))


def update_last(kind, length, tilted):
    if not extras():
        raise ValueError("no added joint to update")
    _robot.joints[-1] = make_joint(kind, length, tilted)


def remove_last():
    if not extras():
        raise ValueError("no added joint to remove")
    _robot.joints.pop()


def describe(j):
    axis = "tilted 90" if abs(j.alpha) > 1e-9 else "vertical"
    if j.kind == "R":
        return f"revolute, {axis} axis, link {j.a:.2f} m"
    return f"prismatic, {axis} axis, stroke {j.hi:.2f} m"


# ---------------- inverse kinematics ----------------
def ik(p, yaw=0.0, q_ref=None):
    ref = home() if q_ref is None else np.asarray(q_ref, float)
    try:
        base = base_k.inverse_kinematics(p, yaw, ref[:4])
    except ValueError:
        if n() == 4:
            raise
        base = ref[:4]                      # base alone can't reach it - let DLS use the added joints
    if n() == 4:
        return base
    return _dls(np.r_[base, ref[4:]], np.asarray(p, float), yaw)


def _dls(q, p, yaw, iters=100, lam=0.01):
    lo, hi = limits()
    q = np.clip(q, lo, hi)
    xd = yd = None
    zd = np.array([0.0, 0.0, -1.0])         # tool must point straight down
    for _ in range(iters):
        F = fk(q)
        T = F[-1]
        x, y, z, pe = T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3]
        if xd is None:                       # cube looks the same every 90 deg: pick the nearest
            cur, a0 = np.arctan2(x[1], x[0]), yaw + np.pi / 2
            a = a0 + np.round((cur - a0) / (np.pi / 2)) * (np.pi / 2)
            xd = np.array([np.cos(a), np.sin(a), 0.0])
            yd = np.cross(zd, xd)
        e = np.r_[p - pe, 0.5 * (np.cross(x, xd) + np.cross(y, yd) + np.cross(z, zd))]
        if np.linalg.norm(e[:3]) < 1e-6 and np.linalg.norm(e[3:]) < 1e-5:
            return q
        J = np.zeros((6, n()))               # geometric Jacobian: joint i moves along/about z_(i-1)
        for i, jt in enumerate(joints()):
            zi, oi = F[i][:3, 2], F[i][:3, 3]
            if jt.kind == "R":
                J[:3, i], J[3:, i] = np.cross(zi, pe - oi), zi
            else:
                J[:3, i] = zi
        dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
        q = np.clip(q + np.clip(dq, -0.3, 0.3), lo, hi)
    F = fk(q)
    pos_err = np.linalg.norm(p - F[-1][:3, 3])
    tilt = np.degrees(np.arccos(np.clip(-F[-1][2, 2], -1, 1)))
    if pos_err > 1e-3 or tilt > 0.5:
        raise ValueError(f"this chain can't reach {np.round(p, 2)} with the gripper pointing down "
                         f"(off by {pos_err * 1000:.0f} mm, tilted {tilt:.0f} deg)")
    return q

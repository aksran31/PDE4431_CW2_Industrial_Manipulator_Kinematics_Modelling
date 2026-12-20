import numpy as np
from config.robot_parameters import PEDESTAL, ARM_BASE, DROP


def dh_matrix(theta, d, a, alpha):
    # standard DH: Rz(theta) * Tz(d) * Tx(a) * Rx(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca,  st * sa, a * ct],
                     [st,  ct * ca, -ct * sa, a * st],
                     [0,        sa,       ca,      d],
                     [0,         0,        0,      1]])


def dh_table(q):
    # one row per joint: (theta, d, a, alpha) - same table as my sketch
    q1, q2, q3, q4 = q
    return [(q1,        PEDESTAL,       0, 0),          # 1 R  base yaw
            (np.pi / 2, q2,             0, np.pi / 2),  # 2 P  lift
            (0,         ARM_BASE + q3,  0, np.pi / 2),  # 3 P  telescope
            (q4,        DROP,           0, 0)]          # 4 R  wrist roll


def forward_kinematics(q):
    # returns T0..T4 (5 frames); the last one is the TCP
    T = np.eye(4)
    frames = [T]
    for row in dh_table(q):
        T = T @ dh_matrix(*row)
        frames.append(T)
    return frames


def tcp_position(q):
    return forward_kinematics(q)[-1][:3, 3]


# ---------------- inverse kinematics ----------------
from config.robot_parameters import Q_MIN, Q_MAX


def within_limits(q):
    return bool(np.all(q >= Q_MIN - 1e-9) and np.all(q <= Q_MAX + 1e-9))


def gripper_yaw(q):
    # seen from above, x4 points at (q1 + 90 deg - q4) because z4 points down.
    # The fingers close along x4, so the gripper is square to a cube of yaw (q1 - q4).
    return q[0] - q[3]


def inverse_kinematics(p, yaw=0.0, q_ref=None):
    # closed form - read straight off the FK equations:
    #   x = (0.40 + q3) cos q1,  y = (0.40 + q3) sin q1,  z = q2
    x, y, z = p
    q2 = z                                # lift: TCP height is q2 exactly
    q3 = np.hypot(x, y) - ARM_BASE        # telescope: reach minus the fixed arm
    ref = q_ref if q_ref is not None else np.zeros(4)

    # base yaw: atan2, then the 360-deg copy that stays inside the joint limits and is closest
    # to where the base is now (so it turns the short way when it can, the long way when it must)
    a = np.arctan2(y, x)
    c1 = [a + 2 * np.pi * n for n in (-1, 0, 1) if Q_MIN[0] <= a + 2 * np.pi * n <= Q_MAX[0]]
    if not c1:
        raise ValueError(f"target {np.round(p, 3)} needs a base angle outside the joint limits")
    q1 = min(c1, key=lambda v: abs(v - ref[0]))

    # wrist roll: q1 - q4 = cube yaw. A cube looks the same every 90 deg, so pick the
    # option closest to the current roll -> the smallest twist
    c4 = [q1 - yaw + n * np.pi / 2 for n in range(-8, 9)]
    q4 = min((v for v in c4 if Q_MIN[3] <= v <= Q_MAX[3]), key=lambda v: abs(v - ref[3]))

    q = np.array([q1, q2, q3, q4])
    if not within_limits(q):
        raise ValueError(f"target {np.round(p, 3)} is out of reach -> q = {np.round(q, 3)}")
    return q

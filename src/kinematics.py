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


def inverse_kinematics(p):
    # closed form - read straight off the FK equations:
    #   x = (0.40 + q3) cos q1,  y = (0.40 + q3) sin q1,  z = q2
    x, y, z = p
    q1 = np.arctan2(y, x)                 # turn the base to face the target
    q2 = z                                # lift: TCP height is q2 exactly
    q3 = np.hypot(x, y) - ARM_BASE        # telescope: reach minus the fixed arm
    # wrist roll: x4 points at (q1 + 90 deg - q4) seen from above, because z4 points down.
    # q4 = q1 keeps x4 along world +y, so the fingers stay square to the cube faces
    q4 = q1
    q = np.array([q1, q2, q3, q4])
    if not within_limits(q):
        raise ValueError(f"target {np.round(p, 3)} is out of reach -> q = {np.round(q, 3)}")
    return q

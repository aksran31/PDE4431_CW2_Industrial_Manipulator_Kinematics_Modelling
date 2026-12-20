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

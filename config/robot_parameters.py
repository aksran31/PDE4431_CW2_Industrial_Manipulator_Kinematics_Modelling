# R-P-P-R cylindrical robot - dimensions in metres, angles in radians
import numpy as np

PEDESTAL = 0.30      # d1: base pedestal that holds the yaw bearing (J1)
ARM_BASE = 0.40      # fixed part of the arm, so reach d3 = 0.40 + q3
DROP = 0.30          # d4: wrist post 0.20 + gripper 0.10, down to the TCP

# joint order: q1 base yaw [rad], q2 lift [m], q3 telescope [m], q4 wrist roll [rad]
JOINT_TYPES = ["R", "P", "P", "R"]
Q_MIN = np.array([np.radians(-170), 0.00, 0.00, np.radians(-180)])
Q_MAX = np.array([np.radians(170),  1.70, 0.80, np.radians(180)])

# ---- task layout (my own design choices - the brief gives no coordinates) ----
CUBE = 0.08                       # cube edge length

# floor objects: centre of each cube (the TCP grips the cube at its centre)
OBJECTS = {
    "A": np.array([0.55, -0.35, CUBE / 2]),
    "B": np.array([0.80, -0.35, CUBE / 2]),
    "C": np.array([1.05, -0.35, CUBE / 2]),
}

# shelves: (x, y) of the centre and the height of the top surface
SHELVES = {
    "1": (0.60, 0.45, 0.55),
    "2": (0.20, 0.80, 0.95),
    "3": (-0.40, 0.65, 1.35),
}


def place_point(shelf):
    # where the cube centre ends up when it sits on that shelf
    x, y, h = SHELVES[shelf]
    return np.array([x, y, h + CUBE / 2])

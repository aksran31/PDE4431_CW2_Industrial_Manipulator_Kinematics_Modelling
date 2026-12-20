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
# each cube lies at a different angle on the floor, so the wrist roll (J4) has to line the gripper up
OBJECT_YAW = {"A": np.radians(0), "B": np.radians(30), "C": np.radians(-40)}

# shelves spread round the robot: (x, y) of the centre and the height of the top surface
SHELVES = {
    "1": (0.00, 0.80, 0.55),      # left side,   90 deg
    "2": (-0.75, 0.30, 0.95),     # behind,     158 deg
    "3": (-0.35, -0.75, 1.35),    # back right, -115 deg
}


def shelf_yaw(shelf):
    # each shelf faces the robot, and the cube is put down square to its edge
    x, y, _ = SHELVES[shelf]
    return np.arctan2(y, x)


def place_point(shelf):
    # where the cube centre is released: 5 mm above the shelf surface, so it never scrapes it
    x, y, h = SHELVES[shelf]
    return np.array([x, y, h + CUBE / 2 + 0.005])

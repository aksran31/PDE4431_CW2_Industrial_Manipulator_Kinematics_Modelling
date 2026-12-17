
import numpy as np

# Robot dimensions (metres)
BASE_HEIGHT = 0.30

# Robot link lengths (metres)
L1 = 0.6
L2 = 0.8
L3 = 0.8

# Joint order:
# q1 = vertical prismatic joint
# q2 = base rotation
# q3 = shoulder rotation
# q4 = elbow rotation
# q5 = wrist rotation

JOINT_LOWER = np.array([
    0.0,
    -np.pi,
    -np.pi,
    -np.pi,
    -np.pi
], dtype=float)

JOINT_UPPER = np.array([
    1.10,
    np.pi,
    np.pi,
    np.pi,
    np.pi
], dtype=float)

# Three objects arranged in front of the robot.
# Coordinates represent the CENTRE of each cube.
OBJECTS = {
    "Object A": np.array([0.55, -0.35, 0.04]),
    "Object B": np.array([0.80, -0.35, 0.04]),
    "Object C": np.array([1.05, -0.35, 0.04])
}

# Three shelves arranged as a vertical storage rack.
# Coordinates represent the TOP surface of each shelf.
SHELVES = {
    "Shelf 1": np.array([0.95, 0.25, 0.55]),
    "Shelf 2": np.array([0.95, 0.25, 0.95]),
    "Shelf 3": np.array([0.95, 0.25, 1.35])
}

# Workpiece dimensions
OBJECT_SIZE = 0.08

# Shelf dimensions
SHELF_WIDTH = 0.48
SHELF_DEPTH = 0.38
SHELF_THICKNESS = 0.04

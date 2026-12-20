# R-P-P-R cylindrical robot - dimensions in metres, angles in radians
import numpy as np

PEDESTAL = 0.30      # d1: base pedestal that holds the yaw bearing (J1)
ARM_BASE = 0.40      # fixed part of the arm, so reach d3 = 0.40 + q3
DROP = 0.30          # d4: wrist post 0.20 + gripper 0.10, down to the TCP

# joint order: q1 base yaw [rad], q2 lift [m], q3 telescope [m], q4 wrist roll [rad]
JOINT_TYPES = ["R", "P", "P", "R"]
Q_MIN = np.array([np.radians(-170), 0.00, 0.00, np.radians(-180)])
Q_MAX = np.array([np.radians(170),  1.70, 0.80, np.radians(180)])

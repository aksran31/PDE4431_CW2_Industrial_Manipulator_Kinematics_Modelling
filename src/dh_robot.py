# A DH chain built from rows: each joint knows its type and its constant DH values,
# and adds its variable to theta (revolute) or d (prismatic).
import numpy as np
from src.kinematics import dh_matrix


class Joint:
    def __init__(self, kind, theta, d, a, alpha, lo, hi):
        self.kind = kind
        self.theta, self.d, self.a, self.alpha = theta, d, a, alpha
        self.lo, self.hi = lo, hi

    def row(self, q):
        if self.kind == "R":
            return self.theta + q, self.d, self.a, self.alpha
        return self.theta, self.d + q, self.a, self.alpha


class DHRobot:
    def __init__(self, joints):
        self.joints = list(joints)

    @property
    def n(self):
        return len(self.joints)

    def limits(self):
        return np.array([j.lo for j in self.joints]), np.array([j.hi for j in self.joints])

    def fk(self, q):
        T = np.eye(4)
        frames = [T]
        for j, qi in zip(self.joints, q):
            T = T @ dh_matrix(*j.row(qi))
            frames.append(T)
        return frames


def rppr():
    # my robot - the same table as the README and my sketch
    return DHRobot([Joint("R", 0, 0.30, 0, 0, np.radians(-170), np.radians(170)),
                    Joint("P", np.pi / 2, 0.0, 0, np.pi / 2, 0.0, 1.70),
                    Joint("P", 0, 0.40, 0, np.pi / 2, 0.0, 0.80),
                    Joint("R", 0, 0.30, 0, 0, -np.pi, np.pi)])

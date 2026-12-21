# A general DH robot: any chain of revolute / prismatic joints, built from a list of DH rows.
# Forward kinematics, a numerical Jacobian, and damped-least-squares (DLS) inverse kinematics
# that works for ANY chain - so links can be added or removed at run time.
import numpy as np
from src.kinematics import dh_matrix


class Joint:
    def __init__(self, kind, theta=0.0, d=0.0, a=0.0, alpha=0.0, lo=None, hi=None):
        self.kind = kind                    # "R": variable adds to theta, "P": variable adds to d
        self.theta, self.d, self.a, self.alpha = theta, d, a, alpha
        if lo is None:
            lo, hi = (-np.pi, np.pi) if kind == "R" else (0.0, 0.6)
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

    def tip(self, q):
        return self.fk(q)[-1][:3, 3]

    def jacobian(self, q, h=1e-6):
        # numerical: nudge each joint and see how the tip moves (works for any chain)
        J = np.zeros((3, self.n))
        for i in range(self.n):
            dq = np.zeros(self.n); dq[i] = h
            J[:, i] = (self.tip(q + dq) - self.tip(q - dq)) / (2 * h)
        return J

    def ik_dls(self, target, q0, lam=0.05, iters=300, tol=1e-4):
        # damped least squares:  dq = J^T (J J^T + lambda^2 I)^-1 e
        # the damping keeps steps sensible near singular poses, where plain J^-1 blows up
        lo, hi = self.limits()
        q = np.clip(np.array(q0, float), lo, hi)
        for k in range(iters):
            e = np.asarray(target) - self.tip(q)
            if np.linalg.norm(e) < tol:
                return q, np.linalg.norm(e), k
            J = self.jacobian(q)
            dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(3), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, hi)
        return q, np.linalg.norm(np.asarray(target) - self.tip(q)), iters


def rppr():
    # my robot, as general DH rows (same numbers as the table in the README)
    return DHRobot([Joint("R", 0, 0.30, 0, 0, np.radians(-170), np.radians(170)),
                    Joint("P", np.pi / 2, 0.0, 0, np.pi / 2, 0.0, 1.70),
                    Joint("P", 0, 0.40, 0, np.pi / 2, 0.0, 0.80),
                    Joint("R", 0, 0.30, 0, 0, -np.pi, np.pi)])

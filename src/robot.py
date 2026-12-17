import numpy as np
from scipy.optimize import least_squares

from config.robot_parameters import (
    BASE_HEIGHT,
    L1,
    L2,
    L3,
    JOINT_LOWER,
    JOINT_UPPER
)


def dh_matrix(theta, d, a, alpha):
    """
    Standard Denavit-Hartenberg transformation matrix.
    """

    ct = np.cos(theta)
    st = np.sin(theta)
    ca = np.cos(alpha)
    sa = np.sin(alpha)

    return np.array([
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0, sa, ca, d],
        [0, 0, 0, 1]
    ])


def forward_kinematics(q):
    """
    Calculate the robot's joint positions and end-effector position.

    q = [q1, q2, q3, q4, q5]

    Returns:
        end_effector: final XYZ position
        points: XYZ positions of all joints
        transforms: transformation matrices
    """

    q1, q2, q3, q4, q5 = q

    dh_parameters = [
        (0, BASE_HEIGHT + q1, 0, 0),
        (q2, 0, 0, np.pi / 2),
        (q3, 0, L1, 0),
        (q4, 0, L2, 0),
        (q5, 0, L3, 0)
    ]

    T = np.eye(4)

    points = [T[:3, 3].copy()]
    transforms = []

    for theta, d, a, alpha in dh_parameters:
        T = T @ dh_matrix(theta, d, a, alpha)

        transforms.append(T.copy())
        points.append(T[:3, 3].copy())

    end_effector = T[:3, 3].copy()

    return end_effector, np.array(points), transforms



def inverse_kinematics(target, seed=None):
    """
    Numerical inverse kinematics with downward tool orientation.
    Uses multiple initial guesses to find a reachable configuration.
    """

    target = np.asarray(target, dtype=float)

    if seed is None:
        seed = np.array([0.45, 0.0, -0.55, 0.85, -1.87])

    seed = np.asarray(seed, dtype=float)

    downward_direction = np.array([0.0, 0.0, -1.0])

    def residual(q):
        position, _, transforms = forward_kinematics(q)

        tool_direction = (
            transforms[-1][:3, :3] @ np.array([1.0, 0.0, 0.0])
        )

        position_error = position - target
        orientation_error = tool_direction - downward_direction

        return np.concatenate([
            position_error,
            0.30 * orientation_error
        ])

    starts = [seed.copy()]

    base_angle = np.arctan2(target[1], target[0])

    for shoulder in np.linspace(-2.0, 2.0, 9):
        for elbow in np.linspace(-2.0, 2.0, 9):

            wrist = -np.pi / 2 - shoulder - elbow

            starts.append(np.array([
                np.clip(seed[0], JOINT_LOWER[0], JOINT_UPPER[0]),
                np.clip(base_angle, JOINT_LOWER[1], JOINT_UPPER[1]),
                shoulder,
                elbow,
                wrist
            ]))

    best_solution = None
    best_score = float("inf")

    for initial in starts:

        initial = np.clip(
            initial,
            JOINT_LOWER + 1e-7,
            JOINT_UPPER - 1e-7
        )

        result = least_squares(
            residual,
            initial,
            bounds=(JOINT_LOWER, JOINT_UPPER),
            max_nfev=1500,
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12
        )

        q = result.x

        position, _, transforms = forward_kinematics(q)

        position_error = np.linalg.norm(position - target)

        tool_direction = (
            transforms[-1][:3, :3] @ np.array([1.0, 0.0, 0.0])
        )

        orientation_error = np.linalg.norm(
            tool_direction - downward_direction
        )

        joint_change = np.linalg.norm(q - seed)

        score = (
            position_error
            + 0.15 * orientation_error
            + 0.001 * joint_change
        )

        if score < best_score:
            best_score = score
            best_solution = q.copy()

    position, _, transforms = forward_kinematics(best_solution)

    position_error = np.linalg.norm(position - target)

    tool_direction = (
        transforms[-1][:3, :3] @ np.array([1.0, 0.0, 0.0])
    )

    orientation_error = np.linalg.norm(
        tool_direction - downward_direction
    )

    # Allow a 2 cm position tolerance while testing the simulation.
    if position_error > 0.020:
        raise RuntimeError(
            f"Target {target.tolist()} is unreachable. "
            f"Position error: {position_error:.4f} m. "
            f"Orientation error: {orientation_error:.4f}"
        )

    if orientation_error > 0.12:
        raise RuntimeError(
            f"Tool orientation is incorrect. "
            f"Orientation error: {orientation_error:.4f}"
        )

    return best_solution

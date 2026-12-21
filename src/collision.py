# Collision checker: on every frame, measure how close each part of the robot gets to
# every shelf (board + post) and to the floor. Negative clearance = collision.
import numpy as np
from config.robot_parameters import SHELVES, CUBE, ARM_BASE, shelf_yaw
from src.robot_model import fk as forward_kinematics

BOARD = (0.30, 0.30, 0.04)
POST_R = 0.02


def robot_points(q, holding):
    # sample points on the arm, the wrist post, the gripper and a held cube
    F = forward_kinematics(q)
    root, wrist, tcp = F[2][:3, 3], F[3][:3, 3], F[-1][:3, 3]
    x4, y4, down = F[-1][:3, 0], F[-1][:3, 1], F[-1][:3, 2]
    pts = [root + s * (wrist - root) for s in np.linspace(0.15, 1, 25)]          # arm + telescope
    palm_top = tcp - (CUBE / 2 + 0.028) * down
    chain = [F[i][:3, 3] for i in range(3, len(F) - 1)] + [palm_top]             # wrist post + any extra links
    for a, b in zip(chain[:-1], chain[1:]):
        pts += [a + s * (b - a) for s in np.linspace(0, 1, 10)]
    for sx in (-1, 1):                                                           # palm + finger tips
        for sy in (-1, 1):
            pts.append(tcp - (CUBE / 2 + 0.006) * down + sx * 0.07 * x4 + sy * 0.025 * y4)
            pts.append(tcp + 0.03 * down + sx * 0.05 * x4 + sy * 0.017 * y4)
    if holding:                                                                  # bottom of the held cube
        pts += [tcp + CUBE / 2 * down + sx * CUBE / 2 * x4 + sy * CUBE / 2 * y4
                for sx in (-1, 1) for sy in (-1, 1)]
    return np.array(pts)


def box_distance(p, centre, yaw, size):
    # distance from points p to a box turned by yaw about z (0 inside)
    c, s = np.cos(yaw), np.sin(yaw)
    d = p - centre
    local = np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]])
    out = np.maximum(np.abs(local) - np.asarray(size) / 2, 0)
    return np.linalg.norm(out, axis=1)


TRAVEL = ("go to", "carry", "return", "rising", "swing")


def check(frames, travel_only=False):
    # travel_only: skip the moments the gripper is meant to be close (descend, grip, lower, release)
    worst = {"clearance": np.inf}
    for i, f in enumerate(frames):
        if travel_only and not any(w in f["label"] for w in TRAVEL):
            continue
        pts = robot_points(f["q"], f["holding"])
        for name, (x, y, h) in SHELVES.items():
            d_board = box_distance(pts, np.array([x, y, h - BOARD[2] / 2]), shelf_yaw(name), BOARD)
            d_post = box_distance(pts, np.array([x, y, (h - BOARD[2]) / 2]), 0, (2 * POST_R, 2 * POST_R, h - BOARD[2]))
            d = min(d_board.min(), d_post.min())
            if d < worst["clearance"]:
                worst = dict(clearance=d, frame=i, what=f"shelf {name}", label=f["label"])
        robot_only = pts[:-4] if f["holding"] else pts          # a held cube was resting on the floor - fine
        floor = robot_only[:, 2].min()
        if floor < worst["clearance"]:
            worst = dict(clearance=floor, frame=i, what="floor", label=f["label"])
    return worst

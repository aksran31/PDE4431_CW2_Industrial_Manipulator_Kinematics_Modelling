# Motion planning for the pick-and-place task
#  - quintic time scaling: s = 10t^3 - 15t^4 + 6t^5  (zero velocity AND acceleration at both ends)
#  - straight vertical descents / lifts: IK solved at every frame
#  - transfers rise to a safe height first; if the base swings past a shelf, the height
#    goes above that shelf too, so the arm never sweeps through one
#  - the wrist roll lines the gripper up with each cube, then with the shelf
import numpy as np
from config.robot_parameters import OBJECTS, OBJECT_YAW, SHELVES, place_point, shelf_yaw
from src.robot_model import ik as inverse_kinematics, tcp as tcp_position, gripper_yaw, home, v_max

FPS = 30
CLEAR = 0.18                    # approach height above every pick / place point
OPEN, CLOSED = 0.13, 0.086      # gap between the fingers (cube is 0.08)
BOARD_HALF_DIAG = 0.22          # half the diagonal of a 0.30 m shelf board, plus a little margin
GRIPPER_HALF = 0.08             # half the width of the open gripper / a held cube

# joint speed limits (yaw 75 deg/s, lift 0.6 m/s, telescope 0.5 m/s, roll 120 deg/s, added joints) live in robot_model
V_LINE = 0.45                   # tool speed on straight-line moves (m/s)
PEAK = 15 / 8                   # a quintic's peak speed is 1.875 x its average speed


def joint_time(q0, q1):
    # slowest joint sets the time, so no joint goes over its speed limit
    return max(0.6, PEAK * np.max(np.abs(q1 - q0) / v_max()))


def line_time(p0, p1):
    return max(0.5, PEAK * np.linalg.norm(p1 - p0) / V_LINE)


def quintic(secs):
    # samples at FPS, rounded UP so a move never takes less time than planned (keeps speeds under the limits)
    t = np.linspace(0, 1, max(int(np.ceil(secs * FPS)) + 1, 2))
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def joint_move(q0, q1, secs=None):
    secs = joint_time(q0, q1) if secs is None else secs
    s = quintic(secs)[:, None]
    return list(q0 + s * (q1 - q0))


_FAST = [False]                 # timing-only mode, used by the pick-order optimiser


def line_move(p0, p1, q_ref, yaw, secs=None):
    secs = line_time(p0, p1) if secs is None else secs
    n = len(quintic(secs))
    if _FAST[0]:
        # the duration only depends on the end points, so solve IK once at the end
        return [inverse_kinematics(p1, yaw, q_ref)] * n
    out = []
    for s in quintic(secs):
        q_ref = inverse_kinematics(p0 + s * (p1 - p0), yaw, q_ref)
        out.append(q_ref)
    return out


def safe_height(a0, a1, r_max):
    # highest shelf the arm really passes over while the base swings from a0 to a1, plus clearance.
    # A shelf counts only if (1) the swing crosses the shelf's own angular width at its distance and
    # (2) the arm reaches out far enough (r_max) to be over its board - otherwise it passes in front.
    z = 0.0
    for s, (x, y, h) in SHELVES.items():
        r_s, phi = np.hypot(x, y), np.arctan2(y, x)
        half = np.arctan2(BOARD_HALF_DIAG, r_s) + np.arctan2(GRIPPER_HALF, max(r_max, 0.3))
        lo, hi = min(a0, a1) - half, max(a0, a1) + half
        crosses = any(lo <= phi + 2 * np.pi * n <= hi for n in (-1, 0, 1))
        reaches = r_max + GRIPPER_HALF >= r_s - BOARD_HALF_DIAG
        if crosses and reaches:
            z = max(z, place_point(s)[2] + CLEAR)
    return z


def transit(q, p_to, yaw_to):
    # rise vertically -> swing/extend at the safe height -> drop vertically
    p_from, yaw_from = tcp_position(q), gripper_yaw(q)
    q_end = inverse_kinematics(p_to, yaw_to, q)                 # where the base will end up
    r_max = max(np.hypot(*p_from[:2]), np.hypot(*p_to[:2]))   # the telescope moves steadily between the two
    z = max(p_from[2], p_to[2], safe_height(q[0], q_end[0], r_max))
    up, over = p_from.copy(), p_to.copy()
    up[2] = over[2] = z
    path = line_move(p_from, up, q, yaw_from) if z - p_from[2] > 1e-3 else []
    q = path[-1] if path else q
    q_over = inverse_kinematics(over, yaw_to, q)
    path += joint_move(q, q_over)
    if z - p_to[2] > 1e-3:
        path += line_move(over, p_to, q_over, yaw_to)
    return path


DEFAULT_JOBS = [("A", "1"), ("B", "2"), ("C", "3")]


def plan_duration(jobs=DEFAULT_JOBS):
    # how long a plan takes, without building every frame (IK only at the key poses).
    # Gives the same frame count as plan_task, many times faster - so 36 orders plan quickly
    # even with added joints, whose IK is iterative.
    _FAST[0] = True
    try:
        return len(plan_task(jobs)) / FPS
    finally:
        _FAST[0] = False


def plan_task(jobs=DEFAULT_JOBS):
    # jobs = list of (cube, shelf) pairs, done in that order
    frames = []
    cubes = {k: (p.copy(), OBJECT_YAW[k]) for k, p in OBJECTS.items()}   # name -> (centre, yaw)
    HOME = home()
    q = HOME.copy()
    held_offset = 0.0           # cube yaw minus gripper yaw while held (a multiple of 90 deg)

    def add(qs, label, grip=OPEN, holding=None):
        nonlocal cubes, q
        if _FAST[0]:                                      # timing only: count the frames
            frames.extend([None] * len(qs))
            if qs:
                q = qs[-1]
            return
        for i, qq in enumerate(qs):
            g = grip(i / max(len(qs) - 1, 1)) if callable(grip) else grip
            cubes = dict(cubes)
            if holding:                                   # held cube follows the gripper
                cubes[holding] = (tcp_position(qq), gripper_yaw(qq) + held_offset)
            frames.append(dict(q=qq, label=label, cubes=cubes, grip=g, holding=holding))
        if qs:
            q = qs[-1]

    add([q] * FPS, "home")
    for obj, shelf in jobs:
        pick, place, up = OBJECTS[obj].copy(), place_point(shelf), np.array([0, 0, CLEAR])
        yaw_pick, yaw_place = OBJECT_YAW[obj], shelf_yaw(shelf)
        tag = f"cube {obj} -> shelf {shelf}"
        add(transit(q, pick + up, yaw_pick), f"{tag}: go to cube, twist gripper to {np.degrees(yaw_pick):.0f} deg")
        add(line_move(pick + up, pick, q, yaw_pick), f"{tag}: descend")
        add([q] * 20, f"{tag}: grip", lambda s: OPEN + s * (CLOSED - OPEN))
        held_offset = yaw_pick - gripper_yaw(q)
        add(line_move(pick, pick + up, q, yaw_pick), f"{tag}: lift", CLOSED, obj)
        add(transit(q, place + up, yaw_place), f"{tag}: carry, line up with shelf", CLOSED, obj)
        add(line_move(place + up, place, q, yaw_place), f"{tag}: lower", CLOSED, obj)
        cubes[obj] = (place.copy(), gripper_yaw(q) + held_offset)
        add([q] * 20, f"{tag}: release", lambda s: CLOSED + s * (OPEN - CLOSED))
        add(line_move(place, place + up, q, yaw_place), f"{tag}: retreat")
    add(transit(q, tcp_position(HOME), gripper_yaw(HOME)), "return home")
    add(joint_move(q, HOME), "return home")
    add([q] * 45, "done - all three cubes placed")
    return frames


def move_to(q, target, label, yaw=0.0, secs=None):
    # used by the single-target buttons
    return [dict(q=qq, label=label, cubes=None, grip=None, holding=None)
            for qq in joint_move(q, inverse_kinematics(target, yaw, q), secs)]

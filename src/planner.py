# Motion planning for the pick-and-place task
#  - quintic time scaling: s = 10t^3 - 15t^4 + 6t^5  (zero velocity AND acceleration at both ends)
#  - straight vertical descents / lifts: IK solved at every frame
#  - transfers rise to a safe height first; if the base swings past a shelf, the height
#    goes above that shelf too, so the arm never sweeps through one
#  - the wrist roll lines the gripper up with each cube, then with the shelf
import numpy as np
from config.robot_parameters import OBJECTS, OBJECT_YAW, SHELVES, place_point, shelf_yaw
from src.kinematics import inverse_kinematics, tcp_position, gripper_yaw

FPS = 30
CLEAR = 0.18                    # approach height above every pick / place point
OPEN, CLOSED = 0.13, 0.086      # gap between the fingers (cube is 0.08)
HOME = np.array([0.0, 0.90, 0.20, 0.0])
SWEEP_MARGIN = np.radians(20)   # a shelf counts as "passed" if it is within 20 deg of the swing

# joint speed limits: yaw 75 deg/s, lift 0.6 m/s, telescope 0.5 m/s, roll 120 deg/s
V_MAX = np.array([np.radians(75), 0.6, 0.5, np.radians(120)])
V_LINE = 0.45                   # tool speed on straight-line moves (m/s)
PEAK = 15 / 8                   # a quintic's peak speed is 1.875 x its average speed


def joint_time(q0, q1):
    # slowest joint sets the time, so no joint goes over its speed limit
    return max(0.6, PEAK * np.max(np.abs(q1 - q0) / V_MAX))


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


def line_move(p0, p1, q_ref, yaw, secs=None):
    secs = line_time(p0, p1) if secs is None else secs
    out = []
    for s in quintic(secs):
        q_ref = inverse_kinematics(p0 + s * (p1 - p0), yaw, q_ref)
        out.append(q_ref)
    return out


def safe_height(a0, a1):
    # highest shelf the base swings past between angles a0 and a1, plus clearance
    lo, hi = min(a0, a1) - SWEEP_MARGIN, max(a0, a1) + SWEEP_MARGIN
    z = 0.0
    for s, (x, y, h) in SHELVES.items():
        phi = np.arctan2(y, x)
        if any(lo <= phi + 2 * np.pi * n <= hi for n in (-1, 0, 1)):
            z = max(z, place_point(s)[2] + CLEAR)
    return z


def transit(q, p_to, yaw_to):
    # rise vertically -> swing/extend at the safe height -> drop vertically
    p_from, yaw_from = tcp_position(q), gripper_yaw(q)
    q_end = inverse_kinematics(p_to, yaw_to, q)                 # where the base will end up
    z = max(p_from[2], p_to[2], safe_height(q[0], q_end[0]))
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


def plan_task(jobs=DEFAULT_JOBS):
    # jobs = list of (cube, shelf) pairs, done in that order
    frames = []
    cubes = {k: (p.copy(), OBJECT_YAW[k]) for k, p in OBJECTS.items()}   # name -> (centre, yaw)
    q = HOME.copy()
    held_offset = 0.0           # cube yaw minus gripper yaw while held (a multiple of 90 deg)

    def add(qs, label, grip=OPEN, holding=None):
        nonlocal cubes, q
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

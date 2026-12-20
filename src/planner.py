# Motion planning for the pick-and-place task
#  - quintic time scaling: s = 10t^3 - 15t^4 + 6t^5  (zero velocity AND acceleration at both ends)
#  - straight vertical descents / lifts: IK solved at every frame
#  - transfers rise to a safe travel height first, so the arm never sweeps through a shelf
import numpy as np
from config.robot_parameters import OBJECTS, SHELVES, place_point
from src.kinematics import inverse_kinematics, tcp_position

FPS = 30
CLEAR = 0.18                    # approach height above every pick / place point
OPEN, CLOSED = 0.12, 0.08       # gripper finger gap (m)
HOME = np.array([0.0, 0.90, 0.20, 0.0])


def quintic(n):
    t = np.linspace(0, 1, max(int(n), 2))
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def unwrap_near(q, ref):
    # pick the base angle closest to the current one, so the robot turns the short way
    q = q.copy()
    shift = ref[0] + np.arctan2(np.sin(q[0] - ref[0]), np.cos(q[0] - ref[0])) - q[0]
    q[0] += shift
    q[3] += shift               # wrist roll follows the base (q4 = q1 keeps the fingers square)
    return q


def joint_move(q0, q1, secs):
    s = quintic(secs * FPS)[:, None]
    return list(q0 + s * (q1 - q0))


def line_move(p0, p1, q_ref, secs):
    out = []
    for s in quintic(secs * FPS):
        q_ref = unwrap_near(inverse_kinematics(p0 + s * (p1 - p0)), q_ref)
        out.append(q_ref)
    return out


def transit(q, p_to, secs):
    # rise vertically -> turn/extend at the higher height -> drop vertically
    p_from = tcp_position(q)
    z = max(p_from[2], p_to[2])
    up, over = p_from.copy(), p_to.copy()
    up[2] = over[2] = z
    path = line_move(p_from, up, q, 0.5 + 2 * (z - p_from[2])) if z - p_from[2] > 1e-3 else []
    q = path[-1] if path else q
    q_over = unwrap_near(inverse_kinematics(over), q)
    path += joint_move(q, q_over, secs)
    if z - p_to[2] > 1e-3:
        path += line_move(over, p_to, q_over, 0.5 + 2 * (z - p_to[2]))
    return path


def plan_task():
    frames = []
    cubes = {k: p.copy() for k, p in OBJECTS.items()}
    q = HOME.copy()

    def add(qs, label, grip=OPEN, holding=None):
        nonlocal cubes, q
        for i, qq in enumerate(qs):
            g = grip(i / max(len(qs) - 1, 1)) if callable(grip) else grip
            cubes = {k: v.copy() for k, v in cubes.items()}
            if holding:
                cubes[holding] = tcp_position(qq)     # held cube follows the TCP
            frames.append(dict(q=qq, label=label, cubes=cubes, grip=g, holding=holding))
        if qs:
            q = qs[-1]

    add([q] * FPS, "home")
    for obj, shelf in zip(OBJECTS, SHELVES):
        pick, place, up = OBJECTS[obj].copy(), place_point(shelf), np.array([0, 0, CLEAR])
        tag = f"cube {obj} -> shelf {shelf}"
        add(transit(q, pick + up, 2.5), f"{tag}: go to cube")
        add(line_move(pick + up, pick, q, 1.2), f"{tag}: descend")
        add([q] * 20, f"{tag}: grip", lambda s: OPEN + s * (CLOSED - OPEN))
        add(line_move(pick, pick + up, q, 1.2), f"{tag}: lift", CLOSED, obj)
        add(transit(q, place + up, 3.0), f"{tag}: carry to shelf", CLOSED, obj)
        add(line_move(place + up, place, q, 1.2), f"{tag}: lower", CLOSED, obj)
        cubes[obj] = place.copy()
        add([q] * 20, f"{tag}: release", lambda s: CLOSED + s * (OPEN - CLOSED))
        add(line_move(place, place + up, q, 1.2), f"{tag}: retreat")
    add(transit(q, tcp_position(HOME), 2.5), "return home")
    add(joint_move(q, HOME, 0.6), "return home")
    add([q] * 45, "done - all three cubes placed")
    return frames


def move_to(q, target, label, secs=2.0):
    # used by the single-target buttons
    return [dict(q=qq, label=label, cubes=None, grip=None, holding=None)
            for qq in joint_move(q, unwrap_near(inverse_kinematics(target), q), secs)]

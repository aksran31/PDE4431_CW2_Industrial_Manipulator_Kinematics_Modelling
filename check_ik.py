# Stage 4 check: solve IK for every target, then run FK on the answer to prove it lands there
import numpy as np
from config.robot_parameters import OBJECTS, SHELVES, place_point
from src.kinematics import inverse_kinematics, forward_kinematics, tcp_position

targets = [(f"floor  {k}", p) for k, p in OBJECTS.items()] + \
          [(f"shelf  {k}", place_point(k)) for k in SHELVES]

print(f"{'target':10} {'x,y,z (m)':>22} | {'q1 deg':>7} {'q2 m':>6} {'q3 m':>6} {'q4 deg':>7} | error")
for name, p in targets:
    q = inverse_kinematics(p)
    err = np.linalg.norm(tcp_position(q) - p)
    x4 = forward_kinematics(q)[-1][:3, 0]
    print(f"{name:10} {str(np.round(p, 3)):>22} | {np.degrees(q[0]):7.1f} {q[1]:6.3f} {q[2]:6.3f} "
          f"{np.degrees(q[3]):7.1f} | {err:.1e} m   x4 = {np.round(x4, 3)}")

print("\nand one that should fail:")
try:
    inverse_kinematics([2.0, 0.0, 0.5])
except ValueError as e:
    print("  ", e)

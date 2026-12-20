# Stage 3 check: does the DH chain agree with the geometry worked out by hand?
#   x = (0.40 + q3) cos q1,  y = (0.40 + q3) sin q1,  z = q2
import numpy as np
from src.kinematics import forward_kinematics, dh_table

np.set_printoptions(precision=3, suppress=True)
q = np.array([np.radians(30), 0.80, 0.45, 0.0])     # test pose

print("DH rows at the test pose (theta, d, a, alpha):")
for i, row in enumerate(dh_table(q), 1):
    print(f"  {i}: theta={np.degrees(row[0]):6.1f}  d={row[1]:.2f}  a={row[2]}  alpha={np.degrees(row[3]):.0f}")

frames = forward_kinematics(q)
for i, T in enumerate(frames):
    print(f"frame {i}: origin {T[:3, 3]}   z-axis {T[:3, 2]}")

r = 0.40 + q[2]
by_hand = np.array([r * np.cos(q[0]), r * np.sin(q[0]), q[1]])
print("\nTCP from DH  :", frames[-1][:3, 3])
print("TCP by hand  :", by_hand)
print("match:", np.allclose(frames[-1][:3, 3], by_hand))
print("tool points down:", np.allclose(frames[-1][:3, 2], [0, 0, -1]))

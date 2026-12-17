# Design notes

- The manipulator is a 5-DOF hybrid chain: one prismatic joint and four revolute joints.
- Standard D-H convention is used throughout.
- The robot is fixed at the world origin.
- The vertical carriage starts 0.30 m above the floor.
- The three link lengths are 0.45 m, 0.35 m and 0.20 m.
- The target positions are assumed design values because the brief does not prescribe coordinates.
- Validate all six target poses using the reachability output before recording the final demonstration.
- The simulation is kinematic only; it does not model forces, gripper mechanics or collisions.

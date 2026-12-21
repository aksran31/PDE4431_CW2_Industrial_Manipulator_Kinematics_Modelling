# PDE4431 Coursework 2 – R-P-P-R Cylindrical Manipulator

**Name:** YOUR NAME · **Student ID:** YOUR ID · **Module:** PDE4431, Middlesex University Dubai

**Demonstration video:** YOUR YOUTUBE LINK

---

## 1. The robot

This is a 4-joint **R-P-P-R cylindrical robot** that picks three cubes up from the floor and places them on three shelves at different heights (0.55 m, 0.95 m and 1.35 m) and positions around it. It was designed and tested purely in simulation in Python, as a stick-figure model with a simple parallel gripper.

| Joint | Type | What it does | Range |
|---|---|---|---|
| J1 | Revolute | Base yaw | ±170° |
| J2 | Prismatic | Vertical lift | 0 – 1.70 m |
| J3 | Prismatic | Telescopic arm (reach 0.40 – 1.20 m) | 0 – 0.80 m |
| J4 | Revolute | Wrist roll, lines the gripper up with each cube | ±180° |

**Why this design?** The task is spread around the robot, with cubes in front and shelves to the side and behind, so a base that turns almost all the way round is the natural first joint. After that, the two prismatic joints give height and reach directly: the lift sets the gripper height and the telescope sets how far out it reaches. The gripper always points straight down, which suits top-down pick and place. The last joint, a wrist roll, turns the gripper to match the angle each cube is lying at. My first design was a 5-joint arm with an elbow. I moved to this layout because it meets the brief with fewer joints, has no elbow singularity, and its kinematics are much easier to check by hand.

## 2. DH parameters

My hand sketch of the coordinate frames and the DH table:

![DH sketch](docs/dh_design_sketch.jpg)

Standard DH, `A_i = Rz(θi) · Tz(di) · Tx(ai) · Rx(αi)`:

| Axis | a | α | d | θ |
|---|---|---|---|---|
| 1 (R) | 0 | 0° | 0.30 | θ1 |
| 2 (P) | 0 | +90° | d2 | 90° |
| 3 (P) | 0 | +90° | 0.40 + d3 | 0° |
| 4 (R) | 0 | 0° | 0.30 | θ4 |

Each z-axis is the axis its joint moves along or about. z0 and z1 are both vertical (the base yaw and the lift), so row 1 has no twist. The 0.30 in row 1 is the height of the pedestal that holds the yaw bearing.

The z-axis changes direction twice, so there are two 90° twists:
- **Row 2:** z turns from vertical to pointing out along the arm, the telescope's slide axis.
- **Row 3:** z turns from along the arm to pointing straight down, the wrist-roll axis.

**Why θ2 is a fixed 90°.** x2 has to be perpendicular to both z1 (vertical) and z2 (along the arm), so it points sideways. Getting from x1 to x2 is a fixed 90° turn.

**The prismatic joints** have their variables in the d column: d2 for the lift, and 0.40 + d3 for the arm. The 0.40 is the fixed part of the arm. The 0.30 in row 4 is the wrist post (0.20) plus the gripper (0.10), down to the tool centre point (TCP).

## 3. Kinematics

**Forward kinematics** (multiplying the four matrices):

```
x = (0.40 + d3)·cos θ1
y = (0.40 + d3)·sin θ1
z = d2
```

The pedestal (+0.30) and the drop to the gripper (−0.30) cancel, so the gripper height is exactly the lift value d2. `check_fk.py` compares the DH chain with these formulas and they agree to machine precision.

**Inverse kinematics** (closed form):

```
θ1 = atan2(y, x)            (the 360° copy that stays inside ±170°, closest to the current angle)
d2 = z
d3 = √(x² + y²) − 0.40
θ4 = θ1 − cube yaw          (± a multiple of 90°, smallest twist)
```

The wrist-roll formula comes from the frames. z4 points down, so seen from above the roll turns the opposite way to the base, and the gripper's yaw is θ1 − θ4. A cube looks the same every 90°, so the solver picks whichever option means the smallest twist from where the wrist is now.

## 4. Motion planning and extra features

- **Quintic trajectories.** Every joint move follows s = 10t³ − 15t⁴ + 6t⁵, so velocity and acceleration are zero at every start and stop, with no jerks.
- **Straight vertical descents and lifts.** IK is solved on every frame so the gripper moves exactly straight down onto a cube and straight up off it.
- **Safe travel height.** Before turning, the arm rises to the higher of its start and end points. If the base will swing past another shelf, it rises above that shelf too, so it never sweeps through one.
- **Joint limits respected.** The base keeps to ±170°. Taking a cube to Shelf 2 (at 158°) means going the long way round, over Shelf 1, as a real robot would.
- **Joint speed limits.** Yaw 75°/s, lift 0.6 m/s, telescope 0.5 m/s, roll 120°/s. Each move lasts as long as its slowest joint needs, so no joint ever goes over its limit.
- **Wrist alignment.** The floor cubes lie at 0°, 30° and −40°. The wrist roll lines the gripper up before gripping, then turns the cube square to the shelf before putting it down.
- **Pick-order optimiser** (`src/optimise.py`). It tries every order of the three cubes and every way of matching cubes to shelves (3! × 3! = 36 plans), and keeps the fastest.
- **Collision checker** (`src/collision.py`). On every frame, it measures the gap between the arm, wrist post, gripper and held cube, and the shelf boards, shelf posts and floor.
- **Interactive front panel.** Buttons for each target, the full task and the optimised order, plus a live DH table and joint values.
- **View controls and robot shell.** The view can be switched between the stick figure and a solid robot shell: a pedestal, a mast, a sliding carriage, a boxed arm with a telescope, and a wrist housing. All the shell's faces are in one collection, so they depth-sort correctly as the robot moves. The DH frames, the TCP trail and the reach rings can each be turned on or off, and the trail can be cleared.
- **Link Builder** (`link_builder.py`). A sandbox built on a general DH robot class (`src/dh_robot.py`). It starts from my R-P-P-R table, then lets the user add revolute or prismatic links, change each link's twist (α = 0°, +90°, −90°) and length, and remove links. Joint sliders are rebuilt for every chain, the DH table updates live, and a Monte-Carlo workspace cloud can be shown.
- **Damped least-squares IK.** The Link Builder solves IK for any chain with a numerical Jacobian and damped least squares, dq = Jᵀ(JJᵀ + λ²I)⁻¹e. The damping keeps the steps stable near singular poses. For my robot, the general class gives exactly the same answer as the closed-form kinematics.

## 5. Results

![Simulation](docs/simulation.png)

| Check | Result |
|---|---|
| All 6 targets reachable, IK checked with FK | error < 10⁻¹⁵ m |
| Plans tried by the optimiser | 36, all reachable |
| Best plan | A→3, B→1, C→2 in 60.4 s (default order 62.3 s, slowest 63.6 s) |
| Closest approach (cube set onto a shelf) | 5 mm, the planned release gap |
| Closest approach during travel moves | 185 mm |
| Peak joint speed vs limit | base 99.8 %, lift 75 %, telescope 42 %, roll 61 % |

![Robot shell view](docs/shell_view.png)

![Joint profiles](results/joint_profiles.png)

The plots show position, velocity and acceleration for every joint over the best plan. The velocity curves are smooth bell shapes that start and end at zero and stay inside the dotted speed limits. The base is the joint that sets the pace: its long swings reach its limit, while the other joints have spare speed. The optimiser saves about 5% against the slowest order, because some orders avoid long base swings between the back shelves.

![Link Builder](docs/link_builder.png)

The Link Builder with two extra links added to my robot (R-P-P-R-R-P). DLS IK reaches the target (green ×) in 4 iterations.

## 6. How to run

```bash
pip install -r requirements.txt
python main.py        # the 3D front panel: target buttons, RUN TASK, BEST ORDER, view toggles
python link_builder.py   # add / remove / reshape links, DLS IK for any chain
python analyse.py     # optimiser, collision check, joint plots -> results/
python check_fk.py    # forward kinematics check against the hand formula
python check_ik.py    # IK for all six targets, checked with FK
```

## 7. Files

| File | Contents |
|---|---|
| `config/robot_parameters.py` | dimensions, joint limits, cube and shelf positions |
| `src/kinematics.py` | DH table, forward and inverse kinematics |
| `src/planner.py` | trajectories, travel height, speed limits, the pick-and-place sequence |
| `src/optimise.py` | pick-order optimiser |
| `src/collision.py` | collision checker |
| `src/scene.py` | 3D drawing |
| `src/shell.py` | solid robot shell |
| `src/dh_robot.py` | general DH robot: FK, numerical Jacobian, DLS IK |
| `link_builder.py` | Link Builder sandbox |
| `src/plots.py` | joint profile plots |
| `main.py` | front panel |

## 8. Limitations

- **Kinematics only.** The simulation doesn't model masses, forces or motor torques, and the gripper is not physically simulated.
- **Approximate collision check.** It samples points on the robot rather than using exact geometry, so it's a close check, not a proof.
- **Tall lift.** It needs a 1.70 m stroke because the top shelf is 1.35 m high. A real build might lower the top shelf or use a two-stage lift.

## 9. Acknowledgements

I developed this project with help from an AI assistant (Claude), which I used for guidance on the DH derivation and for help writing and checking the code and this README.

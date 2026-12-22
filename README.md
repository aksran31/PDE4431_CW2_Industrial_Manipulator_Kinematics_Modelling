# PDE4431 Coursework 2 – R-P-P-R Cylindrical Manipulator

**Name:** Akamksha Ranil · **Student ID:** M01150677 · **Module:** PDE4431 Robot Manipulation, Middlesex University Dubai

**Demonstration video (3:03):** https://youtu.be/qwYvcVttM1c

**Code repository:** https://github.com/aksran31/PDE4431_CW2_Industrial_Manipulator_Kinematics_Modelling

---

## 1. The robot

This is a 4-joint **R-P-P-R cylindrical robot** that picks three cubes up from the floor and places them on three shelves at different heights (0.55 m, 0.95 m and 1.35 m) and positions around it. It was designed and tested purely in simulation in Python, as a stick-figure model with a simple parallel gripper.

| Joint | Type | What it does | Range |
|---|---|---|---|
| J1 | Revolute | Base yaw | ±170° |
| J2 | Prismatic | Vertical lift, q2 | 0 – 1.70 m |
| J3 | Prismatic | Telescopic arm, q3 (reach 0.40 – 1.20 m) | 0 – 0.80 m |
| J4 | Revolute | Wrist roll, lines the gripper up with each cube | ±180° |

**Why this design?** The task is spread around the robot, with cubes in front and shelves to the side and behind, so a base that turns almost all the way round is the natural first joint. After that, the two prismatic joints give height and reach directly: the lift sets the gripper height and the telescope sets how far out it reaches. The gripper always points straight down, which suits top-down pick and place. The last joint, a wrist roll, turns the gripper to match the angle each cube is lying at. My first design was a 5-joint arm with an elbow. I moved to this layout because it meets the brief with fewer joints, has no elbow singularity, and its kinematics are much easier to check by hand.

## 2. DH parameters

My hand sketch of the coordinate frames and the DH table:

![DH sketch](docs/dh_design_sketch.jpg)

Standard DH, `A_i = Rz(θi) · Tz(di) · Tx(ai) · Rx(αi)`:

| Axis | a | α | d | θ |
|---|---|---|---|---|
| 1 (R) | 0 | 0° | 0.30 | θ1 |
| 2 (P) | 0 | +90° | q2 | 90° |
| 3 (P) | 0 | +90° | 0.40 + q3 | 0° |
| 4 (R) | 0 | 0° | 0.30 | θ4 |

Each z-axis is the axis its joint moves along or about. z0 and z1 are both vertical (the base yaw and the lift), so row 1 has no twist. The 0.30 in row 1 is the height of the pedestal that holds the yaw bearing.

The z-axis changes direction twice, so there are two 90° twists:
- **Row 2:** z turns from vertical to pointing out along the arm, the telescope's slide axis.
- **Row 3:** z turns from along the arm to pointing straight down, the wrist-roll axis.

**Why θ2 is a fixed 90°.** x2 has to be perpendicular to both z1 (vertical) and z2 (along the arm), so it points sideways. Getting from x1 to x2 is a fixed 90° turn.

**The prismatic joints** have their variables in the d column: d2 = q2 for the lift, and d3 = 0.40 + q3 for the arm, where q2 and q3 are the joint variables, as on my sketch. The 0.40 is the fixed part of the arm. The 0.30 in row 4 is the wrist post (0.20) plus the gripper (0.10), down to the tool centre point (TCP).

## 3. Kinematics

**Forward kinematics** (multiplying the four matrices):

```
x = (0.40 + q3)·cos θ1
y = (0.40 + q3)·sin θ1
z = q2
```

The pedestal (+0.30) and the drop to the gripper (−0.30) cancel, so the gripper height is exactly the lift value q2. `check_fk.py` compares the DH chain with these formulas and they agree to machine precision.

**Inverse kinematics** (closed form):

```
θ1 = atan2(y, x)            (the 360° copy that stays inside ±170°, closest to the current angle)
q2 = z
q3 = √(x² + y²) − 0.40
θ4 = θ1 − cube yaw          (± a multiple of 90°, smallest twist)
```

The wrist-roll formula comes from the frames. z4 points down, so seen from above the roll turns the opposite way to the base, and the gripper's yaw is θ1 − θ4. A cube looks the same every 90°, so the solver picks whichever option means the smallest twist from where the wrist is now.

## 4. Motion planning and extra features

- **Quintic trajectories.** Every joint move follows s = 10t³ − 15t⁴ + 6t⁵, so velocity and acceleration are zero at every start and stop, with no jerks.
- **Straight vertical descents and lifts.** IK is solved on every frame so the gripper moves exactly straight down onto a cube and straight up off it.
- **Safe travel height.** Before turning, the arm rises to the higher of its start and end points. If it will pass over another shelf, it rises above that shelf too. A shelf only counts if the swing crosses the shelf's actual width at its distance, *and* the arm reaches out far enough to be over its board. So the robot never sweeps through a shelf, but it doesn't climb for shelves it passes in front of.
- **Joint limits respected.** The base keeps to ±170°. Taking a cube to Shelf 2 (at 158°) means going the long way round, over Shelf 1, as a real robot would.
- **Joint speed limits.** Yaw 75°/s, lift 0.6 m/s, telescope 0.5 m/s, roll 120°/s. Each move lasts as long as its slowest joint needs, so no joint ever goes over its limit.
- **Wrist alignment.** The floor cubes lie at 0°, 30° and −40°. The wrist roll lines the gripper up before gripping, then turns the cube square to the shelf before putting it down.
- **Pick-order optimiser** (`src/optimise.py`). It tries every order of the three cubes and every way of matching cubes to shelves (3! × 3! = 36 plans), and keeps the fastest. Orders are compared by their duration alone, which needs IK only at the key poses, and only the fastest order is planned frame by frame. This keeps the search quick even with added joints, whose IK is iterative.
- **Collision checker** (`src/collision.py`). On every frame, it measures the gap between the arm, wrist post, gripper and held cube, and the shelf boards, shelf posts and floor.
- **Control-station interface.** The sidebar has three tabs:
  - **CONTROL:** buttons for each target, the full task and the optimised order, plus view layers.
  - **SHELVES:** move the shelves.
  - **JOINTS:** add joints.

  Alongside it are a live top-down map of the workcell, joint gauges showing every joint against its limits, a live DH table, and a status bar that reports what the program checked.
- **Run timer and run log.** While a task runs, a timer over the 3D view shows the elapsed motion time against the planned total. When a run finishes or is stopped, it is added to a run log in the CONTROL tab, so runs with different shelf layouts or pick orders can be compared. Paused time doesn't count.
- **Fixed views.** **3D**, **TOP**, **FRONT** and **SIDE** buttons. The last three use an orthographic projection, like engineering drawings. The 3D view can also be dragged with the mouse.
- **View layers and robot shell.** The view can be switched between the stick figure and a solid robot shell: a pedestal, a mast, a sliding carriage, a boxed arm with a telescope, and a wrist housing. All the shell's faces are in one collection, so they depth-sort correctly. The DH frames, the TCP trail and the reach rings can each be turned on or off, and the trail can be cleared.
- **Movable shelves.** Pick a shelf and set it with three sliders, each labelled with its range: angle (−165° to 165°), distance from the robot (0.50–1.10 m) and height (0.10–1.45 m). The shelf previews live in the 3D view and on the map. **Apply** checks that shelves don't overlap each other or the floor cubes, then re-plans the whole task and collision-checks every frame before using the new layout. If anything fails, the old layout stays and the reason is shown. **Defaults** restores the original layout.
- **Adding joints after J4.** Choose the type (revolute or prismatic), the axis (vertical or tilted 90°) and a length (0.05–0.40 m), then add the joint, update the last one, or remove joints. The DH table, gauges and drawing update. After every change, the program re-plans the task and reports whether the new chain can still do it.
- **Damped least-squares IK for any chain.** With no added joints, IK is the closed form above. With added joints, the closed form gives a starting guess, and damped least squares refines it using the geometric Jacobian, dq = Jᵀ(JJᵀ + λ²I)⁻¹e. The error vector holds position, the tool pointing down, and the gripper's yaw. A tilted joint makes "pointing down" impossible, because the base has no pitch joint to correct it, and the program reports that rather than faking a pose.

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

![Top view with an added joint](docs/top_view_added_joint.png)

Running `python analyse.py` saves `results/joint_profiles.png`: position, velocity and acceleration for every joint over the best plan. The velocity curves are smooth bell shapes that start and end at zero and stay inside the dotted speed limits. The base is the joint that sets the pace: its long swings reach its limit, while the other joints have spare speed. The optimiser saves about 5% against the slowest order, because some orders avoid long base swings between the back shelves.

## 6. How to run

```bash
pip install -r requirements.txt
python main.py        # control station: CONTROL / SHELVES / JOINTS tabs, 3D / TOP / FRONT / SIDE views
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
| `src/dh_robot.py` | DH joint and chain classes |
| `src/robot_model.py` | the live robot (base + added joints), closed-form / DLS IK |
| `src/plots.py` | joint profile plots |
| `main.py` | control station interface |

## 8. Limitations

- **Kinematics only.** The simulation doesn't model masses, forces or motor torques, and the gripper is not physically simulated.
- **Approximate collision check.** It samples points on the robot rather than using exact geometry, so it's a close check, not a proof.
- **Tall lift.** It needs a 1.70 m stroke because the top shelf is 1.35 m high. A real build might lower the top shelf or use a two-stage lift.

## 9. Acknowledgements

I developed this project with help from an AI assistant (Claude), which I used for guidance on the DH derivation and for help writing and checking the code.
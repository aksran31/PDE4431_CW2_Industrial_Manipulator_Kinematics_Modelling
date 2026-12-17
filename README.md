# PDE4431 Coursework 2 - Industrial Manipulator Kinematics Modelling

## Project overview

This project develops a Python simulation of a five-degree-of-freedom hybrid industrial manipulator. The robot uses one vertical prismatic joint and four revolute joints. Its kinematics are modelled using the standard Denavit-Hartenberg convention.

The simulation demonstrates a complete pick-and-place sequence in which three objects are picked from floor-level positions and transferred to three shelves at different heights.

## Robot design

| Joint | Type | Description |
|---|---|---|
| J1 | Prismatic | Vertical carriage movement |
| J2 | Revolute | Base yaw |
| J3 | Revolute | Shoulder |
| J4 | Revolute | Elbow |
| J5 | Revolute | Wrist |

### Standard D-H parameters

The D-H table uses the standard transformation order:
`RotZ(theta) * TransZ(d) * TransX(a) * RotX(alpha)`.

| Joint | theta | d | a | alpha |
|---|---|---|---|---|
| J1 | 0 | 0.30 + q1 | 0 | 0 |
| J2 | q2 | 0 | 0 | +90 degrees |
| J3 | q3 | 0 | 0.45 m | 0 |
| J4 | q4 | 0 | 0.35 m | 0 |
| J5 | q5 | 0 | 0.20 m | 0 |

`q1` is the prismatic displacement. `q2` to `q5` are revolute joint variables.

## Features

- Standard D-H homogeneous transformation matrices
- Forward kinematics
- Numerical inverse kinematics using SciPy
- Joint limits
- Smooth joint-space trajectory interpolation
- 3D Matplotlib stick-figure visualisation
- Animated three-object pick-and-place sequence
- Reachability check with end-effector position error

## Workspace assumptions

All dimensions are in metres. The robot base is at the origin and the floor is at Z = 0.

| Target | X | Y | Z |
|---|---:|---:|---:|
| Object A | 0.65 | -0.35 | 0.05 |
| Object B | 0.85 | 0.15 | 0.05 |
| Object C | 0.55 | 0.55 | 0.05 |
| Shelf 1 placement | 0.75 | -0.35 | 0.70 |
| Shelf 2 placement | 0.95 | 0.15 | 1.05 |
| Shelf 3 placement | 0.70 | 0.55 | 1.40 |

These are design assumptions selected for the simulation and should be identified as such in the coursework video and documentation.

## Installation and execution

Python 3.11 or later is recommended.

```bash
git clone https://github.com/YOUR-USERNAME/PDE4431_CW2_Industrial_Manipulator_Kinematics_Modelling.git
cd PDE4431_CW2_Industrial_Manipulator_Kinematics_Modelling

python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

The program first prints a reachability check for all six target positions, then opens the 3D animation.

## Project structure

```text
PDE4431_CW2_Industrial_Manipulator_Kinematics_Modelling/
├── config/
│   └── robot_parameters.py
├── src/
│   ├── __init__.py
│   ├── robot.py
│   └── simulation.py
├── results/
│   └── simulation_screenshots/
├── docs/
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Limitations

This is a kinematic simulation, not a dynamic or force-control model. The end effector is represented by a point and the objects are visual markers. The animation demonstrates geometric reachability and the intended pick-and-place sequence; it does not simulate gripping forces or physical contact.

## Demonstration video

YouTube link: *Add your unlisted or public demonstration video here.*

## Coursework

PDE4431 - Industrial Manipulator Kinematics Modelling  
Coursework 2 - December 2026


Link length
Placement of box on floor or board
Number of joints [3R 1P or 2R 2P]
DH value - Configuration - in video - 3min
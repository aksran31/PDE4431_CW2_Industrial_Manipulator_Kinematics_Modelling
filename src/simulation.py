
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation

from src.robot import (
    forward_kinematics,
    inverse_kinematics
)

from src.end_effector import (
    GRIPPER_OPENING,
    GRIPPER_CLOSED,
    flange_target_from_tcp,
    get_tool_pose,
    get_object_grasp_position,
    draw_gripper
)

from config.robot_parameters import (
    OBJECTS,
    SHELVES,
    OBJECT_SIZE,
    SHELF_WIDTH,
    SHELF_DEPTH,
    SHELF_THICKNESS
)


OBJECT_COLOURS = {
    "Object A": "orange",
    "Object B": "royalblue",
    "Object C": "purple"
}


def add_shelf(ax, position, name):
    """
    Draw a shelf.

    The supplied Z coordinate represents the top surface.
    """

    x, y, z = position

    ax.bar3d(
        x - SHELF_WIDTH / 2,
        y - SHELF_DEPTH / 2,
        z - SHELF_THICKNESS,
        SHELF_WIDTH,
        SHELF_DEPTH,
        SHELF_THICKNESS,
        color="grey",
        alpha=0.90,
        shade=True
    )

    ax.text(
        x,
        y,
        z + 0.07,
        name,
        ha="center",
        fontsize=9
    )


def add_object(ax, position, colour):
    """
    Draw a cube using its centre position.
    """

    half = OBJECT_SIZE / 2

    x, y, z = position

    return ax.bar3d(
        x - half,
        y - half,
        z - half,
        OBJECT_SIZE,
        OBJECT_SIZE,
        OBJECT_SIZE,
        color=colour,
        alpha=1.0,
        shade=True
    )


def build_sequence():
    """
    Generate the pick-and-place joint configurations.

    All target positions refer to the gripper TCP.
    The cube centre coincides with the TCP during grasping.
    """

    home = np.array([
        0.45,
        0.0,
        -0.55,
        0.85,
        -1.87
    ], dtype=float)

    keyframes = [home.copy()]
    segments = []

    object_items = list(OBJECTS.items())
    shelf_items = list(SHELVES.items())

    for object_name, object_position in object_items:

        if object_name not in OBJECT_COLOURS:
            raise ValueError(
                f"No display colour defined for {object_name}"
            )

        # Find the matching shelf by object order.
        object_index = list(OBJECTS.keys()).index(object_name)
        shelf_name, shelf_position = shelf_items[object_index]

        object_center = np.asarray(
            object_position,
            dtype=float
        ).copy()

        # Shelf position is its top surface.
        # Cube centre must be half its height above that surface.
        place_center = np.asarray(
            shelf_position,
            dtype=float
        ).copy()

        # Object bottom sits 1 cm above the shelf surface.
        place_center[2] += OBJECT_SIZE / 2 + 0.01

        above_object = object_center + np.array([
            0.0, 0.0, 0.18
        ])

        above_shelf = place_center + np.array([
            0.0, 0.0, 0.18
        ])

        # Each target is a TCP position.
        targets = [
            above_object,
            object_center,
            object_center,
            above_object,
            above_shelf,
            place_center,
            place_center,
            above_shelf
        ]

        phases = [
            "Approaching object",
            "Descending to object",
            "Closing gripper",
            "Lifting object",
            "Moving to shelf",
            "Lowering onto shelf",
            "Releasing object",
            "Retreating"
        ]

        for target, phase in zip(targets, phases):

            # Convert the TCP target into the wrist-flange target.
            flange_target = flange_target_from_tcp(target)

            solution = inverse_kinematics(
                flange_target,
                seed=keyframes[-1]
            )

            keyframes.append(solution)

            segments.append({
                "object_name": object_name,
                "shelf_name": shelf_name,
                "phase": phase,
                "object_center": object_center.copy(),
                "place_center": place_center.copy()
            })

    # Return to the home position after all objects are placed.
    keyframes.append(home.copy())

    segments.append({
        "phase": "Returning home",
        "object_name": None,
        "place_center": None
    })

    return np.array(keyframes), segments


def interpolate_joint_positions(q_start, q_end, steps=30):
    """
    Smooth interpolation between two joint configurations.
    """

    return [
        (1.0 - t) * q_start + t * q_end
        for t in np.linspace(0.0, 1.0, steps)
    ]


def prepare_animation_frames(keyframes, segments):
    """
    Generate animation frames and grasp/release states.
    """

    frames = []

    current_positions = {
        name: position.copy()
        for name, position in OBJECTS.items()
    }

    for index, segment in enumerate(segments):

        q_start = keyframes[index]
        q_end = keyframes[index + 1]

        configurations = interpolate_joint_positions(
            q_start,
            q_end,
            steps=30
        )

        progress_values = np.linspace(
            0.0,
            1.0,
            len(configurations)
        )

        phase = segment["phase"]
        object_name = segment.get("object_name")

        for progress, q in zip(
            progress_values,
            configurations
        ):

            opening = GRIPPER_OPENING
            carried_object = None

            if phase == "Closing gripper":

                opening = (
                    GRIPPER_OPENING
                    + progress * (
                        GRIPPER_CLOSED - GRIPPER_OPENING
                    )
                )

                # The object becomes attached only after the fingers
                # have completed their closing movement.
                if progress >= 0.999:
                    carried_object = object_name

            elif phase in (
                "Lifting object",
                "Moving to shelf",
                "Lowering onto shelf"
            ):

                opening = GRIPPER_CLOSED
                carried_object = object_name

                # Release only when the lowering movement finishes.
                if (
                    phase == "Lowering onto shelf"
                    and progress >= 0.999
                ):

                    current_positions[object_name] = (
                        segment["place_center"].copy()
                    )

                    carried_object = None

            elif phase == "Releasing object":

                opening = (
                    GRIPPER_CLOSED
                    + progress * (
                        GRIPPER_OPENING - GRIPPER_CLOSED
                    )
                )

            # All other phases keep the gripper open.
            position_snapshot = {
                name: position.copy()
                for name, position in current_positions.items()
            }

            frames.append({
                "q": q.copy(),
                "phase": phase,
                "progress": progress,
                "opening": opening,
                "carried_object": carried_object,
                "positions": position_snapshot
            })

    # Final home frame.
    frames.append({
        "q": keyframes[-1].copy(),
        "phase": "Returning home",
        "progress": 1.0,
        "opening": GRIPPER_OPENING,
        "carried_object": None,
        "positions": {
            name: position.copy()
            for name, position in current_positions.items()
        }
    })

    return frames


def create_animation():

    print("Generating inverse kinematics sequence...")

    keyframes, segments = build_sequence()

    print(f"Generated {len(keyframes)} joint configurations.")

    print("Preparing animation frames...")

    frames = prepare_animation_frames(
        keyframes,
        segments
    )

    print(f"Generated {len(frames)} animation frames.")
    print("Starting pick-and-place simulation...")

    fig = plt.figure(figsize=(12, 9))

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    fig.suptitle(
        "Hybrid Industrial Manipulator with Parallel-Jaw EOAT",
        fontsize=14
    )

    # Draw the three shelves once.
    for shelf_name, shelf_position in SHELVES.items():
        add_shelf(
            ax,
            shelf_position,
            shelf_name
        )

    # Robot arm.
    robot_line, = ax.plot(
        [],
        [],
        [],
        "-o",
        linewidth=4,
        markersize=6,
        color="black"
    )

    # TCP indicator.
    tcp_marker, = ax.plot(
        [],
        [],
        [],
        "ro",
        markersize=5
    )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")

    ax.set_xlim(-0.1, 1.5)
    ax.set_ylim(-0.75, 0.75)
    ax.set_zlim(0.0, 1.85)

    ax.set_box_aspect((1.6, 1.5, 1.85))
    ax.view_init(elev=25, azim=-55)
    ax.grid(True)

    object_artists = []
    object_labels = []
    gripper_artists = []

    def update(frame_index):

        nonlocal object_artists
        nonlocal object_labels
        nonlocal gripper_artists

        frame = frames[frame_index]

        q = frame["q"]

        flange, joint_points, transforms = (
            forward_kinematics(q)
        )

        rotation = transforms[-1][:3, :3]

        tcp, tool_direction, lateral_direction = (
            get_tool_pose(
                flange,
                rotation
            )
        )

        # Update robot arm.
        robot_line.set_data(
            joint_points[:, 0],
            joint_points[:, 1]
        )

        robot_line.set_3d_properties(
            joint_points[:, 2]
        )

        # Update TCP marker.
        tcp_marker.set_data(
            [tcp[0]],
            [tcp[1]]
        )

        tcp_marker.set_3d_properties(
            [tcp[2]]
        )

        # Remove old gripper geometry.
        for artist in gripper_artists:
            artist.remove()

        gripper_artists = draw_gripper(
            ax,
            tcp,
            tool_direction,
            lateral_direction,
            frame["opening"]
        )

        # Remove old object drawings and labels.
        for artist in object_artists:
            artist.remove()

        for label in object_labels:
            label.remove()

        object_artists = []
        object_labels = []

        # Draw all objects.
        for object_name in OBJECTS:

            position = frame["positions"][object_name].copy()

            # The cube follows the TCP only while grasped.
            if frame["carried_object"] == object_name:

                position = get_object_grasp_position(
                    tcp,
                    tool_direction
                )

            colour = OBJECT_COLOURS[object_name]

            artist = add_object(
                ax,
                position,
                colour
            )

            object_artists.append(artist)

            label = ax.text(
                position[0],
                position[1],
                position[2] + OBJECT_SIZE,
                object_name,
                fontsize=8,
                ha="center"
            )

            object_labels.append(label)

        ax.set_title(
            frame["phase"],
            fontsize=11
        )

        return (
            [robot_line, tcp_marker]
            + gripper_artists
            + object_artists
            + object_labels
        )

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=45,
        blit=False,
        repeat=False
    )

    plt.tight_layout()
    plt.show()

    return animation


# Compatibility with an older main.py that imports run_simulation.
def run_simulation():
    return create_animation()

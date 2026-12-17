
import numpy as np

# Tool dimensions (metres)
TOOL_LENGTH = 0.10

# Parallel-jaw gripper dimensions
GRIPPER_OPENING = 0.14
GRIPPER_CLOSED = 0.082

FINGER_LENGTH = 0.10
FINGER_WIDTH = 0.018
FINGER_DEPTH = 0.035

PALM_WIDTH = 0.15
PALM_DEPTH = 0.10
PALM_HEIGHT = 0.045

WRIST_BLOCK_SIZE = 0.075


def get_tool_pose(flange_position, rotation):
    """
    Calculate the tool centre point (TCP).

    The robot's final local X-axis is assumed to point vertically
    downwards when the gripper is in its working orientation.
    """

    direction = rotation @ np.array([1.0, 0.0, 0.0])
    lateral = rotation @ np.array([0.0, 1.0, 0.0])

    direction = direction / np.linalg.norm(direction)
    lateral = lateral / np.linalg.norm(lateral)

    tcp = flange_position + TOOL_LENGTH * direction

    return tcp, direction, lateral


def flange_target_from_tcp(tcp_target):
    """
    Convert a desired TCP position into a wrist-flange target.

    This conversion assumes the tool points vertically downwards.
    """

    tcp_target = np.asarray(tcp_target, dtype=float)

    return tcp_target + np.array([
        0.0,
        0.0,
        TOOL_LENGTH
    ])


def get_object_grasp_position(tcp, tool_direction):
    """
    The cube centre coincides with the TCP while being carried.
    """

    return np.asarray(tcp, dtype=float).copy()



def draw_gripper(ax, tcp, direction, lateral, opening):
    """
    Draw a parallel-jaw gripper with fingers that stop
    at the bottom of the grasped object.

    TCP represents the centre of the object.
    """

    artists = []

    direction = np.asarray(direction, dtype=float)
    lateral = np.asarray(lateral, dtype=float)

    direction /= np.linalg.norm(direction)
    lateral /= np.linalg.norm(lateral)

    # Palm and wrist remain above the object.
    palm_center = tcp - direction * 0.105
    wrist_center = tcp - direction * 0.17

    finger_offset = (opening + FINGER_WIDTH) / 2

    # Fingers stop at the bottom of the object.
    # They must not extend below the object or into the shelf.
    finger_center = tcp - direction * 0.01

    left_center = finger_center - lateral * finger_offset
    right_center = finger_center + lateral * finger_offset

    def add_box(center, width, depth, height, colour):
        x, y, z = center

        artist = ax.bar3d(
            x - width / 2,
            y - depth / 2,
            z - height / 2,
            width,
            depth,
            height,
            color=colour,
            shade=True,
            alpha=1.0
        )

        artists.append(artist)

    # Wrist mounting block
    add_box(
        wrist_center,
        WRIST_BLOCK_SIZE,
        WRIST_BLOCK_SIZE,
        WRIST_BLOCK_SIZE,
        "dimgray"
    )

    # Gripper palm
    add_box(
        palm_center,
        PALM_WIDTH,
        PALM_DEPTH,
        PALM_HEIGHT,
        "slategray"
    )

    # Parallel gripping fingers
    add_box(
        left_center,
        FINGER_WIDTH,
        FINGER_DEPTH,
        FINGER_LENGTH,
        "black"
    )

    add_box(
        right_center,
        FINGER_WIDTH,
        FINGER_DEPTH,
        FINGER_LENGTH,
        "black"
    )

    return artists


import argparse
import math
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass
import json
import sys
from pathlib import Path


import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider, TextBox
from robot_geometry import DEFAULT_JAW_TIP_OFFSET

try:
    from RoboDriver import RoboArmJoints
except Exception:
    RoboArmJoints = None


@dataclass
class Joint:
    name: str
    joint_type: str
    parent: str
    child: str
    xyz: np.ndarray
    rpy: np.ndarray
    axis: np.ndarray
    lower: float | None
    upper: float | None


DEFAULT_ZERO_POSE = {
    "gripper": 0.0,
    "wrist_roll": 0.0,
    "wrist_flex": 1.22,
    "elbow_flex": 0.92,
    "shoulder_lift": -1.2265625,
    "shoulder_pan": 0.0,
}

IK_JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SIM_JOINT_OFFSETS = {
    "gripper":- math.pi / 2,
}
SIM_JOINT_DIRECTIONS = {}


def parse_xyz(text: str | None) -> np.ndarray:
    if not text:
        return np.zeros(3, dtype=float)
    return np.array([float(v) for v in text.split()], dtype=float)


def rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=float)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=float)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=float)
    return rz @ ry @ rx


def make_transform(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rpy_to_matrix(rpy)
    transform[:3, 3] = xyz
    return transform


def rotation_about_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.array(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm == 0:
        return np.eye(4, dtype=float)

    axis = axis / norm
    x, y, z = axis
    c = math.cos(angle)
    s = math.sin(angle)
    one_c = 1 - c

    rot = np.array(
        [
            [c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s],
            [y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s],
            [z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c],
        ],
        dtype=float,
    )

    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rot
    return transform


def parse_urdf_like(path: str) -> tuple[list[str], list[Joint]]:
    tree = ET.parse(path)
    root = tree.getroot()

    links = [link.attrib["name"] for link in root.findall("link")]
    joints: list[Joint] = []

    for joint in root.findall("joint"):
        origin = joint.find("origin")
        axis = joint.find("axis")
        limit = joint.find("limit")
        parent = joint.find("parent")
        child = joint.find("child")

        joints.append(
            Joint(
                name=joint.attrib["name"],
                joint_type=joint.attrib.get("type", "fixed"),
                parent=parent.attrib["link"],
                child=child.attrib["link"],
                xyz=parse_xyz(origin.attrib.get("xyz") if origin is not None else None),
                rpy=parse_xyz(origin.attrib.get("rpy") if origin is not None else None),
                axis=parse_xyz(axis.attrib.get("xyz") if axis is not None else None),
                lower=float(limit.attrib["lower"]) if limit is not None and "lower" in limit.attrib else None,
                upper=float(limit.attrib["upper"]) if limit is not None and "upper" in limit.attrib else None,
            )
        )

    return links, joints


def build_tree(joints: list[Joint]) -> tuple[dict[str, list[Joint]], set[str], set[str], dict[str, Joint]]:
    children: dict[str, list[Joint]] = {}
    parent_links = set()
    child_links = set()
    joint_by_name: dict[str, Joint] = {}

    for joint in joints:
        children.setdefault(joint.parent, []).append(joint)
        parent_links.add(joint.parent)
        child_links.add(joint.child)
        joint_by_name[joint.name] = joint

    return children, parent_links, child_links, joint_by_name


def compute_fk(
    root_link: str,
    children_map: dict[str, list[Joint]],
    joint_values: dict[str, float],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    link_frames: dict[str, np.ndarray] = {root_link: np.eye(4, dtype=float)}
    joint_frames: dict[str, np.ndarray] = {}

    def visit(link_name: str) -> None:
        parent_frame = link_frames[link_name]
        for joint in children_map.get(link_name, []):
            origin_tf = make_transform(joint.xyz, joint.rpy)
            motion_tf = np.eye(4, dtype=float)

            if joint.joint_type in {"revolute", "continuous"}:
                sim_angle = (
                    joint_values.get(joint.name, 0.0) * SIM_JOINT_DIRECTIONS.get(joint.name, 1.0)
                    + SIM_JOINT_OFFSETS.get(joint.name, 0.0)
                )
                motion_tf = rotation_about_axis(joint.axis, sim_angle)

            joint_frame = parent_frame @ origin_tf
            child_frame = joint_frame @ motion_tf
            joint_frames[joint.name] = joint_frame
            link_frames[joint.child] = child_frame
            visit(joint.child)

    visit(root_link)
    return link_frames, joint_frames


def point_in_link_frame(link_frame: np.ndarray, local_point: np.ndarray) -> np.ndarray:
    homogeneous = np.ones(4, dtype=float)
    homogeneous[:3] = local_point
    return (link_frame @ homogeneous)[:3]


def axis_limits_from_points(points: np.ndarray) -> tuple[np.ndarray, float]:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = (mins + maxs) / 2.0
    radius = max((maxs - mins).max() / 2.0, 0.05)
    return center, radius


def default_joint_value(joint: Joint) -> float:
    if joint.name == "wrist_roll":
        return 0.0
    if joint.name in DEFAULT_ZERO_POSE:
        return DEFAULT_ZERO_POSE[joint.name]
    if joint.joint_type == "fixed":
        return 0.0
    if joint.lower is not None and joint.upper is not None:
        return max(min(0.0, joint.upper), joint.lower)
    return 0.0


def slider_range(joint: Joint) -> tuple[float, float]:
    if joint.joint_type == "continuous":
        return -math.pi, math.pi
    if joint.lower is not None and joint.upper is not None:
        return joint.lower, joint.upper
    return -math.pi, math.pi


def get_tip_position(
    root_link: str,
    children_map: dict[str, list[Joint]],
    joint_values: dict[str, float],
    tip_link: str,
    tip_offset: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    link_frames, joint_frames = compute_fk(root_link, children_map, joint_values)
    tip_position = point_in_link_frame(link_frames[tip_link], tip_offset)
    return tip_position, link_frames, joint_frames


def geometric_jacobian(
    root_link: str,
    children_map: dict[str, list[Joint]],
    joint_by_name: dict[str, Joint],
    joint_names: list[str],
    joint_values: dict[str, float],
    tip_link: str,
    tip_offset: np.ndarray,
) -> np.ndarray:
    tip_position, _, joint_frames = get_tip_position(root_link, children_map, joint_values, tip_link, tip_offset)
    jacobian = np.zeros((3, len(joint_names)), dtype=float)

    for index, joint_name in enumerate(joint_names):
        joint = joint_by_name[joint_name]
        joint_origin = joint_frames[joint_name][:3, 3]
        axis_local = joint.axis
        axis_norm = np.linalg.norm(axis_local)
        if axis_norm == 0:
            continue
        axis_world = joint_frames[joint_name][:3, :3] @ (axis_local / axis_norm)
        jacobian[:, index] = np.cross(axis_world, tip_position - joint_origin)

    return jacobian


def point_geometric_jacobian(
    joint_names: list[str],
    joint_by_name: dict[str, Joint],
    joint_frames: dict[str, np.ndarray],
    point_world: np.ndarray,
) -> np.ndarray:
    jacobian = np.zeros((3, len(joint_names)), dtype=float)

    for index, joint_name in enumerate(joint_names):
        joint = joint_by_name[joint_name]
        axis_local = joint.axis
        axis_norm = np.linalg.norm(axis_local)
        if axis_norm == 0:
            continue

        joint_origin = joint_frames[joint_name][:3, 3]
        axis_world = joint_frames[joint_name][:3, :3] @ (axis_local / axis_norm)
        jacobian[:, index] = np.cross(axis_world, point_world - joint_origin)

    return jacobian


def link_parallel_ground_error(
    start_position: np.ndarray,
    end_position: np.ndarray,
) -> np.ndarray:
    link_vector = end_position - start_position
    return np.array([link_vector[2]], dtype=float)


def link_parallel_ground_jacobian(
    joint_names: list[str],
    joint_by_name: dict[str, Joint],
    joint_frames: dict[str, np.ndarray],
    start_position: np.ndarray,
    end_position: np.ndarray,
) -> np.ndarray:
    end_jacobian = point_geometric_jacobian(joint_names, joint_by_name, joint_frames, end_position)
    start_jacobian = point_geometric_jacobian(joint_names, joint_by_name, joint_frames, start_position)
    link_vector_jacobian = end_jacobian - start_jacobian
    return link_vector_jacobian[2:3, :]


def clip_to_limits(joint_values: dict[str, float], joint_by_name: dict[str, Joint]) -> dict[str, float]:
    clipped = dict(joint_values)
    for name, value in clipped.items():
        joint = joint_by_name[name]
        if joint.lower is not None:
            value = max(value, joint.lower)
        if joint.upper is not None:
            value = min(value, joint.upper)
        clipped[name] = value
    return clipped


def solve_position_ik(
    root_link: str,
    children_map: dict[str, list[Joint]],
    joint_by_name: dict[str, Joint],
    target: np.ndarray,
    tip_link: str,
    tip_offset: np.ndarray,
    solve_joint_names: list[str],
    initial_joint_values: dict[str, float] | None = None,
    max_iterations: int = 120,
    tolerance: float = 1e-4,
    damping: float = 1e-4,
    max_step: float = 0.35,
) -> tuple[dict[str, float], float]:
    joint_values = {
        name: (
            initial_joint_values[name]
            if initial_joint_values is not None and name in initial_joint_values
            else DEFAULT_ZERO_POSE.get(name, 0.0)
        )
        for name in solve_joint_names
    }
    joint_values = clip_to_limits(joint_values, joint_by_name)
    best_values = dict(joint_values)
    best_error = float("inf")

    for _ in range(max_iterations):
        current_position, link_frames, joint_frames = get_tip_position(
            root_link, children_map, joint_values, tip_link, tip_offset
        )
        error = target - current_position
        error_norm = float(np.linalg.norm(error))

        if error_norm < best_error:
            best_error = error_norm
            best_values = dict(joint_values)

        if error_norm < tolerance:
            return joint_values, error_norm

        jacobian = geometric_jacobian(
            root_link, children_map, joint_by_name, solve_joint_names, joint_values, tip_link, tip_offset
        )
        normal_matrix = jacobian.T @ jacobian + damping * np.eye(len(solve_joint_names), dtype=float)
        step = np.linalg.solve(normal_matrix, jacobian.T @ error)

        step_norm = float(np.linalg.norm(step))
        if step_norm > max_step:
            step = step * (max_step / step_norm)

        candidate = dict(joint_values)
        for name, delta in zip(solve_joint_names, step):
            candidate[name] += float(delta)
        joint_values = clip_to_limits(candidate, joint_by_name)

    return best_values, best_error


def draw_robot(
    ax: plt.Axes,
    joints: list[Joint],
    link_frames: dict[str, np.ndarray],
    joint_frames: dict[str, np.ndarray],
    show_axes: bool,
    annotate: bool,
    center: np.ndarray,
    radius: float,
    tip_position: np.ndarray,
    target_position: np.ndarray | None,
    camera_position: np.ndarray | None = None,
    camera_mount_position: np.ndarray | None = None,
    camera_forward_direction: np.ndarray | None = None,
) -> None:
    ax.cla()

    for joint in joints:
        parent_pos = link_frames[joint.parent][:3, 3]
        joint_pos = joint_frames[joint.name][:3, 3]
        child_pos = link_frames[joint.child][:3, 3]

        ax.plot(
            [parent_pos[0], joint_pos[0]],
            [parent_pos[1], joint_pos[1]],
            [parent_pos[2], joint_pos[2]],
            color="tab:blue",
            linewidth=2,
        )
        ax.plot(
            [joint_pos[0], child_pos[0]],
            [joint_pos[1], child_pos[1]],
            [joint_pos[2], child_pos[2]],
            color="tab:orange",
            linewidth=2,
        )
        ax.scatter(joint_pos[0], joint_pos[1], joint_pos[2], color="tab:red", s=40)

        if show_axes and np.linalg.norm(joint.axis) > 0:
            axis_world = joint_frames[joint.name][:3, :3] @ (joint.axis / np.linalg.norm(joint.axis))
            ax.quiver(
                joint_pos[0],
                joint_pos[1],
                joint_pos[2],
                axis_world[0],
                axis_world[1],
                axis_world[2],
                length=max(radius * 0.18, 0.03),
                color="tab:green",
                normalize=True,
            )

        if annotate:
            ax.text(joint_pos[0], joint_pos[1], joint_pos[2], joint.name, fontsize=8)

    if annotate:
        for link_name, frame in link_frames.items():
            pos = frame[:3, 3]
            ax.text(pos[0], pos[1], pos[2], f" {link_name}", fontsize=8, color="black")

    ax.scatter(tip_position[0], tip_position[1], tip_position[2], color="purple", s=70, label="jaw tip")
    if target_position is not None:
        ax.scatter(
            target_position[0],
            target_position[1],
            target_position[2],
            color="magenta",
            s=70,
            marker="x",
            label="target",
        )
        ax.plot(
            [tip_position[0], target_position[0]],
            [tip_position[1], target_position[1]],
            [tip_position[2], target_position[2]],
            color="magenta",
            linestyle="--",
            linewidth=1.2,
        )
    if camera_position is not None:
        ax.scatter(
            camera_position[0],
            camera_position[1],
            camera_position[2],
            color="cyan",
            s=70,
            label="camera",
        )
        ax.text(
            camera_position[0],
            camera_position[1],
            camera_position[2],
            " camera",
            fontsize=8,
            color="cyan",
        )
        if camera_mount_position is not None:
            ax.plot(
                [camera_mount_position[0], camera_position[0]],
                [camera_mount_position[1], camera_position[1]],
                [camera_mount_position[2], camera_position[2]],
                color="cyan",
                linestyle="--",
                linewidth=1.5,
            )
            ax.scatter(
                camera_mount_position[0],
                camera_mount_position[1],
                camera_mount_position[2],
                color="deepskyblue",
                s=30,
                label="camera mount",
            )
        if camera_forward_direction is not None and np.linalg.norm(camera_forward_direction) > 0:
            arrow_length = max(radius * 0.22, 0.04)
            direction = camera_forward_direction / np.linalg.norm(camera_forward_direction)
            arrow_tip = camera_position + direction * arrow_length
            ax.quiver(
                camera_position[0],
                camera_position[1],
                camera_position[2],
                direction[0],
                direction[1],
                direction[2],
                length=arrow_length,
                color="cyan",
                normalize=True,
            )
            ax.text(
                arrow_tip[0],
                arrow_tip[1],
                arrow_tip[2],
                " view dir",
                fontsize=8,
                color="cyan",
            )

    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_title("SO101 Mechanical Skeleton + IK")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.grid(True)
    ax.legend(loc="upper left")


def build_hardware_command(joint_values: dict[str, float]) -> list[list[object]]:
    order = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    return [[name, float(joint_values[name])] for name in order if name in joint_values]


def resolve_handeye_path() -> Path | None:
    for candidate in (Path("handeye_calibration.json"), Path("calibrateUtils") / "handeye_calibration.json"):
        resolved = candidate.resolve()
        if resolved.exists():
            return resolved
    return None


def load_handeye_camera_mount() -> tuple[str, np.ndarray] | None:
    handeye_path = resolve_handeye_path()
    if handeye_path is None:
        return None
    payload = json.loads(handeye_path.read_text(encoding="utf-8"))
    return payload["mounted_link"], np.array(payload["link_T_camera"], dtype=float)


def visualize(path: str, show_axes: bool, annotate: bool) -> None:
    _, joints = parse_urdf_like(path)
    children_map, parent_links, child_links, joint_by_name = build_tree(joints)

    roots = sorted(parent_links - child_links)
    root_link = "world" if "world" in parent_links else roots[0]

    movable_joints = [joint for joint in joints if joint.joint_type in {"revolute", "continuous"}]
    joint_values = {joint.name: default_joint_value(joint) for joint in movable_joints}
    target_position: np.ndarray | None = None
    handeye_mount = load_handeye_camera_mount()

    tip_position, link_frames, joint_frames = get_tip_position(
        root_link, children_map, joint_values, "jaw_link", DEFAULT_JAW_TIP_OFFSET
    )
    camera_position = None
    camera_mount_position = None
    camera_forward_direction = None
    if handeye_mount is not None:
        mounted_link, link_T_camera = handeye_mount
        if mounted_link in link_frames:
            base_T_camera = link_frames[mounted_link] @ link_T_camera
            camera_position = base_T_camera[:3, 3]
            camera_mount_position = link_frames[mounted_link][:3, 3]
            camera_forward_direction = base_T_camera[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=float)
    all_points = np.array([frame[:3, 3] for frame in link_frames.values()] + [tip_position], dtype=float)
    if camera_position is not None:
        all_points = np.vstack([all_points, camera_position])
    center, radius = axis_limits_from_points(all_points)
    radius = max(radius, 0.18)

    slider_count = len(movable_joints)
    slider_panel_height = max(0.24, 0.10 + slider_count * 0.055)
    fig = plt.figure(figsize=(14, 9 + slider_count * 0.35))
    ax = fig.add_axes([0.06, slider_panel_height + 0.07, 0.62, 0.86 - slider_panel_height], projection="3d")

    status_ax = fig.add_axes([0.72, 0.78, 0.24, 0.12])
    status_ax.axis("off")
    status_text = status_ax.text(0.0, 1.0, "", va="top", fontsize=10)
    hardware_state = {
        "arm": None,
        "connecting": False,
        "connected": False,
        "last_error": "",
    }

    draw_robot(
        ax,
        joints,
        link_frames,
        joint_frames,
        show_axes,
        annotate,
        center,
        radius,
        tip_position,
        target_position,
        camera_position,
        camera_mount_position,
        camera_forward_direction,
    )

    sliders: list[Slider] = []
    slider_by_name: dict[str, Slider] = {}
    for index, joint in enumerate(movable_joints):
        slider_bottom = slider_panel_height - 0.04 - index * 0.05
        slider_ax = fig.add_axes([0.06, slider_bottom, 0.62, 0.025])
        lower, upper = slider_range(joint)
        slider = Slider(
            ax=slider_ax,
            label=f"{joint.name} (rad)",
            valmin=lower,
            valmax=upper,
            valinit=joint_values[joint.name],
        )
        sliders.append(slider)
        slider_by_name[joint.name] = slider

    x_box = TextBox(fig.add_axes([0.74, 0.63, 0.18, 0.05]), "target x", initial="0.18")
    y_box = TextBox(fig.add_axes([0.74, 0.56, 0.18, 0.05]), "target y", initial="0.00")
    z_box = TextBox(fig.add_axes([0.74, 0.49, 0.18, 0.05]), "target z", initial="0.12")

    solve_button = Button(fig.add_axes([0.74, 0.40, 0.18, 0.06]), "Solve IK")
    reset_button = Button(fig.add_axes([0.74, 0.32, 0.18, 0.06]), "Reset Pose")
    connect_button = Button(fig.add_axes([0.74, 0.24, 0.18, 0.06]), "Connect Arm")
    send_button = Button(fig.add_axes([0.74, 0.16, 0.18, 0.06]), "Send Pose")

    help_ax = fig.add_axes([0.72, 0.01, 0.25, 0.12])
    help_ax.axis("off")
    help_ax.text(
        0.0,
        1.0,
        "Assumptions:\n"
        "- world_to_base is the origin\n"
        f"- jaw tip local xyz = [{DEFAULT_JAW_TIP_OFFSET[0]:.3f}, {DEFAULT_JAW_TIP_OFFSET[1]:.3f}, {DEFAULT_JAW_TIP_OFFSET[2]:.3f}] m\n"
        "- Send Pose uses robo_arm_class.py\n\n"
        "Colors:\n"
        "Blue: parent to joint offset\n"
        "Orange: joint to child frame\n"
        "Red: joint position\n"
        "Green: joint axis\n"
        "Purple: jaw tip\n"
        "Magenta X: target point\n"
        "Cyan: camera + forward axis",
        va="top",
        fontsize=9,
    )

    updating_from_solver = {"value": False}

    def refresh_plot() -> None:
        tip_pos, new_link_frames, new_joint_frames = get_tip_position(
            root_link, children_map, joint_values, "jaw_link", DEFAULT_JAW_TIP_OFFSET
        )
        camera_pos = None
        camera_mount_pos = None
        camera_forward_dir = None
        if handeye_mount is not None:
            mounted_link, link_T_camera = handeye_mount
            if mounted_link in new_link_frames:
                base_T_camera = new_link_frames[mounted_link] @ link_T_camera
                camera_pos = base_T_camera[:3, 3]
                camera_mount_pos = new_link_frames[mounted_link][:3, 3]
                camera_forward_dir = base_T_camera[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=float)
        draw_robot(
            ax,
            joints,
            new_link_frames,
            new_joint_frames,
            show_axes,
            annotate,
            center,
            radius,
            tip_pos,
            target_position,
            camera_pos,
            camera_mount_pos,
            camera_forward_dir,
        )

        lines = [
            f"jaw tip: [{tip_pos[0]:.3f}, {tip_pos[1]:.3f}, {tip_pos[2]:.3f}] m",
            f"tip off: [{DEFAULT_JAW_TIP_OFFSET[0]:.3f}, {DEFAULT_JAW_TIP_OFFSET[1]:.3f}, {DEFAULT_JAW_TIP_OFFSET[2]:.3f}] m",
        ]
        if target_position is not None:
            err = np.linalg.norm(target_position - tip_pos)
            lines.append(f"target:  [{target_position[0]:.3f}, {target_position[1]:.3f}, {target_position[2]:.3f}] m")
            lines.append(f"error:   {err:.4f} m")
        if hardware_state["connecting"]:
            lines.append("arm: connecting...")
        elif hardware_state["connected"]:
            lines.append("arm: connected")
        elif RoboArmJoints is None:
            lines.append("arm: driver import failed")
        else:
            lines.append("arm: not connected")
        if hardware_state["last_error"]:
            lines.append(f"hw msg: {hardware_state['last_error']}")
        status_text.set_text("\n".join(lines))
        fig.canvas.draw_idle()

    def connect_hardware_async() -> None:
        if RoboArmJoints is None:
            hardware_state["last_error"] = "cannot import robo_arm_class.py"
            refresh_plot()
            return
        if hardware_state["connecting"] or hardware_state["connected"]:
            refresh_plot()
            return

        hardware_state["connecting"] = True
        hardware_state["last_error"] = ""
        refresh_plot()

        def worker() -> None:
            try:
                hardware_state["arm"] = RoboArmJoints()
                hardware_state["connected"] = True
                hardware_state["last_error"] = "connected"
            except Exception as exc:
                hardware_state["arm"] = None
                hardware_state["connected"] = False
                hardware_state["last_error"] = f"{type(exc).__name__}: {exc}"
            finally:
                hardware_state["connecting"] = False
                fig.canvas.draw_idle()

        threading.Thread(target=worker, daemon=True).start()

    def send_pose_async() -> None:
        if not hardware_state["connected"] or hardware_state["arm"] is None:
            hardware_state["last_error"] = "arm is not connected"
            refresh_plot()
            return

        command = build_hardware_command(joint_values)
        hardware_state["last_error"] = "sending pose..."
        refresh_plot()

        def worker() -> None:
            try:
                hardware_state["arm"].joints_move_radian(command, speed=500, acc=1000)
                hardware_state["last_error"] = "pose sent"
            except Exception as exc:
                hardware_state["last_error"] = f"{type(exc).__name__}: {exc}"
            finally:
                fig.canvas.draw_idle()

        threading.Thread(target=worker, daemon=True).start()

    def on_slider_change(_: float) -> None:
        if updating_from_solver["value"]:
            return
        for joint in movable_joints:
            joint_values[joint.name] = slider_by_name[joint.name].val
        refresh_plot()

    for slider in sliders:
        slider.on_changed(on_slider_change)

    def on_reset(_: object) -> None:
        updating_from_solver["value"] = True
        for joint in movable_joints:
            target_value = 0.0 if joint.name == "wrist_roll" else DEFAULT_ZERO_POSE.get(joint.name, 0.0)
            joint_values[joint.name] = target_value
            slider_by_name[joint.name].set_val(target_value)
        updating_from_solver["value"] = False
        refresh_plot()

    def on_solve(_: object) -> None:
        nonlocal target_position
        try:
            target_position = np.array(
                [float(x_box.text), float(y_box.text), float(z_box.text)],
                dtype=float,
            )
        except ValueError:
            status_text.set_text("Target input must be valid floats.")
            fig.canvas.draw_idle()
            return

        solved_subset, error = solve_position_ik(
            root_link=root_link,
            children_map=children_map,
            joint_by_name=joint_by_name,
            target=target_position,
            tip_link="jaw_link",
            tip_offset=DEFAULT_JAW_TIP_OFFSET,
            solve_joint_names=IK_JOINT_NAMES,
            initial_joint_values=joint_values,
        )

        updating_from_solver["value"] = True
        for joint_name, value in solved_subset.items():
            joint_values[joint_name] = value
            slider_by_name[joint_name].set_val(value)
        if "wrist_roll" in joint_values:
            joint_values["wrist_roll"] = 0.0
            slider_by_name["wrist_roll"].set_val(0.0)
        updating_from_solver["value"] = False

        refresh_plot()
        current_tip, _, _ = get_tip_position(
            root_link, children_map, joint_values, "jaw_link", DEFAULT_JAW_TIP_OFFSET
        )
        status_text.set_text(
            f"jaw tip: [{current_tip[0]:.3f}, {current_tip[1]:.3f}, {current_tip[2]:.3f}] m\n"
            f"target:  [{target_position[0]:.3f}, {target_position[1]:.3f}, {target_position[2]:.3f}] m\n"
            f"error:   {error:.4f} m"
        )
        fig.canvas.draw_idle()

    def on_connect(_: object) -> None:
        connect_hardware_async()

    def on_send(_: object) -> None:
        send_pose_async()

    solve_button.on_clicked(on_solve)
    reset_button.on_clicked(on_reset)
    connect_button.on_clicked(on_connect)
    send_button.on_clicked(on_send)

    refresh_plot()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive visualization and IK for the SO101 arm.")
    parser.add_argument(
        "--file",
        default="so101_follower.urdf.xacro",
        help="Path to the URDF/Xacro file.",
    )
    parser.add_argument(
        "--hide-axes",
        action="store_true",
        help="Hide joint axis arrows.",
    )
    parser.add_argument(
        "--no-annotate",
        action="store_true",
        help="Hide link and joint labels.",
    )
    args = parser.parse_args()

    visualize(args.file, show_axes=not args.hide_axes, annotate=not args.no_annotate)


if __name__ == "__main__":
    main()

"""Adapter for the course-provided SO101 URDF/FK/IK runtime.

This module bridges two coordinate/control worlds:

- The taskbook runtime works with SO101 joint radians and URDF link frames.
- Our LeKiwi hardware path sends Feetech raw servo positions.

The calibrated Home raw pose is treated as the physical zero reference for the
taskbook model.  This is still a calibration assumption, but it is much closer
to the course pipeline than the old hand-written two-link IK.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np

from hardware import SO101Arm


TASKBOOK_TO_RAW_JOINT = {
    "shoulder_pan": "base",
    "shoulder_lift": "shoulder_lift",
    "elbow_flex": "elbow_flex",
    "wrist_flex": "wrist_flex",
    "wrist_roll": "wrist_roll",
}


class TaskbookSO101Adapter:
    """Use the taskbook SO101 model while executing with our raw servos."""

    def __init__(self, cfg: Dict[str, Any], runtime_dir: str | Path | None = None):
        self.cfg = cfg
        self.raw_arm = SO101Arm(cfg)
        self.runtime_dir = Path(runtime_dir) if runtime_dir else Path(__file__).resolve().parent / "taskbook_runtime"
        if not self.runtime_dir.exists():
            raise FileNotFoundError(f"任务书 SO101 runtime 不存在：{self.runtime_dir}")
        if str(self.runtime_dir) not in sys.path:
            sys.path.insert(0, str(self.runtime_dir))

        self.viz = importlib.import_module("visualize_so101")
        self.urdf_path = self.runtime_dir / "so101_follower.urdf.xacro"
        _, self.joints = self.viz.parse_urdf_like(str(self.urdf_path))
        self.children_map, parent_links, child_links, self.joint_by_name = self.viz.build_tree(self.joints)
        roots = sorted(parent_links - child_links)
        self.root_link = "world" if "world" in parent_links else roots[0]
        self.default_joint_values = {
            joint.name: float(self.viz.default_joint_value(joint))
            for joint in self.joints
            if joint.joint_type in {"revolute", "continuous"}
        }
        self.home_taskbook = self.raw_positions_to_taskbook_rad(cfg["home_positions"])

    def raw_positions_to_taskbook_rad(self, positions: Dict[str, int]) -> Dict[str, float]:
        """Convert Feetech raw positions into taskbook-model joint radians."""

        values = dict(self.default_joint_values)
        for taskbook_joint, raw_joint in TASKBOOK_TO_RAW_JOINT.items():
            if raw_joint not in positions:
                continue
            # Home raw should map to the taskbook default pose.  Raw deltas then
            # become small calibrated offsets around that pose.
            values[taskbook_joint] = float(self.default_joint_values.get(taskbook_joint, 0.0)) + self.raw_arm.raw_to_rad(
                raw_joint, int(positions[raw_joint])
            )
        if "gripper" in values:
            values["gripper"] = float(self.default_joint_values.get("gripper", 0.0))
        return values

    def taskbook_rad_to_raw_positions(self, joint_values: Dict[str, float]) -> Dict[str, int]:
        """Convert taskbook IK radians back to Feetech raw servo positions."""

        result = dict(self.cfg["home_positions"])
        for taskbook_joint, raw_joint in TASKBOOK_TO_RAW_JOINT.items():
            if taskbook_joint not in joint_values:
                continue
            delta = float(joint_values[taskbook_joint]) - float(self.default_joint_values.get(taskbook_joint, 0.0))
            result[raw_joint] = self.raw_arm.rad_to_raw(raw_joint, delta)
        return result

    def link_frames_from_raw(self, positions: Dict[str, int]) -> Dict[str, np.ndarray]:
        joint_values = self.raw_positions_to_taskbook_rad(positions)
        link_frames, _ = self.viz.compute_fk(self.root_link, self.children_map, joint_values)
        return link_frames

    def base_T_reference_link(self, positions: Dict[str, int], reference_link: str) -> np.ndarray:
        link_frames = self.link_frames_from_raw(positions)
        candidates = [reference_link, "wrist_link", "gripper_link", "jaw_link"]
        for name in candidates:
            if name in link_frames:
                return link_frames[name]
        raise RuntimeError(f"任务书 SO101 模型中找不到 reference link：{reference_link}，可用 link={list(link_frames)}")

    def solve_raw_positions(
        self,
        target_base_xyz: Iterable[float],
        initial_raw_positions: Dict[str, int] | None = None,
    ) -> Tuple[Dict[str, int], float]:
        initial = self.raw_positions_to_taskbook_rad(initial_raw_positions or self.cfg["home_positions"])
        solved_subset, error = self.viz.solve_position_ik(
            root_link=self.root_link,
            children_map=self.children_map,
            joint_by_name=self.joint_by_name,
            target=np.asarray(list(target_base_xyz), dtype=float),
            tip_link="jaw_link",
            tip_offset=self.viz.DEFAULT_JAW_TIP_OFFSET,
            solve_joint_names=list(self.viz.IK_JOINT_NAMES),
            initial_joint_values=initial,
        )
        solved = dict(initial)
        solved.update({name: float(value) for name, value in solved_subset.items()})
        return self.taskbook_rad_to_raw_positions(solved), float(error)

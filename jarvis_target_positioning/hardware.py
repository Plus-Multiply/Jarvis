"""
JARVIS 目标定位任务的硬件与几何工具。

这个文件刻意不依赖主项目的 Agent，方便在标定阶段单独运行。
核心职责：
1. 打开摄像头并保存/返回图像帧；
2. 通过飞特串口协议控制 SO101 舵机；
3. 提供最小可调的 SO101 正/逆运动学；
4. 提供像素射线、齐次矩阵等几何工具。
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import cv2
import numpy as np
import yaml


BBox = Tuple[int, int, int, int]


def load_config(path: str = "config.yaml") -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_json(path: str | Path, data: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rotation_matrix_to_rotvec(rotation: np.ndarray) -> np.ndarray:
    rotvec, _ = cv2.Rodrigues(rotation.astype(np.float64))
    return rotvec.reshape(3)


def rotvec_to_rotation_matrix(rotvec: Iterable[float]) -> np.ndarray:
    rotation, _ = cv2.Rodrigues(np.asarray(list(rotvec), dtype=np.float64).reshape(3, 1))
    return rotation


def make_transform(rotation: np.ndarray, translation: Iterable[float]) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = np.asarray(list(translation), dtype=np.float64).reshape(3)
    return transform


def invert_transform(transform: np.ndarray) -> np.ndarray:
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = transform[:3, :3].T
    inv[:3, 3] = -inv[:3, :3] @ transform[:3, 3]
    return inv


def apply_transform(transform: np.ndarray, point_xyz: Iterable[float]) -> np.ndarray:
    point_h = np.ones(4, dtype=np.float64)
    point_h[:3] = np.asarray(list(point_xyz), dtype=np.float64).reshape(3)
    return (transform @ point_h)[:3]


class Camera:
    """摄像头封装，支持 Linux /dev/videoX 和 Windows 摄像头 index。"""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.capture = None

    def __enter__(self) -> "Camera":
        device = self.cfg.get("device", 0)
        self.capture = self._open_capture(device)
        if not self.capture.isOpened():
            raise RuntimeError(f"无法打开摄像头：{device}")

        fourcc = str(self.cfg.get("fourcc", "MJPG")).upper()
        if len(fourcc) == 4:
            self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.cfg.get("width", 640)))
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.cfg.get("height", 480)))
        self.capture.set(cv2.CAP_PROP_FPS, float(self.cfg.get("fps", 30)))
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return self

    def _open_capture(self, device: Any) -> Any:
        """稳健打开摄像头。

        OpenCV 在部分树莓派环境里对 ``cv2.VideoCapture('/dev/video0', CAP_V4L2)``
        会报 “backend ... can't be used to capture by name”。因此这里按优先级尝试：
        1. /dev/videoX -> 数字 index + CAP_V4L2；
        2. 原始设备名不指定 backend；
        3. 数字 index 不指定 backend。
        """

        candidates: list[tuple[Any, int | None]] = []
        if isinstance(device, str):
            dev = device.strip()
            match = re.fullmatch(r"/dev/video(\d+)", dev)
            if match:
                candidates.append((int(match.group(1)), getattr(cv2, "CAP_V4L2", 0)))
                candidates.append((int(match.group(1)), None))
            elif dev.isdigit():
                candidates.append((int(dev), getattr(cv2, "CAP_V4L2", 0)))
                candidates.append((int(dev), None))
            candidates.append((dev, None))
        else:
            candidates.append((device, getattr(cv2, "CAP_V4L2", 0)))
            candidates.append((device, None))

        last_capture = None
        for source, backend in candidates:
            capture = cv2.VideoCapture(source) if backend is None else cv2.VideoCapture(source, backend)
            if capture.isOpened():
                return capture
            capture.release()
            last_capture = capture
        return last_capture or cv2.VideoCapture(device)

    def __exit__(self, *_args: Any) -> None:
        if self.capture is not None:
            self.capture.release()

    def read(self, warmup: int = 8) -> np.ndarray:
        if self.capture is None:
            raise RuntimeError("Camera 尚未打开。")
        best = None
        best_brightness = -1.0
        for _ in range(max(1, warmup)):
            ok, frame = self.capture.read()
            if not ok or frame is None:
                continue
            frame = self._rotate(frame)
            brightness = float(frame.mean())
            if brightness > best_brightness:
                best = frame
                best_brightness = brightness
        if best is None:
            raise RuntimeError("摄像头读取失败。")
        return best

    def _rotate(self, frame: np.ndarray) -> np.ndarray:
        rotate_deg = int(self.cfg.get("rotate_deg", 0))
        if rotate_deg == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        if rotate_deg in {-90, 270}:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if abs(rotate_deg) == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        return frame


class SerialServoBus:
    INST_WRITE = 3

    def __init__(self, port: str, baudrate: int, timeout_sec: float):
        import serial

        self.ser = serial.Serial(port, baudrate, timeout=timeout_sec)
        self.port = port

    @staticmethod
    def checksum(packet_bytes: list[int]) -> int:
        return ~sum(packet_bytes) & 0xFF

    def send_write(self, servo_id: int, address: int, data_bytes: list[int]) -> bool:
        params = [address] + data_bytes
        length = 2 + len(params)
        payload = [servo_id, length, self.INST_WRITE] + params
        packet = [0xFF, 0xFF] + payload + [self.checksum(payload)]
        self.ser.write(bytes(packet))
        time.sleep(0.02)
        self.ser.read(64)
        return True

    def close(self) -> None:
        if self.ser and self.ser.is_open:
            self.ser.close()


class SO101Arm:
    """SO101 舵机控制和简化运动学。

    注意：raw_to_angle 的标定必须结合实体继续校准；否则 IK 只能作为初始值。
    """

    def __init__(self, cfg: Dict[str, Any], bus: Optional[SerialServoBus] = None):
        self.cfg = cfg
        self.ids = cfg["servo_ids"]
        self.home = cfg["home_positions"]
        self.kin_cfg = cfg["kinematics"]
        self.bus = bus

    def move_positions(self, positions: Dict[str, int], speed: int = 320, acc: int = 16, delay: float = 0.12) -> None:
        if self.bus is None:
            print("[DRY-RUN] move_positions:", positions)
            return
        for joint_name, position in positions.items():
            self.move_one(joint_name, int(position), speed=speed, acc=acc)
            time.sleep(delay)

    def move_one(self, joint_name: str, position: int, speed: int = 320, acc: int = 16) -> None:
        if self.bus is None:
            print(f"[DRY-RUN] {joint_name} -> {position}")
            return
        servo_id = int(self.ids[joint_name])
        pos_lo = position & 0xFF
        pos_hi = (position >> 8) & 0xFF
        spd_lo = speed & 0xFF
        spd_hi = (speed >> 8) & 0xFF
        self.bus.send_write(servo_id, 33, [0])
        self.bus.send_write(servo_id, 40, [1])
        self.bus.send_write(servo_id, 41, [acc, pos_lo, pos_hi, 0, 0, spd_lo, spd_hi])

    def raw_to_rad(self, joint: str, raw: int) -> float:
        joint_cfg = self.kin_cfg["joints"][joint]
        return float(joint_cfg["sign"]) * (raw - int(joint_cfg["zero_raw"])) * float(joint_cfg["rad_per_raw"])

    def rad_to_raw(self, joint: str, rad: float) -> int:
        joint_cfg = self.kin_cfg["joints"][joint]
        raw = int(joint_cfg["zero_raw"] + rad / (float(joint_cfg["sign"]) * float(joint_cfg["rad_per_raw"])))
        return max(0, min(4095, raw))

    def forward_kinematics(self, positions: Dict[str, int]) -> np.ndarray:
        q0 = self.raw_to_rad("base", positions["base"])
        q1 = self.raw_to_rad("shoulder_lift", positions["shoulder_lift"])
        q2 = self.raw_to_rad("elbow_flex", positions["elbow_flex"])
        q3 = self.raw_to_rad("wrist_flex", positions["wrist_flex"])
        q4 = self.raw_to_rad("wrist_roll", positions["wrist_roll"])
        base_h = float(self.kin_cfg["base_height_m"])
        shoulder_x = float(self.kin_cfg["shoulder_offset_x_m"])
        l1 = float(self.kin_cfg["upper_arm_m"])
        l2 = float(self.kin_cfg["forearm_m"])
        lw = float(self.kin_cfg["wrist_m"])

        planar_x = shoulder_x + l1 * math.cos(q1) + l2 * math.cos(q1 + q2) + lw * math.cos(q1 + q2 + q3)
        z = base_h + l1 * math.sin(q1) + l2 * math.sin(q1 + q2) + lw * math.sin(q1 + q2 + q3)
        x = planar_x * math.cos(q0)
        y = planar_x * math.sin(q0)
        yaw = q0
        pitch = q1 + q2 + q3
        # 末端 roll 对手眼标定很重要；如果忽略它，很多样本会被 OpenCV 认为“旋转信息不足”。
        rotation = rotz(yaw) @ roty(-pitch) @ rotx(q4)
        return make_transform(rotation, [x, y, z])

    def inverse_kinematics_to_point(self, target_xyz: Iterable[float]) -> Dict[str, int]:
        x, y, z = [float(v) for v in target_xyz]
        base_angle = math.atan2(y, x)
        r = math.sqrt(x * x + y * y) - float(self.kin_cfg["shoulder_offset_x_m"])
        z_rel = z - float(self.kin_cfg["base_height_m"])
        l1 = float(self.kin_cfg["upper_arm_m"])
        l2 = float(self.kin_cfg["forearm_m"])
        dist = max(1e-6, min(math.sqrt(r * r + z_rel * z_rel), l1 + l2 - 1e-4))
        cos_elbow = (dist * dist - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
        cos_elbow = max(-1.0, min(1.0, cos_elbow))
        elbow = math.acos(cos_elbow)
        shoulder = math.atan2(z_rel, r) - math.atan2(l2 * math.sin(elbow), l1 + l2 * math.cos(elbow))
        wrist = -(shoulder + elbow)
        result = dict(self.home)
        result["base"] = self.rad_to_raw("base", base_angle)
        result["shoulder_lift"] = self.rad_to_raw("shoulder_lift", shoulder)
        result["elbow_flex"] = self.rad_to_raw("elbow_flex", elbow)
        result["wrist_flex"] = self.rad_to_raw("wrist_flex", wrist)
        return result


class OmniBase:
    """LeKiwi 三轮底盘的最小串口控制器。"""

    def __init__(self, cfg: Dict[str, Any], bus: SerialServoBus):
        self.cfg = cfg
        self.bus = bus
        self.ids = cfg["wheel_ids"]

    @staticmethod
    def _encode_speed(speed: int) -> tuple[int, int]:
        speed = int(max(-3400, min(3400, speed)))
        raw = ((-speed) | 0x8000) if speed < 0 else speed
        return raw & 0xFF, (raw >> 8) & 0xFF

    def set_wheel_mode(self) -> None:
        for servo_id in self.ids.values():
            self.bus.send_write(int(servo_id), 33, [1])

    def set_joint_mode(self) -> None:
        for servo_id in self.ids.values():
            self.bus.send_write(int(servo_id), 33, [0])

    def spin_wheel(self, wheel: str, speed: int, acc: int = 30) -> None:
        servo_id = int(self.ids[wheel])
        spd_lo, spd_hi = self._encode_speed(speed)
        self.bus.send_write(servo_id, 41, [int(acc), 0, 0, 0, 0, spd_lo, spd_hi])

    def stop(self, acc: int = 20) -> None:
        for wheel in ("left", "back", "right"):
            self.spin_wheel(wheel, 0, acc=acc)

    def drive_motion(self, motion: str, speed: int, duration_sec: float, acc: Optional[int] = None) -> None:
        motions = self.cfg.get("motions", {})
        if motion not in motions:
            raise ValueError(f"未知底盘动作 {motion}，可选：{list(motions)}")
        acc_value = int(acc if acc is not None else self.cfg.get("acc", 30))
        ratios = motions[motion]
        self.set_wheel_mode()
        for wheel in ("left", "back", "right"):
            self.spin_wheel(wheel, int(float(ratios.get(wheel, 0)) * speed), acc=acc_value)
        time.sleep(max(0.0, float(duration_sec)))
        self.stop(acc=20)
        time.sleep(0.12)


def roty(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rotx(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rotz(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def detect_red_bbox(
    frame: np.ndarray,
    min_area: float = 1800,
    min_width: int = 35,
    min_height: int = 35,
    ignore_border_px: int = 20,
) -> Optional[BBox]:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, (0, 70, 50), (10, 255, 255))
    mask2 = cv2.inRange(hsv, (170, 70, 50), (180, 255, 255))
    mask = cv2.bitwise_or(mask1, mask2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    height, width = frame.shape[:2]
    candidates = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        x, y, w, h = cv2.boundingRect(contour)
        if area < min_area:
            continue
        if w < min_width or h < min_height:
            continue
        if (
            x < ignore_border_px
            or y < ignore_border_px
            or x + w > width - ignore_border_px
            or y + h > height - ignore_border_px
        ):
            continue
        # 面积优先，略微偏好靠近画面中心的候选，避免角落小噪声。
        cx = x + w / 2.0
        cy = y + h / 2.0
        center_distance = math.hypot((cx - width / 2.0) / width, (cy - height / 2.0) / height)
        score = area - center_distance * 150.0
        candidates.append((score, area, x, y, w, h))
    if not candidates:
        return None
    _score, _area, x, y, w, h = max(candidates, key=lambda item: item[0])
    return int(x), int(y), int(x + w), int(y + h)


def pixel_to_camera_ray(pixel_uv: Tuple[float, float], camera_matrix: np.ndarray) -> np.ndarray:
    u, v = pixel_uv
    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]
    ray = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
    return ray / np.linalg.norm(ray)


def intersect_ray_with_base_z(camera_T_base: np.ndarray, ray_camera: np.ndarray, z_base: float) -> Optional[np.ndarray]:
    # camera_T_base 命名为 base_T_camera 更直观：输入是 base 坐标下的相机位姿。
    origin = camera_T_base[:3, 3]
    direction = camera_T_base[:3, :3] @ ray_camera
    if abs(direction[2]) < 1e-6:
        return None
    scale = (z_base - origin[2]) / direction[2]
    if scale <= 0:
        return None
    return origin + scale * direction


@dataclass
class CalibrationBundle:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    link_T_camera: np.ndarray
    reference_link: str = "wrist_roll_link"

    @property
    def gripper_T_camera(self) -> np.ndarray:
        """兼容旧脚本；教程语义上应优先使用 link_T_camera。"""

        return self.link_T_camera


def load_calibration_bundle(cfg: Dict[str, Any]) -> CalibrationBundle:
    intr = load_json(cfg["paths"]["intrinsics_file"])
    handeye = load_json(cfg["paths"]["handeye_file"])
    transform = handeye.get("link_T_camera") or handeye.get("gripper_T_camera")
    if transform is None:
        raise RuntimeError("handeye_calibration.json 缺少 link_T_camera / gripper_T_camera。")
    return CalibrationBundle(
        camera_matrix=np.asarray(intr["camera_matrix"], dtype=np.float64),
        dist_coeffs=np.asarray(intr["dist_coeffs"], dtype=np.float64),
        link_T_camera=np.asarray(transform, dtype=np.float64),
        reference_link=str(handeye.get("reference_link", cfg.get("handeye", {}).get("reference_link", "wrist_roll_link"))),
    )


def ray_in_base(base_T_camera: np.ndarray, ray_camera: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """把相机坐标系下的像素射线变换到机械臂 base 坐标系。"""

    origin = base_T_camera[:3, 3].astype(np.float64)
    direction = base_T_camera[:3, :3] @ ray_camera.astype(np.float64)
    direction = direction / max(1e-9, float(np.linalg.norm(direction)))
    return origin, direction


def triangulate_rays(rays: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, float, list[float]]:
    """多条 3D 射线的最小二乘交点。

    对每条射线 o + t d，点 p 到射线的正交距离由 (I - d d^T)(p - o) 给出。
    汇总所有射线后求解线性最小二乘，得到最接近所有视线的目标点。
    """

    if len(rays) < 2:
        raise ValueError("至少需要两条射线才能进行三角化。")
    lhs = np.zeros((3, 3), dtype=np.float64)
    rhs = np.zeros(3, dtype=np.float64)
    identity = np.eye(3, dtype=np.float64)
    for origin, direction in rays:
        direction = direction / max(1e-9, float(np.linalg.norm(direction)))
        projection = identity - np.outer(direction, direction)
        lhs += projection
        rhs += projection @ origin
    point = np.linalg.solve(lhs + np.eye(3) * 1e-9, rhs)
    distances = []
    for origin, direction in rays:
        delta = point - origin
        closest = origin + direction * float(np.dot(delta, direction))
        distances.append(float(np.linalg.norm(point - closest)))
    return point, float(np.mean(distances)), distances

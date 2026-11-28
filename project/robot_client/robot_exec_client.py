"""PC 主脑调用树莓派硬件执行器的 HTTP 客户端。

这个模块只做一件事：把高层 Agent 的动作/拍照请求转成 HTTP JSON。
模型推理、意图解析、视觉理解仍然留在 PC 主脑侧。
"""

from __future__ import annotations

import base64
import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
from urllib import error, request


LOGGER = logging.getLogger(__name__)


class RobotExecError(RuntimeError):
    """远程机器人执行器调用失败。"""


@dataclass
class RobotExecClient:
    """轻量 HTTP 客户端。"""

    base_url: str
    timeout_sec: float = 12.0

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")

    def request_json(
        self,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        method: str = "POST",
        timeout_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """发送 JSON 请求并返回 JSON 响应。"""

        url = self.base_url + path
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        req = request.Request(url, data=data, headers=headers, method=method)
        timeout = float(timeout_sec if timeout_sec is not None else self.timeout_sec)
        try:
            with request.urlopen(req, timeout=timeout) as resp:
                result = json.loads(resp.read().decode("utf-8"))
        except (error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RobotExecError(f"调用树莓派执行器失败：{url} {exc}") from exc

        if not result.get("ok", False):
            raise RobotExecError(f"树莓派执行器返回失败：{url} {result}")
        return result

    def status(self) -> Dict[str, Any]:
        return self.request_json("/status", payload=None, method="GET")

    def snapshot(self, camera: str = "front") -> Dict[str, Any]:
        """获取一张远程摄像头 JPEG。"""

        return self.request_json("/snapshot", {"camera": camera})

    def snapshot_frame(self, camera: str = "front"):
        """获取远程摄像头帧并解码为 OpenCV BGR 图像。"""

        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise RobotExecError("PC 主脑需要安装 opencv-python 和 numpy 才能解码远程图像。") from exc

        result = self.snapshot(camera)
        image_b64 = result.get("image_b64", "")
        if not image_b64:
            raise RobotExecError(f"远程快照缺少 image_b64：{result}")

        image_bytes = base64.b64decode(image_b64)
        array = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if frame is None:
            raise RobotExecError("远程 JPEG 解码失败。")
        return frame

    def base_velocity(self, linear_x: float, angular_z: float) -> Dict[str, Any]:
        return self.request_json("/base_velocity", {"linear_x": linear_x, "angular_z": angular_z})

    def base_motion(self, motion: str, speed: int, duration_sec: float) -> Dict[str, Any]:
        return self.request_json(
            "/base_motion",
            {"motion": motion, "speed": int(speed), "duration_sec": float(duration_sec)},
        )

    def stop(self) -> Dict[str, Any]:
        return self.request_json("/stop", {})

    def arm_home(self) -> Dict[str, Any]:
        return self.request_json("/arm_home", {}, timeout_sec=max(self.timeout_sec, 90.0))

    def arm_probe(self, offsets: Dict[str, int], label: str = "probe") -> Dict[str, Any]:
        """让执行器按舵机 raw offset 做一次小幅主动视觉采样动作。"""

        return self.request_json("/arm_probe", {"offsets": offsets, "label": label}, timeout_sec=max(self.timeout_sec, 90.0))

    def touch_bbox(self, bbox: Tuple[int, int, int, int], image_size: Tuple[int, int], grasp: bool = False) -> Dict[str, Any]:
        return self.request_json(
            "/touch_bbox",
            {"bbox": list(bbox), "image_size": list(image_size), "grasp": bool(grasp)},
            timeout_sec=max(self.timeout_sec, 180.0),
        )

    def wrist_servo(self, bbox: Tuple[int, int, int, int], image_size: Tuple[int, int]) -> Dict[str, Any]:
        return self.request_json("/wrist_servo", {"bbox": list(bbox), "image_size": list(image_size)}, timeout_sec=max(self.timeout_sec, 90.0))

    def fixed_trajectory(self, trajectory_path: str) -> Dict[str, Any]:
        """让树莓派执行器回放固定工位示教轨迹。"""

        return self.request_json(
            "/fixed_trajectory",
            {"trajectory_path": trajectory_path},
            timeout_sec=max(self.timeout_sec, 240.0),
        )

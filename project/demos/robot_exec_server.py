"""树莓派硬件执行器服务。

该服务运行在树莓派上，把 JARVIS 拆成：

- PC 主脑：ASR / LLM / VLM / YOLO / Orchestrator。
- 树莓派执行器：相机快照、底盘、机械臂、夹爪。

运行：
    conda activate lerobot
    cd ~/project
    python demos/robot_exec_server.py --host 0.0.0.0 --port 8788
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from control_agent.control_agent import ControlAgent  # noqa: E402
from vision_agent.vision_agent import VisionAgent  # noqa: E402


LOGGER = logging.getLogger("robot_exec_server")


def load_config() -> Dict[str, Any]:
    config_path = PROJECT_ROOT / "configs" / "config.yaml"
    text = config_path.read_text(encoding="utf-8")
    if yaml is None:
        raise RuntimeError("缺少 PyYAML，请先安装 pyyaml。")
    config = yaml.safe_load(text)
    # 执行器必须直接控制本机硬件，不能再走远程客户端。
    config["system"]["hardware_mode"] = True
    config.setdefault("robot_exec", {})["enabled"] = False
    return config


def setup_logging(config: Dict[str, Any]) -> None:
    level_name = config.get("system", {}).get("log_level", "INFO")
    logging.basicConfig(
        level=getattr(logging, str(level_name).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


class RobotExecRuntime:
    """持有硬件 Agent。

    摄像头和控制分开加锁：Dashboard 刷图不能把底盘 stop/base_velocity 卡死。
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.camera_lock = threading.Lock()
        self.control_lock = threading.Lock()
        self.vision = VisionAgent(config)
        self.control = ControlAgent(config)

    def status(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "message": "robot_exec_server alive",
            "detail": {
                "hardware_mode": self.config.get("system", {}).get("hardware_mode"),
                "cameras": list(getattr(self.vision, "captures", {}).keys()),
            },
        }

    def snapshot(self, camera: str) -> Dict[str, Any]:
        if cv2 is None:
            raise RuntimeError("树莓派执行器缺少 OpenCV，无法编码快照。")
        with self.camera_lock:
            frame = self.vision.get_frame(camera)
        if frame is None:
            raise RuntimeError(f"摄像头无图像：{camera}")

        quality = int(self.config.get("robot_exec", {}).get("snapshot_jpeg_quality", 75))
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise RuntimeError("快照 JPEG 编码失败。")
        height, width = frame.shape[:2]
        return {
            "ok": True,
            "camera": camera,
            "width": width,
            "height": height,
            "image_b64": base64.b64encode(encoded.tobytes()).decode("ascii"),
        }

    def base_velocity(self, linear_x: float, angular_z: float) -> Dict[str, Any]:
        with self.control_lock:
            self.control._send_base_velocity(float(linear_x), float(angular_z))
        return {
            "ok": True,
            "message": "底盘速度已执行。",
            "detail": {"linear_x": float(linear_x), "angular_z": float(angular_z)},
        }

    def base_motion(self, motion: str, speed: int, duration_sec: float) -> Dict[str, Any]:
        with self.control_lock:
            status = self.control.drive_base_motion(motion=motion, speed=int(speed), duration_sec=float(duration_sec))
        return {"ok": status.success, "message": status.message, "detail": status.detail}

    def stop(self) -> Dict[str, Any]:
        with self.control_lock:
            status = self.control.stop_base()
        return {"ok": status.success, "message": status.message, "detail": status.detail}

    def arm_home(self) -> Dict[str, Any]:
        with self.control_lock:
            status = self.control.move_arm_home()
        return {"ok": status.success, "message": status.message, "detail": status.detail}

    def arm_probe(self, offsets: Any, label: str) -> Dict[str, Any]:
        if not isinstance(offsets, dict):
            raise ValueError(f"offsets 必须是 dict：{offsets}")
        cleaned_offsets = {str(key): int(value) for key, value in offsets.items()}
        with self.control_lock:
            status = self.control.active_probe_arm(offsets=cleaned_offsets, label=str(label))
        return {"ok": status.success, "message": status.message, "detail": status.detail}

    def touch_bbox(self, bbox: Any, image_size: Any, grasp: bool) -> Dict[str, Any]:
        bbox_tuple = tuple(int(v) for v in bbox)
        image_size_tuple = tuple(int(v) for v in image_size)
        if len(bbox_tuple) != 4 or len(image_size_tuple) != 2:
            raise ValueError(f"bbox/image_size 格式错误：bbox={bbox} image_size={image_size}")
        with self.control_lock:
            status = self.control.touch_target_bbox(bbox=bbox_tuple, image_size=image_size_tuple, grasp=bool(grasp))
        return {"ok": status.success, "message": status.message, "detail": status.detail}

    def wrist_servo(self, bbox: Any, image_size: Any) -> Dict[str, Any]:
        bbox_tuple = tuple(int(v) for v in bbox)
        image_size_tuple = tuple(int(v) for v in image_size)

        class Observation:
            visible = True

        observation = Observation()
        observation.bbox = bbox_tuple
        observation.image_size = image_size_tuple
        with self.control_lock:
            status = self.control.wrist_visual_servo_step(observation)
        return {"ok": status.success, "message": status.message, "detail": status.detail}

    def fixed_trajectory(self, trajectory_path: str) -> Dict[str, Any]:
        with self.control_lock:
            status = self.control.replay_fixed_trajectory(trajectory_path=trajectory_path)
        return {"ok": status.success, "message": status.message, "detail": status.detail}

    def release(self) -> None:
        self.control.release()
        self.vision.release()


class RobotExecHandler(BaseHTTPRequestHandler):
    runtime: RobotExecRuntime

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw else {}

    def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        runtime = self.runtime
        if path == "/status":
            return runtime.status()
        if path == "/snapshot":
            return runtime.snapshot(str(payload.get("camera", "front")))
        if path == "/base_velocity":
            return runtime.base_velocity(float(payload.get("linear_x", 0.0)), float(payload.get("angular_z", 0.0)))
        if path == "/base_motion":
            return runtime.base_motion(
                motion=str(payload.get("motion", "")),
                speed=int(payload.get("speed", 150)),
                duration_sec=float(payload.get("duration_sec", 0.4)),
            )
        if path == "/stop":
            return runtime.stop()
        if path == "/arm_home":
            return runtime.arm_home()
        if path == "/arm_probe":
            return runtime.arm_probe(payload.get("offsets", {}), str(payload.get("label", "probe")))
        if path == "/touch_bbox":
            return runtime.touch_bbox(payload.get("bbox", []), payload.get("image_size", []), bool(payload.get("grasp", False)))
        if path == "/wrist_servo":
            return runtime.wrist_servo(payload.get("bbox", []), payload.get("image_size", []))
        if path == "/fixed_trajectory":
            return runtime.fixed_trajectory(str(payload.get("trajectory_path", "")))
        return {"ok": False, "message": f"unknown path: {path}", "detail": {}}

    def do_GET(self) -> None:  # noqa: N802
        try:
            result = self._handle(self.path.split("?", 1)[0], {})
            self._send_json(result, 200 if result.get("ok") else 404)
        except Exception as exc:
            LOGGER.exception("GET 请求失败：%s", self.path)
            self._send_json({"ok": False, "message": str(exc), "detail": {}}, 500)

    def do_POST(self) -> None:  # noqa: N802
        try:
            payload = self._read_json()
            result = self._handle(self.path.split("?", 1)[0], payload)
            self._send_json(result, 200 if result.get("ok") else 400)
        except Exception as exc:
            LOGGER.exception("POST 请求失败：%s", self.path)
            self._send_json({"ok": False, "message": str(exc), "detail": {}}, 500)

    def log_message(self, fmt: str, *args: Any) -> None:
        LOGGER.info("%s - %s", self.address_string(), fmt % args)


def main() -> None:
    parser = argparse.ArgumentParser(description="JARVIS Raspberry Pi hardware executor")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8788)
    args = parser.parse_args()

    config = load_config()
    setup_logging(config)
    runtime = RobotExecRuntime(config)
    RobotExecHandler.runtime = runtime
    server = ThreadingHTTPServer((args.host, args.port), RobotExecHandler)
    LOGGER.info("JARVIS 树莓派执行器已启动：http://%s:%s", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("收到中断，关闭执行器。")
    finally:
        runtime.release()
        server.server_close()


if __name__ == "__main__":
    main()

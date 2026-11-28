"""
任务：视觉感知、理解与多关节控制。

运行示例：
    python pipeline.py --config config.yaml --dry-run
    python pipeline.py --config config.yaml --yes

完整流程：
1. 前视摄像头拍摄人手臂动作；
2. 调用 VLM API 解析图片；
3. VLM 只允许从安全预设动作中选择一个 label；
4. 程序根据 label 控制 SO101 机械臂模仿动作。
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
from pathlib import Path
from typing import Any, Dict
from urllib import request

import cv2
import yaml


def load_config(path: str = "config.yaml") -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


class Camera:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.capture = None

    def __enter__(self) -> "Camera":
        device = self.cfg.get("device", 0)
        source: Any = int(device) if isinstance(device, str) and device.isdigit() else device
        backend = getattr(cv2, "CAP_V4L2", 0) if isinstance(source, str) else 0
        self.capture = cv2.VideoCapture(source, backend)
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

    def __exit__(self, *_args: Any) -> None:
        if self.capture is not None:
            self.capture.release()

    def read(self, warmup: int = 8):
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

    def _rotate(self, frame):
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


class ArmController:
    def __init__(self, arm_cfg: Dict[str, Any], bus: SerialServoBus | None):
        self.cfg = arm_cfg
        self.ids = arm_cfg["servo_ids"]
        self.bus = bus

    def move_pose(self, pose: Dict[str, int]) -> None:
        speed = int(self.cfg.get("speed", 340))
        acc = int(self.cfg.get("acceleration", 16))
        delay = float(self.cfg.get("step_delay_sec", 0.12))
        if self.bus is None:
            print("[DRY-RUN] move_pose:", pose)
            return
        for joint, position in pose.items():
            self.move_one(joint, int(position), speed, acc)
            time.sleep(delay)

    def move_one(self, joint: str, position: int, speed: int, acc: int) -> None:
        servo_id = int(self.ids[joint])
        pos_lo = position & 0xFF
        pos_hi = (position >> 8) & 0xFF
        spd_lo = speed & 0xFF
        spd_hi = (speed >> 8) & 0xFF
        self.bus.send_write(servo_id, 33, [0])
        self.bus.send_write(servo_id, 40, [1])
        self.bus.send_write(servo_id, 41, [acc, pos_lo, pos_hi, 0, 0, spd_lo, spd_hi])


def capture_image(cfg: Dict[str, Any]) -> Path:
    image_path = Path(cfg["paths"]["latest_image"])
    ensure_dir(image_path.parent)
    with Camera(cfg["camera"]) as camera:
        frame = camera.read()
    cv2.imwrite(str(image_path), frame)
    print("已拍照：", image_path)
    return image_path


def image_to_data_url(image_path: Path, max_width: int, quality: int) -> str:
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise RuntimeError(f"无法读取图片：{image_path}")
    h, w = frame.shape[:2]
    if w > max_width:
        frame = cv2.resize(frame, (max_width, int(h * max_width / w)))
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("图片编码失败。")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("utf-8")


def build_prompt(cfg: Dict[str, Any]) -> str:
    presets = cfg["arm"]["presets"]
    preset_text = "\n".join(f"- {name}: {item['description']}" for name, item in presets.items())
    return (
        "你是 JARVIS 机器人的视觉动作理解模块。请观察图片中人的手臂动作，"
        "从给定安全动作集合中选择最接近的一个。\n"
        "安全动作集合：\n"
        f"{preset_text}\n\n"
        "只输出 JSON，不要输出解释。JSON 格式：\n"
        '{"action": "动作名", "description": "中文简述", "confidence": 0.0到1.0}\n'
        "如果图片中看不清手臂，action 选择 neutral。"
    )


def call_vlm(cfg: Dict[str, Any], image_path: Path) -> Dict[str, Any]:
    vlm_cfg = cfg["vlm"]
    api_key = os.getenv(vlm_cfg.get("api_key_env", "ARK_API_KEY"), "")
    if not api_key:
        raise RuntimeError(f"未设置环境变量 {vlm_cfg.get('api_key_env', 'ARK_API_KEY')}")
    data_url = image_to_data_url(
        image_path,
        max_width=int(vlm_cfg.get("image_max_width", 384)),
        quality=int(vlm_cfg.get("jpeg_quality", 65)),
    )
    prompt = build_prompt(cfg)
    payload = {
        "model": vlm_cfg["model"],
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": data_url},
                ],
            }
        ],
        "temperature": 0.1,
        "max_output_tokens": int(vlm_cfg.get("max_output_tokens", 220)),
        "thinking": {"type": "disabled"},
    }
    url = vlm_cfg["base_url"].rstrip("/") + "/responses"
    req = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=float(vlm_cfg.get("timeout_sec", 30))) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = extract_response_text(data)
    print("VLM 输出：", text)
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        result = {"action": "neutral", "description": text, "confidence": 0.0}
    if result.get("action") not in cfg["arm"]["presets"]:
        result["action"] = "neutral"
    result_path = Path(cfg["paths"]["latest_result"])
    ensure_dir(result_path.parent)
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def extract_response_text(data: Dict[str, Any]) -> str:
    if isinstance(data.get("output_text"), str):
        return data["output_text"]
    for item in data.get("output", []):
        for content in item.get("content", []):
            if isinstance(content.get("text"), str):
                return content["text"]
    return ""


def execute_action(cfg: Dict[str, Any], action: str, dry_run: bool, yes: bool) -> None:
    preset = cfg["arm"]["presets"][action]
    poses = preset["poses"]
    print(f"准备执行动作：{action} - {preset['description']}")
    for idx, pose in enumerate(poses):
        print(f"  pose {idx}: {pose}")
    if not yes and not dry_run:
        input("确认机械臂周围安全后按 Enter 执行；取消请 Ctrl+C...")

    bus = None if dry_run else SerialServoBus(
        cfg["serial"]["port"],
        int(cfg["serial"]["baudrate"]),
        float(cfg["serial"]["timeout_sec"]),
    )
    try:
        arm = ArmController(cfg["arm"], bus)
        arm.move_pose(cfg["arm"]["home"])
        for pose in poses:
            arm.move_pose(pose)
            time.sleep(0.3)
        arm.move_pose(cfg["arm"]["home"])
    finally:
        if bus is not None:
            bus.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    image_path = capture_image(cfg)
    result = call_vlm(cfg, image_path)
    print("解析结果：", result)
    execute_action(cfg, str(result["action"]), dry_run=args.dry_run, yes=args.yes)


if __name__ == "__main__":
    main()

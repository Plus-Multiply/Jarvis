"""
JARVIS 实体双摄像头测试脚本。

用途：
1. 强制启用 hardware_mode，按 configs/config.yaml 打开 front/wrist 两个摄像头。
2. 保存校正后的截图，验证前视摄像头和腕部摄像头是否接入正确。

运行示例：
    python demos/test_hardware_cameras.py
"""

from __future__ import annotations

import copy
import logging
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import cv2
except ImportError as exc:
    raise RuntimeError("缺少 OpenCV，请先安装 opencv-python-headless 或 opencv-python。") from exc

from vision_agent.vision_agent import VisionAgent  # noqa: E402


def load_config() -> dict:
    config_path = PROJECT_ROOT / "configs" / "config.yaml"
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def setup_logging(config: dict) -> None:
    level_name = config.get("system", {}).get("log_level", "INFO")
    logging.basicConfig(
        level=getattr(logging, level_name.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def main() -> None:
    config = load_config()
    setup_logging(config)

    hardware_config = copy.deepcopy(config)
    hardware_config.setdefault("system", {})["hardware_mode"] = True

    output_dir = PROJECT_ROOT / "camera_test"
    output_dir.mkdir(exist_ok=True)

    vision = VisionAgent(hardware_config)
    try:
        camera_cfgs = hardware_config["vision"].get("cameras", {})
        for camera_name, camera_cfg in camera_cfgs.items():
            frame = vision.get_frame(camera_name)
            if frame is None:
                print(f"{camera_name}: 读取失败 device={camera_cfg.get('device')}")
                continue
            output_path = output_dir / f"{camera_name}.jpg"
            cv2.imwrite(str(output_path), frame)
            height, width = frame.shape[:2]
            print(f"{camera_name}: device={camera_cfg.get('device')} rotate={camera_cfg.get('rotate_deg')} -> {output_path}")
            print(f"{camera_name}: resolution={width}x{height}")
    finally:
        vision.release()


if __name__ == "__main__":
    main()

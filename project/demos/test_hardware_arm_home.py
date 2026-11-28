"""
JARVIS 实体机械臂 Home 姿态测试脚本。

用途：
1. 不启动语音、视觉和调度器，只测试 ControlAgent 是否能移动机械臂到 Home。
2. Home 原始舵机 position 从 configs/config.yaml 的 control.arm.serial.home_positions 读取。
3. 强制启用 hardware_mode，避免为了单次测试反复修改配置。

运行示例：
    python demos/test_hardware_arm_home.py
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

from control_agent.control_agent import ControlAgent  # noqa: E402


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

    arm_cfg = hardware_config["control"]["arm"]["serial"]
    print("========== JARVIS Hardware Arm Home Test ==========")
    print(f"port: {arm_cfg['port']}")
    print(f"servo ids: {arm_cfg['servo_ids']}")
    print(f"home positions: {arm_cfg['home_positions']}")
    print("请确认机械臂周围空旷，手边能立刻断开驱动板电源。")
    print("注意：机械臂移动完成后会保持力矩，断电前请用手扶住机械臂。")
    input("确认安全后按 Enter 开始...")

    control = ControlAgent(hardware_config)
    try:
        status = control.move_arm_home()
        print(status.message)
        print(status.detail)
    finally:
        control.release()


if __name__ == "__main__":
    main()

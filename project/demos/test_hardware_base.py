"""
JARVIS 实体底盘控制测试脚本。

用途：
1. 不启动语音、视觉和调度器，只测试 ControlAgent 是否能控制真实底盘。
2. 读取 configs/config.yaml 中的串口、轮子 ID、运动映射和停止策略。
3. 强制启用 hardware_mode，避免为了单次测试反复修改配置文件。

运行示例：
    python demos/test_hardware_base.py --motion forward --speed 150 --duration 0.6
    python demos/test_hardware_base.py --motion rotate_ccw --speed 120 --duration 0.5
    python demos/test_hardware_base.py --stop
"""

from __future__ import annotations

import argparse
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
    parser = argparse.ArgumentParser(description="JARVIS hardware base motion test")
    parser.add_argument(
        "--motion",
        default="forward",
        choices=["forward", "backward", "left", "right", "rotate_ccw", "rotate_cw"],
        help="要执行的底盘动作。",
    )
    parser.add_argument("--speed", type=int, default=150, help="原始轮速幅值，建议先从 120-150 开始。")
    parser.add_argument("--duration", type=float, default=0.6, help="动作持续时间，单位秒。")
    parser.add_argument("--stop", action="store_true", help="只发送安全停止，不执行运动。")
    args = parser.parse_args()

    config = load_config()
    setup_logging(config)

    hardware_config = copy.deepcopy(config)
    hardware_config.setdefault("system", {})["hardware_mode"] = True

    serial_cfg = hardware_config["control"]["serial_base"]
    print("========== JARVIS Hardware Base Test ==========")
    print(f"port: {serial_cfg['port']}")
    print(f"wheel ids: {serial_cfg['wheel_ids']}")
    print(f"motion: {args.motion}")
    print(f"speed: {args.speed}")
    print(f"duration: {args.duration}")
    print("请确认机器人在空旷地面，手边能立刻断开驱动板电源。")
    input("确认安全后按 Enter 开始...")

    control = ControlAgent(hardware_config)
    try:
        if args.stop:
            status = control.stop_base()
        else:
            status = control.drive_base_motion(args.motion, speed=args.speed, duration_sec=args.duration)
        print(status.message)
        print(status.detail)
    finally:
        control.release()


if __name__ == "__main__":
    main()

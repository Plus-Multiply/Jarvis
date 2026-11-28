"""回放固定工位盒子夹取轨迹。

运行：
    conda activate lerobot
    cd ~/project
    python demos/replay_fixed_pickup.py --yes
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from control_agent.control_agent import ControlAgent  # noqa: E402


def load_config() -> Dict[str, Any]:
    with (PROJECT_ROOT / "configs" / "config.yaml").open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def setup_logging(config: Dict[str, Any]) -> None:
    level_name = config.get("system", {}).get("log_level", "INFO")
    logging.basicConfig(
        level=getattr(logging, str(level_name).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay fixed-position pickup trajectory")
    parser.add_argument("--trajectory", default=None, help="默认读取 config.demo_fixed_pickup.trajectory_path")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    config = load_config()
    setup_logging(config)
    trajectory = args.trajectory or config.get("demo_fixed_pickup", {}).get(
        "trajectory_path",
        "fixed_trajectories/fixed_box_pickup.json",
    )
    path = Path(trajectory)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    print("========== JARVIS Fixed Pickup Replay ==========")
    print(f"轨迹文件：{path}")
    if not path.exists():
        raise FileNotFoundError(f"轨迹文件不存在：{path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    print(f"name: {payload.get('name')}")
    print(f"description: {payload.get('description')}")
    print(f"frames: {len(payload.get('frames', []))}")
    for i, frame in enumerate(payload.get("frames", [])):
        print(f"  {i:02d} {frame.get('label')}: {frame.get('positions')}")

    if args.dry_run:
        print("dry-run：只打印轨迹，不执行。")
        return

    if not args.yes:
        print("请确认机器人和盒子已经放在录制时完全相同的位置。")
        print("请确认机械臂周围空旷，手边能立刻断开驱动板电源。")
        input("确认安全后按 Enter 开始回放...")

    hardware_config = copy.deepcopy(config)
    hardware_config.setdefault("system", {})["hardware_mode"] = True
    hardware_config.setdefault("robot_exec", {})["enabled"] = False
    control = ControlAgent(hardware_config)
    try:
        status = control.replay_fixed_trajectory(str(path))
        print(status.message)
        print(status.detail)
    finally:
        control.release()


if __name__ == "__main__":
    main()

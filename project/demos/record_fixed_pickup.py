"""录制固定工位盒子夹取轨迹。

用途：
    你把机器人和小盒子放在固定位置，然后用这个脚本一步步手动调机械臂。
    每到一个可靠姿态，就 save 一个关键帧。最后 write 保存为 JSON。

运行：
    conda activate lerobot
    cd ~/project
    python demos/record_fixed_pickup.py

常用命令：
    home
    move elbow_flex 2600
    nudge wrist_flex -80
    open
    close
    save pre_grasp
    list
    play
    write
    quit
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from control_agent.control_agent import ControlAgent  # noqa: E402


JOINTS = ["base", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def load_config() -> Dict[str, Any]:
    with (PROJECT_ROOT / "configs" / "config.yaml").open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def setup_logging(config: Dict[str, Any]) -> None:
    level_name = config.get("system", {}).get("log_level", "INFO")
    logging.basicConfig(
        level=getattr(logging, str(level_name).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def save_trajectory(path: Path, frames: List[Dict[str, Any]], description: str) -> None:
    payload = {
        "name": "fixed_box_pickup",
        "description": description,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "note": "固定工位示教轨迹：机器人起点和目标盒子位置必须保持一致。",
        "frames": frames,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def print_help() -> None:
    print(
        """
命令：
  home                         回 Home
  move <joint> <pos> [speed]   移动单个关节到 raw pos
  nudge <joint> <delta>        在当前位置基础上微调
  open                         打开夹爪
  close                        闭合夹爪
  save <label> [hold_sec]      保存当前关键帧
  list                         显示已保存关键帧
  play                         回放当前内存中的关键帧
  write                        保存到文件
  help                         显示帮助
  quit                         退出

关节名：
  base, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
"""
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Record fixed-position pickup trajectory")
    parser.add_argument("--output", default="fixed_trajectories/fixed_box_pickup.json")
    parser.add_argument("--description", default="固定盒子夹取演示轨迹")
    args = parser.parse_args()

    config = load_config()
    setup_logging(config)
    hardware_config = copy.deepcopy(config)
    hardware_config.setdefault("system", {})["hardware_mode"] = True
    hardware_config.setdefault("robot_exec", {})["enabled"] = False

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    print("========== JARVIS Fixed Pickup Recorder ==========")
    print(f"输出文件：{output_path}")
    print("请确认驱动板供电稳定，机械臂周围空旷，手边能立刻断电。")
    print("建议先把盒子固定在演示位置，并从 Home 开始录。")
    input("确认安全后按 Enter 连接硬件...")

    control = ControlAgent(hardware_config)
    frames: List[Dict[str, Any]] = []
    try:
        if control.serial_arm is None:
            raise RuntimeError("机械臂串口未初始化，请检查 config.yaml 的 hardware_mode/serial 配置。")

        current = dict(control.serial_arm.current_positions)
        default_speed = int(config.get("demo_fixed_pickup", {}).get("speed", 360))
        default_acc = int(config.get("demo_fixed_pickup", {}).get("acceleration", 16))
        default_delay = float(config.get("demo_fixed_pickup", {}).get("per_joint_delay_sec", 0.18))
        default_hold = float(config.get("demo_fixed_pickup", {}).get("hold_sec", 0.35))
        gripper_open = int(config["control"]["arm"]["serial"].get("grasp_open_position", 2048))
        gripper_close = int(config["control"]["arm"]["serial"].get("grasp_close_position", 2094))

        print_help()
        while True:
            raw = input("fixed-demo> ").strip()
            if not raw:
                continue
            parts = raw.split()
            cmd = parts[0].lower()

            if cmd in {"quit", "exit", "q"}:
                break
            if cmd == "help":
                print_help()
                continue
            if cmd == "home":
                control.serial_arm.move_home()
                current = dict(control.serial_arm.current_positions)
                print(f"current={current}")
                continue
            if cmd == "open":
                control.serial_arm.move_servo_position("gripper", gripper_open, speed=default_speed, acc=default_acc)
                current["gripper"] = gripper_open
                continue
            if cmd == "close":
                control.serial_arm.move_servo_position("gripper", gripper_close, speed=default_speed, acc=default_acc)
                current["gripper"] = gripper_close
                continue
            if cmd == "move" and len(parts) >= 3:
                joint = parts[1]
                if joint not in JOINTS:
                    print(f"未知关节：{joint}")
                    continue
                pos = int(parts[2])
                speed = int(parts[3]) if len(parts) >= 4 else default_speed
                control.serial_arm.move_servo_position(joint, pos, speed=speed, acc=default_acc)
                current[joint] = pos
                print(f"current={current}")
                continue
            if cmd == "nudge" and len(parts) >= 3:
                joint = parts[1]
                if joint not in JOINTS:
                    print(f"未知关节：{joint}")
                    continue
                pos = int(current.get(joint, 2048)) + int(parts[2])
                control.serial_arm.move_servo_position(joint, pos, speed=default_speed, acc=default_acc)
                current[joint] = pos
                print(f"current={current}")
                continue
            if cmd == "save" and len(parts) >= 2:
                label = parts[1]
                hold = float(parts[2]) if len(parts) >= 3 else default_hold
                frames.append(
                    {
                        "label": label,
                        "positions": dict(current),
                        "joint_order": ["shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "base", "gripper"],
                        "speed": default_speed,
                        "acceleration": default_acc,
                        "per_joint_delay_sec": default_delay,
                        "hold_sec": hold,
                    }
                )
                print(f"已保存关键帧 {len(frames)}: {label}")
                continue
            if cmd == "list":
                for i, frame in enumerate(frames):
                    print(f"{i:02d} {frame['label']}: {frame['positions']}")
                continue
            if cmd == "play":
                temp_path = PROJECT_ROOT / "fixed_trajectories" / ".recording_preview.json"
                save_trajectory(temp_path, frames, args.description)
                status = control.replay_fixed_trajectory(str(temp_path))
                print(status)
                continue
            if cmd == "write":
                save_trajectory(output_path, frames, args.description)
                print(f"已保存：{output_path}")
                continue

            print("无法识别命令，输入 help 查看用法。")
    finally:
        control.release()


if __name__ == "__main__":
    main()

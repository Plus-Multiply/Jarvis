"""参考组 LeRobot 动作接口演示。

这个脚本把 `D:\\study\\A\\参考` 中最有用的动作部分抽出来：

- 使用 `LeKiwiClientConfig / LeKiwiClient`
- 使用 `client.send_action(action_dict)`
- 动作 key 与参考组保持一致：
  `arm_shoulder_pan.pos`, `arm_shoulder_lift.pos`, ...,
  `x.vel`, `y.vel`, `theta.vel`

用途：
    如果树莓派上 LeRobot/LeKiwi host 正常运行，可以直接用这个脚本
    回放固定工位盒子夹取轨迹，而不是走我们自己的串口 raw 控制。

运行示例：
    python demos/reference_lerobot_action_demo.py --robot-ip 172.30.65.115 --trajectory fixed_trajectories/fixed_box_pickup.json --yes
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict
from urllib.parse import urlparse

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


RAW_TO_LEROBOT_KEY = {
    "base": "arm_shoulder_pan.pos",
    "shoulder_lift": "arm_shoulder_lift.pos",
    "elbow_flex": "arm_elbow_flex.pos",
    "wrist_flex": "arm_wrist_flex.pos",
    "wrist_roll": "arm_wrist_roll.pos",
    "gripper": "arm_gripper.pos",
}


def load_config() -> Dict[str, Any]:
    with (PROJECT_ROOT / "configs" / "config.yaml").open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def default_robot_ip(config: Dict[str, Any]) -> str:
    base_url = str(config.get("robot_exec", {}).get("base_url", "http://172.30.65.115:8788"))
    parsed = urlparse(base_url)
    return parsed.hostname or "172.30.65.115"


def frame_to_action(frame: Dict[str, Any]) -> Dict[str, float]:
    positions = frame.get("positions", {})
    action: Dict[str, float] = {
        "x.vel": 0.0,
        "y.vel": 0.0,
        "theta.vel": 0.0,
    }
    for raw_name, lerobot_key in RAW_TO_LEROBOT_KEY.items():
        if raw_name in positions:
            action[lerobot_key] = float(positions[raw_name])
    return action


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay fixed action with reference LeRobot API")
    parser.add_argument("--robot-ip", default=None)
    parser.add_argument("--trajectory", default=None)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--front-camera", default="/dev/video2")
    parser.add_argument("--wrist-camera", default="/dev/video0")
    parser.add_argument("--no-cameras", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    config = load_config()
    robot_ip = args.robot_ip or default_robot_ip(config)
    trajectory = args.trajectory or config.get("demo_fixed_pickup", {}).get(
        "trajectory_path",
        "fixed_trajectories/fixed_box_pickup.json",
    )
    trajectory_path = Path(str(trajectory))
    if not trajectory_path.is_absolute():
        trajectory_path = PROJECT_ROOT / trajectory_path
    if not trajectory_path.exists():
        raise FileNotFoundError(f"轨迹文件不存在：{trajectory_path}")

    payload = json.loads(trajectory_path.read_text(encoding="utf-8"))
    frames = payload.get("frames", [])
    if not frames:
        raise RuntimeError(f"轨迹文件没有 frames：{trajectory_path}")

    print("========== Reference LeRobot Action Demo ==========")
    print(f"robot_ip: {robot_ip}")
    print(f"trajectory: {trajectory_path}")
    print(f"frames: {len(frames)}")
    for i, frame in enumerate(frames):
        print(f"{i:02d} {frame.get('label')}: {frame_to_action(frame)}")

    if args.dry_run:
        print("dry-run：只打印 LeRobot action，不连接机器人。")
        return

    if not args.yes:
        print("请确认机器人和盒子位置与录制时一致，机械臂周围空旷。")
        input("确认安全后按 Enter 连接 LeKiwiClient...")

    try:
        from lerobot.robots.lekiwi import LeKiwiClientConfig, LeKiwiClient
        from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
        from lerobot.utils.robot_utils import precise_sleep
    except ImportError as exc:
        raise RuntimeError("缺少 lerobot，请先安装参考组所需 LeRobot 环境。") from exc

    cameras = {}
    if not args.no_cameras:
        cameras = {
            "front": OpenCVCameraConfig(index_or_path=args.front_camera, fps=30, width=640, height=480, fourcc="MJPG"),
            "wrist": OpenCVCameraConfig(index_or_path=args.wrist_camera, fps=30, width=640, height=480, fourcc="MJPG"),
        }

    client_config = LeKiwiClientConfig(
        remote_ip=robot_ip,
        id="jarvis_reference_action_client",
        cameras=cameras,
    )
    client = LeKiwiClient(client_config)

    print("连接 LeKiwiClient...")
    client.connect()
    print("已连接，开始回放参考动作轨迹。")

    try:
        for i, frame in enumerate(frames):
            label = str(frame.get("label", f"frame_{i:03d}"))
            action = frame_to_action(frame)
            hold_sec = float(frame.get("hold_sec", 0.35))
            repeat = max(1, int(round(hold_sec * args.fps)))
            print(f"[{i + 1}/{len(frames)}] {label}: {action}")
            for _ in range(repeat):
                client.send_action(action)
                precise_sleep(1.0 / max(args.fps, 1.0))

        stop_action = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
        client.send_action(stop_action)
        print("参考 LeRobot 动作轨迹回放完成。")
    finally:
        client.disconnect()


if __name__ == "__main__":
    main()

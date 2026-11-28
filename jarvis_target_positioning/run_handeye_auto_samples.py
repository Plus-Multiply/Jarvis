"""
自动手眼标定采样。

树莓派端运行：
    conda activate lerobot
    cd ~/jarvis_target_positioning
    python run_handeye_auto_samples.py

流程：
1. 机械臂依次移动到 config.yaml 的 handeye.poses；
2. 每个姿态稳定后，用腕部摄像头拍棋盘格；
3. 检测棋盘格角点并 solvePnP；
4. 保存 handeye_samples.json。

注意：
- 棋盘格必须固定不动；
- 每个姿态都要能看到完整棋盘格；
- 若某个姿态会撞结构或棋盘格看不到，可以在 config.yaml 删除/修改该姿态。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from hardware import Camera, SO101Arm, SerialServoBus, ensure_dir, load_config, load_json, save_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true", help="只拍照/计算，不发送舵机命令。")
    args = parser.parse_args()

    cfg = load_config(args.config)
    intr = load_json(cfg["paths"]["intrinsics_file"])
    camera_matrix = np.asarray(intr["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.asarray(intr["dist_coeffs"], dtype=np.float64)

    cols, rows = cfg["chessboard"]["inner_corners"]
    square_size = float(cfg["chessboard"]["square_size_m"])
    object_points = np.zeros((rows * cols, 3), np.float32)
    object_points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    object_points *= square_size

    out_dir = ensure_dir(Path(cfg["paths"]["output_dir"]) / "handeye_images")
    handeye_cfg = cfg.get("handeye", {})
    poses = handeye_cfg.get("poses", [])
    if len(poses) < 8:
        raise RuntimeError("handeye.poses 太少，建议至少 12 个姿态。")

    bus = None
    if not args.dry_run:
        bus = SerialServoBus(
            port=cfg["serial"]["port"],
            baudrate=int(cfg["serial"]["baudrate"]),
            timeout_sec=float(cfg["serial"]["timeout_sec"]),
        )
    arm = SO101Arm(cfg["arm"], bus=bus)
    samples = []

    print("开始自动手眼采样。请固定棋盘格，并确保每个姿态都能看到完整棋盘格。")
    print("若机械臂可能碰撞，请立刻断电。")

    try:
        with Camera(cfg["camera"]) as camera:
            for idx, pose in enumerate(poses):
                print(f"\n[{idx + 1}/{len(poses)}] 准备移动到姿态：{pose}")
                if handeye_cfg.get("require_enter_before_each_pose", True):
                    input("确认姿态安全、棋盘格固定后按 Enter 移动并采样...")

                arm.move_positions(
                    pose,
                    speed=int(handeye_cfg.get("servo_speed", 240)),
                    acc=int(handeye_cfg.get("servo_acc", 12)),
                    delay=0.12,
                )
                time.sleep(float(handeye_cfg.get("settle_sec", 0.45)))

                frame = camera.read()
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                ok, corners = cv2.findChessboardCorners(gray, (cols, rows))
                image_path = out_dir / f"auto_handeye_{idx:03d}.jpg"
                cv2.imwrite(str(image_path), frame)
                if not ok:
                    print(f"[失败] 姿态 {idx} 未检测到棋盘角点，图片：{image_path}")
                    continue

                corners = cv2.cornerSubPix(
                    gray,
                    corners,
                    winSize=(11, 11),
                    zeroZone=(-1, -1),
                    criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
                )
                pnp_ok, rvec, tvec = cv2.solvePnP(object_points, corners, camera_matrix, dist_coeffs)
                if not pnp_ok:
                    print(f"[失败] 姿态 {idx} solvePnP 失败。")
                    continue

                base_T_gripper = arm.forward_kinematics(pose)
                sample = {
                    "image": str(image_path),
                    "positions": pose,
                    "base_T_gripper": base_T_gripper.tolist(),
                    "target_rvec_camera": rvec.reshape(3).tolist(),
                    "target_tvec_camera": tvec.reshape(3).tolist(),
                    "timestamp": time.time(),
                }
                samples.append(sample)
                debug = frame.copy()
                cv2.drawChessboardCorners(debug, (cols, rows), corners, True)
                debug_path = out_dir / f"auto_handeye_{idx:03d}_corners.jpg"
                cv2.imwrite(str(debug_path), debug)
                print(f"[成功] 有效样本 {len(samples)} 张，debug：{debug_path}")

    finally:
        if bus is not None:
            bus.close()

    save_json(cfg["paths"]["handeye_samples_file"], {"samples": samples, "source": "run_handeye_auto_samples.py"})
    print("\n自动手眼采样完成：", cfg["paths"]["handeye_samples_file"])
    print("有效样本数量：", len(samples))
    if len(samples) < 12:
        print("警告：有效样本少于 12，建议修改姿态或棋盘格位置后重新采样。")
    else:
        print("下一步运行：python solve_handeye.py")


if __name__ == "__main__":
    main()

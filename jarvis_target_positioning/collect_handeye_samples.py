"""
任务二：手眼标定采样。

运行示例：
    python collect_handeye_samples.py --config config.yaml

说明：
- 每个样本会保存一张腕部相机图片；
- 同时保存当前机械臂舵机 raw 位置及简化 FK 得到的 base_T_gripper；
- 若你暂时没有读舵机当前位置的接口，可以用 --positions 手动传入六个 raw 值。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from hardware import Camera, SO101Arm, ensure_dir, load_config, load_json, save_json


def parse_positions(text: str, home: dict) -> dict:
    if not text:
        return dict(home)
    values = [int(v.strip()) for v in text.split(",")]
    if len(values) != 6:
        raise ValueError("--positions 需要 6 个逗号分隔 raw 值：base,shoulder,elbow,wrist,wrist_roll,gripper")
    names = ["base", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    return dict(zip(names, values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--num-samples", type=int, default=14)
    parser.add_argument("--positions", default="", help="手动传入当前舵机 raw 值，六个逗号分隔。")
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
    arm = SO101Arm(cfg["arm"])
    samples = []

    print("开始手眼标定采样。棋盘格必须固定不动，每次让机械臂/腕部相机换一个明显不同姿态。")
    with Camera(cfg["camera"]) as camera:
        for idx in range(args.num_samples):
            input(f"\n[{idx + 1}/{args.num_samples}] 调整机械臂姿态，确认棋盘格可见后按 Enter 拍照...")
            positions = parse_positions(args.positions, cfg["arm"]["home_positions"])
            frame = camera.read()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            ok, corners = cv2.findChessboardCorners(gray, (cols, rows))
            image_path = out_dir / f"handeye_{idx:03d}.jpg"
            cv2.imwrite(str(image_path), frame)
            if not ok:
                print(f"[失败] 未检测到棋盘角点：{image_path}")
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
                print("[失败] solvePnP 失败。")
                continue

            base_T_gripper = arm.forward_kinematics(positions)
            sample = {
                "image": str(image_path),
                "positions": positions,
                "base_T_gripper": base_T_gripper.tolist(),
                "target_rvec_camera": rvec.reshape(3).tolist(),
                "target_tvec_camera": tvec.reshape(3).tolist(),
                "timestamp": time.time(),
            }
            samples.append(sample)
            debug = frame.copy()
            cv2.drawChessboardCorners(debug, (cols, rows), corners, True)
            cv2.imwrite(str(out_dir / f"handeye_{idx:03d}_corners.jpg"), debug)
            print(f"[成功] 有效样本 {len(samples)} 张。")

    save_json(cfg["paths"]["handeye_samples_file"], {"samples": samples})
    print("\n采样完成：", cfg["paths"]["handeye_samples_file"])
    if len(samples) < 12:
        print("警告：有效样本少于 12，手眼标定可能不稳定。")


if __name__ == "__main__":
    main()

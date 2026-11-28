"""
任务一：相机内参标定。

运行示例：
    python calibrate_intrinsics.py --config config.yaml --num-images 25

流程：
1. 每按一次 Enter 拍一张棋盘格照片；
2. 自动检测 9x6 内角点；
3. 成功样本足够后调用 cv2.calibrateCamera；
4. 输出 camera_intrinsics.json。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from hardware import Camera, ensure_dir, load_config, save_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--num-images", type=int, default=25)
    parser.add_argument("--min-valid", type=int, default=15)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = ensure_dir(Path(cfg["paths"]["output_dir"]) / "intrinsics_images")
    cols, rows = cfg["chessboard"]["inner_corners"]
    square_size = float(cfg["chessboard"]["square_size_m"])

    object_points_one = np.zeros((rows * cols, 3), np.float32)
    object_points_one[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    object_points_one *= square_size

    object_points = []
    image_points = []
    image_size = None

    print("开始采集内参标定图片。请让棋盘格出现在不同位置、不同角度、远近变化。")
    with Camera(cfg["camera"]) as camera:
        for idx in range(args.num_images):
            input(f"\n[{idx + 1}/{args.num_images}] 摆好棋盘格后按 Enter 拍照...")
            frame = camera.read()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            image_size = gray.shape[::-1]
            ok, corners = cv2.findChessboardCorners(gray, (cols, rows))
            image_path = out_dir / f"intrinsics_{idx:03d}.jpg"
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
            object_points.append(object_points_one.copy())
            image_points.append(corners)
            debug = frame.copy()
            cv2.drawChessboardCorners(debug, (cols, rows), corners, ok)
            cv2.imwrite(str(out_dir / f"intrinsics_{idx:03d}_corners.jpg"), debug)
            print(f"[成功] 有效样本 {len(object_points)} 张：{image_path}")
            time.sleep(0.1)

    if len(object_points) < args.min_valid:
        raise RuntimeError(f"有效样本只有 {len(object_points)} 张，少于 {args.min_valid}，请重新采集。")

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
    )
    result = {
        "rms_reprojection_error": float(rms),
        "image_size": list(image_size),
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.reshape(-1).tolist(),
        "num_valid_images": len(object_points),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_json(cfg["paths"]["intrinsics_file"], result)
    print("\n内参标定完成：", cfg["paths"]["intrinsics_file"])
    print("rms_reprojection_error =", rms)
    if rms >= 1.0:
        print("警告：重投影误差 >= 1.0，建议重新采集更清晰、更多角度的图片。")


if __name__ == "__main__":
    main()

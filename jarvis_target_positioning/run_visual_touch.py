"""
任务三/四：视觉选点 + 坐标变换 + IK + 机械臂触碰。

运行示例：
    python run_visual_touch.py --config config.yaml --target red --dry-run
    python run_visual_touch.py --config config.yaml --target red --yes

重要：
- 没有 camera_intrinsics.json 和 handeye_calibration.json 时，本脚本会拒绝执行；
- 首次执行务必加 --dry-run 看目标坐标和关节 raw 是否合理；
- 真实运动时手必须在电源旁，随时断电。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from hardware import (
    Camera,
    SO101Arm,
    SerialServoBus,
    detect_red_bbox,
    ensure_dir,
    invert_transform,
    load_calibration_bundle,
    load_config,
    pixel_to_camera_ray,
)


def ray_plane_candidate(name: str, base_T_camera: np.ndarray, ray_camera: np.ndarray, table_z: float):
    """计算一条相机射线与 base 坐标系 z=table_z 平面的交点，并返回诊断信息。"""

    origin = base_T_camera[:3, 3]
    direction = base_T_camera[:3, :3] @ ray_camera
    if abs(direction[2]) < 1e-8:
        scale = None
        point = None
    else:
        scale = float((table_z - origin[2]) / direction[2])
        point = origin + scale * direction if scale > 0 else None
    reach = None if point is None else float(np.linalg.norm(point[:2]))
    return {
        "name": name,
        "origin": origin,
        "direction": direction,
        "scale": scale,
        "point": point,
        "reach": reach,
    }


def choose_target_intersection(cfg, base_T_gripper: np.ndarray, gripper_T_camera: np.ndarray, ray_camera: np.ndarray):
    """自动尝试常见手眼方向/相机光轴方向，选择一个安全候选点。

    这不是为了掩盖标定问题，而是为了把方向错误暴露得更清楚：
    dry-run 会打印所有候选，真实执行只允许 reach 落在安全范围内的候选。
    """

    table_z = float(cfg["touch"]["table_z_m"])
    max_reach = float(cfg["touch"]["max_reach_m"])
    normal_base_T_camera = base_T_gripper @ gripper_T_camera
    inverted_base_T_camera = base_T_gripper @ invert_transform(gripper_T_camera)
    candidates = [
        ray_plane_candidate("normal_handeye + camera_ray", normal_base_T_camera, ray_camera, table_z),
        ray_plane_candidate("normal_handeye + reversed_ray", normal_base_T_camera, -ray_camera, table_z),
        ray_plane_candidate("inverted_handeye + camera_ray", inverted_base_T_camera, ray_camera, table_z),
        ray_plane_candidate("inverted_handeye + reversed_ray", inverted_base_T_camera, -ray_camera, table_z),
    ]

    print("射线/平面求交候选：")
    for item in candidates:
        point = item["point"]
        print(
            " - {name}: origin={origin}, dir={direction}, scale={scale}, reach={reach}, point={point}".format(
                name=item["name"],
                origin=[round(float(v), 4) for v in item["origin"]],
                direction=[round(float(v), 4) for v in item["direction"]],
                scale=None if item["scale"] is None else round(float(item["scale"]), 4),
                reach=None if item["reach"] is None else round(float(item["reach"]), 4),
                point=None if point is None else [round(float(v), 4) for v in point],
            )
        )

    valid = [
        item
        for item in candidates
        if item["point"] is not None and item["reach"] is not None and 0.02 <= item["reach"] <= max_reach
    ]
    if valid:
        return valid[0]
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--target", default="red", choices=["red"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--pre-only", action="store_true", help="只移动到预触碰位，不下探触碰。用于首次安全验证。")
    parser.add_argument("--allow-large-motion", action="store_true", help="允许超过 max_servo_delta 的大幅关节变化。")
    parser.add_argument("--yes", action="store_true", help="跳过执行前确认。")
    args = parser.parse_args()

    cfg = load_config(args.config)
    calibration = load_calibration_bundle(cfg)
    out_dir = ensure_dir(Path(cfg["paths"]["output_dir"]) / "touch_debug")

    if args.dry_run:
        print("提示：dry-run 不会移动机械臂。请先确保机械臂实际处于 config.yaml 的 Home 姿态，否则几何会错。")
    else:
        print("真实执行前先移动机械臂到 Home，再拍照定位。")
        bus = SerialServoBus(
            port=cfg["serial"]["port"],
            baudrate=int(cfg["serial"]["baudrate"]),
            timeout_sec=float(cfg["serial"]["timeout_sec"]),
        )
        try:
            live_arm = SO101Arm(cfg["arm"], bus=bus)
            live_arm.move_positions(
                cfg["arm"]["home_positions"],
                speed=int(cfg["touch"]["servo_speed"]),
                acc=int(cfg["touch"]["servo_acc"]),
            )
        finally:
            bus.close()

    with Camera(cfg["camera"]) as camera:
        frame = camera.read()
    vision_cfg = cfg.get("vision", {})
    bbox = detect_red_bbox(
        frame,
        min_area=float(vision_cfg.get("red_min_area", 1800)),
        min_width=int(vision_cfg.get("red_min_width", 35)),
        min_height=int(vision_cfg.get("red_min_height", 35)),
        ignore_border_px=int(vision_cfg.get("red_ignore_border_px", 20)),
    )
    if bbox is None:
        cv2.imwrite(str(out_dir / "red_detection_failed.jpg"), frame)
        raise RuntimeError(
            "未检测到合格红色目标。已保存 red_detection_failed.jpg。"
            "请让红色盒子面积更大、不要贴画面边缘，或调整 red_min_area/red_min_width/red_min_height。"
        )

    x1, y1, x2, y2 = bbox
    u = (x1 + x2) / 2.0
    v = (y1 + y2) / 2.0
    frame_h, frame_w = frame.shape[:2]
    if y1 <= int(vision_cfg.get("red_ignore_border_px", 20)) or x1 <= int(vision_cfg.get("red_ignore_border_px", 20)):
        raise RuntimeError(f"红色目标 bbox={bbox} 贴近画面边缘，疑似误检。请把目标放到画面中部。")
    debug = frame.copy()
    cv2.rectangle(debug, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.circle(debug, (int(u), int(v)), 5, (255, 255, 255), -1)
    cv2.imwrite(str(out_dir / "target_red_debug.jpg"), debug)

    arm = SO101Arm(cfg["arm"])
    base_T_gripper = arm.forward_kinematics(cfg["arm"]["home_positions"])
    ray_camera = pixel_to_camera_ray((u, v), calibration.camera_matrix)
    chosen = choose_target_intersection(cfg, base_T_gripper, calibration.gripper_T_camera, ray_camera)
    if chosen is None:
        raise RuntimeError(
            "没有找到安全的射线/桌面交点。请检查：机械臂是否在 Home、table_z_m 是否正确、"
            "handeye_calibration.json 的方向是否合理。"
        )
    target_base = chosen["point"]

    reach = float(np.linalg.norm(target_base[:2]))
    max_reach = float(cfg["touch"]["max_reach_m"])
    print("目标 bbox:", bbox)
    print("目标像素:", (round(u, 1), round(v, 1)))
    print("采用几何候选:", chosen["name"])
    print("目标 base 坐标 m:", [round(float(x), 4) for x in target_base])
    print("水平 reach m:", round(reach, 4))
    if reach > max_reach:
        raise RuntimeError(f"目标超出安全触碰范围：{reach:.3f}m > {max_reach:.3f}m")

    pre_target = target_base.copy()
    pre_target[2] += float(cfg["touch"]["pre_touch_offset_m"])
    touch_target = target_base.copy()
    touch_target[2] += float(cfg["touch"].get("touch_depth_m", 0.0))
    pre_positions = arm.inverse_kinematics_to_point(pre_target)
    touch_positions = arm.inverse_kinematics_to_point(touch_target)
    print("预触碰 raw:", pre_positions)
    print("触碰 raw:", touch_positions)
    home_positions = cfg["arm"]["home_positions"]
    max_delta = int(cfg["touch"].get("max_servo_delta", 750))
    for name, value in touch_positions.items():
        delta = abs(int(value) - int(home_positions.get(name, value)))
        if delta > max_delta and not args.allow_large_motion:
            raise RuntimeError(
                f"关节 {name} 从 Home 到触碰位变化过大：delta={delta} > {max_delta}。"
                "请先把目标放到画面更中心的位置重新 dry-run，或确认安全后加 --allow-large-motion。"
            )

    if args.dry_run:
        print("dry-run 模式：不发送舵机命令。")
        return

    if cfg["touch"].get("require_enter_before_motion", True) and not args.yes:
        input("确认周围安全并准备执行触碰后按 Enter；如需取消请 Ctrl+C...")

    bus = SerialServoBus(
        port=cfg["serial"]["port"],
        baudrate=int(cfg["serial"]["baudrate"]),
        timeout_sec=float(cfg["serial"]["timeout_sec"]),
    )
    try:
        live_arm = SO101Arm(cfg["arm"], bus=bus)
        speed = int(cfg["touch"]["servo_speed"])
        acc = int(cfg["touch"]["servo_acc"])
        live_arm.move_positions(cfg["arm"]["home_positions"], speed=speed, acc=acc)
        live_arm.move_positions(pre_positions, speed=speed, acc=acc)
        if not args.pre_only:
            live_arm.move_positions(touch_positions, speed=speed, acc=acc)
            if cfg["touch"].get("grasp_after_touch", False):
                live_arm.move_one("gripper", int(cfg["touch"]["gripper_close_pos"]), speed=speed, acc=acc)
        live_arm.move_positions(cfg["arm"]["home_positions"], speed=speed, acc=acc)
    finally:
        bus.close()


if __name__ == "__main__":
    main()

"""
任务二：根据采样数据求解手眼标定。

运行示例：
    python solve_handeye.py --config config.yaml
"""

from __future__ import annotations

import argparse
import math
import time

import cv2
import numpy as np

from hardware import SO101Arm, load_config, load_json, make_transform, rotvec_to_rotation_matrix, save_json


def rotation_angle_deg(rotation: np.ndarray) -> float:
    """返回旋转矩阵对应的旋转角，单位 degree。"""

    trace = float(np.trace(rotation))
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
    return math.degrees(math.acos(cos_theta))


def motion_diagnostics(rotations: list[np.ndarray], name: str) -> dict:
    """统计样本之间相对旋转角，判断数据是否足够“有信息量”。"""

    angles = []
    for i in range(len(rotations)):
        for j in range(i + 1, len(rotations)):
            relative = rotations[j] @ rotations[i].T
            angles.append(rotation_angle_deg(relative))
    if not angles:
        return {"name": name, "count": 0, "min_deg": 0.0, "max_deg": 0.0, "mean_deg": 0.0}
    return {
        "name": name,
        "count": len(angles),
        "min_deg": round(float(np.min(angles)), 3),
        "max_deg": round(float(np.max(angles)), 3),
        "mean_deg": round(float(np.mean(angles)), 3),
    }


def is_valid_handeye(rotation: np.ndarray, translation: np.ndarray) -> bool:
    """过滤 OpenCV 失败时常见的单位矩阵/NaN 结果。"""

    if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        return False
    angle = rotation_angle_deg(rotation)
    t_norm = float(np.linalg.norm(translation.reshape(3)))
    if angle < 1e-3 and t_norm < 1e-6:
        return False
    # 腕部相机相对末端一般是厘米级到十几厘米，超过 0.5m 大概率异常。
    if t_norm > 0.5:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset = load_json(cfg["paths"]["handeye_samples_file"])
    samples = dataset["samples"]
    if len(samples) < 12:
        raise RuntimeError("手眼标定至少建议 12 个有效样本。")

    arm = SO101Arm(cfg["arm"])
    R_gripper2base = []
    t_gripper2base = []
    R_target2cam = []
    t_target2cam = []
    for sample in samples:
        # 不直接使用样本文件中保存的 base_T_gripper：
        # 早期版本 FK 没有计入 wrist_roll，旧样本里的矩阵会缺少关键旋转信息。
        base_T_gripper = arm.forward_kinematics(sample["positions"])
        # OpenCV 参数名 R_gripper2base 表示“gripper 坐标到 base 坐标的变换”，
        # 也就是 FK 给出的 base_T_gripper，不需要取逆。
        R_gripper2base.append(base_T_gripper[:3, :3])
        t_gripper2base.append(base_T_gripper[:3, 3])
        R_target2cam.append(rotvec_to_rotation_matrix(sample["target_rvec_camera"]))
        t_target2cam.append(np.asarray(sample["target_tvec_camera"], dtype=np.float64))

    gripper_diag = motion_diagnostics(R_gripper2base, "gripper2base")
    target_diag = motion_diagnostics(R_target2cam, "target2cam")
    print("运动诊断 gripper2base:", gripper_diag)
    print("运动诊断 target2cam:", target_diag)
    if gripper_diag["max_deg"] < 15 or target_diag["max_deg"] < 15:
        print("警告：样本最大相对旋转小于 15 度，手眼标定可能失败。建议采集更大角度变化。")

    methods = [
        ("PARK", cv2.CALIB_HAND_EYE_PARK),
        ("HORAUD", cv2.CALIB_HAND_EYE_HORAUD),
        ("TSAI", cv2.CALIB_HAND_EYE_TSAI),
        ("ANDREFF", cv2.CALIB_HAND_EYE_ANDREFF),
        ("DANIILIDIS", cv2.CALIB_HAND_EYE_DANIILIDIS),
    ]
    candidates = []
    for method_name, method_id in methods:
        try:
            rotation, translation = cv2.calibrateHandEye(
                R_gripper2base,
                t_gripper2base,
                R_target2cam,
                t_target2cam,
                method=method_id,
            )
        except cv2.error as exc:
            print(f"[失败] {method_name}: {exc}")
            continue
        translation = translation.reshape(3)
        valid = is_valid_handeye(rotation, translation)
        print(
            f"[{method_name}] valid={valid} angle={rotation_angle_deg(rotation):.3f}deg "
            f"t_norm={np.linalg.norm(translation):.4f} t={translation.tolist()}"
        )
        if valid:
            candidates.append((method_name, rotation, translation))

    if not candidates:
        raise RuntimeError(
            "手眼标定失败：没有得到有效 gripper_T_camera。"
            "请重新采样，确保机械臂/腕部相机有明显旋转变化，棋盘格始终固定不动且完整可见。"
        )

    method_name, R_cam2link, t_cam2link = candidates[0]
    link_T_camera = make_transform(R_cam2link, t_cam2link.reshape(3))
    reference_link = str(cfg.get("handeye", {}).get("reference_link", "wrist_roll_link"))
    result = {
        "method": f"cv2.CALIB_HAND_EYE_{method_name}",
        "equation": "A_i X = X B_i",
        "reference_link": reference_link,
        "num_samples": len(samples),
        "motion_diagnostics": {
            "gripper2base": gripper_diag,
            "target2cam": target_diag,
        },
        # 教程要求检查 link_T_camera：这里的 link 是 wrist_roll_link。
        "link_T_camera": link_T_camera.tolist(),
        # 兼容旧版脚本的字段名，内容与 link_T_camera 相同。
        "gripper_T_camera": link_T_camera.tolist(),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "warning": (
            "若机械臂 FK/舵机零点标定不准，该结果会偏。请检查 link_T_camera 的平移量是否接近腕部相机"
            "相对 wrist_roll_link 的真实安装距离，角度是否符合相机安装方向。"
        ),
    }
    save_json(cfg["paths"]["handeye_file"], result)
    print("手眼标定完成：", cfg["paths"]["handeye_file"])
    print(f"{reference_link}_T_camera / link_T_camera =")
    print(link_T_camera)


if __name__ == "__main__":
    main()

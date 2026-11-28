"""
JARVIS 目标定位任务书状态检查。

它不控制机器人，只检查课程任务书要求的关键产物：
1. 腕部相机内参 camera_intrinsics.json；
2. 手眼采样 handeye_samples.json 和采样图片；
3. 手眼标定 handeye_calibration.json；
4. 通用目标定位/触碰输出 generic_target_result.json。

运行：
    python taskbook_status.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def check_item(name: str, ok: bool, detail: str) -> bool:
    mark = "OK" if ok else "NO"
    print(f"[{mark}] {name}: {detail}")
    return ok


def matrix_translation_norm(matrix: list[list[float]]) -> float:
    arr = np.asarray(matrix, dtype=float)
    return float(np.linalg.norm(arr[:3, 3]))


def main() -> None:
    root = Path(".")
    cfg_path = root / "config.yaml"
    if not cfg_path.exists():
        raise RuntimeError("请在 jarvis_target_positioning 目录下运行。")

    cfg = load_yaml(cfg_path)
    paths = cfg["paths"]
    passed = []

    intr_path = Path(paths["intrinsics_file"])
    if intr_path.exists():
        intr = load_json(intr_path)
        rms = float(intr.get("rms_reprojection_error", 999))
        num = int(intr.get("num_valid_images", 0))
        passed.append(check_item("内参标定", rms < 1.0 and num >= 15, f"RMS={rms:.4f}, valid_images={num}, file={intr_path}"))
    else:
        passed.append(check_item("内参标定", False, f"缺少 {intr_path}"))

    samples_path = Path(paths["handeye_samples_file"])
    if samples_path.exists():
        dataset = load_json(samples_path)
        samples = dataset.get("samples", [])
        image_ok = sum(1 for sample in samples if Path(sample.get("image", "")).exists())
        passed.append(
            check_item(
                "手眼采样",
                len(samples) >= 12 and image_ok >= 12,
                f"samples={len(samples)}, images_exist={image_ok}, file={samples_path}",
            )
        )
    else:
        passed.append(check_item("手眼采样", False, f"缺少 {samples_path}"))

    handeye_path = Path(paths["handeye_file"])
    if handeye_path.exists():
        handeye = load_json(handeye_path)
        transform = handeye.get("link_T_camera") or handeye.get("gripper_T_camera")
        if transform:
            t_norm = matrix_translation_norm(transform)
            diag = handeye.get("motion_diagnostics", {})
            g_max = float(diag.get("gripper2base", {}).get("max_deg", 0))
            c_max = float(diag.get("target2cam", {}).get("max_deg", 0))
            passed.append(
                check_item(
                    "手眼标定",
                    0.01 <= t_norm <= 0.30 and g_max >= 15 and c_max >= 15,
                    f"t_norm={t_norm:.4f}m, gripper_max={g_max:.2f}deg, target_max={c_max:.2f}deg, file={handeye_path}",
                )
            )
        else:
            passed.append(check_item("手眼标定", False, f"{handeye_path} 缺少 link_T_camera"))
    else:
        passed.append(check_item("手眼标定", False, f"缺少 {handeye_path}"))

    generic_dir = Path(paths.get("generic_touch_dir", "target_positioning_output/generic_touch"))
    result_path = generic_dir / "generic_target_result.json"
    if result_path.exists():
        result = load_json(result_path)
        residual = float(result.get("ray_residual_m", 999))
        reach = float(result.get("reach_m", 999))
        max_residual = float(cfg.get("target_localization", {}).get("max_ray_residual_m", 0.055))
        max_reach = float(cfg.get("target_localization", {}).get("max_reach_m", 0.24))
        passed.append(
            check_item(
                "通用目标定位",
                residual <= max_residual and reach <= max_reach,
                f"residual={residual:.4f}m, reach={reach:.4f}m, file={result_path}",
            )
        )
    else:
        passed.append(check_item("通用目标定位", False, f"尚未生成 {result_path}"))

    touch_samples_path = Path(paths["output_dir"]) / "touch_calibration_samples.json"
    if touch_samples_path.exists():
        samples_payload = load_json(touch_samples_path)
        samples = samples_payload.get("samples", [])
        passed.append(
            check_item(
                "实体触碰 IK 样本",
                len(samples) >= 1,
                f"samples={len(samples)}, file={touch_samples_path}；>=1 可复用，>=3 可局部插值泛化",
            )
        )
    else:
        passed.append(check_item("实体触碰 IK 样本", False, f"尚未生成 {touch_samples_path}"))

    print("\n========== 总结 ==========")
    if all(passed):
        print("任务书目标定位链路和实体触碰样本均已具备。下一步可执行 calibrated touch/grasp。")
    else:
        print("还有未达标项。不要继续假装触碰成功，先按上面 NO 项补齐。")


if __name__ == "__main__":
    main()

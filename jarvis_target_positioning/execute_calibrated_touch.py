"""
复用触碰 IK 标定样本执行触碰/夹取。

它读取：
- target_positioning_output/generic_touch/generic_target_result.json
- target_positioning_output/touch_calibration_samples.json

默认使用多个标定样本做距离加权插值；样本不足时退回最近邻。
这比当前未校准 analytic IK 更可信，也比单个样本更能泛化到附近位置。
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Dict

from hardware import SO101Arm, SerialServoBus, load_config, load_json


def dist3(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def pick_nearest_sample(samples: list[Dict[str, Any]], target_xyz: list[float]) -> tuple[Dict[str, Any], float]:
    if not samples:
        raise RuntimeError("touch_calibration_samples.json 没有样本。请先运行 web_touch_calibrator.py 保存触碰样本。")
    best = min(samples, key=lambda item: dist3(item["target_base_xyz_m"], target_xyz))
    return best, dist3(best["target_base_xyz_m"], target_xyz)


def weighted_interpolate_positions(
    samples: list[Dict[str, Any]],
    target_xyz: list[float],
    k: int,
    power: float,
) -> tuple[Dict[str, int], list[Dict[str, Any]], float]:
    """用最近 k 个触碰样本对舵机位置做反距离加权插值。"""

    if not samples:
        raise RuntimeError("touch_calibration_samples.json 没有样本。请先运行 web_touch_calibrator.py 保存触碰样本。")
    ranked = sorted(samples, key=lambda item: dist3(item["target_base_xyz_m"], target_xyz))
    used = ranked[: max(1, min(k, len(ranked)))]
    nearest_distance = dist3(used[0]["target_base_xyz_m"], target_xyz)
    if nearest_distance < 1e-6:
        return {name: int(value) for name, value in used[0]["positions"].items()}, used, nearest_distance

    weights = []
    for sample in used:
        distance = max(1e-6, dist3(sample["target_base_xyz_m"], target_xyz))
        weights.append(1.0 / (distance**power))
    total_weight = sum(weights)

    joint_names = sorted({name for sample in used for name in sample.get("positions", {})})
    positions: Dict[str, int] = {}
    for joint_name in joint_names:
        numerator = 0.0
        denominator = 0.0
        for sample, weight in zip(used, weights):
            if joint_name not in sample.get("positions", {}):
                continue
            numerator += float(sample["positions"][joint_name]) * weight
            denominator += weight
        if denominator > 0:
            positions[joint_name] = int(round(numerator / denominator))
    return positions, used, nearest_distance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--result", default="target_positioning_output/generic_touch/generic_target_result.json")
    parser.add_argument("--samples", default="target_positioning_output/touch_calibration_samples.json")
    parser.add_argument("--pre-only", action="store_true")
    parser.add_argument("--grasp", action="store_true")
    parser.add_argument("--method", choices=["weighted", "nearest"], default="weighted")
    parser.add_argument("--k", type=int, default=4, help="weighted 方法使用最近 k 个样本。")
    parser.add_argument("--power", type=float, default=2.0, help="weighted 方法的反距离权重指数。")
    parser.add_argument("--allow-far-sample", action="store_true")
    parser.add_argument("--max-sample-distance", type=float, default=0.06)
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    result = load_json(args.result)
    target_xyz = result["target_base_xyz_m"]
    sample_payload = load_json(args.samples)
    samples = sample_payload.get("samples", [])
    if args.method == "nearest" or len(samples) < 3:
        sample, distance = pick_nearest_sample(samples, target_xyz)
        positions = {name: int(value) for name, value in sample["positions"].items()}
        used_samples = [sample]
        method = "nearest"
    else:
        positions, used_samples, distance = weighted_interpolate_positions(
            samples=samples,
            target_xyz=target_xyz,
            k=args.k,
            power=args.power,
        )
        method = "weighted"
    home = cfg["arm"]["home_positions"]

    print("当前目标 xyz:", [round(float(v), 4) for v in target_xyz])
    print("执行方法:", method)
    print("最近样本距离 m:", round(distance, 4))
    print("使用样本:")
    for index, used in enumerate(used_samples):
        print(
            f"  #{index + 1}: xyz="
            f"{[round(float(v), 4) for v in used['target_base_xyz_m']]}, "
            f"distance={dist3(used['target_base_xyz_m'], target_xyz):.4f}m"
        )
    print("执行舵机位:", positions)
    if distance > args.max_sample_distance and not args.allow_far_sample:
        raise RuntimeError(
            f"最近标定样本距离当前目标 {distance:.3f}m，超过 {args.max_sample_distance:.3f}m。"
            "请重新定位当前目标后用 web_touch_calibrator.py 保存新样本，或确认安全后加 --allow-far-sample。"
        )
    if not args.yes:
        input("确认周围安全，手放在驱动板电源旁。按 Enter 执行；取消请 Ctrl+C...")

    bus = SerialServoBus(
        port=cfg["serial"]["port"],
        baudrate=int(cfg["serial"]["baudrate"]),
        timeout_sec=float(cfg["serial"]["timeout_sec"]),
    )
    try:
        arm = SO101Arm(cfg["arm"], bus=bus)
        speed = int(cfg["touch"].get("servo_speed", 260))
        acc = int(cfg["touch"].get("servo_acc", 12))
        print("[执行] 回 Home")
        arm.move_positions(home, speed=speed, acc=acc)
        time.sleep(0.25)
        print("[执行] 移动到标定触碰位")
        arm.move_positions(positions, speed=speed, acc=acc)
        if args.pre_only:
            print("[执行] pre-only：停在标定触碰位，请观察。")
            if not args.yes:
                input("观察完成后按 Enter 回 Home；异常请直接断电...")
        elif args.grasp:
            print("[执行] 闭合夹爪")
            arm.move_one("gripper", int(cfg["touch"].get("gripper_close_pos", 2094)), speed=speed, acc=acc)
            time.sleep(0.4)
        print("[执行] 回 Home")
        arm.move_positions(home, speed=speed, acc=acc)
    finally:
        bus.close()


if __name__ == "__main__":
    main()

"""
通用目标定位与触碰管线。

这份脚本按课程教程的思路组织：
1. 读取相机内参 camera_intrinsics.json；
2. 读取手眼标定 handeye_calibration.json 中的 link_T_camera；
3. 控制腕部相机从多个机械臂姿态观察目标；
4. 每张图调用 VLM，根据自然语言目标描述选择目标像素；
5. 将像素射线通过 base_T_link @ link_T_camera 转换到机械臂 base 坐标系；
6. 用多条射线三角化目标 3D 点；
7. 通过 IK 生成预触碰/触碰姿态，必要时执行触碰或夹取。

运行示例：
    python run_generic_visual_touch.py --instruction "红色的盒子" --dry-run
    python run_generic_visual_touch.py --instruction "桌上的开关" --execute --yes
    python run_generic_visual_touch.py --instruction "蓝色杯子" --execute --grasp --yes
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
from http.client import RemoteDisconnected
from pathlib import Path
from typing import Any, Dict, Optional
from urllib import error, request

import cv2
import numpy as np

from hardware import (
    Camera,
    OmniBase,
    SO101Arm,
    SerialServoBus,
    ensure_dir,
    load_calibration_bundle,
    load_config,
    load_json,
    ray_in_base,
    save_json,
    triangulate_rays,
)
from taskbook_so101_adapter import TaskbookSO101Adapter


def extract_responses_text(data: Dict[str, Any]) -> Optional[str]:
    if isinstance(data.get("output_text"), str):
        return data["output_text"]
    for item in data.get("output", []):
        for content in item.get("content", []):
            if isinstance(content.get("text"), str):
                return content["text"]
    return None


def extract_json_object(text: str) -> Dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"VLM 未返回 JSON：{text[:160]}")
    return json.loads(text[start : end + 1])


def normalize_vlm_geometry(selection: Dict[str, Any], image_width: int, image_height: int) -> Dict[str, Any]:
    """兼容 VLM 常见的两种坐标输出。

    虽然 prompt 要求返回真实像素坐标，但很多视觉模型会默认输出 0-1000 的图像坐标。
    如果 point/bbox 明显超出真实分辨率、但落在 0-1000 附近，就自动缩放回真实像素。
    """

    point = selection.get("point")
    bbox = selection.get("bbox")
    values = []
    if isinstance(point, list) and len(point) >= 2:
        values.extend(float(x) for x in point[:2])
    if isinstance(bbox, list) and len(bbox) >= 4:
        values.extend(float(x) for x in bbox[:4])

    use_thousand_scale = False
    if values:
        max_value = max(values)
        min_value = min(values)
        real_limit = max(image_width, image_height)
        use_thousand_scale = min_value >= 0 and max_value <= 1005 and max_value > real_limit + 20

    def convert_xy(x: float, y: float) -> list[float]:
        if use_thousand_scale:
            return [x / 1000.0 * image_width, y / 1000.0 * image_height]
        return [x, y]

    if isinstance(point, list) and len(point) >= 2:
        selection["point"] = convert_xy(float(point[0]), float(point[1]))
        selection["coordinate_mode"] = "0-1000_scaled" if use_thousand_scale else "pixel"

    if isinstance(bbox, list) and len(bbox) >= 4:
        x1, y1 = convert_xy(float(bbox[0]), float(bbox[1]))
        x2, y2 = convert_xy(float(bbox[2]), float(bbox[3]))
        x1, x2 = sorted([x1, x2])
        y1, y2 = sorted([y1, y2])
        selection["bbox"] = [
            max(0.0, min(float(image_width - 1), x1)),
            max(0.0, min(float(image_height - 1), y1)),
            max(0.0, min(float(image_width - 1), x2)),
            max(0.0, min(float(image_height - 1), y2)),
        ]
    elif bbox is not None:
        selection["bbox"] = None

    return selection


def encode_frame_for_vlm(frame: np.ndarray, vlm_cfg: Dict[str, Any]) -> tuple[str, float, tuple[int, int]]:
    max_width = int(vlm_cfg.get("image_max_width", 640))
    height, width = frame.shape[:2]
    scale = 1.0
    send_frame = frame
    if width > max_width:
        scale = max_width / width
        send_frame = cv2.resize(frame, (max_width, int(height * scale)))
    quality = int(vlm_cfg.get("jpeg_quality", 82))
    ok, encoded = cv2.imencode(".jpg", send_frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("图像 JPEG 编码失败。")
    data_url = "data:image/jpeg;base64," + base64.b64encode(encoded).decode("utf-8")
    send_h, send_w = send_frame.shape[:2]
    return data_url, scale, (send_w, send_h)


def call_vlm_target_selector(frame: np.ndarray, instruction: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    vlm_cfg = cfg.get("vlm", {})
    if not vlm_cfg.get("enabled", False):
        raise RuntimeError("config.yaml 中 vlm.enabled=false，无法进行通用目标选点。")
    api_key = os.getenv(vlm_cfg.get("api_key_env", "ARK_API_KEY"), "")
    if not api_key:
        raise RuntimeError(f"缺少 VLM API Key 环境变量：{vlm_cfg.get('api_key_env', 'ARK_API_KEY')}")

    data_url, scale, (send_w, send_h) = encode_frame_for_vlm(frame, vlm_cfg)
    prompt = f"""
你是机器人 JARVIS 的腕部相机目标选点模块。
用户要机器人触碰或抓取的目标是：{instruction}

请只根据图像内容，在图像中找到最符合用户描述的一个物体或可触碰部位。
返回坐标必须以这张输入图像为准，图像宽 {send_w} 像素，高 {send_h} 像素。

只输出 JSON，不要 Markdown，不要解释代码。格式：
{{
  "visible": true,
  "point": [u, v],
  "bbox": [x1, y1, x2, y2],
  "confidence": 0.0,
  "reason": "一句中文原因"
}}

规则：
- 如果目标不可见或不确定，visible=false，point/bbox 用 null；
- point 选在物体可触碰区域中心，不能选到人手、背景、文字边缘或画面外；
- bbox 必须框住目标主体；
- confidence 表示你对目标匹配的把握。
""".strip()

    api_type = vlm_cfg.get("api_type", "responses")
    if api_type == "responses":
        payload = {
            "model": vlm_cfg.get("model", "doubao-seed-1-6-vision-250815"),
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_image", "image_url": data_url},
                    ],
                }
            ],
            "temperature": 0.0,
            "max_output_tokens": int(vlm_cfg.get("max_output_tokens", 260)),
        }
        if vlm_cfg.get("thinking"):
            payload["thinking"] = vlm_cfg["thinking"]
        url = vlm_cfg.get("base_url", "").rstrip("/") + "/responses"
    else:
        payload = {
            "model": vlm_cfg.get("model"),
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            "temperature": 0.0,
            "max_tokens": int(vlm_cfg.get("max_output_tokens", 260)),
        }
        url = vlm_cfg.get("base_url", "").rstrip("/") + "/chat/completions"

    req = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    started = time.perf_counter()
    try:
        with request.urlopen(req, timeout=float(vlm_cfg.get("timeout_sec", 45))) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (error.URLError, RemoteDisconnected, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"VLM 目标选点失败：{exc}") from exc

    if api_type == "responses":
        text = extract_responses_text(data)
    else:
        text = data["choices"][0]["message"]["content"]
    if not text:
        raise RuntimeError("VLM 返回为空，无法解析目标点。")
    result = extract_json_object(text)
    result = normalize_vlm_geometry(result, send_w, send_h)
    result["elapsed_sec"] = round(time.perf_counter() - started, 3)

    if result.get("visible") and result.get("point"):
        u, v = [float(x) for x in result["point"]]
        result["point_original"] = [u / scale, v / scale]
    return result


def undistorted_pixel_ray(pixel_uv: tuple[float, float], camera_matrix: np.ndarray, dist_coeffs: np.ndarray) -> np.ndarray:
    pts = np.asarray([[[pixel_uv[0], pixel_uv[1]]]], dtype=np.float64)
    normalized = cv2.undistortPoints(pts, camera_matrix, dist_coeffs).reshape(2)
    ray = np.array([normalized[0], normalized[1], 1.0], dtype=np.float64)
    return ray / max(1e-9, float(np.linalg.norm(ray)))


def validate_servo_motion(cfg: Dict[str, Any], positions: Dict[str, int], allow_large_motion: bool) -> None:
    max_delta = int(cfg["touch"].get("max_servo_delta", 750))
    home = cfg["arm"]["home_positions"]
    for joint, value in positions.items():
        delta = abs(int(value) - int(home.get(joint, value)))
        if delta > max_delta and not allow_large_motion:
            raise RuntimeError(
                f"关节 {joint} 变化过大：delta={delta} > {max_delta}。"
                "先用 --dry-run 检查定位结果，确认安全后再加 --allow-large-motion。"
            )


def execute_touch_positions(
    cfg: Dict[str, Any],
    pre_positions: Dict[str, int],
    touch_positions: Dict[str, int],
    grasp: bool,
    pre_only: bool,
    yes: bool,
) -> None:
    """执行预触碰、触碰和可选夹取，并打印每一步，方便现场判断是否真的下发命令。"""

    if cfg["touch"].get("require_enter_before_motion", True) and not yes:
        input("确认周围安全、手放在电源旁，按 Enter 执行最终动作；取消请 Ctrl+C...")

    bus = SerialServoBus(
        port=cfg["serial"]["port"],
        baudrate=int(cfg["serial"]["baudrate"]),
        timeout_sec=float(cfg["serial"]["timeout_sec"]),
    )
    try:
        live_arm = SO101Arm(cfg["arm"], bus=bus)
        speed = int(cfg["touch"]["servo_speed"])
        acc = int(cfg["touch"]["servo_acc"])
        print("[执行] 回 Home")
        live_arm.move_positions(cfg["arm"]["home_positions"], speed=speed, acc=acc)
        print("[执行] 移动到预触碰位")
        live_arm.move_positions(pre_positions, speed=speed, acc=acc)
        if pre_only:
            print("[执行] pre-only：不下探触碰。")
            if not yes:
                input("观察预触碰位置是否合理。按 Enter 返回 Home；如需紧急停止请直接断电...")
        else:
            print("[执行] 下探触碰")
            live_arm.move_positions(touch_positions, speed=speed, acc=acc)
        if grasp and not pre_only:
            print("[执行] 闭合夹爪")
            live_arm.move_one("gripper", int(cfg["touch"]["gripper_close_pos"]), speed=speed, acc=acc)
            time.sleep(0.3)
        print("[执行] 返回 Home")
        live_arm.move_positions(cfg["arm"]["home_positions"], speed=speed, acc=acc)
    finally:
        bus.close()


def approach_base_if_requested(cfg: Dict[str, Any], args: argparse.Namespace) -> None:
    """按固定小步让底盘靠近目标。

    这是“远距离目标 -> 底盘先靠近 -> 腕部相机近距离定位 -> 机械臂触碰”的第一段。
    当前版本不假装有全局深度：靠近几步由参数控制，随后必须重新拍照定位。
    """

    approach_cfg = cfg.get("base", {}).get("approach", {})
    steps = int(args.approach_steps if args.approach_steps is not None else approach_cfg.get("steps", 0))
    if steps <= 0:
        return
    if args.reuse_last_result:
        raise RuntimeError("--approach-steps 会改变机器人位置，不能和 --reuse-last-result 同时使用。")

    motion = args.approach_motion or str(approach_cfg.get("motion", "forward"))
    speed = int(args.approach_speed if args.approach_speed is not None else approach_cfg.get("speed", 260))
    duration = float(
        args.approach_duration if args.approach_duration is not None else approach_cfg.get("duration_sec", 0.45)
    )
    settle = float(approach_cfg.get("settle_sec", 0.25))

    if not args.yes:
        input(
            f"准备底盘靠近：motion={motion}, speed={speed}, duration={duration}s, steps={steps}。"
            "确认地面安全后按 Enter；取消请 Ctrl+C..."
        )

    bus = SerialServoBus(
        port=cfg["serial"]["port"],
        baudrate=int(cfg["serial"]["baudrate"]),
        timeout_sec=float(cfg["serial"]["timeout_sec"]),
    )
    try:
        base = OmniBase(cfg["base"], bus=bus)
        for index in range(steps):
            print(f"[底盘靠近] 第 {index + 1}/{steps} 步：{motion} speed={speed} duration={duration}s")
            base.drive_motion(motion, speed=speed, duration_sec=duration)
            time.sleep(settle)
        base.stop()
    finally:
        bus.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--instruction", required=True, help="自然语言目标，例如：红色盒子、桌上的开关、蓝色杯子。")
    parser.add_argument("--num-views", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="只定位和生成动作，不执行最终触碰。")
    parser.add_argument("--execute", action="store_true", help="执行最终触碰动作。")
    parser.add_argument("--pre-only", action="store_true", help="只移动到预触碰位后返回 Home，不下探触碰。用于首次安全验证。")
    parser.add_argument("--grasp", action="store_true", help="触碰后闭合夹爪，尝试夹取。")
    parser.add_argument("--no-motion", action="store_true", help="不移动腕部相机，只用当前姿态拍一张。只能用于调试 VLM 选点。")
    parser.add_argument("--reuse-last-result", action="store_true", help="复用上一次 generic_target_result.json，不重新拍照定位。")
    parser.add_argument("--approach-steps", type=int, default=None, help="触碰前先让底盘靠近目标的小步数，例如 2 或 3。")
    parser.add_argument("--approach-motion", default="", help="底盘靠近动作，默认 forward；若方向反了可用 backward。")
    parser.add_argument("--approach-speed", type=int, default=None, help="底盘靠近速度 raw，默认读取 config。")
    parser.add_argument("--approach-duration", type=float, default=None, help="每步底盘靠近持续秒数，默认读取 config。")
    parser.add_argument("--approach-only", action="store_true", help="只执行底盘靠近，不做视觉定位和机械臂动作。")
    parser.add_argument("--camera-device", default="", help="临时覆盖 config.yaml 的 camera.device，例如 /dev/video0 或 /dev/video2。")
    parser.add_argument("--camera-rotate", type=int, default=None, help="临时覆盖 camera.rotate_deg，例如 -90。")
    parser.add_argument("--allow-large-motion", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    if args.execute and args.dry_run:
        raise RuntimeError("--execute 和 --dry-run 不能同时使用。")

    cfg = load_config(args.config)
    if args.camera_device:
        cfg["camera"]["device"] = args.camera_device
    if args.camera_rotate is not None:
        cfg["camera"]["rotate_deg"] = args.camera_rotate
    calibration = load_calibration_bundle(cfg)
    target_cfg = cfg.get("target_localization", {})
    out_dir = ensure_dir(Path(cfg["paths"].get("generic_touch_dir", "target_positioning_output/generic_touch")))
    arm = SO101Arm(cfg["arm"])
    taskbook_arm = TaskbookSO101Adapter(cfg["arm"])

    approach_base_if_requested(cfg, args)
    if args.approach_only:
        print("approach-only：底盘靠近完成，未执行视觉定位/触碰。")
        return

    if args.reuse_last_result:
        result_path = out_dir / "generic_target_result.json"
        if not result_path.exists():
            raise RuntimeError(f"找不到上一次定位结果：{result_path}")
        last = load_json(result_path)
        pre_positions = last.get("pre_touch_positions")
        touch_positions = last.get("touch_positions")
        if not pre_positions or not touch_positions:
            raise RuntimeError(f"{result_path} 缺少 pre_touch_positions / touch_positions。")
        print("复用上一次定位结果：", result_path)
        print("目标 base 坐标 m:", [round(float(v), 4) for v in last.get("target_base_xyz_m", [])])
        print("平均射线残差 m:", round(float(last.get("ray_residual_m", -1)), 4))
        print("预触碰 raw:", pre_positions)
        print("触碰 raw:", touch_positions)
        validate_servo_motion(cfg, touch_positions, args.allow_large_motion)
        if args.dry_run or not args.execute:
            print("未执行动作。加 --execute 可直接复用该结果执行。")
            return
        execute_touch_positions(cfg, pre_positions, touch_positions, args.grasp, args.pre_only, args.yes)
        return

    poses = target_cfg.get("view_poses", [cfg["arm"]["home_positions"]])
    if args.no_motion:
        poses = [cfg["arm"]["home_positions"]]
    else:
        poses = poses[: max(1, int(args.num_views))]

    observations = []
    bus = None
    if not args.no_motion:
        bus = SerialServoBus(
            port=cfg["serial"]["port"],
            baudrate=int(cfg["serial"]["baudrate"]),
            timeout_sec=float(cfg["serial"]["timeout_sec"]),
        )
        arm = SO101Arm(cfg["arm"], bus=bus)

    try:
        with Camera(cfg["camera"]) as camera:
            for index, pose in enumerate(poses):
                print(f"\n[视角 {index + 1}/{len(poses)}] pose={pose}")
                if bus is not None:
                    if target_cfg.get("require_enter_before_each_view", True) and not args.yes:
                        input("确认目标固定、机械臂路径安全后按 Enter 采集该视角；取消请 Ctrl+C...")
                    arm.move_positions(
                        pose,
                        speed=int(target_cfg.get("servo_speed", 260)),
                        acc=int(target_cfg.get("servo_acc", 12)),
                    )
                    time.sleep(float(target_cfg.get("settle_sec", 0.45)))

                frame = camera.read()
                image_path = out_dir / f"view_{index:02d}.jpg"
                cv2.imwrite(str(image_path), frame)

                selection = call_vlm_target_selector(frame, args.instruction, cfg)
                print("VLM 选点：", selection)
                if not selection.get("visible") or not selection.get("point_original"):
                    continue
                confidence = float(selection.get("confidence", 0.0))
                if confidence < 0.35:
                    print(f"跳过低置信度观测 confidence={confidence:.2f}")
                    continue

                u, v = [float(x) for x in selection["point_original"]]
                height, width = frame.shape[:2]
                if not (0 <= u < width and 0 <= v < height):
                    print(f"跳过越界像素 point={(u, v)} image={(width, height)}")
                    continue

                debug = frame.copy()
                if selection.get("bbox"):
                    x1, y1, x2, y2 = [int(round(float(x))) for x in selection["bbox"]]
                    cv2.rectangle(debug, (x1, y1), (x2, y2), (0, 220, 255), 2)
                cv2.circle(debug, (int(round(u)), int(round(v))), 6, (255, 255, 255), -1)
                cv2.imwrite(str(out_dir / f"view_{index:02d}_selected.jpg"), debug)

                base_T_link = taskbook_arm.base_T_reference_link(pose, calibration.reference_link)
                base_T_camera = base_T_link @ calibration.link_T_camera
                ray_camera = undistorted_pixel_ray((u, v), calibration.camera_matrix, calibration.dist_coeffs)
                origin, direction = ray_in_base(base_T_camera, ray_camera)
                observations.append(
                    {
                        "view_index": index,
                        "image_path": str(image_path),
                        "positions": pose,
                        "selection": selection,
                        "ray_origin_base": origin.tolist(),
                        "ray_direction_base": direction.tolist(),
                    }
                )
    finally:
        if bus is not None:
            bus.close()

    min_obs = int(target_cfg.get("min_observations", 2))
    if len(observations) < min_obs:
        save_json(out_dir / "generic_target_failed.json", {"instruction": args.instruction, "observations": observations})
        raise RuntimeError(f"有效 VLM 观测只有 {len(observations)} 个，少于 {min_obs} 个。请调整目标位置/光照后重试。")

    rays = [
        (np.asarray(obs["ray_origin_base"], dtype=np.float64), np.asarray(obs["ray_direction_base"], dtype=np.float64))
        for obs in observations
    ]
    target_base, residual, distances = triangulate_rays(rays)
    reach = float(np.linalg.norm(target_base[:2]))
    result = {
        "instruction": args.instruction,
        "reference_link": calibration.reference_link,
        "target_base_xyz_m": target_base.tolist(),
        "ray_residual_m": residual,
        "ray_distances_m": distances,
        "reach_m": reach,
        "observations": observations,
    }

    print("\n========== 通用目标定位结果 ==========")
    print("目标 base 坐标 m:", [round(float(v), 4) for v in target_base])
    print("平均射线残差 m:", round(residual, 4))
    print("水平 reach m:", round(reach, 4))

    if residual > float(target_cfg.get("max_ray_residual_m", 0.055)):
        save_json(out_dir / "generic_target_result.json", result)
        raise RuntimeError(
            f"多视角射线残差过大：{residual:.3f}m。"
            "这通常说明 VLM 选错目标、手眼标定不准，或目标在采样过程中移动了。"
        )
    if reach > float(target_cfg.get("max_reach_m", cfg["touch"].get("max_reach_m", 0.24))):
        save_json(out_dir / "generic_target_result.json", result)
        raise RuntimeError(f"目标超出机械臂安全触碰范围：reach={reach:.3f}m。")
    if target_base[2] < float(target_cfg.get("z_floor_m", 0.0)) or target_base[2] > float(target_cfg.get("z_ceiling_m", 0.18)):
        save_json(out_dir / "generic_target_result.json", result)
        raise RuntimeError(f"目标 z={target_base[2]:.3f}m 超出安全高度范围，请检查标定或选点。")

    pre_target = target_base.copy()
    pre_target[2] += float(cfg["touch"].get("pre_touch_offset_m", 0.035))
    touch_target = target_base.copy()
    touch_target[2] += float(cfg["touch"].get("touch_depth_m", 0.025))
    pre_positions, pre_ik_error = taskbook_arm.solve_raw_positions(pre_target, cfg["arm"]["home_positions"])
    touch_positions, touch_ik_error = taskbook_arm.solve_raw_positions(touch_target, pre_positions)
    validate_servo_motion(cfg, touch_positions, args.allow_large_motion)
    result["pre_touch_positions"] = pre_positions
    result["touch_positions"] = touch_positions
    result["taskbook_so101_ik"] = {
        "enabled": True,
        "runtime": str(taskbook_arm.runtime_dir),
        "pre_ik_error_m": pre_ik_error,
        "touch_ik_error_m": touch_ik_error,
    }
    save_json(out_dir / "generic_target_result.json", result)
    print("预触碰 raw:", pre_positions)
    print("触碰 raw:", touch_positions)
    print("SO101 IK 误差 m:", {"pre": round(pre_ik_error, 4), "touch": round(touch_ik_error, 4)})
    print("结果已保存:", out_dir / "generic_target_result.json")

    if args.dry_run or not args.execute:
        print("未执行最终触碰。确认上面的坐标/残差/关节变化合理后，再加 --execute。")
        return

    execute_touch_positions(cfg, pre_positions, touch_positions, args.grasp, args.pre_only, args.yes)


if __name__ == "__main__":
    main()

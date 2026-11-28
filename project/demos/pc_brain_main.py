"""PC 主脑模式入口。

这个入口把大模型和视觉推理全部放在 PC 上运行，树莓派只作为硬件执行器：

PC:
    AudioAgent / VisionAgent / ControlAgent(remote) / Orchestrator

Raspberry Pi:
    demos/robot_exec_server.py

运行前先在树莓派启动：
    conda activate lerobot
    cd ~/project
    python demos/robot_exec_server.py --host 0.0.0.0 --port 8788

PC 端运行：
    cd D:\\study\\A\\project
    python demos\\pc_brain_main.py --robot-url http://172.30.65.115:8788
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def load_dotenv_if_available() -> None:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path)
    except ImportError:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv_if_available()

from audio_agent.audio_agent import AudioAgent  # noqa: E402
from control_agent.control_agent import ControlAgent  # noqa: E402
from orchestrator.orchestrator import Orchestrator  # noqa: E402
from vision_agent.vision_agent import VisionAgent  # noqa: E402


def load_config() -> Dict[str, Any]:
    if yaml is None:
        raise RuntimeError("缺少 PyYAML，请先安装 pyyaml。")
    with (PROJECT_ROOT / "configs" / "config.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(config: Dict[str, Any]) -> None:
    level_name = config.get("system", {}).get("log_level", "INFO")
    logging.basicConfig(
        level=getattr(logging, str(level_name).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def apply_pc_brain_overrides(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """把普通 config.yaml 转成 PC 主脑配置。"""

    config["system"]["hardware_mode"] = False
    config["system"]["loop_hz"] = args.loop_hz
    config.setdefault("robot_exec", {})
    config["robot_exec"].update(
        {
            "enabled": True,
            "base_url": args.robot_url.rstrip("/"),
            "timeout_sec": args.robot_timeout,
            "use_remote_vision": True,
            "use_remote_control": True,
        }
    )

    config["audio"]["input_mode"] = args.input_mode
    if args.tts_backend:
        config["audio"]["tts_backend"] = args.tts_backend
    # PC 自己发声，不需要再把 TTS 音频发给 PC 接收器。
    config["audio"].setdefault("remote_player", {})["enabled"] = False

    # PC 算力更强，优先用本地 YOLO；如果未安装 ultralytics，VisionAgent 会按已有逻辑 fallback。
    if args.detector:
        config["vision"].setdefault("detector", {})["backend"] = args.detector
    config["vision"].setdefault("detector", {})["allow_mock_fallback"] = False
    config["vision"]["default_camera"] = args.default_camera
    apply_turbo_speed_profile(config)
    return config


def apply_turbo_speed_profile(config: Dict[str, Any]) -> None:
    """PC 主脑模式固定使用 turbo 速度预设。

    树莓派全量运行时为了省算力和稳态，配置偏保守；PC 主脑模式下模型在 PC 上跑，
    底盘动作可以更果断一些。这里仍然保留 bounded step，而不是长时间盲动。
    """

    base_cfg = config["control"]["base"]
    align_cfg = base_cfg.setdefault("touch_align", {})
    serial_base = config["control"].setdefault("serial_base", {})

    base_cfg["max_linear_speed"] = 0.36
    base_cfg["max_angular_speed"] = 0.70
    base_cfg["manual_motion_speed"] = 430
    base_cfg["manual_motion_duration_sec"] = 0.60
    base_cfg["min_follow_linear_speed"] = 0.20
    align_cfg["iterations"] = 22
    align_cfg["lateral_enabled"] = False
    align_cfg["force_wrist_min_bbox_height_ratio"] = 0.22
    align_cfg["force_wrist_center_error_px"] = 190
    align_cfg["approach_speed"] = 360
    align_cfg["approach_duration_sec"] = 0.38
    align_cfg["rotate_speed"] = 170
    align_cfg["rotate_duration_sec"] = 0.28
    align_cfg["lateral_speed"] = 290
    align_cfg["lateral_duration_sec"] = 0.34
    align_cfg["proceed_to_wrist_when_visible"] = True
    align_cfg["sleep_sec"] = 0.05
    serial_base["acceleration"] = max(int(serial_base.get("acceleration", 40)), 95)


def detector_preflight(config: Dict[str, Any], vision: VisionAgent, warmup: bool) -> Dict[str, Any]:
    """确认 PC 主脑侧视觉后端是否真的可用。"""

    detector_cfg = config.get("vision", {}).get("detector", {})
    backend = str(detector_cfg.get("backend", ""))
    result: Dict[str, Any] = {
        "backend": backend,
        "mock_fallback": bool(detector_cfg.get("allow_mock_fallback", False)),
        "remote_vision": bool(config.get("robot_exec", {}).get("use_remote_vision", False)),
    }

    if backend == "yolo":
        model_name = str(detector_cfg.get("yolo_model", "yolov8n.pt"))
        result["model"] = model_name
        try:
            from ultralytics import YOLO  # noqa: F401

            result["ultralytics"] = "ok"
            if warmup:
                vision._get_yolo_model()
                result["warmup"] = "loaded"
        except Exception as exc:
            result["ultralytics"] = f"failed: {exc}"
    elif backend == "opencv_yolo":
        model_path = Path(str(detector_cfg.get("onnx_model", "yolov8n.onnx")))
        if not model_path.is_absolute():
            model_path = PROJECT_ROOT / model_path
        result["model"] = str(model_path)
        result["model_exists"] = model_path.exists()
        try:
            import cv2  # noqa: F401

            result["opencv"] = "ok"
            if warmup:
                vision._get_opencv_yolo_net()
                result["warmup"] = "loaded"
        except Exception as exc:
            result["opencv"] = f"failed: {exc}"
    else:
        result["note"] = "该 detector 不是 YOLO。"
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="JARVIS PC brain mode")
    parser.add_argument("--robot-url", default="http://172.30.65.115:8788")
    parser.add_argument("--robot-timeout", type=float, default=30.0)
    parser.add_argument("--input-mode", choices=["terminal", "microphone"], default="terminal")
    parser.add_argument("--tts-backend", default="")
    parser.add_argument("--detector", choices=["yolo", "opencv_yolo", "opencv_face", "mock_open_vocab"], default="yolo")
    parser.add_argument("--default-camera", choices=["front", "wrist"], default="front")
    parser.add_argument("--loop-hz", type=float, default=6.0)
    parser.add_argument("--no-detector-warmup", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = apply_pc_brain_overrides(load_config(), args)
    setup_logging(config)

    audio = AudioAgent(config)
    vision = VisionAgent(config)
    control = ControlAgent(config)
    detector_status = detector_preflight(config, vision, warmup=not args.no_detector_warmup)
    orchestrator = Orchestrator(config=config, audio=audio, vision=vision, control=control)

    print("\n========== JARVIS PC Brain Mode ==========")
    print(f"树莓派执行器：{args.robot_url}")
    print("PC 负责：ASR/LLM/VLM/YOLO/调度/TTS")
    print("树莓派负责：前视/腕部拍照、底盘、机械臂、夹爪")
    print(f"视觉后端：{detector_status}")
    print("速度模式：turbo")
    print("可输入：你看到了什么 / 跟着我 / 往前走一点 / 碰一下瓶子 / 夹起瓶子 / 把瓶子拿过来")
    print("输入 exit / quit 退出。")
    print("==========================================\n")

    try:
        while True:
            user_text = audio.listen()
            if not user_text:
                continue
            if user_text.lower() in {"exit", "quit"}:
                audio.speak("已退出 JARVIS PC 主脑模式。")
                break
            orchestrator.run_once(user_text)
    except KeyboardInterrupt:
        audio.speak("收到中断，JARVIS 已停止。")
    finally:
        control.stop_base()
        control.release()
        vision.release()


if __name__ == "__main__":
    main()

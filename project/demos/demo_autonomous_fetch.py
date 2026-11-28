"""
JARVIS 视觉伺服版自主取物演示。

它不是 SLAM/全局导航，而是课程演示可控版：
1. 前视相机找人并短距离靠近；
2. 底盘原地小角度扫视，寻找目标；
3. 可选根据前视 bbox 做几步靠近/对准；
4. 调用 jarvis_target_positioning 的多视角定位 + calibrated grasp；
5. 再次寻找人并短距离靠近。

运行前提：
- ~/project 为主项目；
- ~/jarvis_target_positioning 已完成 taskbook_status.py，且有 >=3 个实体触碰 IK 样本；
- 目标放在已标定工作区附近；
- 场地空旷，异常时立刻断驱动板电源。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audio_agent.audio_agent import AudioAgent  # noqa: E402
from control_agent.control_agent import ControlAgent  # noqa: E402
from demos.main_demo import load_dotenv_if_available  # noqa: E402
from vision_agent.vision_agent import VisionAgent  # noqa: E402


LOGGER = logging.getLogger("demo_autonomous_fetch")


def load_config() -> Dict[str, Any]:
    config_path = PROJECT_ROOT / "configs" / "config.yaml"
    if yaml is None:
        raise RuntimeError("缺少 PyYAML，请先安装 pyyaml。")
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def setup_logging(config: Dict[str, Any]) -> None:
    level_name = config.get("system", {}).get("log_level", "INFO")
    logging.basicConfig(
        level=getattr(logging, level_name.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


class AutonomousFetchDemo:
    def __init__(self, config: Dict[str, Any], args: argparse.Namespace):
        self.config = config
        self.args = args
        self.audio = AudioAgent(config)
        self.vision = VisionAgent(config)
        self.control: Optional[ControlAgent] = ControlAgent(config)
        self.events: list[Dict[str, Any]] = []
        self.started_at_ms = int(time.time() * 1000)

    def record_event(self, phase: str, detail: Dict[str, Any]) -> None:
        event = {
            "time_sec": round(time.time(), 3),
            "phase": phase,
            "detail": detail,
        }
        self.events.append(event)
        image_path = detail.get("image_path")
        if image_path:
            print(f"[DEBUG IMAGE] {phase}: {image_path}")

    def close(self) -> None:
        if self.control is not None:
            try:
                self.control.stop_base()
            finally:
                self.control.release()
                self.control = None
        self.vision.release()

    def reset_control(self) -> None:
        if self.control is not None:
            self.control.release()
        self.control = ControlAgent(self.config)

    def reset_vision(self) -> None:
        self.vision.release()
        self.vision = VisionAgent(self.config)

    def speak(self, text: str) -> None:
        print(f"[JARVIS] {text}")
        if not self.args.no_tts:
            self.audio.speak(text)

    def require_control(self) -> ControlAgent:
        if self.control is None:
            self.reset_control()
        assert self.control is not None
        return self.control

    def approach_visual_target(
        self,
        target: str,
        steps: int,
        camera_name: str = "front",
        min_conf: float = 0.25,
        stop_when_aligned: bool = False,
        require_aligned: bool = False,
    ) -> bool:
        """基于 bbox 的短步视觉伺服靠近/对准。"""

        control = self.require_control()
        ok_seen = False
        aligned = False
        for step in range(steps):
            observation = self.vision.locate_target(target, camera_name=camera_name)
            LOGGER.info("视觉靠近 target=%s step=%d observation=%s", target, step, observation)
            self.record_event(
                "approach",
                {
                    "target": target,
                    "step": step,
                    "camera": camera_name,
                    "visible": observation.visible,
                    "confidence": observation.confidence,
                    "bbox": observation.bbox,
                    "center_uv": observation.center_uv,
                    "image_path": observation.image_path,
                    "reason": observation.reason,
                },
            )
            if not observation.visible or observation.confidence < min_conf:
                control.stop_base()
                time.sleep(self.args.step_sleep)
                continue
            ok_seen = True
            status = control.approach_target_bbox(observation)
            LOGGER.info("视觉靠近 target=%s step=%d status=%s", target, step, status)
            self.record_event("base_motion", {"target": target, "step": step, "status": status.detail})
            if stop_when_aligned and status.detail.get("aligned_center") and status.detail.get("aligned_size"):
                control.stop_base()
                aligned = True
                return True
            time.sleep(self.args.step_sleep)
        control.stop_base()
        return aligned if require_aligned else ok_seen

    def scan_for_target(self, target: str) -> bool:
        """原地扫视寻找目标。"""

        control = self.require_control()
        for scan_idx in range(self.args.scan_steps):
            observation = self.vision.locate_target(target, camera_name="front")
            LOGGER.info("扫视 target=%s step=%d observation=%s", target, scan_idx, observation)
            self.record_event(
                "scan",
                {
                    "target": target,
                    "step": scan_idx,
                    "visible": observation.visible,
                    "confidence": observation.confidence,
                    "bbox": observation.bbox,
                    "center_uv": observation.center_uv,
                    "image_path": observation.image_path,
                    "reason": observation.reason,
                },
            )
            if observation.visible and observation.confidence >= self.args.min_confidence:
                control.stop_base()
                return True
            control.drive_base_motion(
                motion=self.args.scan_motion,
                speed=self.args.scan_speed,
                duration_sec=self.args.scan_duration,
            )
            time.sleep(self.args.step_sleep)
        control.stop_base()
        return False

    def release_hardware_for_subprocess(self) -> None:
        """释放串口和摄像头，避免目标定位包无法打开硬件资源。"""

        if self.control is not None:
            self.control.stop_base()
            self.control.release()
            self.control = None
        self.vision.release()

    def run_target_positioning_command(self, command: list[str]) -> None:
        target_root = Path(self.args.target_positioning_dir).expanduser()
        if not target_root.exists():
            raise RuntimeError(f"目标定位目录不存在：{target_root}")
        LOGGER.info("运行目标定位命令：%s cwd=%s", " ".join(command), target_root)
        print("[RUN]", " ".join(command))
        self.record_event("subprocess", {"cwd": str(target_root), "command": command})
        subprocess.run(command, cwd=str(target_root), check=True)

    def save_run_log(self) -> str:
        output_dir = PROJECT_ROOT / "fetch_debug"
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"fetch_{self.started_at_ms}.json"
        payload = {
            "target": self.args.target,
            "grasp": bool(self.args.grasp),
            "events": self.events,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[FETCH DEBUG LOG] {path}")
        return str(path)

    def locate_and_grasp_target(self) -> None:
        self.release_hardware_for_subprocess()
        env_key = os.getenv("ARK_API_KEY", "")
        if not env_key:
            LOGGER.warning("未检测到 ARK_API_KEY，VLM 目标定位可能失败。")

        self.run_target_positioning_command(
            [
                sys.executable,
                "run_generic_visual_touch.py",
                "--instruction",
                self.args.target,
                "--dry-run",
                "--num-views",
                str(self.args.target_views),
                "--camera-device",
                self.args.wrist_camera,
                "--camera-rotate",
                str(self.args.wrist_rotate),
                "--allow-large-motion",
                "--yes",
            ]
        )
        if self.args.dry_run_grasp:
            self.speak("dry-run-grasp 已启用：已完成腕部定位预演，不执行机械臂夹取。")
            self.reset_vision()
            self.reset_control()
            return

        grasp_cmd = [
            sys.executable,
            "execute_calibrated_touch.py",
            "--max-sample-distance",
            str(self.args.max_sample_distance),
            "--yes",
        ]
        if self.args.grasp:
            grasp_cmd.append("--grasp")
        if self.args.allow_far_sample:
            grasp_cmd.append("--allow-far-sample")
        self.run_target_positioning_command(grasp_cmd)
        self.reset_vision()
        self.reset_control()

    def run(self) -> None:
        self.speak("开始视觉伺服版取物演示。请保持场地空旷。")
        if self.args.approach_person_steps > 0:
            self.speak("我先寻找你并靠近。")
            seen_person = self.approach_visual_target(
                "person",
                steps=self.args.approach_person_steps,
                min_conf=self.args.min_confidence,
                stop_when_aligned=False,
            )
            self.speak("我看到你了。" if seen_person else "我暂时没有稳定看到你。")

        self.speak(f"我开始扫视寻找{self.args.target}。")
        found_target = self.scan_for_target(self.args.target)
        if not found_target:
            self.speak(f"我没有稳定找到{self.args.target}，停止演示。")
            return
        self.speak(f"我看到{self.args.target}了。")

        if self.args.approach_target_steps > 0:
            self.speak(f"我先靠近并对准{self.args.target}。")
            target_ready = self.approach_visual_target(
                self.args.target,
                steps=self.args.approach_target_steps,
                min_conf=self.args.min_confidence,
                stop_when_aligned=True,
                require_aligned=self.args.require_target_aligned,
            )
            if not target_ready and self.args.require_target_aligned:
                self.speak(f"我看到了{self.args.target}，但还没有靠近到腕部相机可操作距离，先停止取物。")
                return
            if not target_ready:
                self.speak(f"我看到了{self.args.target}，但前视没有完全对齐；我继续尝试腕部定位和执行。")

        self.speak(f"我将使用腕部相机定位并{'夹取' if self.args.grasp else '触碰'}{self.args.target}。")
        self.locate_and_grasp_target()
        self.speak(f"{self.args.target}操作完成。")

        if self.args.return_person_steps > 0:
            self.speak("我重新寻找你并回来。")
            seen_person = self.approach_visual_target(
                "person",
                steps=self.args.return_person_steps,
                min_conf=self.args.min_confidence,
                stop_when_aligned=False,
            )
            self.speak("我回到你附近了。" if seen_person else "我没有稳定看到你，已停止。")
        self.speak("演示流程结束。")


def main() -> None:
    parser = argparse.ArgumentParser(description="JARVIS visual-servo autonomous fetch demo")
    parser.add_argument("--target", default="瓶子")
    parser.add_argument("--grasp", action="store_true")
    parser.add_argument("--no-tts", action="store_true")
    parser.add_argument("--target-positioning-dir", default=str(Path.home() / "jarvis_target_positioning"))
    parser.add_argument("--wrist-camera", default="/dev/video0")
    parser.add_argument("--wrist-rotate", type=int, default=-90)
    parser.add_argument("--target-views", type=int, default=4)
    parser.add_argument("--dry-run-grasp", action="store_true", help="只跑目标定位，不执行真实触碰/夹取。")
    parser.add_argument("--min-confidence", type=float, default=0.25)
    parser.add_argument("--approach-person-steps", type=int, default=4)
    parser.add_argument("--return-person-steps", type=int, default=4)
    parser.add_argument("--approach-target-steps", type=int, default=20)
    parser.add_argument("--require-target-aligned", action="store_true", help="保守模式：前视未达到近场阈值就停止，不继续腕部定位。")
    parser.add_argument("--scan-steps", type=int, default=12)
    parser.add_argument("--scan-motion", choices=["rotate_cw", "rotate_ccw"], default="rotate_cw")
    parser.add_argument("--scan-speed", type=int, default=90)
    parser.add_argument("--scan-duration", type=float, default=0.35)
    parser.add_argument("--step-sleep", type=float, default=0.2)
    parser.add_argument("--max-sample-distance", type=float, default=0.08)
    parser.add_argument("--allow-far-sample", action="store_true")
    args = parser.parse_args()

    load_dotenv_if_available()
    config = load_config()
    # 演示脚本始终通过命令行参数输入，不从麦克风阻塞。
    config.setdefault("audio", {})["input_mode"] = "terminal"
    setup_logging(config)

    demo = AutonomousFetchDemo(config, args)
    try:
        demo.run()
    finally:
        demo.save_run_log()
        demo.close()


if __name__ == "__main__":
    main()

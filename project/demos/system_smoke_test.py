"""
JARVIS 系统级软件自检。

目的：
- 验证最终交付不是单个 demo，而是统一的 multi-agent 主流程。
- 在没有机器人硬件时，用 Mock/离线模式跑通课程要求的核心意图分发。

运行：
    python demos/system_smoke_test.py

该脚本不会移动真实机器人：
- 强制 hardware_mode=false；
- 强制 terminal/mock 输入；
- 关闭 VLM，避免自检依赖网络和摄像头；
- 使用离线 Mock LLM，验证 Orchestrator 调度链路。
"""

from __future__ import annotations

import copy
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audio_agent.audio_agent import AudioAgent  # noqa: E402
from control_agent.control_agent import ControlAgent  # noqa: E402
from orchestrator.orchestrator import Orchestrator  # noqa: E402
from vision_agent.vision_agent import VisionAgent  # noqa: E402


def load_config() -> Dict[str, Any]:
    config_path = PROJECT_ROOT / "configs" / "config.yaml"
    if yaml is None:
        raise RuntimeError("缺少 PyYAML，请先安装 pyyaml。")
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def build_mock_config() -> Dict[str, Any]:
    config = copy.deepcopy(load_config())
    config.setdefault("system", {})["hardware_mode"] = False
    config.setdefault("system", {})["log_level"] = "INFO"
    config.setdefault("audio", {})["input_mode"] = "terminal"
    config.setdefault("audio", {})["tts_backend"] = "print"
    config.setdefault("llm", {})["api_key_env"] = "JARVIS_NO_REAL_KEY_FOR_SMOKE_TEST"
    config.setdefault("llm", {})["enable_offline_mock"] = True
    config.setdefault("vision", {}).setdefault("vlm", {})["enabled"] = False
    config.setdefault("vision", {}).setdefault("detector", {})["allow_mock_fallback"] = True
    config["vision"]["mock_image_path"] = ""
    return config


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    config = build_mock_config()
    audio = AudioAgent(config)
    vision = VisionAgent(config)
    control = ControlAgent(config)
    orchestrator = Orchestrator(config=config, audio=audio, vision=vision, control=control)

    commands: List[str] = [
        "你现在看到了什么",
        "往前走一点",
        "跟着我",
        "碰一下瓶子",
        "夹起瓶子",
        "把瓶子拿过来",
    ]

    print("========== JARVIS System Smoke Test ==========")
    try:
        for command in commands:
            print(f"\n[TEST COMMAND] {command}")
            orchestrator.run_once(command)
        print("\n[OK] JARVIS 主系统软件自检通过：场景问答、底盘动作、跟随、触碰、夹取、取物入口均可调度。")
    finally:
        control.stop_base()
        control.release()
        vision.release()


if __name__ == "__main__":
    main()

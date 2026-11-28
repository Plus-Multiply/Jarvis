"""
JARVIS 麦克风 ASR 测试脚本

用法：
    python demos/test_asr_mic.py --list-devices
    python demos/test_asr_mic.py
    python demos/test_asr_mic.py --device 1
    python demos/test_asr_mic.py --repeat

说明：
- 只测试麦克风输入和 sherpa-onnx ASR，不启动视觉、底盘、机械臂。
- 需要 config.yaml 中的 audio.sherpa_onnx 模型路径正确。
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from audio_agent.audio_agent import AudioAgent  # noqa: E402
from demos.main_demo import load_config  # noqa: E402


def list_devices() -> None:
    """打印本机音频设备。"""

    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("缺少 sounddevice，请先安装：python -m pip install sounddevice") from exc

    print("========== Audio Devices ==========")
    print(sd.query_devices())
    print("===================================")


def main() -> None:
    parser = argparse.ArgumentParser(description="JARVIS 麦克风 ASR 测试")
    parser.add_argument("--list-devices", action="store_true", help="列出可用音频输入/输出设备")
    parser.add_argument("--device", type=int, default=None, help="指定 sounddevice 输入设备 ID")
    parser.add_argument("--repeat", action="store_true", help="循环识别，按 Ctrl+C 退出")
    args = parser.parse_args()

    if args.list_devices:
        list_devices()
        return

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    config = load_config()
    config["system"]["hardware_mode"] = True
    if args.device is not None:
        config["audio"]["input_device"] = args.device

    agent = AudioAgent(config)
    print("========== JARVIS Mic ASR Test ==========")
    print("请说一句话。识别完成后会打印文本。")
    print("如果长时间没有反应，请先用 --list-devices 查看麦克风设备。")
    print("=========================================")

    try:
        while True:
            text = agent.listen()
            print(f"[ASR 识别结果] {text}")
            if not args.repeat:
                break
            print("\n继续说下一句，按 Ctrl+C 退出。")
    except KeyboardInterrupt:
        print("\n已退出麦克风 ASR 测试。")


if __name__ == "__main__":
    main()
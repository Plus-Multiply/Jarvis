"""
JARVIS TTS 语音回复测试脚本

用法：
    python demos/test_tts.py
    python demos/test_tts.py "你好，我是 JARVIS。"
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from audio_agent.audio_agent import AudioAgent  # noqa: E402
from demos.main_demo import load_config  # noqa: E402


def main() -> None:
    config = load_config()
    # 即使 system.hardware_mode=false，也强制测试语音输出。
    config.setdefault("audio", {})["speak_in_software_mode"] = True
    text = " ".join(sys.argv[1:]).strip() or "你好，我是 JARVIS。语音回复模块已经启动。"
    agent = AudioAgent(config)
    agent.speak(text)


if __name__ == "__main__":
    main()
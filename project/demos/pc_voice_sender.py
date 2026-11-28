"""
JARVIS PC 语音发送器。

用途：
1. 在电脑端持续监听麦克风；
2. 使用本项目 AudioAgent 的 sherpa-onnx ASR 转文字；
3. 把识别出的文本发送给树莓派指令服务。

电脑端运行：
    python demos/pc_voice_sender.py

树莓派端需要先运行：
    conda activate lerobot
    cd ~/project
    export JARVIS_REMOTE_AUDIO_URL=http://10.54.36.138:8765/play
    python demos/robot_command_server.py --host 0.0.0.0 --port 8777
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from pathlib import Path
from urllib import error, request

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audio_agent.audio_agent import AudioAgent  # noqa: E402
from demos.main_demo import load_dotenv_if_available  # noqa: E402


LOGGER = logging.getLogger("pc_voice_sender")


def load_config() -> dict:
    config_path = PROJECT_ROOT / "configs" / "config.yaml"
    with config_path.open("r", encoding="utf-8") as file:
        if yaml is None:
            raise RuntimeError("缺少 PyYAML，请先安装 pyyaml。")
        return yaml.safe_load(file)


def post_command(url: str, text: str, timeout_sec: float) -> dict:
    payload = json.dumps({"text": text}, ensure_ascii=False).encode("utf-8")
    req = request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="JARVIS PC voice sender")
    parser.add_argument("--url", default="http://10.54.36.115:8777/command")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    load_dotenv_if_available()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    config = copy.deepcopy(load_config())
    config.setdefault("system", {})["hardware_mode"] = True
    config.setdefault("audio", {})["input_mode"] = "microphone"
    # PC 端只负责听，不负责本地说话；树莓派会通过远程音频接收器让电脑播放回复。
    config["audio"]["tts_backend"] = "print"

    audio = AudioAgent(config)

    print("========== JARVIS PC Voice Sender ==========")
    print(f"目标服务：{args.url}")
    print("直接说任务指令。Ctrl+C 退出。")
    print("============================================")

    try:
        while True:
            text = audio.listen().strip()
            if not text:
                continue
            print(f"[ASR] {text}")
            try:
                result = post_command(args.url, text, args.timeout)
                print("[发送结果]", result)
            except error.URLError as exc:
                print(f"[发送失败] 无法连接树莓派服务：{exc}")
            except TimeoutError:
                print("[发送失败] 等待树莓派执行超时。")
            except Exception as exc:
                print(f"[发送失败] {exc}")
    except KeyboardInterrupt:
        print("\n已退出语音发送器。")


if __name__ == "__main__":
    main()

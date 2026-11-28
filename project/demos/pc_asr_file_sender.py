"""
JARVIS PC 语音文件指令发送器。

用途：
在不方便开口说话时，用本地 mp3/wav 语音文件模拟“语音输入”：

    语音文件 -> sherpa-onnx ASR -> 文本 -> HTTP 发给树莓派 JARVIS

电脑端运行示例：
    python demos/pc_asr_file_sender.py --url http://raspberrypi.local:8777/command --audio audio-input-test.mp3

前置条件：
1. 树莓派端已运行 robot_command_server.py。
2. PC 当前 Python 环境已能运行 demos/test_asr_file.py。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib import error, request


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audio_agent.audio_agent import AudioAgent  # noqa: E402
from demos.main_demo import load_config  # noqa: E402
from demos.test_asr_file import load_audio  # noqa: E402


def transcribe_audio_file(audio_path: Path) -> str:
    config = load_config()
    sample_rate = int(config["audio"].get("sample_rate", 16000))
    agent = AudioAgent(config)
    recognizer = agent._get_sherpa_recognizer()
    audio, sr = load_audio(audio_path, sample_rate)
    return agent._transcribe_samples(recognizer, audio, sr)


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
    parser = argparse.ArgumentParser(description="JARVIS PC ASR file command sender")
    parser.add_argument("--url", required=True, help="树莓派指令服务地址，例如 http://10.54.36.115:8777/command")
    parser.add_argument("--audio", required=True, help="本地语音文件路径，例如 audio-input-test.mp3")
    parser.add_argument("--timeout", type=float, default=120.0, help="等待树莓派执行完成的超时时间。")
    parser.add_argument("--dry-run", action="store_true", help="只识别语音，不发送给树莓派。")
    args = parser.parse_args()

    audio_path = Path(args.audio).expanduser().resolve()
    if not audio_path.exists():
        raise FileNotFoundError(f"音频文件不存在：{audio_path}")

    print("========== JARVIS PC ASR File Sender ==========")
    print(f"音频文件：{audio_path}")
    print("正在识别...")
    text = transcribe_audio_file(audio_path).strip()
    print(f"识别结果：{text}")

    if not text:
        print("识别结果为空，不发送。")
        return
    if args.dry_run:
        print("dry-run 模式，不发送。")
        return

    print(f"发送到：{args.url}")
    try:
        result = post_command(args.url, text, args.timeout)
        print("[发送结果]", result)
    except error.URLError as exc:
        print(f"[发送失败] 无法连接树莓派服务：{exc}")
    except TimeoutError:
        print("[发送失败] 等待树莓派执行超时。")
    except Exception as exc:
        print(f"[发送失败] {exc}")


if __name__ == "__main__":
    main()

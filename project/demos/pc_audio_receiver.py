"""
JARVIS PC 音频接收器。

用途：
树莓派运行 JARVIS 主程序时，如果树莓派没有扬声器，可以把 TTS 生成的 mp3
通过局域网 POST 到这台电脑，由电脑扬声器播放。

电脑端运行：
    python demos/pc_audio_receiver.py --host 0.0.0.0 --port 8765

树莓派端运行前设置：
    export JARVIS_REMOTE_AUDIO_URL=http://电脑IP:8765/play
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


LOGGER = logging.getLogger("pc_audio_receiver")
CACHE_DIR = Path(".jarvis_remote_audio")


def play_with_windows_mediaplayer(audio_path: Path) -> bool:
    script = (
        "Add-Type -AssemblyName PresentationCore;"
        "$p=New-Object System.Windows.Media.MediaPlayer;"
        f"$p.Open([Uri]::new('{audio_path.resolve().as_posix()}'));"
        "$p.Play();"
        "while(!$p.NaturalDuration.HasTimeSpan){Start-Sleep -Milliseconds 50};"
        "$ms=[Math]::Min(30000,[Math]::Max(800,$p.NaturalDuration.TimeSpan.TotalMilliseconds+300));"
        "Start-Sleep -Milliseconds ([int]$ms);"
        "$p.Close();"
    )
    completed = subprocess.run(
        ["powershell.exe", "-NoProfile", "-STA", "-Command", script],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=35,
        check=False,
    )
    return completed.returncode == 0


def play_in_background(audio_path: Path) -> None:
    """后台播放音频，避免阻塞树莓派的 HTTP 请求。"""

    def worker() -> None:
        try:
            ok = play_with_windows_mediaplayer(audio_path)
            if ok:
                LOGGER.info("播放完成：%s", audio_path)
            else:
                LOGGER.warning("播放失败：%s", audio_path)
        except Exception as exc:
            LOGGER.exception("后台播放异常：%s", exc)

    threading.Thread(target=worker, daemon=True).start()


class AudioHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/play":
            self.send_response(404)
            self.end_headers()
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            audio_bytes = self.rfile.read(length)
            if not audio_bytes:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"empty body")
                return

            CACHE_DIR.mkdir(exist_ok=True)
            suffix = ".mp3"
            content_type = self.headers.get("Content-Type", "")
            if "wav" in content_type:
                suffix = ".wav"
            audio_path = CACHE_DIR / f"jarvis_{int(time.time())}_{uuid.uuid4().hex}{suffix}"
            audio_path.write_bytes(audio_bytes)

            LOGGER.info("收到音频：%s size=%.1fKB", audio_path, len(audio_bytes) / 1024)
            play_in_background(audio_path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
        except Exception as exc:  # 保证服务不因一次播放失败退出。
            LOGGER.exception("处理音频请求失败：%s", exc)
            self.send_response(500)
            self.end_headers()
            self.wfile.write(str(exc).encode("utf-8", errors="ignore"))

    def log_message(self, format: str, *args) -> None:
        LOGGER.info("%s - %s", self.client_address[0], format % args)


def main() -> None:
    parser = argparse.ArgumentParser(description="JARVIS PC audio receiver")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    server = ThreadingHTTPServer((args.host, args.port), AudioHandler)
    LOGGER.info("JARVIS PC 音频接收器已启动：http://%s:%s/play", args.host, args.port)
    LOGGER.info("在树莓派设置：export JARVIS_REMOTE_AUDIO_URL=http://电脑IP:%s/play", args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()

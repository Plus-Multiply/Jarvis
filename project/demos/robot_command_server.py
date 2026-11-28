"""
JARVIS 树莓派指令服务。

用途：
让 JARVIS 主程序运行在树莓派上，负责视觉、底盘、机械臂和 TTS；
电脑端通过 HTTP POST 把识别出的文字指令发送过来。

树莓派端运行：
    python demos/robot_command_server.py --host 0.0.0.0 --port 8777

电脑端发送：
    python demos/pc_command_sender.py --url http://树莓派IP:8777/command

接口：
    GET  /health
    POST /command    JSON: {"text": "你现在看到了什么"}
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import urlparse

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
from orchestrator.orchestrator import Orchestrator  # noqa: E402
from vision_agent.vision_agent import VisionAgent  # noqa: E402


LOGGER = logging.getLogger("robot_command_server")


def load_config() -> Dict[str, Any]:
    config_path = PROJECT_ROOT / "configs" / "config.yaml"
    with config_path.open("r", encoding="utf-8") as file:
        if yaml is None:
            raise RuntimeError("缺少 PyYAML，请先安装 pyyaml。")
        return yaml.safe_load(file)


def setup_logging(config: Dict[str, Any]) -> None:
    level_name = config.get("system", {}).get("log_level", "INFO")
    logging.basicConfig(
        level=getattr(logging, level_name.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


class JarvisRuntime:
    """持有 JARVIS 各 Agent，并串行执行远程指令。"""

    def __init__(self, config: Dict[str, Any]):
        # 服务模式下不从树莓派本地读取用户输入，输入来自 HTTP。
        config.setdefault("audio", {})["input_mode"] = "terminal"
        self.config = config
        self.audio = AudioAgent(config)
        self.vision = VisionAgent(config)
        self.control = ControlAgent(config)
        self.orchestrator = Orchestrator(config=config, audio=self.audio, vision=self.vision, control=self.control)
        self.lock = threading.Lock()
        wake_cfg = config.get("audio", {}).get("wake", {})
        self.wake_enabled = bool(wake_cfg.get("enabled", False))
        self.awake = not self.wake_enabled
        self.wake_words = [str(word).lower().replace(" ", "") for word in wake_cfg.get("words", ["jarvis"])]
        self.wake_reply = str(wake_cfg.get("reply", "我在，怎么啦？"))
        self.ignore_reply = str(wake_cfg.get("ignore_reply", ""))

    def handle_text(self, text: str) -> Dict[str, Any]:
        with self.lock:
            if self.wake_enabled and self._is_wake_text(text):
                self.awake = True
                self.audio.speak(self.wake_reply)
                return {"ok": True, "text": text, "awake": True, "event": "wake"}

            if self.wake_enabled and not self.awake:
                LOGGER.info("尚未唤醒，忽略远程指令：%s", text)
                if self.ignore_reply:
                    self.audio.speak(self.ignore_reply)
                return {"ok": True, "text": text, "awake": False, "ignored": True}

            self.orchestrator.run_once(text)
            # Orchestrator 的 fetch 子流程会释放并重建 vision/control；
            # 这里同步 Runtime 引用，避免服务关闭或后续扩展仍指向旧对象。
            self.vision = self.orchestrator.vision
            self.control = self.orchestrator.control
            if self.wake_enabled:
                self.awake = False
            return {"ok": True, "text": text, "awake": self.awake, "state": str(self.orchestrator.state)}

    def _is_wake_text(self, text: str) -> bool:
        normalized = text.lower().replace(" ", "").replace("，", "").replace(",", "")
        return any(word and word in normalized for word in self.wake_words)

    def close(self) -> None:
        try:
            self.control.stop_base()
        finally:
            self.control.release()
            self.vision.release()


class CommandHandler(BaseHTTPRequestHandler):
    runtime: JarvisRuntime

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._send_json(200, {"ok": True, "service": "jarvis-command-server"})
            return
        self._send_json(404, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/command":
            self._send_json(404, {"ok": False, "error": "not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            payload = json.loads(raw_body.decode("utf-8"))
            text = str(payload.get("text", "")).strip()
            if not text:
                self._send_json(400, {"ok": False, "error": "empty text"})
                return

            LOGGER.info("收到远程指令：%s", text)
            result = self.runtime.handle_text(text)
            self._send_json(200, result)
        except Exception as exc:
            LOGGER.exception("执行远程指令失败：%s", exc)
            self._send_json(500, {"ok": False, "error": str(exc)})

    def log_message(self, format: str, *args: Any) -> None:
        LOGGER.info("%s - %s", self.client_address[0], format % args)


def main() -> None:
    parser = argparse.ArgumentParser(description="JARVIS robot command server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8777)
    args = parser.parse_args()

    load_dotenv_if_available()
    config = load_config()
    setup_logging(config)

    runtime = JarvisRuntime(config)
    CommandHandler.runtime = runtime
    server = ThreadingHTTPServer((args.host, args.port), CommandHandler)

    hardware_mode = bool(config.get("system", {}).get("hardware_mode", False))
    LOGGER.info("JARVIS 指令服务已启动：http://%s:%s/command", args.host, args.port)
    LOGGER.info("当前模式：%s", "真实硬件模式" if hardware_mode else "Mock 软件模式")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("收到中断，正在关闭 JARVIS 指令服务。")
    finally:
        server.server_close()
        runtime.close()


if __name__ == "__main__":
    main()

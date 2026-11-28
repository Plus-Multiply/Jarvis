"""JARVIS PC 调试 Dashboard。

在 PC 上启动一个本地网页，用来观察树莓派执行器状态、前视/腕部摄像头画面，
并提供停止、Home、小步底盘控制按钮。

运行前先在树莓派启动：
    conda activate lerobot
    cd ~/project
    python demos/robot_exec_server.py --host 0.0.0.0 --port 8788

PC 端启动：
    cd D:\\study\\A\\project
    python demos\\pc_robot_dashboard.py --robot-url http://172.30.65.115:8788 --port 8899

浏览器打开：
    http://127.0.0.1:8899
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib import error, parse, request


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


LOGGER = logging.getLogger("pc_robot_dashboard")


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>JARVIS Dashboard</title>
  <style>
    :root {
      color-scheme: light;
      font-family: "Segoe UI", "Microsoft YaHei", Arial, sans-serif;
      background: #f6f7f9;
      color: #20242a;
    }
    body {
      margin: 0;
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      padding: 14px 18px;
      background: #101820;
      color: white;
    }
    h1 {
      margin: 0;
      font-size: 20px;
      font-weight: 650;
      letter-spacing: 0;
    }
    main {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 340px;
      gap: 14px;
      padding: 14px;
    }
    .video-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }
    .panel {
      background: white;
      border: 1px solid #dde1e7;
      border-radius: 8px;
      overflow: hidden;
    }
    .panel h2 {
      margin: 0;
      padding: 10px 12px;
      font-size: 15px;
      background: #eef2f6;
      border-bottom: 1px solid #dde1e7;
    }
    .camera {
      width: 100%;
      aspect-ratio: 4 / 3;
      display: block;
      object-fit: contain;
      background: #111;
    }
    .side {
      display: grid;
      gap: 14px;
      align-content: start;
    }
    .content {
      padding: 12px;
    }
    .status-row {
      display: flex;
      justify-content: space-between;
      gap: 10px;
      padding: 6px 0;
      border-bottom: 1px solid #eef0f3;
      font-size: 14px;
    }
    .status-row:last-child {
      border-bottom: 0;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      min-height: 24px;
      padding: 0 9px;
      border-radius: 999px;
      background: #dfeee4;
      color: #176634;
      font-weight: 650;
      font-size: 13px;
    }
    .badge.bad {
      background: #f8dddd;
      color: #9a1c1c;
    }
    .buttons {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
    }
    button {
      min-height: 40px;
      border: 1px solid #cbd3dd;
      background: #ffffff;
      border-radius: 7px;
      font-size: 14px;
      cursor: pointer;
    }
    button:hover {
      background: #f0f4f8;
    }
    button.danger {
      grid-column: span 3;
      background: #c62828;
      color: white;
      border-color: #b71c1c;
      font-weight: 700;
    }
    button.primary {
      background: #1769aa;
      color: white;
      border-color: #12598f;
    }
    pre {
      white-space: pre-wrap;
      word-break: break-word;
      max-height: 230px;
      overflow: auto;
      margin: 0;
      padding: 10px;
      background: #111820;
      color: #dce9f5;
      font-size: 12px;
      line-height: 1.45;
    }
    @media (max-width: 920px) {
      main {
        grid-template-columns: 1fr;
      }
      .video-grid {
        grid-template-columns: 1fr;
      }
    }
  </style>
</head>
<body>
  <header>
    <h1>JARVIS Robot Dashboard</h1>
    <span id="alive" class="badge bad">连接中</span>
  </header>
  <main>
    <section class="video-grid">
      <article class="panel">
        <h2>Front Camera</h2>
        <img id="front" class="camera" alt="front camera" />
      </article>
      <article class="panel">
        <h2>Wrist Camera</h2>
        <img id="wrist" class="camera" alt="wrist camera" />
      </article>
    </section>
    <aside class="side">
      <article class="panel">
        <h2>Robot Status</h2>
        <div class="content">
          <div class="status-row"><span>执行器</span><span id="robotUrl"></span></div>
          <div class="status-row"><span>最后刷新</span><span id="lastUpdate">-</span></div>
          <div class="status-row"><span>摄像头</span><span id="cameras">-</span></div>
        </div>
      </article>
      <article class="panel">
        <h2>Quick Controls</h2>
        <div class="content">
          <div class="buttons">
            <button onclick="motion('forward')">前进</button>
            <button onclick="motion('rotate_ccw')">左转</button>
            <button onclick="motion('rotate_cw')">右转</button>
            <button onclick="motion('left')">左移</button>
            <button onclick="motion('backward')">后退</button>
            <button onclick="motion('right')">右移</button>
            <button class="primary" onclick="armHome()">Arm Home</button>
            <button class="danger" onclick="stopRobot()">STOP</button>
          </div>
        </div>
      </article>
      <article class="panel">
        <h2>Log</h2>
        <pre id="log"></pre>
      </article>
    </aside>
  </main>
  <script>
    const robotUrl = "__ROBOT_URL__";
    const front = document.getElementById("front");
    const wrist = document.getElementById("wrist");
    const alive = document.getElementById("alive");
    const logBox = document.getElementById("log");
    document.getElementById("robotUrl").textContent = robotUrl;

    function log(msg) {
      const now = new Date().toLocaleTimeString();
      logBox.textContent = `[${now}] ${msg}\n` + logBox.textContent;
    }

    async function getJson(url, options) {
      const resp = await fetch(url, options);
      const data = await resp.json();
      if (!data.ok) throw new Error(JSON.stringify(data));
      return data;
    }

    async function refreshStatus() {
      try {
        const data = await getJson("/api/status");
        alive.textContent = "已连接";
        alive.className = "badge";
        document.getElementById("lastUpdate").textContent = new Date().toLocaleTimeString();
        document.getElementById("cameras").textContent = (data.detail && data.detail.cameras || []).join(", ") || "-";
      } catch (err) {
        alive.textContent = "断开";
        alive.className = "badge bad";
        log("status failed: " + err.message);
      }
    }

    function refreshImages() {
      const t = Date.now();
      front.src = `/api/snapshot.jpg?camera=front&t=${t}`;
      wrist.src = `/api/snapshot.jpg?camera=wrist&t=${t}`;
    }

    async function post(path, payload) {
      const data = await getJson(path, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload || {})
      });
      log(JSON.stringify(data));
      return data;
    }

    async function motion(name) {
      try {
        await post("/api/base_motion", {motion: name, speed: 300, duration_sec: 0.32});
        refreshImages();
      } catch (err) {
        log("motion failed: " + err.message);
      }
    }

    async function stopRobot() {
      try {
        await post("/api/stop", {});
      } catch (err) {
        log("stop failed: " + err.message);
      }
    }

    async function armHome() {
      try {
        await post("/api/arm_home", {});
        refreshImages();
      } catch (err) {
        log("arm home failed: " + err.message);
      }
    }

    refreshStatus();
    refreshImages();
    setInterval(refreshStatus, 2000);
    setInterval(refreshImages, 1200);
  </script>
</body>
</html>
"""


class DashboardHandler(BaseHTTPRequestHandler):
    robot_url: str
    robot_timeout: float

    def _send(self, data: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
        self._send(json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _proxy_json(self, path: str, payload: Dict[str, Any] | None = None, method: str = "POST") -> Dict[str, Any]:
        url = self.robot_url.rstrip("/") + path
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = request.Request(url, data=data, headers={"Content-Type": "application/json"}, method=method)
        with request.urlopen(req, timeout=self.robot_timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        parsed = parse.urlparse(self.path)
        if parsed.path == "/":
            html = HTML.replace("__ROBOT_URL__", self.robot_url)
            self._send(html.encode("utf-8"), "text/html; charset=utf-8")
            return
        if parsed.path == "/api/status":
            try:
                self._send_json(self._proxy_json("/status", payload=None, method="GET"))
            except Exception as exc:
                self._send_json({"ok": False, "message": str(exc), "detail": {}}, 502)
            return
        if parsed.path == "/api/snapshot.jpg":
            camera = parse.parse_qs(parsed.query).get("camera", ["front"])[0]
            try:
                data = self._proxy_json("/snapshot", {"camera": camera})
                image = base64.b64decode(data["image_b64"])
                self._send(image, "image/jpeg")
            except Exception as exc:
                LOGGER.warning("snapshot failed: %s", exc)
                self._send(str(exc).encode("utf-8"), "text/plain; charset=utf-8", 502)
            return
        self._send_json({"ok": False, "message": f"unknown path: {parsed.path}", "detail": {}}, 404)

    def do_POST(self) -> None:  # noqa: N802
        parsed = parse.urlparse(self.path)
        routes = {
            "/api/base_motion": "/base_motion",
            "/api/stop": "/stop",
            "/api/arm_home": "/arm_home",
        }
        if parsed.path not in routes:
            self._send_json({"ok": False, "message": f"unknown path: {parsed.path}", "detail": {}}, 404)
            return
        try:
            self._send_json(self._proxy_json(routes[parsed.path], self._read_json()))
        except Exception as exc:
            self._send_json({"ok": False, "message": str(exc), "detail": {}}, 502)

    def log_message(self, fmt: str, *args: Any) -> None:
        LOGGER.info("%s - %s", self.address_string(), fmt % args)


def main() -> None:
    parser = argparse.ArgumentParser(description="JARVIS PC robot dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--robot-url", default="http://172.30.65.115:8788")
    parser.add_argument("--robot-timeout", type=float, default=8.0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    DashboardHandler.robot_url = args.robot_url.rstrip("/")
    DashboardHandler.robot_timeout = args.robot_timeout
    server = HTTPServer((args.host, args.port), DashboardHandler)
    LOGGER.info("JARVIS Dashboard 已启动：http://%s:%s", args.host, args.port)
    LOGGER.info("连接树莓派执行器：%s", DashboardHandler.robot_url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Dashboard 已停止。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

"""
视觉目标 -> 实体触碰舵机位 标定工具。

用途：
1. 先运行 run_generic_visual_touch.py --dry-run 得到 target_base_xyz_m；
2. 打开本工具，通过网页小步调整机械臂，直到末端真实碰到目标；
3. 点击“保存触碰样本”，得到 touch_calibration_samples.json；
4. 后续 execute_calibrated_touch.py 可复用该样本执行触碰/夹取。

这一步是为了解决 analytic IK 和实体舵机映射不准的问题，不假装 IK 已经可靠。
"""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import parse_qs, urlparse

from hardware import SO101Arm, SerialServoBus, load_config, load_json, save_json
from web_calibrate_intrinsics import LiveCamera


JOINT_ORDER = ["base", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def clamp(value: int, lo: int = 0, hi: int = 4095) -> int:
    return max(lo, min(hi, int(value)))


class TouchCalibrationSession:
    def __init__(self, cfg: Dict[str, Any], target_result_path: Path):
        self.cfg = cfg
        self.target_result_path = target_result_path
        self.target_result = load_json(target_result_path)
        self.target_xyz = self.target_result["target_base_xyz_m"]
        self.instruction = self.target_result.get("instruction", "")
        self.samples_path = Path(cfg["paths"]["output_dir"]) / "touch_calibration_samples.json"
        self.message = "准备就绪。先回 Home，再用按钮小步调整到真实触碰目标的位置。"
        self.positions = dict(cfg["arm"]["home_positions"])
        if "touch_positions" in self.target_result:
            # 只作为起点；如果 analytic IK 错，用户可立刻回 Home。
            self.positions.update({k: int(v) for k, v in self.target_result["touch_positions"].items()})

        self.bus = SerialServoBus(
            port=cfg["serial"]["port"],
            baudrate=int(cfg["serial"]["baudrate"]),
            timeout_sec=float(cfg["serial"]["timeout_sec"]),
        )
        self.arm = SO101Arm(cfg["arm"], bus=self.bus)
        self.speed = int(cfg["touch"].get("servo_speed", 260))
        self.acc = int(cfg["touch"].get("servo_acc", 12))

    def close(self) -> None:
        self.bus.close()

    def status(self, ok: bool = True) -> Dict[str, Any]:
        return {
            "ok": ok,
            "message": self.message,
            "instruction": self.instruction,
            "target_base_xyz_m": self.target_xyz,
            "positions": self.positions,
            "samples_file": str(self.samples_path),
        }

    def move_home(self) -> Dict[str, Any]:
        self.positions = dict(self.cfg["arm"]["home_positions"])
        self.arm.move_positions(self.positions, speed=self.speed, acc=self.acc)
        self.message = "已回 Home。"
        return self.status()

    def move_all_current(self) -> Dict[str, Any]:
        self.arm.move_positions(self.positions, speed=self.speed, acc=self.acc)
        self.message = "已移动到当前记录位置。"
        return self.status()

    def nudge(self, joint: str, delta: int) -> Dict[str, Any]:
        if joint not in JOINT_ORDER:
            self.message = f"未知关节：{joint}"
            return self.status(ok=False)
        self.positions[joint] = clamp(int(self.positions.get(joint, self.cfg["arm"]["home_positions"].get(joint, 2048))) + int(delta))
        self.arm.move_one(joint, self.positions[joint], speed=self.speed, acc=self.acc)
        self.message = f"{joint} 调整 {delta:+d} -> {self.positions[joint]}"
        return self.status()

    def save_sample(self) -> Dict[str, Any]:
        if self.samples_path.exists():
            payload = load_json(self.samples_path)
        else:
            payload = {"samples": []}
        sample = {
            "instruction": self.instruction,
            "target_base_xyz_m": self.target_xyz,
            "positions": dict(self.positions),
            "source_result": str(self.target_result_path),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        payload.setdefault("samples", []).append(sample)
        save_json(self.samples_path, payload)
        self.message = f"已保存触碰标定样本 #{len(payload['samples'])}。"
        return self.status()


INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>JARVIS 触碰 IK 标定</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 20px; background: #101114; color: #f3f3f3; }
    img { width: min(760px, 95vw); border: 1px solid #444; background: #000; }
    button { font-size: 16px; padding: 8px 12px; margin: 5px; }
    .joint { margin: 8px 0; padding: 8px; background: #1d1f24; }
    pre { background: #1d1f24; padding: 12px; white-space: pre-wrap; }
  </style>
</head>
<body>
  <h2>JARVIS 触碰 IK 标定</h2>
  <p>目标：把视觉定位出的 target_base_xyz_m 标定到真实可触碰舵机位置。异常时立刻断驱动板电源。</p>
  <img src="/stream.mjpg" />
  <div>
    <button onclick="post('/home')">回 Home</button>
    <button onclick="post('/move_current')">移动到当前记录位置</button>
    <button onclick="post('/save_sample')">保存触碰样本</button>
    <button onclick="refreshStatus()">刷新状态</button>
  </div>
  <div id="joints"></div>
  <pre id="status">加载中...</pre>
  <script>
    const joints = ["base", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"];
    function buildButtons() {
      const root = document.getElementById("joints");
      root.innerHTML = "";
      for (const joint of joints) {
        const div = document.createElement("div");
        div.className = "joint";
        div.innerHTML = `<b>${joint}</b>
          <button onclick="nudge('${joint}', -100)">-100</button>
          <button onclick="nudge('${joint}', -30)">-30</button>
          <button onclick="nudge('${joint}', -10)">-10</button>
          <button onclick="nudge('${joint}', 10)">+10</button>
          <button onclick="nudge('${joint}', 30)">+30</button>
          <button onclick="nudge('${joint}', 100)">+100</button>`;
        root.appendChild(div);
      }
    }
    async function post(path) {
      const r = await fetch(path, {method: "POST"});
      const data = await r.json();
      document.getElementById("status").textContent = JSON.stringify(data, null, 2);
    }
    function nudge(joint, delta) { post(`/nudge?joint=${joint}&delta=${delta}`); }
    async function refreshStatus() {
      const r = await fetch("/status");
      const data = await r.json();
      document.getElementById("status").textContent = JSON.stringify(data, null, 2);
    }
    buildButtons();
    refreshStatus();
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    camera: LiveCamera
    session: TouchCalibrationSession

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = INDEX_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/status":
            self._send_json(200, self.session.status())
            return
        if parsed.path == "/stream.mjpg":
            self.send_response(200)
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            while True:
                jpeg = self.camera.jpeg()
                if jpeg is None:
                    time.sleep(0.05)
                    continue
                try:
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n\r\n")
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
                    time.sleep(0.08)
                except (BrokenPipeError, ConnectionResetError):
                    break
            return
        self._send_json(404, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/home":
            self._send_json(200, self.session.move_home())
            return
        if parsed.path == "/move_current":
            self._send_json(200, self.session.move_all_current())
            return
        if parsed.path == "/save_sample":
            self._send_json(200, self.session.save_sample())
            return
        if parsed.path == "/nudge":
            query = parse_qs(parsed.query)
            joint = query.get("joint", [""])[0]
            delta = int(query.get("delta", [0])[0])
            self._send_json(200, self.session.nudge(joint, delta))
            return
        self._send_json(404, {"ok": False, "error": "not found"})

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"{self.client_address[0]} - {fmt % args}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--result", default="target_positioning_output/generic_touch/generic_target_result.json")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8792)
    args = parser.parse_args()

    cfg = load_config(args.config)
    camera = LiveCamera(cfg["camera"])
    camera.start()
    session = TouchCalibrationSession(cfg, Path(args.result))
    Handler.camera = camera
    Handler.session = session
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"触碰 IK 标定工具已启动：http://{args.host}:{args.port}")
    print(f"电脑浏览器打开：http://172.30.65.115:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("正在关闭触碰 IK 标定工具。")
    finally:
        server.server_close()
        session.close()
        camera.stop()


if __name__ == "__main__":
    main()

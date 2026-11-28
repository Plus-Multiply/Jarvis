"""
手眼标定 Web 采样工具。

树莓派端运行：
    conda activate lerobot
    cd ~/jarvis_target_positioning
    python web_handeye_sampler.py --host 0.0.0.0 --port 8790

电脑浏览器打开：
    http://10.54.36.115:8790

用途：
1. 实时查看腕部摄像头画面；
2. 按按钮移动到某个手眼标定姿态；
3. 确认棋盘格完整可见后再采集当前样本；
4. 保存 handeye_samples.json。
"""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from hardware import SO101Arm, SerialServoBus, ensure_dir, load_config, load_json, save_json
from web_calibrate_intrinsics import LiveCamera


class HandeyeSession:
    def __init__(self, cfg: Dict[str, Any], camera: LiveCamera, dry_run: bool = False):
        self.cfg = cfg
        self.camera = camera
        self.handeye_cfg = cfg.get("handeye", {})
        self.poses = self.handeye_cfg.get("poses", [])
        self.current_index = 0
        self.samples = []
        self.message = "准备就绪。先移动到一个姿态，确认棋盘格完整可见后采集。"
        self.output_dir = ensure_dir(Path(cfg["paths"]["output_dir"]) / "handeye_images")

        intr = load_json(cfg["paths"]["intrinsics_file"])
        self.camera_matrix = np.asarray(intr["camera_matrix"], dtype=np.float64)
        self.dist_coeffs = np.asarray(intr["dist_coeffs"], dtype=np.float64)
        cols, rows = cfg["chessboard"]["inner_corners"]
        square_size = float(cfg["chessboard"]["square_size_m"])
        self.pattern_size = (cols, rows)
        self.object_points = np.zeros((rows * cols, 3), np.float32)
        self.object_points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
        self.object_points *= square_size

        self.bus = None
        if not dry_run:
            self.bus = SerialServoBus(
                port=cfg["serial"]["port"],
                baudrate=int(cfg["serial"]["baudrate"]),
                timeout_sec=float(cfg["serial"]["timeout_sec"]),
            )
        self.arm = SO101Arm(cfg["arm"], bus=self.bus)

    def close(self) -> None:
        if self.bus is not None:
            self.bus.close()

    def move_to(self, index: int) -> Dict[str, Any]:
        if not self.poses:
            self.message = "config.yaml 中 handeye.poses 为空。"
            return self.status(ok=False)
        self.current_index = max(0, min(index, len(self.poses) - 1))
        pose = self.poses[self.current_index]
        self.arm.move_positions(
            pose,
            speed=int(self.handeye_cfg.get("servo_speed", 240)),
            acc=int(self.handeye_cfg.get("servo_acc", 12)),
            delay=0.12,
        )
        time.sleep(float(self.handeye_cfg.get("settle_sec", 0.45)))
        self.message = f"已移动到姿态 {self.current_index + 1}/{len(self.poses)}。请检查棋盘格是否完整可见。"
        return self.status(ok=True)

    def capture(self) -> Dict[str, Any]:
        if not self.poses:
            self.message = "没有可用姿态。"
            return self.status(ok=False)
        frame = self.camera.frame()
        if frame is None:
            self.message = "没有获取到摄像头画面。"
            return self.status(ok=False)
        pose = self.poses[self.current_index]
        sample_idx = len(self.samples)
        image_path = self.output_dir / f"web_handeye_{sample_idx:03d}_pose_{self.current_index:02d}.jpg"
        cv2.imwrite(str(image_path), frame)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(gray, self.pattern_size)
        if not ok:
            self.message = "采集失败：未检测到棋盘格角点。请微调棋盘格位置或换一个姿态。"
            return self.status(ok=False)

        corners = cv2.cornerSubPix(
            gray,
            corners,
            winSize=(11, 11),
            zeroZone=(-1, -1),
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
        )
        pnp_ok, rvec, tvec = cv2.solvePnP(self.object_points, corners, self.camera_matrix, self.dist_coeffs)
        if not pnp_ok:
            self.message = "采集失败：solvePnP 失败。"
            return self.status(ok=False)

        base_T_gripper = self.arm.forward_kinematics(pose)
        sample = {
            "image": str(image_path),
            "pose_index": self.current_index,
            "positions": pose,
            "base_T_gripper": base_T_gripper.tolist(),
            "target_rvec_camera": rvec.reshape(3).tolist(),
            "target_tvec_camera": tvec.reshape(3).tolist(),
            "timestamp": time.time(),
        }
        self.samples.append(sample)
        debug = frame.copy()
        cv2.drawChessboardCorners(debug, self.pattern_size, corners, True)
        debug_path = self.output_dir / f"web_handeye_{sample_idx:03d}_corners.jpg"
        cv2.imwrite(str(debug_path), debug)
        self.message = f"采集成功：有效样本 {len(self.samples)} 张。debug={debug_path}"
        return self.status(ok=True)

    def save(self) -> Dict[str, Any]:
        save_json(
            self.cfg["paths"]["handeye_samples_file"],
            {"samples": self.samples, "source": "web_handeye_sampler.py"},
        )
        self.message = f"已保存 {len(self.samples)} 个样本到 {self.cfg['paths']['handeye_samples_file']}"
        return self.status(ok=True)

    def status(self, ok: bool = True) -> Dict[str, Any]:
        return {
            "ok": ok,
            "message": self.message,
            "current_index": self.current_index,
            "num_poses": len(self.poses),
            "current_pose": self.poses[self.current_index] if self.poses else None,
            "valid_samples": len(self.samples),
        }


INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>JARVIS 手眼标定采样</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 24px; background: #101114; color: #f3f3f3; }
    img { width: min(920px, 96vw); border: 1px solid #444; background: #000; }
    button { font-size: 17px; padding: 10px 16px; margin: 10px 8px 10px 0; }
    input { font-size: 17px; width: 80px; padding: 8px; }
    pre { background: #1d1f24; padding: 12px; white-space: pre-wrap; }
  </style>
</head>
<body>
  <h2>JARVIS 手眼标定采样</h2>
  <p>棋盘格固定不动。移动到姿态后，确认棋盘格完整清晰可见，再点击采集。</p>
  <img src="/stream.mjpg" />
  <div>
    <button onclick="moveRelative(-1)">上一个姿态</button>
    <button onclick="moveRelative(1)">下一个姿态</button>
    <input id="poseIndex" type="number" min="1" value="1" />
    <button onclick="moveToIndex()">移动到编号</button>
  </div>
  <div>
    <button onclick="post('/capture')">采集当前样本</button>
    <button onclick="post('/save')">保存 handeye_samples.json</button>
    <button onclick="refreshStatus()">刷新状态</button>
  </div>
  <pre id="status">加载中...</pre>
  <script>
    let currentIndex = 0;
    async function post(path) {
      const r = await fetch(path, {method: "POST"});
      const data = await r.json();
      currentIndex = data.current_index || 0;
      document.getElementById("poseIndex").value = currentIndex + 1;
      document.getElementById("status").textContent = JSON.stringify(data, null, 2);
    }
    async function refreshStatus() {
      const r = await fetch("/status");
      const data = await r.json();
      currentIndex = data.current_index || 0;
      document.getElementById("poseIndex").value = currentIndex + 1;
      document.getElementById("status").textContent = JSON.stringify(data, null, 2);
    }
    function moveRelative(delta) { post("/move?index=" + (currentIndex + delta)); }
    function moveToIndex() {
      const idx = parseInt(document.getElementById("poseIndex").value || "1", 10) - 1;
      post("/move?index=" + idx);
    }
    refreshStatus();
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    camera: LiveCamera
    session: HandeyeSession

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
        if parsed.path == "/move":
            query = parse_qs(parsed.query)
            index = int(query.get("index", [self.session.current_index])[0])
            self._send_json(200, self.session.move_to(index))
            return
        if parsed.path == "/capture":
            self._send_json(200, self.session.capture())
            return
        if parsed.path == "/save":
            self._send_json(200, self.session.save())
            return
        self._send_json(404, {"ok": False, "error": "not found"})

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"{self.client_address[0]} - {fmt % args}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    camera = LiveCamera(cfg["camera"])
    camera.start()
    session = HandeyeSession(cfg, camera, dry_run=args.dry_run)
    Handler.camera = camera
    Handler.session = session
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Web 手眼采样工具已启动：http://{args.host}:{args.port}")
    print(f"电脑浏览器打开：http://172.30.65.115:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("正在关闭 Web 手眼采样工具。")
    finally:
        server.server_close()
        session.close()
        camera.stop()


if __name__ == "__main__":
    main()

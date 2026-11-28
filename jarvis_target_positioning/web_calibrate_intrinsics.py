"""
腕部摄像头内参标定 Web 工具。

树莓派端运行：
    conda activate lerobot
    cd ~/jarvis_target_positioning
    python web_calibrate_intrinsics.py --host 0.0.0.0 --port 8788

电脑浏览器打开：
    http://10.54.36.115:8788

功能：
1. 浏览器实时查看腕部摄像头画面；
2. 点击“采集当前帧”检测棋盘格角点；
3. 点击“完成标定”生成 camera_intrinsics.json。
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import urlparse

import cv2
import numpy as np

from hardware import Camera, ensure_dir, load_config, save_json


class LiveCamera:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.capture = None
        self.latest_frame = None
        self.latest_jpeg = None
        self.lock = threading.Lock()
        self.running = False
        self.thread = None

    def start(self) -> None:
        device = self.cfg.get("device", 0)
        # 复用 hardware.Camera 的稳健打开逻辑，避免树莓派上
        # cv2.VideoCapture('/dev/video0', CAP_V4L2) 失败。
        helper = Camera(self.cfg)
        self.capture = helper._open_capture(device)
        if not self.capture.isOpened():
            raise RuntimeError(f"无法打开摄像头：{device}")
        fourcc = str(self.cfg.get("fourcc", "MJPG")).upper()
        if len(fourcc) == 4:
            self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.cfg.get("width", 640)))
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.cfg.get("height", 480)))
        self.capture.set(cv2.CAP_PROP_FPS, float(self.cfg.get("fps", 30)))
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        if self.capture is not None:
            self.capture.release()

    def _loop(self) -> None:
        while self.running:
            ok, frame = self.capture.read()
            if not ok or frame is None:
                time.sleep(0.03)
                continue
            frame = self._rotate(frame)
            ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                continue
            with self.lock:
                self.latest_frame = frame.copy()
                self.latest_jpeg = encoded.tobytes()
            time.sleep(0.03)

    def _rotate(self, frame):
        rotate_deg = int(self.cfg.get("rotate_deg", 0))
        if rotate_deg == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        if rotate_deg in {-90, 270}:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if abs(rotate_deg) == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        return frame

    def frame(self):
        with self.lock:
            return None if self.latest_frame is None else self.latest_frame.copy()

    def jpeg(self):
        with self.lock:
            return self.latest_jpeg


class CalibrationSession:
    def __init__(self, cfg: Dict[str, Any], camera: LiveCamera):
        self.cfg = cfg
        self.camera = camera
        cols, rows = cfg["chessboard"]["inner_corners"]
        square_size = float(cfg["chessboard"]["square_size_m"])
        self.pattern_size = (cols, rows)
        self.object_points_one = np.zeros((rows * cols, 3), np.float32)
        self.object_points_one[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
        self.object_points_one *= square_size
        self.object_points = []
        self.image_points = []
        self.image_size = None
        self.output_dir = ensure_dir(Path(cfg["paths"]["output_dir"]) / "intrinsics_images")
        self.last_message = "准备就绪。"
        self.last_debug_path = ""

    def capture_sample(self) -> Dict[str, Any]:
        frame = self.camera.frame()
        if frame is None:
            self.last_message = "没有获取到摄像头画面。"
            return self.status(ok=False)

        idx = len(self.object_points)
        raw_path = self.output_dir / f"web_intrinsics_{int(time.time())}_{idx:03d}.jpg"
        cv2.imwrite(str(raw_path), frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.image_size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, self.pattern_size)
        if not ok:
            self.last_message = "未检测到棋盘格角点，请调整角度/距离/光照后再试。"
            return self.status(ok=False)

        corners = cv2.cornerSubPix(
            gray,
            corners,
            winSize=(11, 11),
            zeroZone=(-1, -1),
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
        )
        self.object_points.append(self.object_points_one.copy())
        self.image_points.append(corners)
        debug = frame.copy()
        cv2.drawChessboardCorners(debug, self.pattern_size, corners, ok)
        debug_path = self.output_dir / f"web_intrinsics_{idx:03d}_corners.jpg"
        cv2.imwrite(str(debug_path), debug)
        self.last_debug_path = str(debug_path)
        self.last_message = f"采集成功，有效样本 {len(self.object_points)} 张。"
        return self.status(ok=True)

    def finish(self) -> Dict[str, Any]:
        if len(self.object_points) < 15:
            self.last_message = f"有效样本只有 {len(self.object_points)} 张，建议至少 15 张。"
            return self.status(ok=False)
        rms, camera_matrix, dist_coeffs, _rvecs, _tvecs = cv2.calibrateCamera(
            self.object_points,
            self.image_points,
            self.image_size,
            None,
            None,
        )
        result = {
            "rms_reprojection_error": float(rms),
            "image_size": list(self.image_size),
            "camera_matrix": camera_matrix.tolist(),
            "dist_coeffs": dist_coeffs.reshape(-1).tolist(),
            "num_valid_images": len(self.object_points),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        save_json(self.cfg["paths"]["intrinsics_file"], result)
        self.last_message = f"标定完成，RMS={rms:.4f}，已保存到 {self.cfg['paths']['intrinsics_file']}"
        return self.status(ok=True, rms=float(rms), saved_to=self.cfg["paths"]["intrinsics_file"])

    def status(self, ok: bool = True, **extra: Any) -> Dict[str, Any]:
        payload = {
            "ok": ok,
            "valid_samples": len(self.object_points),
            "message": self.last_message,
            "last_debug_path": self.last_debug_path,
        }
        payload.update(extra)
        return payload


INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>JARVIS 腕部摄像头内参标定</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 24px; background: #101114; color: #f3f3f3; }
    img { width: min(920px, 96vw); border: 1px solid #444; background: #000; }
    button { font-size: 18px; padding: 10px 18px; margin: 12px 8px 12px 0; }
    pre { background: #1d1f24; padding: 12px; white-space: pre-wrap; }
  </style>
</head>
<body>
  <h2>JARVIS 腕部摄像头内参标定</h2>
  <p>把棋盘格放到画面不同位置、不同倾斜角度。每次角点清楚后点击采集。</p>
  <img src="/stream.mjpg" />
  <div>
    <button onclick="captureSample()">采集当前帧</button>
    <button onclick="finishCalibration()">完成标定</button>
    <button onclick="refreshStatus()">刷新状态</button>
  </div>
  <pre id="status">加载中...</pre>
  <script>
    async function post(path) {
      const r = await fetch(path, {method: "POST"});
      const data = await r.json();
      document.getElementById("status").textContent = JSON.stringify(data, null, 2);
    }
    async function refreshStatus() {
      const r = await fetch("/status");
      const data = await r.json();
      document.getElementById("status").textContent = JSON.stringify(data, null, 2);
    }
    function captureSample() { post("/capture"); }
    function finishCalibration() { post("/finish"); }
    refreshStatus();
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    camera: LiveCamera
    session: CalibrationSession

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
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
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
        if parsed.path == "/capture":
            self._send_json(200, self.session.capture_sample())
            return
        if parsed.path == "/finish":
            self._send_json(200, self.session.finish())
            return
        self._send_json(404, {"ok": False, "error": "not found"})

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"{self.client_address[0]} - {fmt % args}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8788)
    args = parser.parse_args()

    cfg = load_config(args.config)
    camera = LiveCamera(cfg["camera"])
    camera.start()
    session = CalibrationSession(cfg, camera)
    Handler.camera = camera
    Handler.session = session
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Web 标定工具已启动：http://{args.host}:{args.port}")
    print(f"电脑浏览器打开：http://172.30.65.115:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("正在关闭 Web 标定工具。")
    finally:
        server.server_close()
        camera.stop()


if __name__ == "__main__":
    main()

"""Browser-based click-to-touch GUI for the SO101 camera-guided task.

Run this on the Raspberry Pi, then open the printed URL from the PC browser.
The page shows the wrist camera image.  Click a point on the image and the
server converts that pixel into a table-plane 3D point, solves SO101 IK with
the taskbook runtime, and optionally executes the touch/grasp motion.
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np

from hardware import (
    Camera,
    SO101Arm,
    SerialServoBus,
    ensure_dir,
    load_calibration_bundle,
    load_config,
    ray_in_base,
    save_json,
)
from run_generic_visual_touch import validate_servo_motion
from taskbook_so101_adapter import TaskbookSO101Adapter


LOGGER = logging.getLogger("web_click_touch")


def undistorted_pixel_ray(pixel: Tuple[float, float], camera_matrix: np.ndarray, dist_coeffs: np.ndarray) -> np.ndarray:
    pts = np.asarray([[pixel]], dtype=np.float64)
    normalized = cv2.undistortPoints(pts, camera_matrix, dist_coeffs).reshape(2)
    ray = np.array([normalized[0], normalized[1], 1.0], dtype=np.float64)
    return ray / max(1e-9, float(np.linalg.norm(ray)))


def intersect_table_candidates(
    origin: np.ndarray,
    direction: np.ndarray,
    table_z: float,
    max_reach: float,
) -> list[Dict[str, Any]]:
    candidates: list[Dict[str, Any]] = []
    for mode, sign in (("camera_ray", 1.0), ("reversed_ray", -1.0)):
        ray = direction * sign
        if abs(float(ray[2])) < 1e-6:
            continue
        scale = (float(table_z) - float(origin[2])) / float(ray[2])
        if scale <= 0:
            continue
        point = origin + scale * ray
        reach = float(np.linalg.norm(point[:2]))
        candidates.append(
            {
                "mode": mode,
                "scale": float(scale),
                "point": point,
                "reach_m": reach,
                "within_reach": reach <= max_reach,
            }
        )
    return candidates


class ClickTouchRuntime:
    def __init__(self, cfg: Dict[str, Any], yes: bool = False):
        self.cfg = cfg
        self.yes = yes
        self.output_dir = ensure_dir(Path(cfg["paths"].get("output_dir", "target_positioning_output")) / "click_touch")
        self.calibration = load_calibration_bundle(cfg)
        self.taskbook_arm = TaskbookSO101Adapter(cfg["arm"])
        self.camera = Camera(cfg["camera"])
        self.camera_lock = threading.Lock()
        self.control_lock = threading.Lock()
        self.bus = SerialServoBus(
            port=cfg["serial"]["port"],
            baudrate=int(cfg["serial"]["baudrate"]),
            timeout_sec=float(cfg["serial"]["timeout_sec"]),
        )
        self.arm = SO101Arm(cfg["arm"], bus=self.bus)
        self.current_pose = dict(cfg["arm"]["home_positions"])

    def __enter__(self) -> "ClickTouchRuntime":
        self.camera.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.camera.__exit__(exc_type, exc, tb)
        self.bus.close()

    def home(self) -> Dict[str, Any]:
        with self.control_lock:
            speed = int(self.cfg["touch"].get("servo_speed", 260))
            acc = int(self.cfg["touch"].get("servo_acc", 12))
            self.arm.move_positions(self.cfg["arm"]["home_positions"], speed=speed, acc=acc)
            self.current_pose = dict(self.cfg["arm"]["home_positions"])
        return {"ok": True, "message": "机械臂已回到 Home。", "detail": {"pose": self.current_pose}}

    def snapshot(self) -> bytes:
        with self.camera_lock:
            frame = self.camera.read()
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            raise RuntimeError("JPEG 编码失败。")
        return encoded.tobytes()

    def _latest_frame(self) -> np.ndarray:
        with self.camera_lock:
            return self.camera.read()

    def click_to_target(self, u: float, v: float) -> Dict[str, Any]:
        home_pose = self.cfg["arm"]["home_positions"]
        # The preview is intended to be captured at Home.  Keep the math explicit:
        # click pixel -> wrist camera ray -> base frame -> table-plane point.
        base_T_link = self.taskbook_arm.base_T_reference_link(home_pose, self.calibration.reference_link)
        base_T_camera = base_T_link @ self.calibration.link_T_camera
        ray_camera = undistorted_pixel_ray((u, v), self.calibration.camera_matrix, self.calibration.dist_coeffs)
        origin, direction = ray_in_base(base_T_camera, ray_camera)

        table_z = float(self.cfg["touch"].get("table_z_m", 0.025))
        max_reach = float(self.cfg.get("target_localization", {}).get("max_reach_m", self.cfg["touch"].get("max_reach_m", 0.24)))
        candidates = intersect_table_candidates(origin, direction, table_z=table_z, max_reach=max_reach)
        if not candidates:
            raise RuntimeError("点击射线没有和桌面平面形成可用交点，请先回 Home 或检查手眼标定方向。")
        reachable = [item for item in candidates if item["within_reach"]]
        chosen = min(reachable or candidates, key=lambda item: item["reach_m"])
        target = np.asarray(chosen["point"], dtype=np.float64)

        pre_target = target.copy()
        pre_target[2] += float(self.cfg["touch"].get("pre_touch_offset_m", 0.035))
        touch_target = target.copy()
        touch_target[2] += float(self.cfg["touch"].get("touch_depth_m", 0.025))
        pre_positions, pre_error = self.taskbook_arm.solve_raw_positions(pre_target, home_pose)
        touch_positions, touch_error = self.taskbook_arm.solve_raw_positions(touch_target, pre_positions)

        return {
            "pixel": [float(u), float(v)],
            "reference_link": self.calibration.reference_link,
            "ray_origin_base": origin.tolist(),
            "ray_direction_base": direction.tolist(),
            "candidates": [
                {
                    "mode": item["mode"],
                    "scale": item["scale"],
                    "point": item["point"].tolist(),
                    "reach_m": item["reach_m"],
                    "within_reach": item["within_reach"],
                }
                for item in candidates
            ],
            "chosen_mode": chosen["mode"],
            "target_base_xyz_m": target.tolist(),
            "pre_touch_positions": pre_positions,
            "touch_positions": touch_positions,
            "ik_error_m": {"pre": float(pre_error), "touch": float(touch_error)},
        }

    def handle_click(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        u = float(payload["u"])
        v = float(payload["v"])
        execute = bool(payload.get("execute", False))
        grasp = bool(payload.get("grasp", False))
        pre_only = bool(payload.get("pre_only", False))
        allow_large_motion = bool(payload.get("allow_large_motion", False))

        result = self.click_to_target(u, v)
        validate_servo_motion(self.cfg, result["touch_positions"], allow_large_motion)

        frame = self._latest_frame()
        debug = frame.copy()
        cv2.circle(debug, (int(round(u)), int(round(v))), 7, (255, 255, 255), -1)
        cv2.circle(debug, (int(round(u)), int(round(v))), 13, (0, 0, 255), 2)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        debug_path = self.output_dir / f"click_{stamp}.jpg"
        json_path = self.output_dir / f"click_{stamp}.json"
        cv2.imwrite(str(debug_path), debug)
        result["debug_image"] = str(debug_path)

        if execute:
            with self.control_lock:
                speed = int(self.cfg["touch"].get("servo_speed", 260))
                acc = int(self.cfg["touch"].get("servo_acc", 12))
                self.arm.move_positions(self.cfg["arm"]["home_positions"], speed=speed, acc=acc)
                time.sleep(0.25)
                self.arm.move_positions(result["pre_touch_positions"], speed=speed, acc=acc)
                if not pre_only:
                    self.arm.move_positions(result["touch_positions"], speed=speed, acc=acc)
                    if grasp:
                        self.arm.move_one("gripper", int(self.cfg["touch"].get("gripper_close_pos", 2094)), speed=speed, acc=acc)
                        time.sleep(0.3)
                self.arm.move_positions(self.cfg["arm"]["home_positions"], speed=speed, acc=acc)
                self.current_pose = dict(self.cfg["arm"]["home_positions"])
            result["executed"] = True
        else:
            result["executed"] = False

        save_json(json_path, result)
        result["result_json"] = str(json_path)
        return {"ok": True, "message": "点击目标已计算完成。" + (" 已执行。" if execute else " 未执行。"), "detail": result}


PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>JARVIS Click Touch</title>
  <style>
    body { font-family: system-ui, "Microsoft YaHei", sans-serif; margin: 18px; background: #f4f6f8; color: #1f2933; }
    .row { display: flex; gap: 18px; align-items: flex-start; }
    #frame { width: min(78vw, 820px); border: 2px solid #334155; background: #111827; cursor: crosshair; }
    button, label { font-size: 15px; margin-right: 12px; }
    button { padding: 7px 12px; }
    pre { width: min(42vw, 560px); min-height: 420px; overflow: auto; background: #111827; color: #e5e7eb; padding: 12px; }
  </style>
</head>
<body>
  <h2>JARVIS Click Touch</h2>
  <div>
    <button onclick="home()">回 Home 并刷新</button>
    <button onclick="refresh()">刷新图像</button>
    <label><input id="execute" type="checkbox"> 执行动作</label>
    <label><input id="preonly" type="checkbox" checked> 只到预触碰位</label>
    <label><input id="grasp" type="checkbox"> 夹取</label>
    <label><input id="large" type="checkbox"> 允许大动作</label>
  </div>
  <p>先点“回 Home 并刷新”，然后点击图像中的目标点。首次建议勾选“只到预触碰位”。</p>
  <div class="row">
    <img id="frame" src="/snapshot.jpg" onclick="clickImage(event)" />
    <pre id="log">等待点击...</pre>
  </div>
<script>
function refresh() {
  document.getElementById("frame").src = "/snapshot.jpg?t=" + Date.now();
}
async function home() {
  const res = await fetch("/home", {method: "POST"});
  document.getElementById("log").textContent = JSON.stringify(await res.json(), null, 2);
  refresh();
}
async function clickImage(event) {
  const img = event.target;
  const rect = img.getBoundingClientRect();
  const u = (event.clientX - rect.left) * img.naturalWidth / rect.width;
  const v = (event.clientY - rect.top) * img.naturalHeight / rect.height;
  document.getElementById("log").textContent = "计算中: (" + u.toFixed(1) + ", " + v.toFixed(1) + ")";
  const payload = {
    u, v,
    execute: document.getElementById("execute").checked,
    pre_only: document.getElementById("preonly").checked,
    grasp: document.getElementById("grasp").checked,
    allow_large_motion: document.getElementById("large").checked
  };
  const res = await fetch("/click", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)});
  document.getElementById("log").textContent = JSON.stringify(await res.json(), null, 2);
  refresh();
}
setInterval(refresh, 1600);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    runtime: ClickTouchRuntime

    def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
        self._send(json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"), "application/json; charset=utf-8", status)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        try:
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send(PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/snapshot.jpg":
                self._send(self.runtime.snapshot(), "image/jpeg")
            else:
                self._send_json({"ok": False, "message": f"unknown path: {path}"}, 404)
        except Exception as exc:
            LOGGER.exception("GET failed")
            self._send_json({"ok": False, "message": str(exc), "detail": {}}, 500)

    def do_POST(self) -> None:  # noqa: N802
        try:
            path = self.path.split("?", 1)[0]
            if path == "/home":
                self._send_json(self.runtime.home())
            elif path == "/click":
                self._send_json(self.runtime.handle_click(self._read_json()))
            else:
                self._send_json({"ok": False, "message": f"unknown path: {path}"}, 404)
        except Exception as exc:
            LOGGER.exception("POST failed")
            self._send_json({"ok": False, "message": str(exc), "detail": {}}, 500)

    def log_message(self, fmt: str, *args: Any) -> None:
        LOGGER.info("%s - %s", self.address_string(), fmt % args)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--camera-device", default="")
    parser.add_argument("--camera-rotate", type=int, default=None)
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.camera_device:
        cfg["camera"]["device"] = args.camera_device
    if args.camera_rotate is not None:
        cfg["camera"]["rotate_deg"] = args.camera_rotate

    logging.basicConfig(level=getattr(logging, cfg.get("system", {}).get("log_level", "INFO")), format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    with ClickTouchRuntime(cfg, yes=args.yes) as runtime:
        Handler.runtime = runtime
        server = ThreadingHTTPServer((args.host, args.port), Handler)
        LOGGER.info("Click-to-touch GUI: http://%s:%s", args.host, args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            LOGGER.info("关闭 click-to-touch GUI。")
        finally:
            server.server_close()


if __name__ == "__main__":
    main()

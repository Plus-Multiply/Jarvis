"""Taskbook visual-guidance GUI for SO101/LeKiwi.

This is the acceptance-oriented pipeline for task 3/4:

1. Move the wrist camera through several small poses and save a dataset.
2. Select a target either by clicking the first image or by text/VLM.
3. Track/select the same target in multiple views.
4. Triangulate the 3D point in the robot base frame.
5. Solve SO101 IK with the course-provided URDF runtime.
6. Optionally execute pre-touch/touch/grasp on the real arm.

Run on the Raspberry Pi and open the printed URL from the PC browser.
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    triangulate_rays,
)
from run_generic_visual_touch import call_vlm_target_selector, validate_servo_motion
from taskbook_so101_adapter import TaskbookSO101Adapter


LOGGER = logging.getLogger("web_taskbook_guidance")


def undistorted_pixel_ray(pixel: Tuple[float, float], camera_matrix: np.ndarray, dist_coeffs: np.ndarray) -> np.ndarray:
    pts = np.asarray([[pixel]], dtype=np.float64)
    normalized = cv2.undistortPoints(pts, camera_matrix, dist_coeffs).reshape(2)
    ray = np.array([normalized[0], normalized[1], 1.0], dtype=np.float64)
    return ray / max(1e-9, float(np.linalg.norm(ray)))


def image_bgr_to_jpg_bytes(frame: np.ndarray, quality: int = 82) -> bytes:
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG 编码失败。")
    return encoded.tobytes()


class TaskbookGuidanceRuntime:
    def __init__(self, cfg: Dict[str, Any], yes: bool = False):
        self.cfg = cfg
        self.yes = yes
        self.calibration = load_calibration_bundle(cfg)
        self.taskbook_arm = TaskbookSO101Adapter(cfg["arm"])
        self.output_root = ensure_dir(Path(cfg["paths"].get("output_dir", "target_positioning_output")) / "taskbook_guidance")
        self.camera = Camera(cfg["camera"])
        self.bus = SerialServoBus(
            port=cfg["serial"]["port"],
            baudrate=int(cfg["serial"]["baudrate"]),
            timeout_sec=float(cfg["serial"]["timeout_sec"]),
        )
        self.arm = SO101Arm(cfg["arm"], bus=self.bus)
        self.camera_lock = threading.Lock()
        self.control_lock = threading.Lock()
        self.frames: List[np.ndarray] = []
        self.records: List[Dict[str, Any]] = []
        self.session_dir: Path | None = None
        self.last_result: Dict[str, Any] | None = None

    def __enter__(self) -> "TaskbookGuidanceRuntime":
        self.camera.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.camera.__exit__(exc_type, exc, tb)
        self.bus.close()

    def _capture_frame(self) -> np.ndarray:
        with self.camera_lock:
            return self.camera.read()

    def _pose_to_camera_transform(self, pose: Dict[str, int]) -> np.ndarray:
        base_T_link = self.taskbook_arm.base_T_reference_link(pose, self.calibration.reference_link)
        return base_T_link @ self.calibration.link_T_camera

    def collect(self, num_views: int, no_motion: bool = False) -> Dict[str, Any]:
        target_cfg = self.cfg.get("target_localization", {})
        poses = target_cfg.get("view_poses", [self.cfg["arm"]["home_positions"]])
        poses = [self.cfg["arm"]["home_positions"]] if no_motion else poses[: max(2, int(num_views))]
        stamp = time.strftime("%Y%m%d_%H%M%S")
        session_dir = ensure_dir(self.output_root / f"session_{stamp}")
        frames_dir = ensure_dir(session_dir / "camera_pose_frames")
        speed = int(target_cfg.get("servo_speed", 260))
        acc = int(target_cfg.get("servo_acc", 12))
        settle = float(target_cfg.get("settle_sec", 0.45))

        self.frames = []
        self.records = []
        with self.control_lock:
            for index, pose in enumerate(poses):
                if not no_motion:
                    LOGGER.info("[collect] view=%s pose=%s", index, pose)
                    self.arm.move_positions(pose, speed=speed, acc=acc)
                    time.sleep(settle)
                frame = self._capture_frame()
                image_name = f"frame_{index:04d}.jpg"
                cv2.imwrite(str(frames_dir / image_name), frame)
                base_T_camera = self._pose_to_camera_transform(pose)
                self.frames.append(frame)
                self.records.append(
                    {
                        "image": image_name,
                        "timestamp": time.time(),
                        "R": base_T_camera[:3, :3].tolist(),
                        "t": base_T_camera[:3, 3].tolist(),
                        "arm_positions": {name: int(value) for name, value in pose.items()},
                    }
                )

        intr = {
            "camera_matrix": self.calibration.camera_matrix.tolist(),
            "dist_coeffs": self.calibration.dist_coeffs.reshape(-1).tolist(),
        }
        dataset = {
            "pose_convention": "c2w",
            "camera_intrinsics": {
                "fx": float(self.calibration.camera_matrix[0, 0]),
                "fy": float(self.calibration.camera_matrix[1, 1]),
                "cx": float(self.calibration.camera_matrix[0, 2]),
                "cy": float(self.calibration.camera_matrix[1, 2]),
                "distortion": self.calibration.dist_coeffs.reshape(-1).tolist(),
            },
            "camera_matrix": self.calibration.camera_matrix.tolist(),
            "dist_coeffs": self.calibration.dist_coeffs.reshape(-1).tolist(),
            "reference_link": self.calibration.reference_link,
            "frames": self.records,
            "intrinsics_full": intr,
        }
        save_json(session_dir / "camera_pose_dataset.json", dataset)
        self.session_dir = session_dir
        return {
            "ok": True,
            "message": f"已采集 {len(self.frames)} 个视角。",
            "detail": {"session_dir": str(session_dir), "frame_count": len(self.frames)},
        }

    def frame_jpg(self, index: int = 0) -> bytes:
        if not self.frames:
            frame = self._capture_frame()
        else:
            frame = self.frames[max(0, min(index, len(self.frames) - 1))]
        return image_bgr_to_jpg_bytes(frame)

    def _observations_from_points(self, points: List[Tuple[float, float]]) -> List[Dict[str, Any]]:
        observations = []
        for index, (u, v) in enumerate(points):
            if index >= len(self.records):
                break
            frame = self.frames[index]
            height, width = frame.shape[:2]
            if not (0 <= u < width and 0 <= v < height):
                continue
            base_T_camera = self._pose_to_camera_transform(self.records[index]["arm_positions"])
            ray_camera = undistorted_pixel_ray((u, v), self.calibration.camera_matrix, self.calibration.dist_coeffs)
            origin, direction = ray_in_base(base_T_camera, ray_camera)
            observations.append(
                {
                    "view_index": index,
                    "pixel": [float(u), float(v)],
                    "ray_origin_base": origin.tolist(),
                    "ray_direction_base": direction.tolist(),
                }
            )
        return observations

    def _track_clicked_point(self, u: float, v: float) -> Tuple[List[Tuple[float, float]], List[Dict[str, Any]]]:
        if len(self.frames) < 2:
            raise RuntimeError("请先采集至少 2 个视角。")
        points: List[Tuple[float, float]] = [(float(u), float(v))]
        debug = [{"view_index": 0, "pixel": [float(u), float(v)], "source": "click"}]
        prev_gray = cv2.cvtColor(self.frames[0], cv2.COLOR_BGR2GRAY)
        prev_point = np.array([[[float(u), float(v)]]], dtype=np.float32)
        for index in range(1, len(self.frames)):
            next_gray = cv2.cvtColor(self.frames[index], cv2.COLOR_BGR2GRAY)
            next_point, status, err = cv2.calcOpticalFlowPyrLK(
                prev_gray,
                next_gray,
                prev_point,
                None,
                winSize=(31, 31),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
            )
            if next_point is None or status is None or int(status.reshape(-1)[0]) != 1:
                debug.append({"view_index": index, "tracked": False})
                break
            nu, nv = [float(x) for x in next_point.reshape(2)]
            height, width = self.frames[index].shape[:2]
            if not (0 <= nu < width and 0 <= nv < height):
                debug.append({"view_index": index, "tracked": False, "reason": "out_of_bounds", "pixel": [nu, nv]})
                break
            points.append((nu, nv))
            debug.append({"view_index": index, "pixel": [nu, nv], "source": "lk_track", "err": float(err.reshape(-1)[0])})
            prev_gray = next_gray
            prev_point = next_point
        return points, debug

    def _solve_and_optionally_execute(
        self,
        observations: List[Dict[str, Any]],
        execute: bool,
        pre_only: bool,
        grasp: bool,
        allow_large_motion: bool,
        label: str,
    ) -> Dict[str, Any]:
        if len(observations) < 2:
            raise RuntimeError(f"有效观测只有 {len(observations)} 个，至少需要 2 个。")
        rays = [
            (np.asarray(item["ray_origin_base"], dtype=np.float64), np.asarray(item["ray_direction_base"], dtype=np.float64))
            for item in observations
        ]
        target_base, residual, distances = triangulate_rays(rays)
        pre_target = target_base.copy()
        pre_target[2] += float(self.cfg["touch"].get("pre_touch_offset_m", 0.035))
        touch_target = target_base.copy()
        touch_target[2] += float(self.cfg["touch"].get("touch_depth_m", 0.025))
        home = self.cfg["arm"]["home_positions"]
        pre_positions, pre_error = self.taskbook_arm.solve_raw_positions(pre_target, home)
        touch_positions, touch_error = self.taskbook_arm.solve_raw_positions(touch_target, pre_positions)
        validate_servo_motion(self.cfg, touch_positions, allow_large_motion)
        result = {
            "label": label,
            "target_base_xyz_m": target_base.tolist(),
            "ray_residual_m": float(residual),
            "ray_distances_m": distances,
            "observations": observations,
            "pre_touch_positions": pre_positions,
            "touch_positions": touch_positions,
            "ik_error_m": {"pre": float(pre_error), "touch": float(touch_error)},
            "executed": False,
        }
        if execute:
            with self.control_lock:
                speed = int(self.cfg["touch"].get("servo_speed", 260))
                acc = int(self.cfg["touch"].get("servo_acc", 12))
                self.arm.move_positions(home, speed=speed, acc=acc)
                time.sleep(0.25)
                self.arm.move_positions(pre_positions, speed=speed, acc=acc)
                if not pre_only:
                    self.arm.move_positions(touch_positions, speed=speed, acc=acc)
                    if grasp:
                        self.arm.move_one("gripper", int(self.cfg["touch"].get("gripper_close_pos", 2094)), speed=speed, acc=acc)
                        time.sleep(0.3)
                self.arm.move_positions(home, speed=speed, acc=acc)
            result["executed"] = True
        if self.session_dir is not None:
            save_json(self.session_dir / f"{label}_result.json", result)
            self._save_debug_images(label, observations)
        self.last_result = result
        return result

    def _save_debug_images(self, label: str, observations: List[Dict[str, Any]]) -> None:
        if self.session_dir is None:
            return
        debug_dir = ensure_dir(self.session_dir / "debug")
        by_index = {int(item["view_index"]): item for item in observations}
        for index, frame in enumerate(self.frames):
            debug = frame.copy()
            item = by_index.get(index)
            if item:
                u, v = item["pixel"]
                cv2.circle(debug, (int(round(u)), int(round(v))), 7, (255, 255, 255), -1)
                cv2.circle(debug, (int(round(u)), int(round(v))), 13, (0, 0, 255), 2)
            cv2.imwrite(str(debug_dir / f"{label}_view_{index:02d}.jpg"), debug)

    def click(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        u = float(payload["u"])
        v = float(payload["v"])
        points, track_debug = self._track_clicked_point(u, v)
        observations = self._observations_from_points(points)
        result = self._solve_and_optionally_execute(
            observations=observations,
            execute=bool(payload.get("execute", False)),
            pre_only=bool(payload.get("pre_only", True)),
            grasp=bool(payload.get("grasp", False)),
            allow_large_motion=bool(payload.get("allow_large_motion", False)),
            label="click",
        )
        result["track_debug"] = track_debug
        return {"ok": True, "message": "点击 landmark 已完成 3D 定位/IK。", "detail": result}

    def text_target(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.frames:
            raise RuntimeError("请先采集多视角数据。")
        instruction = str(payload.get("instruction", "")).strip()
        if not instruction:
            raise RuntimeError("请输入目标描述，例如：瓶子、方块、红色盒子。")
        observations = []
        selections = []
        for index, frame in enumerate(self.frames):
            selection = call_vlm_target_selector(frame, instruction, self.cfg)
            selections.append({"view_index": index, "selection": selection})
            if not selection.get("visible") or not selection.get("point_original"):
                continue
            u, v = [float(x) for x in selection["point_original"]]
            observations.extend(self._observations_from_points([(u, v)])[-1:])
        result = self._solve_and_optionally_execute(
            observations=observations,
            execute=bool(payload.get("execute", False)),
            pre_only=bool(payload.get("pre_only", True)),
            grasp=bool(payload.get("grasp", False)),
            allow_large_motion=bool(payload.get("allow_large_motion", False)),
            label="text_target",
        )
        result["vlm_selections"] = selections
        return {"ok": True, "message": f"文本目标“{instruction}”已完成 3D 定位/IK。", "detail": result}

    def home(self) -> Dict[str, Any]:
        with self.control_lock:
            speed = int(self.cfg["touch"].get("servo_speed", 260))
            acc = int(self.cfg["touch"].get("servo_acc", 12))
            self.arm.move_positions(self.cfg["arm"]["home_positions"], speed=speed, acc=acc)
        return {"ok": True, "message": "机械臂已回 Home。", "detail": {"home": self.cfg["arm"]["home_positions"]}}


PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>JARVIS Taskbook Visual Guidance</title>
  <style>
    body { font-family: system-ui, "Microsoft YaHei", sans-serif; margin: 18px; background: #f4f6f8; color: #1f2933; }
    .bar { margin-bottom: 10px; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
    #frame { width: min(76vw, 820px); border: 2px solid #334155; background: #111827; cursor: crosshair; }
    button, input, label { font-size: 15px; }
    button { padding: 7px 12px; }
    pre { width: min(43vw, 620px); min-height: 520px; overflow: auto; background: #111827; color: #e5e7eb; padding: 12px; }
    .row { display: flex; gap: 18px; align-items: flex-start; }
  </style>
</head>
<body>
  <h2>JARVIS 任务书视觉引导联调</h2>
  <div class="bar">
    <button onclick="collect()">采集多视角数据</button>
    <button onclick="home()">回 Home</button>
    <button onclick="refresh()">刷新</button>
    <label>视角数 <input id="views" type="number" value="4" min="2" max="8" style="width:60px"></label>
    <label><input id="execute" type="checkbox"> 执行动作</label>
    <label><input id="preonly" type="checkbox" checked> 只到预触碰位</label>
    <label><input id="grasp" type="checkbox"> 夹取</label>
    <label><input id="large" type="checkbox"> 允许大动作</label>
  </div>
  <div class="bar">
    <input id="targetText" placeholder="目标描述，例如：瓶子/方块/红色盒子" style="width:260px">
    <button onclick="textTarget()">VLM 识别 + 选点 + IK</button>
  </div>
  <p>任务三：先采集，再点击第一张图上的目标点。任务四：先采集，再输入目标描述让 VLM 自动选点。首次建议只到预触碰位。</p>
  <div class="row">
    <img id="frame" src="/frame.jpg" onclick="clickImage(event)" />
    <pre id="log">先点击“采集多视角数据”。</pre>
  </div>
<script>
function options() {
  return {
    execute: document.getElementById("execute").checked,
    pre_only: document.getElementById("preonly").checked,
    grasp: document.getElementById("grasp").checked,
    allow_large_motion: document.getElementById("large").checked
  };
}
async function post(path, payload={}) {
  document.getElementById("log").textContent = "处理中...";
  const res = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)});
  const data = await res.json();
  document.getElementById("log").textContent = JSON.stringify(data, null, 2);
  refresh();
}
function refresh() { document.getElementById("frame").src = "/frame.jpg?t=" + Date.now(); }
function collect() { post("/collect", {num_views: Number(document.getElementById("views").value || 4)}); }
function home() { post("/home", {}); }
function textTarget() {
  post("/text_target", Object.assign({instruction: document.getElementById("targetText").value}, options()));
}
function clickImage(event) {
  const img = event.target;
  const rect = img.getBoundingClientRect();
  const u = (event.clientX - rect.left) * img.naturalWidth / rect.width;
  const v = (event.clientY - rect.top) * img.naturalHeight / rect.height;
  post("/click", Object.assign({u, v}, options()));
}
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    runtime: TaskbookGuidanceRuntime

    def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: Dict[str, Any], status: int = 200) -> None:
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
            elif path == "/frame.jpg":
                self._send(self.runtime.frame_jpg(), "image/jpeg")
            else:
                self._json({"ok": False, "message": f"unknown path: {path}"}, 404)
        except Exception as exc:
            LOGGER.exception("GET failed")
            self._json({"ok": False, "message": str(exc), "detail": {}}, 500)

    def do_POST(self) -> None:  # noqa: N802
        try:
            path = self.path.split("?", 1)[0]
            payload = self._read_json()
            if path == "/collect":
                self._json(self.runtime.collect(num_views=int(payload.get("num_views", 4)), no_motion=bool(payload.get("no_motion", False))))
            elif path == "/click":
                self._json(self.runtime.click(payload))
            elif path == "/text_target":
                self._json(self.runtime.text_target(payload))
            elif path == "/home":
                self._json(self.runtime.home())
            else:
                self._json({"ok": False, "message": f"unknown path: {path}"}, 404)
        except Exception as exc:
            LOGGER.exception("POST failed")
            self._json({"ok": False, "message": str(exc), "detail": {}}, 500)

    def log_message(self, fmt: str, *args: Any) -> None:
        LOGGER.info("%s - %s", self.address_string(), fmt % args)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--camera-device", default="")
    parser.add_argument("--camera-rotate", type=int, default=None)
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.camera_device:
        cfg["camera"]["device"] = args.camera_device
    if args.camera_rotate is not None:
        cfg["camera"]["rotate_deg"] = args.camera_rotate

    logging.basicConfig(
        level=getattr(logging, str(cfg.get("system", {}).get("log_level", "INFO")).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    with TaskbookGuidanceRuntime(cfg, yes=args.yes) as runtime:
        Handler.runtime = runtime
        server = ThreadingHTTPServer((args.host, args.port), Handler)
        LOGGER.info("Taskbook visual guidance GUI: http://%s:%s", args.host, args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            LOGGER.info("关闭视觉引导 GUI。")
        finally:
            server.server_close()


if __name__ == "__main__":
    main()

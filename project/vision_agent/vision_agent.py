"""
JARVIS 视觉理解 Agent

职责：
1. 获取相机图像或本地测试图。
2. 根据自然语言目标进行开放词表检测，输出 2D bbox。
3. 根据相机内参和深度估计目标 3D 坐标。
4. 生成场景描述，供对话或任务规划使用。

当前没有机器人硬件时：
- hardware_mode=False：使用 PC 摄像头 cv2.VideoCapture(0)，或读取本地图片。

真实硬件阶段：
- hardware_mode=True：订阅 ROS `/camera/image_raw`。
"""

from __future__ import annotations

import logging
import base64
import json
import os
import random
import re
import time
from pathlib import Path
from urllib import request, error
from http.client import RemoteDisconnected
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

try:
    import cv2
except ImportError:  # 允许没有 OpenCV 时仍能导入模块，便于代码审阅。
    cv2 = None  # type: ignore


LOGGER = logging.getLogger(__name__)

BBox = Tuple[int, int, int, int]
Point3D = Tuple[float, float, float]


@dataclass
class DetectionResult:
    """视觉检测结果。"""

    label: str
    bbox: BBox
    confidence: float
    center: Tuple[int, int]


@dataclass
class TargetObservation:
    """开放词表目标观测结果。

    这是给 Orchestrator / ControlAgent 使用的通用视觉接口：
    前视摄像头用于远距离发现和底盘靠近，腕部摄像头用于近距离触碰/夹取。
    """

    visible: bool
    label: str
    bbox: BBox
    center_uv: Tuple[int, int]
    confidence: float
    camera_name: str
    image_size: Tuple[int, int]
    image_path: str = ""
    reason: str = ""


class VisionAgent:
    """视觉理解层：目标检测、3D 坐标估计、场景描述。"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.hardware_mode = bool(config["system"].get("hardware_mode", False))
        self.vision_cfg = config["vision"]
        self.ros_cfg = config["ros"]
        self.frame = None
        self.frames: Dict[str, Any] = {}
        self.static_frame = False
        self.captures: Dict[str, Any] = {}
        self.active_camera = str(self.vision_cfg.get("default_camera", "front"))
        self.camera_subscriber = None
        self.yolo_model = None
        self.opencv_yolo_net = None
        self.remote_client = None
        self.remote_vision_enabled = bool(config.get("robot_exec", {}).get("enabled", False)) and bool(
            config.get("robot_exec", {}).get("use_remote_vision", True)
        )

        if self.remote_vision_enabled:
            self._init_remote_vision_client()
            self.capture = None
        elif self.hardware_mode:
            self._init_ros_camera()
        else:
            self.capture = self._init_software_camera()
        LOGGER.info("视觉默认摄像头：%s", self.active_camera)

    def _init_remote_vision_client(self) -> None:
        """PC 主脑模式：通过树莓派执行器 HTTP 接口获取相机帧。"""

        try:
            from robot_client.robot_exec_client import RobotExecClient
        except ImportError as exc:
            raise RuntimeError("缺少 robot_client 模块，无法启用远程视觉。") from exc

        remote_cfg = self.config.get("robot_exec", {})
        base_url = str(remote_cfg.get("base_url", "http://172.30.65.115:8788"))
        timeout_sec = float(remote_cfg.get("timeout_sec", 12))
        self.remote_client = RobotExecClient(base_url=base_url, timeout_sec=timeout_sec)
        LOGGER.info("远程视觉已启用：%s", base_url)

    def _init_ros_camera(self) -> None:
        """真实硬件模式：初始化 ROS 图像订阅。"""

        # TODO: HARDWARE HOOK - 如果使用 ROS 相机，import rospy/rclpy、sensor_msgs/Image、cv_bridge。
        # TODO: HARDWARE HOOK - 订阅 self.ros_cfg["camera_topic"]，在 callback 中更新 self.frame。
        # 当前硬件阶段也允许直接使用 PC 摄像头，便于 Lekiwi 未接 ROS 相机时联调。
        LOGGER.info("硬件模式已开启。若未接 ROS 相机，将尝试使用 PC 摄像头作为视觉输入。")
        self.capture = self._init_software_camera()

    def _init_software_camera(self):
        """软件模式：读取本地图片或打开 PC 摄像头。"""

        if cv2 is None:
            LOGGER.warning("未安装 OpenCV，视觉 Agent 将使用纯 Mock 图像。")
            return None

        image_path = self.vision_cfg.get("mock_image_path", "")
        if image_path:
            frame = cv2.imread(image_path)
            if frame is not None:
                self.frame = frame
                self.static_frame = True
                LOGGER.info("已加载本地测试图片：%s", image_path)
                return None
            LOGGER.warning("本地测试图片读取失败，将尝试打开摄像头：%s", image_path)

        if self.hardware_mode and self.vision_cfg.get("cameras"):
            return self._init_hardware_usb_cameras()

        webcam_index = int(self.vision_cfg.get("webcam_index", 0))
        capture = None
        backends = []
        for backend_name in ("CAP_DSHOW", "CAP_MSMF", "CAP_ANY"):
            backend = getattr(cv2, backend_name, None)
            if backend is not None:
                backends.append((backend, backend_name.replace("CAP_", "")))
        if not backends:
            backends.append((0, "DEFAULT"))

        for backend, name in backends:
            trial = cv2.VideoCapture(webcam_index, backend)
            if trial.isOpened():
                LOGGER.info("PC 摄像头初始化成功：index=%s backend=%s", webcam_index, name)
                capture = trial
                break
            trial.release()

        if capture is None:
            LOGGER.warning("PC 摄像头打开失败，将使用 Mock 检测结果。")
            return None
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.vision_cfg.get("image_width", 640)))
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.vision_cfg.get("image_height", 480)))
        return capture

    def _init_hardware_usb_cameras(self):
        """硬件模式：按配置打开实体 USB 摄像头。"""

        default_capture = None
        camera_cfgs = self.vision_cfg.get("cameras", {})
        for name, camera_cfg in camera_cfgs.items():
            device = camera_cfg.get("device", "")
            capture = self._open_camera_device(device, name, camera_cfg)
            if capture is None:
                continue
            self.captures[name] = capture
            if name == self.active_camera:
                default_capture = capture

        if default_capture is None and self.captures:
            self.active_camera = next(iter(self.captures.keys()))
            default_capture = self.captures[self.active_camera]

        if default_capture is None:
            LOGGER.warning("实体 USB 摄像头打开失败，将使用 Mock 检测结果。")
        return default_capture

    def _open_camera_device(self, device: Any, name: str, camera_cfg: Optional[Dict[str, Any]] = None):
        """打开单个摄像头，支持 /dev/videoX 或整数 index。"""

        if cv2 is None:
            return None

        camera_cfg = camera_cfg or {}
        capture = self._try_open_camera_device(device)
        if not capture.isOpened():
            LOGGER.warning("摄像头打开失败：name=%s device=%s", name, device)
            capture.release()
            return None

        fourcc = str(camera_cfg.get("fourcc", self.vision_cfg.get("camera_fourcc", "MJPG"))).upper()
        if fourcc and len(fourcc) == 4:
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(camera_cfg.get("width", self.vision_cfg.get("image_width", 640))))
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(camera_cfg.get("height", self.vision_cfg.get("image_height", 480))))
        capture.set(cv2.CAP_PROP_FPS, float(camera_cfg.get("fps", 30)))
        capture.set(cv2.CAP_PROP_BUFFERSIZE, int(camera_cfg.get("buffer_size", 1)))
        LOGGER.info(
            "摄像头初始化成功：name=%s device=%s fourcc=%s fps=%s",
            name,
            device,
            fourcc,
            camera_cfg.get("fps", 30),
        )
        return capture

    def _try_open_camera_device(self, device: Any):
        """兼容树莓派上 /dev/videoX 路径和数字 index 的 OpenCV 打开差异。"""

        candidates = []
        if isinstance(device, str):
            dev = device.strip()
            match = re.fullmatch(r"/dev/video(\d+)", dev)
            if match:
                index = int(match.group(1))
                candidates.append((index, getattr(cv2, "CAP_V4L2", 0)))
                candidates.append((index, None))
            elif dev.isdigit():
                index = int(dev)
                candidates.append((index, getattr(cv2, "CAP_V4L2", 0)))
                candidates.append((index, None))
            candidates.append((dev, None))
        else:
            candidates.append((device, getattr(cv2, "CAP_V4L2", 0)))
            candidates.append((device, None))

        last_capture = None
        for source, backend in candidates:
            capture = cv2.VideoCapture(source) if backend is None else cv2.VideoCapture(source, backend)
            if capture.isOpened():
                return capture
            capture.release()
            last_capture = capture
        return last_capture or cv2.VideoCapture(device)

    def get_frame(self, camera_name: Optional[str] = None):
        """获取最新图像帧。"""

        camera_name = camera_name or self.active_camera
        if self.remote_vision_enabled and self.remote_client is not None:
            try:
                frame = self.remote_client.snapshot_frame(camera_name)
                self.frame = frame
                self.frames[camera_name] = frame
                return frame
            except Exception as exc:
                LOGGER.warning("远程摄像头取帧失败：camera=%s error=%s", camera_name, exc)
                return self.frames.get(camera_name, self.frame)

        if self.hardware_mode:
            # TODO: HARDWARE HOOK - 如接入 ROS 相机，应优先返回 ROS callback 中缓存的最新图像。
            if self.static_frame and self.frame is not None:
                return self.frame
            frame = self._read_camera_frame(camera_name)
            if frame is not None:
                return frame
            if camera_name in self.frames:
                return self.frames[camera_name]
            if self.frame is not None:
                return self.frame

        if self.static_frame and self.frame is not None:
            return self.frame

        return self._read_camera_frame(camera_name)

    def _read_camera_frame(self, camera_name: Optional[str] = None):
        """从摄像头读取一帧，并尽量避开刚启动/曝光异常时的黑帧。"""

        camera_name = camera_name or self.active_camera
        capture = self.captures.get(camera_name)
        if capture is None and not (self.hardware_mode and self.vision_cfg.get("cameras")):
            capture = getattr(self, "capture", None)
        if capture is None:
            LOGGER.warning("摄像头未打开：name=%s", camera_name)
            return None

        best_frame = None
        best_brightness = -1.0
        for _ in range(8):
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            frame = self._apply_camera_transform(frame, camera_name)
            brightness = float(frame.mean())
            if brightness > best_brightness:
                best_frame = frame
                best_brightness = brightness
            # 平均亮度过低通常是黑帧；继续多读几帧等自动曝光。
            if brightness >= 25.0:
                self.frame = frame
                self.frames[camera_name] = frame
                LOGGER.info("摄像头帧亮度：%.1f", brightness)
                return frame

        if best_frame is not None:
            self.frame = best_frame
            self.frames[camera_name] = best_frame
            LOGGER.warning("摄像头画面偏暗，平均亮度 %.1f。请检查镜头、光照或摄像头占用。", best_brightness)
            return best_frame
        return None

    def _apply_camera_transform(self, frame: Any, camera_name: str):
        """按配置修正摄像头方向。"""

        if cv2 is None:
            return frame

        camera_cfg = self.vision_cfg.get("cameras", {}).get(camera_name, {})
        rotate_deg = int(camera_cfg.get("rotate_deg", 0))
        if rotate_deg == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        if rotate_deg == -90 or rotate_deg == 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if abs(rotate_deg) == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        return frame

    def locate_target(self, target: str, camera_name: str = "front") -> TargetObservation:
        """用指定摄像头定位自然语言目标。

        主路径：VLM 开放词表选点/框。
        兜底：复用 YOLO/颜色/人脸检测。
        """

        frame = self.get_frame(camera_name)
        if frame is None:
            width = int(self.vision_cfg.get("image_width", 640))
            height = int(self.vision_cfg.get("image_height", 480))
            return TargetObservation(
                visible=False,
                label=target,
                bbox=(0, 0, 0, 0),
                center_uv=(width // 2, height // 2),
                confidence=0.0,
                camera_name=camera_name,
                image_size=(width, height),
                reason="camera_frame_unavailable",
            )

        locate_cfg = self.vision_cfg.get("locate", {})
        prefer_detector = camera_name == "front" and bool(locate_cfg.get("front_prefer_detector", True))
        prefer_vlm = camera_name == "wrist" and bool(locate_cfg.get("wrist_prefer_vlm", True))

        if not prefer_detector or prefer_vlm:
            vlm_observation = self._locate_target_with_vlm(target, frame, camera_name)
            if vlm_observation and vlm_observation.visible:
                return vlm_observation

        detection = self.detect_target(target, camera_name=camera_name, frame=frame)
        if detection.confidence <= 0.0 or detection.label == "lost":
            if prefer_detector:
                vlm_observation = self._locate_target_with_vlm(target, frame, camera_name)
                if vlm_observation and vlm_observation.visible:
                    return vlm_observation
            height, width = frame.shape[:2]
            return TargetObservation(
                visible=False,
                label=target,
                bbox=detection.bbox,
                center_uv=detection.center,
                confidence=detection.confidence,
                camera_name=camera_name,
                image_size=(width, height),
                reason="detector_target_not_found",
            )
        return self._observation_from_detection(target, detection, frame, camera_name, reason="detector_fallback")

    def _locate_target_with_vlm(self, target: str, frame: Any, camera_name: str) -> Optional[TargetObservation]:
        """调用 VLM 在图像中选择自然语言目标，返回可供控制的 bbox/中心点。"""

        vlm_cfg = self.vision_cfg.get("vlm", {})
        if not vlm_cfg.get("enabled", False) or cv2 is None:
            return None

        api_key = os.getenv(vlm_cfg.get("api_key_env", "VLM_API_KEY"), "")
        if not api_key:
            LOGGER.warning("VLM 目标定位已启用但未配置 API Key 环境变量。")
            return None

        height, width = frame.shape[:2]
        send_frame = frame
        scale = 1.0
        max_width = int(vlm_cfg.get("image_max_width", 640))
        if width > max_width:
            scale = max_width / width
            send_frame = cv2.resize(frame, (max_width, int(height * scale)))
        send_h, send_w = send_frame.shape[:2]

        quality = int(vlm_cfg.get("jpeg_quality", 75))
        ok, encoded = cv2.imencode(".jpg", send_frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return None

        data_url = "data:image/jpeg;base64," + base64.b64encode(encoded).decode("utf-8")
        prompt = (
            "你是机器人 JARVIS 的视觉目标定位模块。"
            f"当前摄像头是 {camera_name}，用户目标是：{target}。\n"
            f"图像宽 {send_w} 像素，高 {send_h} 像素。"
            "请只根据图像内容找到最符合目标描述的一个物体或可触碰部位。"
            "只输出 JSON，不要 Markdown："
            "{\"visible\": true, \"point\": [u, v], \"bbox\": [x1, y1, x2, y2], "
            "\"confidence\": 0.0, \"reason\": \"一句中文原因\"}。"
            "如果目标不可见或不确定，visible=false，point/bbox 为 null。"
            "point 选在可触碰或可夹取区域中心；bbox 框住目标主体。"
        )

        api_type = vlm_cfg.get("api_type", "responses")
        if api_type == "responses":
            payload = {
                "model": vlm_cfg.get("model", "doubao-seed-1-6-vision-250815"),
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt},
                            {"type": "input_image", "image_url": data_url},
                        ],
                    }
                ],
                "temperature": 0.0,
                "max_output_tokens": int(vlm_cfg.get("max_output_tokens", 180)),
            }
            if vlm_cfg.get("thinking"):
                payload["thinking"] = vlm_cfg["thinking"]
            url = vlm_cfg.get("base_url", "").rstrip("/") + "/responses"
        else:
            payload = {
                "model": vlm_cfg.get("model"),
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                ],
                "temperature": 0.0,
                "max_tokens": int(vlm_cfg.get("max_output_tokens", 180)),
            }
            url = vlm_cfg.get("base_url", "").rstrip("/") + "/chat/completions"

        req = request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        started_at = time.perf_counter()
        try:
            with request.urlopen(req, timeout=float(vlm_cfg.get("timeout_sec", 45))) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (error.URLError, RemoteDisconnected, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            LOGGER.warning("VLM 目标定位失败：%s", exc)
            return None

        text = self._extract_responses_text(data) if api_type == "responses" else data["choices"][0]["message"]["content"]
        if not text:
            return None
        try:
            selection = self._extract_json_object(text)
        except (ValueError, json.JSONDecodeError) as exc:
            LOGGER.warning("VLM 目标定位返回非 JSON：%s text=%s", exc, text)
            return None

        selection = self._normalize_vlm_selection(selection, send_w, send_h)
        LOGGER.info("VLM 目标定位耗时 %.2fs camera=%s result=%s", time.perf_counter() - started_at, camera_name, selection)
        if not selection.get("visible") or not selection.get("point"):
            return TargetObservation(
                visible=False,
                label=target,
                bbox=(0, 0, 0, 0),
                center_uv=(width // 2, height // 2),
                confidence=float(selection.get("confidence", 0.0)),
                camera_name=camera_name,
                image_size=(width, height),
                reason=str(selection.get("reason", "vlm_target_not_visible")),
            )

        point = selection["point"]
        u = max(0.0, min(float(width - 1), float(point[0]) / scale))
        v = max(0.0, min(float(height - 1), float(point[1]) / scale))
        bbox = self._bbox_from_vlm_selection(selection, u, v, width, height, scale)
        observation = TargetObservation(
            visible=True,
            label=target,
            bbox=bbox,
            center_uv=(int(round(u)), int(round(v))),
            confidence=float(selection.get("confidence", 0.75)),
            camera_name=camera_name,
            image_size=(width, height),
            reason=str(selection.get("reason", "vlm_selected")),
        )
        observation.image_path = self._save_target_debug(frame, observation, source="vlm")
        return observation

    @staticmethod
    def _extract_json_object(text: str) -> Dict[str, Any]:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("no_json_object")
        return json.loads(text[start : end + 1])

    @staticmethod
    def _normalize_vlm_selection(selection: Dict[str, Any], image_width: int, image_height: int) -> Dict[str, Any]:
        values = []
        point = selection.get("point")
        bbox = selection.get("bbox")
        if isinstance(point, list) and len(point) >= 2:
            values.extend(float(item) for item in point[:2])
        if isinstance(bbox, list) and len(bbox) >= 4:
            values.extend(float(item) for item in bbox[:4])
        use_thousand_scale = False
        if values:
            max_value = max(values)
            min_value = min(values)
            real_limit = max(image_width, image_height)
            use_thousand_scale = min_value >= 0 and max_value <= 1005 and max_value > real_limit + 20

        def convert_xy(x: float, y: float) -> list[float]:
            if use_thousand_scale:
                return [x / 1000.0 * image_width, y / 1000.0 * image_height]
            return [x, y]

        if isinstance(point, list) and len(point) >= 2:
            selection["point"] = convert_xy(float(point[0]), float(point[1]))
            selection["coordinate_mode"] = "0-1000_scaled" if use_thousand_scale else "pixel"
        if isinstance(bbox, list) and len(bbox) >= 4:
            x1, y1 = convert_xy(float(bbox[0]), float(bbox[1]))
            x2, y2 = convert_xy(float(bbox[2]), float(bbox[3]))
            x1, x2 = sorted([x1, x2])
            y1, y2 = sorted([y1, y2])
            selection["bbox"] = [
                max(0.0, min(float(image_width - 1), x1)),
                max(0.0, min(float(image_height - 1), y1)),
                max(0.0, min(float(image_width - 1), x2)),
                max(0.0, min(float(image_height - 1), y2)),
            ]
        else:
            selection["bbox"] = None
        return selection

    def _bbox_from_vlm_selection(
        self,
        selection: Dict[str, Any],
        u: float,
        v: float,
        width: int,
        height: int,
        scale: float,
    ) -> BBox:
        bbox = selection.get("bbox")
        if isinstance(bbox, list) and len(bbox) >= 4:
            x1, y1, x2, y2 = [float(item) / scale for item in bbox[:4]]
        else:
            point_box = int(self.vision_cfg.get("vlm_point_bbox_size", 90))
            x1, y1, x2, y2 = u - point_box / 2, v - point_box / 2, u + point_box / 2, v + point_box / 2
        return (
            int(max(0, min(width - 1, round(x1)))),
            int(max(0, min(height - 1, round(y1)))),
            int(max(0, min(width - 1, round(x2)))),
            int(max(0, min(height - 1, round(y2)))),
        )

    def _observation_from_detection(
        self,
        target: str,
        detection: DetectionResult,
        frame: Any,
        camera_name: str,
        reason: str,
    ) -> TargetObservation:
        height, width = frame.shape[:2]
        observation = TargetObservation(
            visible=True,
            label=target or detection.label,
            bbox=detection.bbox,
            center_uv=detection.center,
            confidence=detection.confidence,
            camera_name=camera_name,
            image_size=(width, height),
            reason=reason,
        )
        observation.image_path = self._save_target_debug(frame, observation, source=reason)
        return observation

    def _save_target_debug(self, frame: Any, observation: TargetObservation, source: str) -> str:
        if cv2 is None or frame is None:
            return ""
        debug_dir = Path(self.vision_cfg.get("target_debug_dir", "target_debug"))
        debug_dir.mkdir(parents=True, exist_ok=True)
        debug = frame.copy()
        x1, y1, x2, y2 = observation.bbox
        cv2.rectangle(debug, (x1, y1), (x2, y2), (0, 220, 255), 2)
        cv2.circle(debug, observation.center_uv, 6, (255, 255, 255), -1)
        safe_label = "".join(ch if ch.isalnum() else "_" for ch in observation.label)[:24] or "target"
        path = debug_dir / f"{int(time.time() * 1000)}_{observation.camera_name}_{source}_{safe_label}.jpg"
        cv2.imwrite(str(path), debug)
        return str(path)

    def detect_target(self, instruction: str, camera_name: Optional[str] = None, frame: Any = None) -> DetectionResult:
        """根据自然语言指令检测目标，返回 2D bbox。

        真实项目可替换为 YOLO-World、GroundingDINO、OWL-ViT、SAM2 等开放词表模型。
        """

        frame = frame if frame is not None else self.get_frame(camera_name)
        backend = self.vision_cfg.get("detector", {}).get("backend", "mock_open_vocab")
        red_result = self._detect_red_object_if_requested(instruction, frame)
        if red_result is not None:
            return red_result
        if backend == "opencv_yolo":
            opencv_yolo_result = self._detect_with_opencv_yolo(instruction, frame)
            if opencv_yolo_result is not None:
                return opencv_yolo_result
        if backend == "opencv_face":
            face_result = self._detect_with_opencv_face(instruction, frame)
            if face_result is not None:
                return face_result
        if backend == "yolo":
            yolo_result = self._detect_with_yolo(instruction, frame)
            if yolo_result is not None:
                return yolo_result

        if not self.vision_cfg.get("detector", {}).get("allow_mock_fallback", True):
            return self._empty_detection(instruction, frame)

        if self.hardware_mode:
            return self._detect_with_hardware_pipeline(instruction, frame)
        return self._detect_with_software_pipeline(instruction, frame)

    def _empty_detection(self, instruction: str, frame: Any) -> DetectionResult:
        """真实检测失败时返回低置信度结果，供调度层停车等待。

        实体机器人不能在目标丢失时继续追 Mock 框，否则会出现“没人也在动”的情况。
        """

        width = int(self.vision_cfg.get("image_width", 640))
        height = int(self.vision_cfg.get("image_height", 480))
        if frame is not None:
            height, width = frame.shape[:2]
        center = (width // 2, height // 2)
        bbox = (center[0], center[1], center[0], center[1])
        LOGGER.warning("真实检测未找到目标：%s，返回 lost，不执行 Mock 移动。", instruction)
        return DetectionResult(label="lost", bbox=bbox, confidence=0.0, center=center)

    def _detect_with_hardware_pipeline(self, instruction: str, frame: Any) -> DetectionResult:
        """真实硬件/真实视觉模型检测。"""

        # TODO: HARDWARE HOOK - 调用开放词表检测模型：输入 frame + instruction，输出 bbox。
        # TODO: HARDWARE HOOK - 可结合人脸检测、人体关键点、目标重识别提高追踪稳定性。
        LOGGER.warning("真实开放词表检测模型尚未接入，暂用 Mock bbox 兜底。")
        return self._detect_with_software_pipeline(instruction, frame)

    def _detect_with_software_pipeline(self, instruction: str, frame: Any) -> DetectionResult:
        """软件模式检测。

        有 PC 摄像头时，先用 OpenCV 的简单启发式生成中心目标；
        无图像时生成稳定的 Mock bbox，保证闭环流程可以演示。
        """

        width = int(self.vision_cfg.get("image_width", 640))
        height = int(self.vision_cfg.get("image_height", 480))
        if frame is not None:
            height, width = frame.shape[:2]

        # 这里是离线 Mock：真实展示建议替换为开放词表检测模型。
        jitter_x = random.randint(-25, 25)
        jitter_y = random.randint(-15, 15)
        box_w = max(80, width // 5)
        box_h = max(70, height // 4)
        cx = width // 2 + jitter_x
        cy = height // 2 + jitter_y
        x1 = max(0, cx - box_w // 2)
        y1 = max(0, cy - box_h // 2)
        x2 = min(width - 1, cx + box_w // 2)
        y2 = min(height - 1, cy + box_h // 2)

        label = instruction or "person"
        confidence = float(self.vision_cfg["detector"].get("confidence_threshold", 0.35)) + 0.35
        result = DetectionResult(
            label=label,
            bbox=(x1, y1, x2, y2),
            confidence=min(confidence, 0.95),
            center=((x1 + x2) // 2, (y1 + y2) // 2),
        )
        LOGGER.info("检测目标：label=%s bbox=%s conf=%.2f", result.label, result.bbox, result.confidence)
        return result

    def _detect_red_object_if_requested(self, instruction: str, frame: Any) -> Optional[DetectionResult]:
        """检测“红色盒子/红色物体”等颜色目标。

        COCO YOLO 不认识“开关”“红盒子”这类开放类别。实体演示中如果目标有明显颜色，
        HSV 颜色分割反而更稳定，可以作为触碰任务的视觉定位兜底。
        """

        text = (instruction or "").lower()
        if not any(token in text for token in ["红", "red"]):
            return None
        if frame is None or cv2 is None:
            LOGGER.warning("红色目标检测需要真实图像帧，当前 frame=None。")
            return None

        detector_cfg = self.vision_cfg.get("detector", {})
        min_area = float(detector_cfg.get("red_min_area", 400))
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_red_1 = (0, 70, 50)
        upper_red_1 = (10, 255, 255)
        lower_red_2 = (170, 70, 50)
        upper_red_2 = (180, 255, 255)
        mask1 = cv2.inRange(hsv, lower_red_1, upper_red_1)
        mask2 = cv2.inRange(hsv, lower_red_2, upper_red_2)
        mask = cv2.bitwise_or(mask1, mask2)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)
        contours, _hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            LOGGER.warning("未检测到红色目标，退回通用检测。")
            return None

        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        if area < min_area:
            LOGGER.warning("红色目标面积 %.1f 小于阈值 %.1f，退回通用检测。", area, min_area)
            return None

        x, y, w, h = cv2.boundingRect(contour)
        height, width = frame.shape[:2]
        x2 = min(width - 1, x + w)
        y2 = min(height - 1, y + h)
        result = DetectionResult(
            label="red_object",
            bbox=(int(x), int(y), int(x2), int(y2)),
            confidence=min(0.95, area / max(1.0, width * height) * 8.0),
            center=(int(x + w / 2), int(y + h / 2)),
        )
        LOGGER.info("红色目标检测：bbox=%s area=%.1f center=%s", result.bbox, area, result.center)
        return result

    def _detect_with_opencv_face(self, instruction: str, frame: Any) -> Optional[DetectionResult]:
        """使用 OpenCV Haar Cascade 做轻量人脸检测，适合树莓派实时追踪。

        该方法不依赖 torch/ultralytics，避免树莓派上 YOLO 的 Illegal instruction 问题。
        如果未检测到人脸，返回 None，由外层退回 Mock bbox，保证闭环不中断。
        """

        if frame is None or cv2 is None:
            LOGGER.warning("OpenCV 人脸检测需要真实图像帧，当前 frame=None。")
            return None

        cascade_path = self.vision_cfg.get("detector", {}).get("face_cascade", "")
        if cascade_path:
            cascade = cv2.CascadeClassifier(cascade_path)
        else:
            cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

        if cascade.empty():
            LOGGER.warning("OpenCV 人脸分类器加载失败，退回 Mock 检测。")
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=float(self.vision_cfg.get("detector", {}).get("face_scale_factor", 1.1)),
            minNeighbors=int(self.vision_cfg.get("detector", {}).get("face_min_neighbors", 5)),
            minSize=tuple(self.vision_cfg.get("detector", {}).get("face_min_size", [50, 50])),
        )
        if len(faces) == 0:
            LOGGER.warning("OpenCV 未检测到人脸，退回 Mock 检测。")
            return None

        # 选择面积最大的人脸，通常就是离机器人最近/最主要的人。
        x, y, w, h = max(faces, key=lambda item: int(item[2]) * int(item[3]))
        bbox = (int(x), int(y), int(x + w), int(y + h))
        result = DetectionResult(
            label="person_face",
            bbox=bbox,
            confidence=0.8,
            center=(int(x + w / 2), int(y + h / 2)),
        )
        LOGGER.info("OpenCV 人脸检测：bbox=%s center=%s", result.bbox, result.center)
        return result

    def _detect_with_opencv_yolo(self, instruction: str, frame: Any) -> Optional[DetectionResult]:
        """使用 OpenCV DNN 运行 YOLOv8 ONNX，避免树莓派加载 torch/ultralytics。"""

        if frame is None or cv2 is None:
            LOGGER.warning("OpenCV YOLO 需要真实图像帧，当前 frame=None。")
            return None

        try:
            net = self._get_opencv_yolo_net()
        except Exception as exc:
            LOGGER.warning("OpenCV YOLO 模型不可用：%s，退回 Mock 检测。", exc)
            return None

        detector_cfg = self.vision_cfg.get("detector", {})
        input_size = int(detector_cfg.get("opencv_yolo_imgsz", detector_cfg.get("yolo_imgsz", 640)))
        score_threshold = float(detector_cfg.get("opencv_yolo_score_threshold", detector_cfg.get("confidence_threshold", 0.35)))
        nms_threshold = float(detector_cfg.get("opencv_yolo_nms_threshold", 0.45))
        target_classes = self._target_classes_from_instruction(instruction) or set(detector_cfg.get("opencv_yolo_target_classes", []))

        height, width = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (input_size, input_size), swapRB=True, crop=False)
        net.setInput(blob)
        outputs = net.forward()
        predictions = outputs[0]
        if predictions.ndim == 3:
            predictions = predictions[0]
        # YOLOv8 ONNX 常见输出为 (84, 8400)，转成每行一个候选框。
        if predictions.shape[0] < predictions.shape[1]:
            predictions = predictions.T

        boxes = []
        scores = []
        class_ids = []
        class_names = self._coco_class_names()
        for row in predictions:
            class_scores = row[4:]
            if class_scores.size == 0:
                continue
            class_id = int(class_scores.argmax())
            score = float(class_scores[class_id])
            label = class_names[class_id] if class_id < len(class_names) else str(class_id)
            if target_classes and label not in target_classes:
                continue
            if score < score_threshold:
                continue

            cx, cy, box_w, box_h = [float(value) for value in row[:4]]
            x1 = int((cx - box_w / 2) * width / input_size)
            y1 = int((cy - box_h / 2) * height / input_size)
            w = int(box_w * width / input_size)
            h = int(box_h * height / input_size)
            boxes.append([max(0, x1), max(0, y1), max(1, w), max(1, h)])
            scores.append(score)
            class_ids.append(class_id)

        if not boxes:
            LOGGER.warning("OpenCV YOLO 未检测到目标，退回 Mock 检测。")
            return None

        indices = cv2.dnn.NMSBoxes(boxes, scores, score_threshold, nms_threshold)
        if len(indices) == 0:
            LOGGER.warning("OpenCV YOLO NMS 后无目标，退回 Mock 检测。")
            return None

        flat_indices = [int(i) for i in indices.flatten()] if hasattr(indices, "flatten") else [int(i) for i in indices]
        best_index = max(flat_indices, key=lambda idx: scores[idx])
        x, y, w, h = boxes[best_index]
        x2 = min(width - 1, x + w)
        y2 = min(height - 1, y + h)
        label = class_names[class_ids[best_index]] if class_ids[best_index] < len(class_names) else str(class_ids[best_index])
        result = DetectionResult(
            label=label,
            bbox=(x, y, x2, y2),
            confidence=float(scores[best_index]),
            center=((x + x2) // 2, (y + y2) // 2),
        )
        LOGGER.info("OpenCV YOLO 检测：label=%s bbox=%s conf=%.2f", result.label, result.bbox, result.confidence)
        return result

    def _get_opencv_yolo_net(self):
        """延迟加载 OpenCV DNN YOLO ONNX。"""

        if self.opencv_yolo_net is not None:
            return self.opencv_yolo_net
        if cv2 is None:
            raise RuntimeError("未安装 OpenCV。")

        model_path = self.vision_cfg.get("detector", {}).get("onnx_model", "yolov8n.onnx")
        if not os.path.isabs(model_path):
            model_path = os.path.abspath(model_path)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"ONNX 模型不存在：{model_path}")

        LOGGER.info("正在加载 OpenCV YOLO ONNX：%s", model_path)
        self.opencv_yolo_net = cv2.dnn.readNetFromONNX(model_path)
        self.opencv_yolo_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.opencv_yolo_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        return self.opencv_yolo_net

    @staticmethod
    def _coco_class_names() -> list:
        """COCO 80 类名称，和 YOLOv8n 默认模型一致。"""

        return [
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
            "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
            "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
            "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
            "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
            "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
            "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
            "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
            "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
            "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
            "toothbrush",
        ]

    def _detect_with_yolo(self, instruction: str, frame: Any) -> Optional[DetectionResult]:
        """使用 ultralytics YOLO 从真实图像中检测目标 bbox。"""

        if frame is None:
            LOGGER.warning("YOLO 检测需要真实图像帧，当前 frame=None，退回 Mock 检测。")
            return None

        try:
            model = self._get_yolo_model()
        except Exception as exc:
            LOGGER.warning("YOLO 模型不可用：%s，退回 Mock 检测。", exc)
            return None

        detector_cfg = self.vision_cfg.get("detector", {})
        conf_thres = float(detector_cfg.get("confidence_threshold", 0.35))
        imgsz = int(detector_cfg.get("yolo_imgsz", 640))
        device = detector_cfg.get("yolo_device", "cpu")
        results = model.predict(frame, conf=conf_thres, imgsz=imgsz, device=device, verbose=False)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            LOGGER.warning("YOLO 没有检测到目标，退回 Mock 检测。")
            return None

        names = results[0].names
        target_classes = self._target_classes_from_instruction(instruction)
        best = None
        best_score = -1.0

        for box in results[0].boxes:
            cls_id = int(box.cls[0].item())
            label = str(names.get(cls_id, cls_id))
            conf = float(box.conf[0].item())
            if target_classes and label not in target_classes:
                continue
            if conf > best_score:
                best = box
                best_score = conf

        if best is None:
            # 如果用户说的是 COCO 没有的类别，比如“开关”，先选画面中置信度最高的目标。
            # 后续可换 YOLO-World/GroundingDINO 或训练自定义 switch 类别。
            for box in results[0].boxes:
                conf = float(box.conf[0].item())
                if conf > best_score:
                    best = box
                    best_score = conf

        if best is None:
            return None

        cls_id = int(best.cls[0].item())
        label = str(names.get(cls_id, cls_id))
        x1, y1, x2, y2 = [int(v) for v in best.xyxy[0].tolist()]
        detection = DetectionResult(
            label=label,
            bbox=(x1, y1, x2, y2),
            confidence=best_score,
            center=((x1 + x2) // 2, (y1 + y2) // 2),
        )
        LOGGER.info("YOLO 检测目标：label=%s bbox=%s conf=%.2f", detection.label, detection.bbox, detection.confidence)
        return detection

    def _get_yolo_model(self):
        """延迟加载 YOLO 模型，避免启动时卡顿。"""

        if self.yolo_model is not None:
            return self.yolo_model
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("当前 Python 环境未安装 ultralytics，请执行 pip install ultralytics") from exc

        model_name = self.vision_cfg.get("detector", {}).get("yolo_model", "yolov8n.pt")
        LOGGER.info("正在加载 YOLO 模型：%s", model_name)
        self.yolo_model = YOLO(model_name)
        return self.yolo_model

    @staticmethod
    def _target_classes_from_instruction(instruction: str) -> set:
        """把自然语言目标粗略映射到 COCO 类别名。"""

        text = (instruction or "").lower()
        mapping = {
            "person": ["人", "我", "脸", "身体", "跟随", "看着", "person", "face", "human"],
            "cup": ["杯", "杯子", "马克杯", "cup", "mug"],
            "bottle": ["瓶", "瓶子", "bottle"],
            "chair": ["椅", "椅子", "chair"],
            "laptop": ["电脑", "笔记本", "屏幕", "laptop", "computer", "screen"],
            "keyboard": ["键盘", "keyboard"],
            "mouse": ["鼠标", "mouse"],
            "cell phone": ["手机", "电话", "phone", "cell phone"],
            "book": ["书", "book"],
            "remote": ["遥控器", "remote"],
        }
        classes = {label for label, keys in mapping.items() if any(key in text for key in keys)}
        return classes
    def estimate_3d_position(self, bbox: BBox) -> Point3D:
        """将 2D bbox 估算为相机坐标系下的 3D 点。

        简化模型：
        - 使用 bbox 中心点作为像素点。
        - 使用 config 中 default_depth_m 作为深度。
        - 通过针孔相机模型反投影到 3D。

        真实硬件阶段可替换为 RGB-D 深度、双目、AprilTag 标定或主动视觉估计。
        """

        x1, y1, x2, y2 = bbox
        u = (x1 + x2) / 2.0
        v = (y1 + y2) / 2.0
        intr = self.vision_cfg["camera_intrinsics"]
        fx = float(intr["fx"])
        fy = float(intr["fy"])
        cx = float(intr["cx"])
        cy = float(intr["cy"])
        z = float(self.vision_cfg.get("default_depth_m", 0.65))

        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        point = (round(x, 4), round(y, 4), round(z, 4))
        LOGGER.info("3D 坐标估计 camera_frame xyz=%s", point)
        return point

    def describe_scene(self, question: str = "") -> str:
        """生成当前场景描述。"""

        frame = self.get_frame()
        # 优先使用 VLM 做开放式场景理解；未启用 VLM 时，再用 YOLO 列出可检测物体。
        vlm_text = self._describe_scene_with_vlm(frame, question=question)
        if vlm_text:
            return vlm_text

        if frame is None:
            return "当前没有获取到真实图像。我处在软件演示模式，可以模拟完成识别、追踪和触碰流程。"

        yolo_scene = self._describe_scene_with_yolo(frame)
        if yolo_scene:
            return yolo_scene

        height, width = frame.shape[:2]
        return f"摄像头画面已接入，当前帧分辨率约为 {width}x{height}。但还没有启用 VLM 或可用的 YOLO 检测结果，所以我现在不能可靠判断画面里具体有哪些人或物体。"

    def _describe_scene_with_yolo(self, frame: Any) -> Optional[str]:
        """用 YOLO 检测结果生成简洁场景描述。"""

        detector_cfg = self.vision_cfg.get("detector", {})
        if detector_cfg.get("backend") != "yolo" or frame is None:
            return None

        try:
            model = self._get_yolo_model()
        except Exception as exc:
            LOGGER.warning("YOLO 场景描述不可用：%s", exc)
            return None

        conf_thres = float(detector_cfg.get("confidence_threshold", 0.35))
        imgsz = int(detector_cfg.get("yolo_imgsz", 640))
        device = detector_cfg.get("yolo_device", "cpu")
        results = model.predict(frame, conf=conf_thres, imgsz=imgsz, device=device, verbose=False)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            height, width = frame.shape[:2]
            return f"摄像头画面已接入，当前帧分辨率约为 {width}x{height}。YOLO 暂时没有检测到置信度足够高的常见物体。"

        names = results[0].names
        counts = {}
        best_items = []
        for box in results[0].boxes:
            cls_id = int(box.cls[0].item())
            label = str(names.get(cls_id, cls_id))
            conf = float(box.conf[0].item())
            counts[label] = counts.get(label, 0) + 1
            best_items.append((label, conf))

        best_items.sort(key=lambda item: item[1], reverse=True)
        summary = "、".join(f"{label}x{count}" for label, count in counts.items())
        top = "、".join(f"{label}({conf:.2f})" for label, conf in best_items[:5])
        return f"摄像头画面已接入，YOLO 检测到：{summary}。置信度较高的目标包括：{top}。"
    def _describe_scene_with_vlm(self, frame: Any, question: str = "") -> Optional[str]:
        """调用 OpenAI-compatible VLM 生成场景描述。"""

        vlm_cfg = self.vision_cfg.get("vlm", {})
        if not vlm_cfg.get("enabled", False) or frame is None or cv2 is None:
            return None

        api_key = os.getenv(vlm_cfg.get("api_key_env", "VLM_API_KEY"), "")
        if not api_key:
            LOGGER.warning("VLM 已启用但未配置 API Key 环境变量。")
            return None

        max_width = int(vlm_cfg.get("image_max_width", 640))
        height, width = frame.shape[:2]
        if width > max_width:
            scale = max_width / width
            frame = cv2.resize(frame, (max_width, int(height * scale)))

        quality = int(vlm_cfg.get("jpeg_quality", 80))
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return None

        data_url = "data:image/jpeg;base64," + base64.b64encode(encoded).decode("utf-8")
        api_type = vlm_cfg.get("api_type", "chat_completions")
        started_at = time.perf_counter()
        user_question = question.strip() or "你现在看到了什么？"
        prompt = (
            "你是机器人 JARVIS 的视觉理解模块。请只根据这张图片回答用户问题，"
            "不要编造图片中不存在的细节；如果看不清或无法判断，要直接说明。"
            f"\n用户问题：{user_question}\n"
            "回答要求：中文、简洁、针对问题作答。若用户问位置，请说明大致方位；"
            "若用户问可触碰目标，请指出明显可触碰的物体。"
        )

        if api_type == "responses":
            payload = {
                "model": vlm_cfg.get("model", "doubao-seed-1-6-vision-250815"),
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt},
                            {"type": "input_image", "image_url": data_url},
                        ],
                    }
                ],
                "temperature": 0.2,
                "max_output_tokens": int(vlm_cfg.get("max_output_tokens", 180)),
            }
            if vlm_cfg.get("thinking"):
                payload["thinking"] = vlm_cfg["thinking"]
            url = vlm_cfg.get("base_url", "").rstrip("/") + "/responses"
        else:
            payload = {
                "model": vlm_cfg.get("model", "glm-4v"),
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                ],
                "temperature": 0.2,
                "max_tokens": int(vlm_cfg.get("max_output_tokens", 180)),
            }
            url = vlm_cfg.get("base_url", "").rstrip("/") + "/chat/completions"

        req = request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=float(vlm_cfg.get("timeout_sec", 60))) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                elapsed = time.perf_counter() - started_at
                LOGGER.info("VLM 场景问答耗时 %.2fs", elapsed)
                if api_type == "responses":
                    return self._extract_responses_text(data)
                return data["choices"][0]["message"]["content"]
        except (error.URLError, RemoteDisconnected, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            LOGGER.warning("VLM 场景描述失败：%s", exc)
            return None

    @staticmethod
    def _extract_responses_text(data: Dict[str, Any]) -> Optional[str]:
        """从 Responses API 返回体中提取文本。"""

        if isinstance(data.get("output_text"), str):
            return data["output_text"]
        for item in data.get("output", []):
            for content in item.get("content", []):
                if isinstance(content.get("text"), str):
                    return content["text"]
        return None

    def release(self) -> None:
        """释放视觉资源。"""

        if self.remote_vision_enabled:
            return

        released = set()
        for capture in getattr(self, "captures", {}).values():
            if capture is not None and id(capture) not in released:
                capture.release()
                released.add(id(capture))
        if getattr(self, "capture", None) is not None:
            if id(self.capture) not in released:
                self.capture.release()

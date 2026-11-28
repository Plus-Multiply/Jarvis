"""
JARVIS 调度层 / 大脑

职责：
1. 作为纯软件逻辑层管理状态，不直接依赖硬件。
2. 接收 AudioAgent 的用户文本和 LLM 意图结果。
3. 串联 VisionAgent 与 ControlAgent，形成三个核心闭环：
   - 语音聊天闭环
   - 视觉追踪闭环
   - 物体触碰闭环
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

from audio_agent.audio_agent import AudioAgent, IntentResult
from control_agent.control_agent import ControlAgent
from vision_agent.vision_agent import VisionAgent


LOGGER = logging.getLogger(__name__)


class RobotState(str, Enum):
    """系统状态枚举。"""

    IDLE = "idle"
    CHATTING = "chatting"
    DESCRIBING = "describing"
    TRACKING = "tracking"
    TOUCHING = "touching"
    MOVING = "moving"
    STOPPED = "stopped"


class Orchestrator:
    """多智能体调度器。

    该类只关心任务流与状态机，不关心硬件细节。
    硬件差异由各 Agent 根据 config.system.hardware_mode 自行处理。
    """

    def __init__(self, config: Dict[str, Any], audio: AudioAgent, vision: VisionAgent, control: ControlAgent):
        self.config = config
        self.audio = audio
        self.vision = vision
        self.control = control
        self.state = RobotState.IDLE
        self.loop_hz = float(config["system"].get("loop_hz", 10))
        self.project_root = Path(__file__).resolve().parents[1]
        memory_cfg = config.get("memory", {})
        memory_path = Path(str(memory_cfg.get("path", "memory/jarvis_memory.json")))
        self.memory_path = memory_path if memory_path.is_absolute() else self.project_root / memory_path
        self.memory_enabled = bool(memory_cfg.get("enabled", True))
        self.memory: Dict[str, Any] = self._load_memory()

    def run_once(self, user_text: Optional[str] = None) -> None:
        """执行一次完整的“听懂 -> 调度 -> 反馈”流程。"""

        if user_text is None:
            user_text = self.audio.listen()
        if not user_text:
            return

        intent = self.audio.parse_intent(user_text)
        LOGGER.info("LLM 意图解析：%s", intent)
        self.dispatch(intent)

    def dispatch(self, intent: IntentResult) -> None:
        """根据 LLM 结构化意图分发任务。"""

        handlers = {
            "chat": self._handle_chat,
            "describe_scene": self._handle_describe_scene,
            "track": self._handle_track,
            "touch": self._handle_touch,
            "grasp": self._handle_grasp,
            "fetch": self._handle_fetch,
            "base_motion": self._handle_base_motion,
            "arm_home": self._handle_arm_home,
            "memory_query": self._handle_memory_query,
            "stop": self._handle_stop,
            "unknown": self._handle_unknown,
        }
        handler = handlers.get(intent.intent, self._handle_unknown)
        handler(intent)

    def _load_memory(self) -> Dict[str, Any]:
        """加载简单 JSON 记忆。"""

        if not self.memory_enabled:
            return {"objects": {}, "events": []}
        try:
            if self.memory_path.exists():
                return json.loads(self.memory_path.read_text(encoding="utf-8"))
        except Exception as exc:
            LOGGER.warning("读取记忆文件失败，将使用空记忆：%s", exc)
        return {"objects": {}, "events": []}

    def _save_memory(self) -> None:
        """保存简单 JSON 记忆。"""

        if not self.memory_enabled:
            return
        try:
            self.memory_path.parent.mkdir(parents=True, exist_ok=True)
            self.memory_path.write_text(json.dumps(self.memory, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            LOGGER.warning("保存记忆文件失败：%s", exc)

    def _remember(self, key: str, target: str, location: str, source: str, raw_text: str = "") -> None:
        """记录最近看到/操作过的目标。"""

        if not self.memory_enabled:
            return
        item = {
            "target": target,
            "location": location,
            "source": source,
            "raw_text": raw_text,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.memory.setdefault("objects", {})[key] = item
        self.memory.setdefault("events", []).append(item)
        self.memory["events"] = self.memory["events"][-50:]
        self._save_memory()

    def _recall(self, target: Optional[str]) -> Optional[Dict[str, Any]]:
        """按目标名召回最近记忆；没有目标名则返回最近事件。"""

        objects = self.memory.get("objects", {})
        if target:
            target_text = str(target).strip()
            for key, item in reversed(list(objects.items())):
                if target_text and (target_text in key or target_text in str(item.get("target", ""))):
                    return item
        events = self.memory.get("events", [])
        return events[-1] if events else None

    def _handle_memory_query(self, intent: IntentResult) -> None:
        """回答“刚刚的瓶子在哪”这类记忆问题。"""

        item = self._recall(intent.target)
        if item is None:
            self.audio.speak("我现在还没有可靠记住这个物体的位置。你可以先让我看一下场景，或者让我执行一次寻找。")
            return
        target = item.get("target", intent.target or "它")
        location = item.get("location", "没有具体位置描述")
        timestamp = item.get("timestamp", "刚刚")
        self.audio.speak(f"我记得{target}在：{location}。这是我在 {timestamp} 记录的。")

    def _handle_chat(self, intent: IntentResult) -> None:
        """闭环1：语音聊天。"""

        self.state = RobotState.CHATTING
        scene_context = self.vision.describe_scene(intent.raw_text)
        reply = self.audio.chat(intent.raw_text, scene_context=scene_context)
        self.audio.speak(reply)
        self.state = RobotState.IDLE

    def _handle_describe_scene(self, intent: IntentResult) -> None:
        """视觉场景识别与问答。"""

        self.state = RobotState.DESCRIBING
        scene = self.vision.describe_scene(intent.raw_text)
        self._remember(
            key="last_scene",
            target="当前场景",
            location=scene,
            source="describe_scene",
            raw_text=intent.raw_text,
        )
        # 场景描述必须以 VisionAgent 的真实输出为准。
        # 如果未启用 VLM/检测模型，不再让文本 LLM 编造画面细节。
        self.audio.speak(scene)
        self.state = RobotState.IDLE

    def _handle_track(self, intent: IntentResult) -> None:
        """闭环2：追踪任务。

        流程：
        1. Vision 根据目标描述检测 2D bbox。
        2. Vision 估计 3D 深度。
        3. Control 用 PID 输出底盘线速度/角速度。
        4. 重复若干步，形成实时闭环。
        """

        self.state = RobotState.TRACKING
        target = intent.target or "person"
        self.audio.speak(intent.reply_hint or f"好的，我会开始跟随 {target}。")

        iterations = 20
        sleep_sec = 1.0 / max(self.loop_hz, 1.0)
        image_size = (
            int(self.config["vision"].get("image_width", 640)),
            int(self.config["vision"].get("image_height", 480)),
        )
        last_status = None
        min_track_conf = float(self.config.get("vision", {}).get("detector", {}).get("min_track_confidence", 0.25))

        for step in range(iterations):
            detection = self.vision.detect_target(target)
            if detection.confidence < min_track_conf or detection.label == "lost":
                last_status = self.control.stop_base()
                LOGGER.warning(
                    "追踪闭环 step=%d 目标丢失：label=%s conf=%.2f，底盘保持停止。",
                    step,
                    detection.label,
                    detection.confidence,
                )
                time.sleep(sleep_sec)
                continue
            point_3d = self.vision.estimate_3d_position(detection.bbox)
            last_status = self.control.follow_target(detection.bbox, image_size=image_size, depth_m=point_3d[2])
            LOGGER.info("追踪闭环 step=%d status=%s", step, last_status.detail)
            time.sleep(sleep_sec)

        self.control.stop_base()
        msg = "追踪演示闭环已完成。"
        if last_status:
            msg += f" 最后一次控制量：{last_status.detail}"
        self.audio.speak(msg)
        self.state = RobotState.IDLE

    def _handle_touch(self, intent: IntentResult) -> None:
        """闭环3：通用触碰任务。"""

        self._handle_object_action_pipeline(intent, grasp=False, return_to_user=False)

    def _handle_grasp(self, intent: IntentResult) -> None:
        """通用夹取任务。"""

        self._handle_object_action_pipeline(intent, grasp=True, return_to_user=False)

    def _handle_object_action_pipeline(self, intent: IntentResult, grasp: bool, return_to_user: bool) -> None:
        """系统级物体操作闭环。

        这是 JARVIS 的正式物体交互入口，而不是红盒子/瓶子的单独 demo：

        语音/文本意图 -> 前视找目标 -> 底盘靠近 -> 腕部多视角定位
        -> 校准触碰/夹取 -> 可选找人返回。

        底层执行脚本是一个工具进程，用来独占串口和摄像头；从用户视角看，
        入口仍然是 Orchestrator 的 touch/grasp/fetch handler。
        """

        self.state = RobotState.TOUCHING
        target = intent.target or "目标物体"
        action_zh = "夹取" if grasp else "触碰"
        plan_steps = self._make_task_plan(target=target, grasp=grasp, return_to_user=return_to_user)
        if return_to_user:
            start_msg = intent.reply_hint or f"好的，我会寻找{target}，{action_zh}后回到你附近。"
        else:
            start_msg = intent.reply_hint or f"好的，我会寻找并{action_zh}{target}。"
        self.audio.speak(start_msg)
        if bool(self.config.get("planning", {}).get("speak_steps", True)):
            self.audio.speak("我会这样做：" + "，然后".join(plan_steps) + "。")

        if self._try_fixed_demo_trajectory(intent=intent, target=target, action_zh=action_zh):
            self.state = RobotState.IDLE
            return

        remote_exec_enabled = bool(self.config.get("robot_exec", {}).get("enabled", False))
        if remote_exec_enabled:
            LOGGER.info(
                "进入 PC 主脑 + 树莓派执行器物体操作闭环：target=%s grasp=%s return_to_user=%s",
                target,
                grasp,
                return_to_user,
            )
            self._handle_manipulation(intent, grasp=grasp)
            if return_to_user:
                self._return_to_user_after_fetch(target)
            return

        if not bool(self.config.get("system", {}).get("hardware_mode", False)):
            flow = "front_locate->approach->wrist_locate->calibrated_grasp"
            if not grasp:
                flow = "front_locate->approach->wrist_locate->calibrated_touch"
            if return_to_user:
                flow += "->return_to_person"
            LOGGER.info("[Mock Object Action] target=%s grasp=%s return=%s flow=%s", target, grasp, return_to_user, flow)
            if return_to_user:
                self.audio.speak(f"软件模式下，我已模拟完成寻找{target}、靠近、{action_zh}并返回用户附近的完整闭环。")
            else:
                self.audio.speak(f"软件模式下，我已模拟完成对{target}的{action_zh}闭环。")
            self.state = RobotState.IDLE
            return

        try:
            command = self._build_object_action_command(target=target, grasp=grasp, return_to_user=return_to_user)
        except FileNotFoundError as exc:
            LOGGER.exception("系统级物体操作入口缺失：%s", exc)
            self.audio.speak("物体操作执行入口不存在，无法完成任务。")
            self.state = RobotState.IDLE
            return

        self._run_exclusive_hardware_subprocess(command, success_message=f"{target}{action_zh}流程结束。", fail_target=target)

    def _make_task_plan(self, target: str, grasp: bool, return_to_user: bool) -> List[str]:
        """生成可播报的任务拆解。"""

        fixed_enabled = bool(self.config.get("demo_fixed_pickup", {}).get("enabled", False))
        if fixed_enabled:
            action = "按固定工位示教轨迹执行夹取动作" if grasp else "按固定工位示教轨迹执行触碰动作"
            steps = [f"确认目标是{target}", action]
            if return_to_user:
                steps.append("回到示教轨迹里的收回姿态")
            return steps

        steps = [f"用前视相机寻找{target}", "转向并靠近目标", "切换腕部相机重新确认目标"]
        steps.append("闭合夹爪夹取" if grasp else "控制机械臂轻触目标")
        if return_to_user:
            steps.extend(["重新寻找用户", "移动到用户附近"])
        return steps

    def _try_fixed_demo_trajectory(self, intent: IntentResult, target: str, action_zh: str) -> bool:
        """演示救场路径：固定工位示教轨迹回放。

        该入口只在配置显式开启时生效。它不冒充通用视觉抓取，
        适合“盒子固定放同一位置，机械臂复现一次成功路径”的现场展示。
        """

        fixed_cfg = self.config.get("demo_fixed_pickup", {})
        if not bool(fixed_cfg.get("enabled", False)):
            return False
        trigger_intents = set(fixed_cfg.get("trigger_intents", ["grasp", "fetch"]))
        if intent.intent not in trigger_intents:
            return False

        trajectory_path = str(fixed_cfg.get("trajectory_path", "fixed_trajectories/fixed_box_pickup.json"))
        LOGGER.info(
            "固定工位演示轨迹触发：intent=%s target=%s trajectory=%s",
            intent.intent,
            target,
            trajectory_path,
        )
        status = self.control.replay_fixed_trajectory(trajectory_path=trajectory_path)
        LOGGER.info("固定工位演示轨迹结果：%s", status)
        if status.success:
            self._remember(
                key=str(target),
                target=target,
                location="固定演示工位，也就是机械臂前方预先摆放盒子的位置",
                source="fixed_demo_trajectory",
                raw_text=intent.raw_text,
            )
            self.audio.speak(f"我已经按示教轨迹完成{target}的{action_zh}动作。")
        else:
            self.audio.speak(f"固定示教轨迹执行失败：{status.message}")
        return True

    def _return_to_user_after_fetch(self, target: str) -> None:
        """夹取后用前视 person 检测粗略返回用户方向。"""

        fetch_cfg = self.config.get("orchestrator", {}).get("fetch", {})
        steps = int(fetch_cfg.get("return_person_steps", 4))
        sleep_sec = float(fetch_cfg.get("return_sleep_sec", 0.2))
        min_conf = float(self.config.get("vision", {}).get("detector", {}).get("min_track_confidence", 0.25))
        self.audio.speak(f"我已经尝试夹取{target}，现在会重新寻找你并靠近。")

        for step in range(steps):
            observation = self.vision.locate_target("person", camera_name="front")
            LOGGER.info("取物返回用户 step=%d observation=%s", step, observation)
            if not observation.visible or observation.confidence < min_conf:
                self.control.drive_base_motion("rotate_ccw", speed=90, duration_sec=0.25)
                time.sleep(sleep_sec)
                continue
            status = self.control.approach_target_bbox(observation)
            LOGGER.info("取物返回用户 step=%d status=%s", step, status)
            time.sleep(sleep_sec)

        self.control.stop_base()
        self.audio.speak("我已经回到你附近。")

    def _build_object_action_command(self, target: str, grasp: bool, return_to_user: bool) -> list[str]:
        """构建系统级物体操作子流程命令。"""

        demo_path = Path(__file__).resolve().parents[1] / "demos" / "demo_autonomous_fetch.py"
        if not demo_path.exists():
            raise FileNotFoundError(f"自主物体操作入口不存在：{demo_path}")

        fetch_cfg = self.config.get("orchestrator", {}).get("fetch", {})
        approach_person_steps = int(fetch_cfg.get("approach_person_steps", 4)) if return_to_user else 0
        return_person_steps = int(fetch_cfg.get("return_person_steps", 4)) if return_to_user else 0
        command = [
            sys.executable,
            str(demo_path),
            "--target",
            target,
            "--scan-steps",
            str(fetch_cfg.get("scan_steps", 12)),
            "--approach-person-steps",
            str(approach_person_steps),
            "--return-person-steps",
            str(return_person_steps),
            "--approach-target-steps",
            str(fetch_cfg.get("approach_target_steps", 20)),
        ]
        if grasp:
            command.append("--grasp")
        if bool(fetch_cfg.get("allow_far_sample", False)):
            command.append("--allow-far-sample")
        return command

    def _run_exclusive_hardware_subprocess(self, command: list[str], success_message: str, fail_target: str) -> None:
        """释放主进程硬件资源后运行独占硬件子流程，并恢复 Agent。"""

        try:
            self.control.stop_base()
            self.control.release()
            self.vision.release()
            LOGGER.info("启动系统级硬件子流程：%s", command)
            subprocess.run(command, cwd=str(Path(command[1]).resolve().parents[1]), check=True)
            self.audio.speak(success_message)
        except FileNotFoundError as exc:
            LOGGER.exception("系统级硬件子流程不存在：%s", exc)
            self.audio.speak("物体操作执行入口不存在，无法完成任务。")
        except subprocess.CalledProcessError as exc:
            LOGGER.exception("系统级硬件子流程失败：%s", exc)
            self.audio.speak(f"我尝试操作{fail_target}，但执行过程中失败了。请看终端日志定位是哪一步。")
        finally:
            try:
                self.vision = VisionAgent(self.config)
                self.control = ControlAgent(self.config)
            except Exception as exc:
                LOGGER.exception("硬件子流程后重新初始化 Agent 失败：%s", exc)
            self.state = RobotState.IDLE

    def _handle_fetch(self, intent: IntentResult) -> None:
        """组合取物任务：找目标 -> 靠近 -> 腕部定位 -> 夹取 -> 找人回来。

        这是项目级演示闭环，底层真实夹取由 `demo_autonomous_fetch.py`
        调用已标定的 target_positioning 执行器完成。这里负责把自然语言
        命令接入主调度层，并在调用前释放当前串口/摄像头资源，避免子流程
        打不开 `/dev/ttyACM0` 或 `/dev/video0`。
        """

        self._handle_object_action_pipeline(intent, grasp=True, return_to_user=True)

    def _handle_manipulation(self, intent: IntentResult, grasp: bool) -> None:
        """前视发现 -> 底盘靠近 -> 腕部重定位 -> 触碰/夹取。"""

        self.state = RobotState.TOUCHING
        target = intent.target or "目标物体"
        action_zh = "夹取" if grasp else "触碰"
        self.audio.speak(intent.reply_hint or f"好的，我先寻找 {target}，然后靠近并{action_zh}。")

        align_cfg = self.config.get("control", {}).get("base", {}).get("touch_align", {})
        iterations = int(align_cfg.get("iterations", 8))
        sleep_sec = float(align_cfg.get("sleep_sec", 0.15))
        min_conf = float(self.config.get("vision", {}).get("detector", {}).get("min_track_confidence", 0.25))
        proceed_when_visible = bool(align_cfg.get("proceed_to_wrist_when_visible", True))
        aligned = False
        last_observation = None
        best_observation = None
        best_score = float("inf")
        last_motion = ""

        for step in range(iterations):
            observation = self.vision.locate_target(target, camera_name="front")
            last_observation = observation
            LOGGER.info("通用%s闭环 前视定位 step=%d observation=%s", action_zh, step, observation)
            if not observation.visible or observation.confidence < min_conf:
                recovery_motion = self._reverse_base_motion(last_motion) or "rotate_ccw"
                LOGGER.info(
                    "通用%s闭环 step=%d 目标暂时丢失，执行反向恢复 motion=%s last_motion=%s。",
                    action_zh,
                    step,
                    recovery_motion,
                    last_motion,
                )
                self.control.drive_base_motion(motion=recovery_motion, speed=150, duration_sec=0.22)
                last_motion = recovery_motion
                time.sleep(sleep_sec)
                continue

            self._remember(
                key=str(target),
                target=target,
                location=f"前视相机中可见，bbox={observation.bbox}，camera={observation.camera_name}",
                source="front_locate",
                raw_text=intent.raw_text,
            )

            front_score = self._front_approach_score(observation, align_cfg)
            if front_score < best_score:
                best_score = front_score
                best_observation = observation

            approach_status = self.control.approach_target_bbox(observation)
            LOGGER.info("通用%s闭环 底盘靠近 step=%d status=%s", action_zh, step, approach_status)
            last_motion = str(approach_status.detail.get("motion", last_motion))
            if approach_status.detail.get("aligned_center") and approach_status.detail.get("aligned_size"):
                aligned = True
                break
            if self._front_ready_for_wrist(approach_status.detail, align_cfg):
                LOGGER.info("通用%s闭环 前视目标已足够接近，提前进入腕部阶段：%s", action_zh, approach_status.detail)
                aligned = True
                break
            # 底盘已移动，旧 observation 立即失效。下一轮必须重新拍照定位。
            time.sleep(sleep_sec)

        self.control.stop_base()
        if not aligned:
            if best_observation is None and (last_observation is None or not getattr(last_observation, "visible", False)):
                self.audio.speak(f"我还没有稳定看到 {target}，先不执行{action_zh}。")
                self.state = RobotState.IDLE
                return
            if proceed_when_visible and best_observation is not None:
                LOGGER.info(
                    "通用%s闭环 前视未完全满足阈值，但目标可见，继续进入腕部主动观察。best_score=%.3f best=%s",
                    action_zh,
                    best_score,
                    best_observation,
                )
                self.audio.speak(f"我看到了 {target}，现在切到腕部相机继续靠近和确认。")
            else:
                self.audio.speak(f"我看到了 {target}，但还没有把它稳定靠近到机械臂可操作范围。")
                self.state = RobotState.IDLE
                return

        if not bool(align_cfg.get("manipulate_after_approach", True)):
            self.audio.speak(f"我已经完成对 {target} 的靠近和对准，暂时不执行机械臂{action_zh}。")
            LOGGER.info("通用%s闭环：manipulate_after_approach=false，仅验证底盘靠近。", action_zh)
            self.state = RobotState.IDLE
            return

        # 近距离操作前回到 Home，让腕部相机和机械臂姿态可重复。
        home_status = self.control.move_arm_home()
        LOGGER.info("通用%s闭环 Home 结果：%s", action_zh, home_status)
        time.sleep(0.2)

        samples, target_estimate, wrist_observation = self._collect_active_wrist_samples(
            target=target,
            min_conf=min_conf,
            action_zh=action_zh,
        )
        if not samples:
            LOGGER.warning("腕部主动观察未稳定看到目标，进入近场搜索/下探 fallback。")
            wrist_observation = self._fallback_wrist_search_or_synthetic(target, action_zh)
            samples = [self._make_wrist_sample("fallback", {}, {}, wrist_observation)]
            target_estimate = self._estimate_target_from_wrist_samples(samples)
        LOGGER.info("通用%s闭环 主动腕部采样估计：%s", action_zh, target_estimate)
        LOGGER.info("通用%s闭环 当前腕部定位 observation=%s", action_zh, wrist_observation)
        if not wrist_observation.visible or wrist_observation.confidence < min_conf:
            LOGGER.warning("当前腕部目标不稳定，使用近场中心下探 observation 继续执行。")
            wrist_observation = self._synthetic_near_observation(target, wrist_observation)

        wrist_servo_cfg = self.config.get("control", {}).get("arm", {}).get("serial", {}).get("wrist_visual_servo", {})
        if bool(wrist_servo_cfg.get("enabled", True)):
            wrist_iterations = int(wrist_servo_cfg.get("iterations", 5))
            wrist_sleep_sec = float(wrist_servo_cfg.get("sleep_sec", 0.25))
            servo_aligned = False
            for wrist_step in range(wrist_iterations):
                wrist_observation = self.vision.locate_target(target, camera_name="wrist")
                LOGGER.info("通用%s闭环 腕部视觉伺服定位 step=%d observation=%s", action_zh, wrist_step, wrist_observation)
                if not wrist_observation.visible or wrist_observation.confidence < min_conf:
                    LOGGER.warning("通用%s闭环 腕部视觉伺服 step=%d 目标丢失。", action_zh, wrist_step)
                    time.sleep(wrist_sleep_sec)
                    continue
                servo_status = self.control.wrist_visual_servo_step(wrist_observation)
                LOGGER.info("通用%s闭环 腕部视觉伺服 step=%d status=%s", action_zh, wrist_step, servo_status)
                if not servo_status.success:
                    self.audio.speak(servo_status.message)
                    self.state = RobotState.IDLE
                    return
                if servo_status.detail.get("aligned_near"):
                    servo_aligned = True
                    break
                # 机械臂已移动，旧 wrist_observation 失效，下一步必须重新拍照。
                time.sleep(wrist_sleep_sec)

            wrist_observation = self.vision.locate_target(target, camera_name="wrist")
            LOGGER.info("通用%s闭环 最终腕部定位 observation=%s", action_zh, wrist_observation)
            if not wrist_observation.visible or wrist_observation.confidence < min_conf:
                LOGGER.warning("最终腕部定位不稳定，使用近场中心下探 observation 继续执行。")
                wrist_observation = self._synthetic_near_observation(target, wrist_observation)
            if not servo_aligned and bool(wrist_servo_cfg.get("require_aligned_before_touch", False)):
                self.audio.speak(f"我已经靠近了，但腕部视觉还没有稳定对准 {target}，先不强行{action_zh}。")
                self.state = RobotState.IDLE
                return

        status = self.control.grasp_target_near(wrist_observation) if grasp else self.control.touch_target_near(wrist_observation)
        self.audio.speak(status.message)
        LOGGER.info("通用%s闭环结果：%s", action_zh, status)
        self.state = RobotState.IDLE

    @staticmethod
    def _front_approach_score(observation: Any, align_cfg: Dict[str, Any]) -> float:
        """前视观测评分，越小越适合进入腕部阶段。"""

        image_size = getattr(observation, "image_size", (640, 480))
        width, height = image_size
        x1, y1, x2, y2 = getattr(observation, "bbox", (0, 0, 0, 0))
        cx = (x1 + x2) / 2.0
        bbox_ratio = max(1, y2 - y1) / max(1.0, float(height))
        center_error = abs(width / 2.0 - cx) / max(1.0, width / 2.0)
        min_ratio = float(align_cfg.get("min_operable_bbox_height_ratio", 0.28))
        size_error = max(0.0, min_ratio - bbox_ratio)
        return center_error * 0.7 + size_error * 1.2

    @staticmethod
    def _front_ready_for_wrist(detail: Dict[str, Any], align_cfg: Dict[str, Any]) -> bool:
        """前视目标已经足够让腕部相机接管。"""

        bbox_ratio = float(detail.get("bbox_height_ratio", 0.0))
        center_error_px = abs(float(detail.get("center_error_px", 9999.0)))
        min_ratio = float(align_cfg.get("force_wrist_min_bbox_height_ratio", 0.24))
        max_center_error = float(align_cfg.get("force_wrist_center_error_px", 170))
        return bbox_ratio >= min_ratio and center_error_px <= max_center_error

    @staticmethod
    def _reverse_base_motion(motion: str) -> str:
        """目标丢失时，用上一步反向动作把视野拉回来。"""

        return {
            "rotate_ccw": "rotate_cw",
            "rotate_cw": "rotate_ccw",
            "left": "right",
            "right": "left",
            "forward": "backward",
            "backward": "forward",
        }.get(motion, "")

    def _fallback_wrist_search_or_synthetic(self, target: str, action_zh: str) -> Any:
        """腕部未看到目标时，机械臂继续做近场搜索；仍失败则执行中心下探。"""

        search_steps = [
            ("wrist_search_left", {"base": 110}),
            ("wrist_search_right", {"base": -220}),
            ("wrist_search_center_extend", {"base": 110, "elbow_flex": 170, "wrist_flex": -80}),
        ]
        for label, offsets in search_steps:
            status = self.control.active_probe_arm(offsets=offsets, label=label)
            LOGGER.info("通用%s闭环 腕部 fallback 搜索 label=%s status=%s", action_zh, label, status)
            time.sleep(0.12)
            observation = self.vision.locate_target(target, camera_name="wrist")
            LOGGER.info("通用%s闭环 腕部 fallback 观测 label=%s observation=%s", action_zh, label, observation)
            if getattr(observation, "visible", False):
                return observation
        return self._synthetic_near_observation(target, observation if "observation" in locals() else None)

    @staticmethod
    def _synthetic_near_observation(target: str, reference: Any = None) -> Any:
        """构造一个近场中心下探 observation，让机械臂真实执行动作而不是退出。

        只有在前视已经看到并靠近目标、腕部搜索失败时使用。它不是“宣称成功”，
        而是让 ControlAgent 执行一次物理下探，随后由现场观察继续调 primitive。
        """

        image_size = getattr(reference, "image_size", (640, 480)) if reference is not None else (640, 480)
        width, height = image_size
        bbox_w = max(80, int(width * 0.34))
        bbox_h = max(90, int(height * 0.34))
        cx = width // 2
        cy = int(height * 0.62)
        bbox = (
            max(0, cx - bbox_w // 2),
            max(0, cy - bbox_h // 2),
            min(width - 1, cx + bbox_w // 2),
            min(height - 1, cy + bbox_h // 2),
        )
        return SimpleNamespace(
            visible=True,
            label=target,
            bbox=bbox,
            center_uv=(cx, cy),
            confidence=0.31,
            camera_name="wrist",
            image_size=image_size,
            image_path="",
            reason="synthetic_near_touch_after_front_approach",
        )

    def _collect_active_wrist_samples(
        self,
        target: str,
        min_conf: float,
        action_zh: str,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Any]:
        """主动移动机械臂采集腕部多视角观测。

        课程要求里“机械臂左右移动、主动收集数据、结合观测与运动估计目标位置”
        对应这里的实现：每个 probe 后重新拍腕部图，记录舵机 offset/positions
        和目标 bbox，并用多帧 bbox 反投影得到一个近似 3D 估计。
        """

        probe_cfg = self.config.get("control", {}).get("arm", {}).get("serial", {}).get("active_touch_probe", {})
        if not bool(probe_cfg.get("enabled", True)):
            observation = self.vision.locate_target(target, camera_name="wrist")
            sample = self._make_wrist_sample("single", {}, {}, observation)
            samples = [sample] if sample.get("visible") and sample.get("confidence", 0.0) >= min_conf else []
            return samples, self._estimate_target_from_wrist_samples(samples), observation

        pattern = probe_cfg.get(
            "pattern",
            [
                {"label": "center", "offsets": {}},
                {"label": "look_left", "offsets": {"base": 90}},
                {"label": "look_right", "offsets": {"base": -180}},
                {"label": "return_center", "offsets": {"base": 90}},
                {"label": "extend_probe", "offsets": {"elbow_flex": 120, "wrist_flex": -55}},
            ],
        )
        settle_sec = float(probe_cfg.get("between_sample_sec", 0.12))
        samples: List[Dict[str, Any]] = []
        best_observation = None
        best_score = float("inf")

        for idx, step in enumerate(pattern):
            label = str(step.get("label", f"probe_{idx}"))
            offsets = {str(key): int(value) for key, value in dict(step.get("offsets", {})).items()}
            motion_detail: Dict[str, Any] = {}
            if offsets:
                probe_status = self.control.active_probe_arm(offsets=offsets, label=label)
                motion_detail = probe_status.detail
                LOGGER.info("通用%s闭环 主动采样动作 label=%s status=%s", action_zh, label, probe_status)
                if not probe_status.success:
                    break
                time.sleep(settle_sec)

            observation = self.vision.locate_target(target, camera_name="wrist")
            sample = self._make_wrist_sample(label, offsets, motion_detail, observation)
            LOGGER.info("通用%s闭环 主动采样观测 sample=%s", action_zh, sample)
            if sample.get("visible") and float(sample.get("confidence", 0.0)) >= min_conf:
                samples.append(sample)
                score = self._wrist_sample_score(sample)
                if score < best_score:
                    best_score = score
                    best_observation = observation

        current_observation = self.vision.locate_target(target, camera_name="wrist")
        if not getattr(current_observation, "visible", False) and best_observation is not None:
            current_observation = best_observation
        return samples, self._estimate_target_from_wrist_samples(samples), current_observation

    def _make_wrist_sample(self, label: str, offsets: Dict[str, int], motion_detail: Dict[str, Any], observation: Any) -> Dict[str, Any]:
        """把一次腕部观测整理成可记录/估计的数据结构。"""

        visible = bool(getattr(observation, "visible", False))
        image_size = getattr(observation, "image_size", (640, 480))
        width, height = image_size
        bbox = getattr(observation, "bbox", (0, 0, 0, 0))
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        bbox_h = max(0, y2 - y1)
        x_error = (cx - width / 2.0) / max(1.0, width / 2.0)
        y_error = (cy - height * 0.56) / max(1.0, height / 2.0)
        bbox_ratio = bbox_h / max(1.0, float(height))
        point_3d = None
        if visible:
            try:
                point_3d = self.vision.estimate_3d_position(bbox)
            except Exception as exc:
                LOGGER.warning("腕部样本 3D 估计失败：%s", exc)
        return {
            "label": label,
            "visible": visible,
            "target_label": getattr(observation, "label", ""),
            "confidence": float(getattr(observation, "confidence", 0.0)),
            "bbox": bbox,
            "center_uv": getattr(observation, "center_uv", (int(cx), int(cy))),
            "image_size": image_size,
            "x_error": round(x_error, 4),
            "y_error": round(y_error, 4),
            "bbox_height_ratio": round(bbox_ratio, 4),
            "point_3d_camera": point_3d,
            "offsets": offsets,
            "motion_detail": motion_detail,
            "reason": getattr(observation, "reason", ""),
        }

    @staticmethod
    def _wrist_sample_score(sample: Dict[str, Any]) -> float:
        """越小越适合进入触碰动作。"""

        x_error = abs(float(sample.get("x_error", 1.0)))
        y_error = abs(float(sample.get("y_error", 1.0)))
        bbox_ratio = float(sample.get("bbox_height_ratio", 0.0))
        target_ratio = 0.55
        size_error = abs(target_ratio - bbox_ratio)
        return x_error * 0.8 + y_error * 0.5 + size_error * 0.4

    @staticmethod
    def _estimate_target_from_wrist_samples(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """用多次腕部观测得到近似目标位置估计。"""

        valid = [sample for sample in samples if sample.get("visible")]
        if not valid:
            return {"valid": False, "reason": "no_visible_wrist_samples"}

        points = [sample.get("point_3d_camera") for sample in valid if sample.get("point_3d_camera") is not None]
        avg_point = None
        if points:
            avg_point = tuple(round(sum(point[idx] for point in points) / len(points), 4) for idx in range(3))
        return {
            "valid": True,
            "sample_count": len(valid),
            "avg_x_error": round(sum(float(sample.get("x_error", 0.0)) for sample in valid) / len(valid), 4),
            "avg_y_error": round(sum(float(sample.get("y_error", 0.0)) for sample in valid) / len(valid), 4),
            "max_bbox_height_ratio": round(max(float(sample.get("bbox_height_ratio", 0.0)) for sample in valid), 4),
            "avg_point_3d_camera": avg_point,
            "best_sample": min(valid, key=Orchestrator._wrist_sample_score),
        }

    def _align_base_for_touch(self, target: str):
        """触碰前用前视摄像头和底盘做粗对准。

        这一步解决“看到了红色盒子，但机械臂够不到/位置不对”的问题：
        目标横向偏左/右 -> 底盘旋转修正；目标太小/太远 -> 靠近；目标太大/太近 -> 后退。
        """

        align_cfg = self.config.get("control", {}).get("base", {}).get("touch_align", {})
        if not align_cfg.get("enabled", True):
            return None

        image_size = (
            int(self.config["vision"].get("image_width", 640)),
            int(self.config["vision"].get("image_height", 480)),
        )
        iterations = int(align_cfg.get("iterations", 8))
        center_tolerance = float(align_cfg.get("center_tolerance_px", 45))
        target_ratio = float(align_cfg.get("target_bbox_height_ratio", 0.34))
        ratio_tolerance = float(align_cfg.get("bbox_height_tolerance_ratio", 0.06))
        sleep_sec = float(align_cfg.get("sleep_sec", 0.2))
        min_conf = float(self.config.get("vision", {}).get("detector", {}).get("min_track_confidence", 0.25))

        for step in range(iterations):
            detection = self.vision.detect_target(target)
            if detection.confidence < min_conf or detection.label == "lost":
                self.control.stop_base()
                LOGGER.warning("触碰对准 step=%d 目标丢失：%s", step, detection)
                time.sleep(sleep_sec)
                continue

            width, height = image_size
            x1, y1, x2, y2 = detection.bbox
            center_error = width / 2.0 - (x1 + x2) / 2.0
            bbox_ratio = max(1, y2 - y1) / max(1.0, float(height))
            size_error = target_ratio - bbox_ratio
            LOGGER.info(
                "触碰对准 step=%d label=%s center_error=%.1f bbox_ratio=%.3f size_error=%.3f",
                step,
                detection.label,
                center_error,
                bbox_ratio,
                size_error,
            )

            if abs(center_error) < center_tolerance and abs(size_error) < ratio_tolerance:
                self.control.stop_base()
                LOGGER.info("触碰对准完成。")
                return detection

            # 复用 follow_target 的 PID 和底盘连续速度，只在对准期间临时使用触碰目标比例。
            original_target_ratio = self.config["control"]["base"].get("target_bbox_height_ratio")
            original_tolerance = self.config["control"]["base"].get("bbox_height_tolerance_ratio")
            try:
                self.config["control"]["base"]["target_bbox_height_ratio"] = target_ratio
                self.config["control"]["base"]["bbox_height_tolerance_ratio"] = ratio_tolerance
                self.control.follow_target(detection.bbox, image_size=image_size, depth_m=0.0)
            finally:
                self.config["control"]["base"]["target_bbox_height_ratio"] = original_target_ratio
                self.config["control"]["base"]["bbox_height_tolerance_ratio"] = original_tolerance
            time.sleep(sleep_sec)

        self.control.stop_base()
        LOGGER.info("触碰对准循环结束。")
        return detection if "detection" in locals() else None

    def _handle_arm_home(self, intent: IntentResult) -> None:
        """机械臂回到已标定 Home 姿态。"""

        self.state = RobotState.TOUCHING
        self.audio.speak(intent.reply_hint or "好的，机械臂回到 Home 姿态。")
        status = self.control.move_arm_home()
        self.audio.speak(status.message)
        LOGGER.info("机械臂 Home 结果：%s", status)
        self.state = RobotState.IDLE

    def _handle_base_motion(self, intent: IntentResult) -> None:
        """执行短距离底盘动作，例如“往前走一点”。"""

        self.state = RobotState.MOVING
        # 同时参考 LLM target 和原始文本，避免“右转”被 target=right 误解成右移。
        motion = self._normalize_motion_name(f"{intent.target or ''} {intent.raw_text}")
        speed = int(self.config["control"]["base"].get("manual_motion_speed", 120))
        duration_sec = float(self.config["control"]["base"].get("manual_motion_duration_sec", 0.45))

        if motion is None:
            self.audio.speak("我还没理解要往哪个方向移动。")
            self.state = RobotState.IDLE
            return

        self.audio.speak(intent.reply_hint or f"好的，我会{self._motion_zh(motion)}一点。")
        status = self.control.drive_base_motion(motion=motion, speed=speed, duration_sec=duration_sec)
        LOGGER.info("底盘短动作结果：%s", status)
        self.state = RobotState.IDLE

    @staticmethod
    def _normalize_motion_name(raw_motion: str) -> Optional[str]:
        """把 LLM/离线解析得到的方向归一化到 motion_map 名称。"""

        text = (raw_motion or "").lower()
        mapping = {
            "rotate_ccw": ["rotate_ccw", "ccw", "counterclockwise", "逆时针", "左转"],
            "rotate_cw": ["rotate_cw", "cw", "clockwise", "顺时针", "右转", "转"],
            "forward": ["forward", "front", "ahead", "前", "前进", "往前", "向前"],
            "backward": ["backward", "back", "后", "后退", "往后", "向后", "退"],
            "left": ["left", "左", "左移", "往左", "向左"],
            "right": ["right", "右", "右移", "往右", "向右"],
        }
        for motion, aliases in mapping.items():
            if any(alias in text for alias in aliases):
                return motion
        return None

    @staticmethod
    def _motion_zh(motion: str) -> str:
        return {
            "forward": "往前走",
            "backward": "往后退",
            "left": "往左移",
            "right": "往右移",
            "rotate_ccw": "逆时针转",
            "rotate_cw": "顺时针转",
        }.get(motion, "移动")

    def _handle_stop(self, intent: IntentResult) -> None:
        """停止当前动作。"""

        self.state = RobotState.STOPPED
        status = self.control.stop_base()
        self.audio.speak(status.message)
        self.state = RobotState.IDLE

    def _handle_unknown(self, intent: IntentResult) -> None:
        """未识别意图的兜底处理。"""

        self.state = RobotState.IDLE
        self.audio.speak(intent.reply_hint or "我还没完全理解你的意思，可以换一种说法吗？")

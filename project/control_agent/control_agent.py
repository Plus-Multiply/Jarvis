"""
JARVIS 机械控制 Agent

职责：
1. 根据视觉目标位置生成底盘速度，完成平滑跟随。
2. 根据 3D 目标点规划机械臂触碰动作。
3. 在软件模式下拦截真实动作，使用 Logger 打印并返回状态。

真实硬件阶段：
- 底盘：发布 `/lekiwi/cmd_vel`。
- 机械臂：接入 ROS MoveIt 或厂商 SDK，控制关节与夹爪。
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


LOGGER = logging.getLogger(__name__)
Point3D = Tuple[float, float, float]


@dataclass
class ControlStatus:
    """动作执行状态。"""

    success: bool
    message: str
    detail: Dict[str, Any]


class PIDController:
    """轻量 PID 控制器，用于追踪闭环的速度平滑。"""

    def __init__(self, kp: float, ki: float, kd: float, output_limit: float):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limit = abs(output_limit)
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_time = time.time()

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_time = time.time()

    def step(self, error: float) -> float:
        now = time.time()
        dt = max(now - self.prev_time, 1e-3)
        self.integral += error * dt
        derivative = (error - self.prev_error) / dt
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        self.prev_error = error
        self.prev_time = now
        return max(-self.output_limit, min(self.output_limit, output))


class SerialServoBus:
    """兼容旧文件的串口舵机总线。

    旧项目的 `car_control.py` 和 `ASR_RobotArm.py` 都使用同一种包格式：
    FF FF + payload + checksum，其中 INST_WRITE=3。
    """

    INST_WRITE = 3

    def __init__(self, port: str, baudrate: int, timeout_sec: float):
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError("缺少 pyserial，请先安装：pip install pyserial") from exc

        self.port = port
        self.baudrate = baudrate
        self.ser = serial.Serial(port, baudrate, timeout=timeout_sec)
        LOGGER.info("串口已连接：%s baudrate=%s", port, baudrate)

    @property
    def is_open(self) -> bool:
        return bool(self.ser and self.ser.is_open)

    @staticmethod
    def checksum(packet_bytes: List[int]) -> int:
        return ~sum(packet_bytes) & 0xFF

    def send_write(self, servo_id: int, address: int, data_bytes: List[int]) -> bool:
        if not self.is_open:
            LOGGER.warning("串口未打开，无法发送舵机命令。")
            return False

        params = [address] + data_bytes
        length = 2 + len(params)
        payload = [servo_id, length, self.INST_WRITE] + params
        packet = [0xFF, 0xFF] + payload + [self.checksum(payload)]
        self.ser.write(bytes(packet))
        time.sleep(0.02)
        self.ser.read(64)
        return True

    def close(self) -> None:
        if self.is_open:
            self.ser.close()
            LOGGER.info("串口已关闭：%s", self.port)


class SerialWheelBaseAdapter:
    """旧 `car_control.py` 的轮子控制逻辑适配器。"""

    def __init__(self, bus: SerialServoBus, config: Dict[str, Any]):
        self.bus = bus
        self.config = config
        self.wheel_ids = self._normalize_wheel_ids(config["wheel_ids"])
        self.acc = int(config.get("acceleration", 20))
        self.stop_acc = int(config.get("stop_acceleration", 5))
        self.max_raw_speed = int(config.get("max_raw_speed", 3400))
        self.linear_scale = float(config.get("linear_speed_to_raw", 430))
        self.angular_scale = float(config.get("angular_speed_to_raw", 190))
        self.lateral_scale = float(config.get("lateral_speed_to_raw", self.linear_scale))
        self.stop_repeat = int(config.get("stop_repeat", 5))
        self.stop_interval_sec = float(config.get("stop_interval_sec", 0.08))
        self.torque_off_on_stop = bool(config.get("torque_off_on_stop", True))
        self.motion_map = config.get(
            "motion_map",
            {
                "forward": [-1, 0, 1],
                "backward": [1, 0, -1],
                "left": [1, -1, 0],
                "right": [-1, 1, 0],
                "rotate_ccw": [1, 1, 1],
                "rotate_cw": [-1, -1, -1],
            },
        )
        self._torque_enabled = False
        self.setup()

    @staticmethod
    def _normalize_wheel_ids(wheel_ids: Dict[str, Any]) -> Dict[str, int]:
        """兼容配置里的 rear/back 命名，统一成 left/back/right。"""

        return {
            "left": int(wheel_ids["left"]),
            "back": int(wheel_ids.get("back", wheel_ids.get("rear"))),
            "right": int(wheel_ids["right"]),
        }

    def setup(self) -> None:
        LOGGER.info("初始化轮子模式。")
        for servo_id in self.wheel_ids.values():
            self.bus.send_write(int(servo_id), 33, [1])
        self.stop()

    def torque_on(self) -> None:
        for servo_id in self.wheel_ids.values():
            self.bus.send_write(int(servo_id), 40, [1])
            time.sleep(0.02)
        self._torque_enabled = True

    def torque_off(self) -> None:
        for servo_id in self.wheel_ids.values():
            self.bus.send_write(int(servo_id), 40, [0])
            time.sleep(0.05)
        self._torque_enabled = False

    def set_velocity(self, linear_x: float, angular_z: float) -> None:
        """将连续速度映射到实测三轮原始速度。

        实测结果：
        - forward: left=-, back=0, right=+
        - rotate_ccw: left=+, back=+, right=+
        """

        if abs(linear_x) < 1e-4 and abs(angular_z) < 1e-4:
            self.stop()
            return

        if not self._torque_enabled:
            self.torque_on()

        linear_raw = linear_x * self.linear_scale
        angular_raw = angular_z * self.angular_scale
        wheel_speeds = {
            "left": -linear_raw + angular_raw,
            "back": angular_raw,
            "right": linear_raw + angular_raw,
        }
        self.set_raw_wheel_speeds(wheel_speeds)
        LOGGER.info("[Serial Base] linear=%.3f angular=%.3f raw=%s", linear_x, angular_z, wheel_speeds)

    def set_lateral_velocity(self, linear_y: float) -> None:
        """控制左右平移，正值表示左移，负值表示右移。"""

        if abs(linear_y) < 1e-4:
            self.stop()
            return
        if not self._torque_enabled:
            self.torque_on()
        lateral_raw = linear_y * self.lateral_scale
        wheel_speeds = {
            "left": lateral_raw,
            "back": -lateral_raw,
            "right": 0.0,
        }
        self.set_raw_wheel_speeds(wheel_speeds)
        LOGGER.info("[Serial Base] lateral=%.3f raw=%s", linear_y, wheel_speeds)

    def drive_motion(self, motion: str, speed: int, duration_sec: float) -> None:
        """按标定动作名执行短动作，便于硬件调试和演示。"""

        if motion not in self.motion_map:
            raise ValueError(f"未知底盘动作：{motion}")
        if not self._torque_enabled:
            self.torque_on()
        factors = self.motion_map[motion]
        wheel_speeds = {
            "left": int(factors[0] * speed),
            "back": int(factors[1] * speed),
            "right": int(factors[2] * speed),
        }
        self.set_raw_wheel_speeds(wheel_speeds)
        time.sleep(max(0.0, duration_sec))
        self.stop()

    def set_raw_wheel_speeds(self, wheel_speeds: Dict[str, float]) -> None:
        for name, speed in wheel_speeds.items():
            clipped_speed = int(max(-self.max_raw_speed, min(self.max_raw_speed, speed)))
            self.spin(int(self.wheel_ids[name]), clipped_speed, acc=self.acc)

    def spin(self, servo_id: int, speed: int, acc: Optional[int] = None) -> None:
        if speed < 0:
            raw_speed = (-speed) | 0x8000
        else:
            raw_speed = speed
        spd_lo = raw_speed & 0xFF
        spd_hi = (raw_speed >> 8) & 0xFF
        self.bus.send_write(servo_id, 41, [int(acc if acc is not None else self.acc), 0, 0, 0, 0, spd_lo, spd_hi])

    def stop(self) -> None:
        if self.torque_off_on_stop and not self._torque_enabled:
            self.torque_off()
            return
        for _ in range(self.stop_repeat):
            for servo_id in self.wheel_ids.values():
                self.spin(int(servo_id), 0, acc=self.stop_acc)
                time.sleep(0.02)
            time.sleep(self.stop_interval_sec)
        if self.torque_off_on_stop:
            self.torque_off()


class SerialArmAdapter:
    """旧机械臂串口舵机控制逻辑适配器。"""

    SERVO_ORDER = ["base", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

    def __init__(self, bus: SerialServoBus, config: Dict[str, Any]):
        self.bus = bus
        self.config = config
        self.servo_ids = config["servo_ids"]
        self.servo_ranges = config["servo_ranges"]
        self.speed = int(config.get("speed", 3000))
        self.acc = int(config.get("acceleration", 50))
        self.home_positions = config.get("home_positions", {})
        self.home_move_order = config.get("home_move_order", ["shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "base", "gripper"])
        self.home_speed = int(config.get("home_speed", 160))
        self.home_acc = int(config.get("home_acceleration", 8))
        self.home_hold_sec = float(config.get("home_hold_sec", 0.5))
        self.touch_stub_positions = config.get("touch_stub_positions", {})
        self.pre_touch_positions = config.get("pre_touch_positions", {})
        self.touch_positions = config.get("touch_positions", {})
        self.touch_stub_speed = int(config.get("touch_stub_speed", 120))
        self.touch_stub_acc = int(config.get("touch_stub_acceleration", 6))
        self.touch_stub_hold_sec = float(config.get("touch_stub_hold_sec", 0.5))
        self.grasp_after_touch = bool(config.get("grasp_after_touch", False))
        self.grasp_close_position = int(config.get("grasp_close_position", 2094))
        self.grasp_open_position = int(config.get("grasp_open_position", self.home_positions.get("gripper", 2048)))
        self.return_home_after_touch = bool(config.get("return_home_after_touch", True))
        self.touch_joint_order = config.get(
            "touch_joint_order",
            ["base", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
        )
        self.current_positions = dict(self.home_positions)

    def set_joint_mode(self, servo_id: int) -> bool:
        return self.bus.send_write(servo_id, 33, [0])

    def torque_on(self, servo_id: int) -> bool:
        return self.bus.send_write(servo_id, 40, [1])

    def angle_to_position(self, joint_name: str, angle_deg: float) -> int:
        servo_range = self.servo_ranges[joint_name]
        min_pos = int(servo_range["min"])
        max_pos = int(servo_range["max"])
        angle_deg = max(0.0, min(180.0, angle_deg))
        position = int(min_pos + (angle_deg / 180.0) * (max_pos - min_pos))
        return max(min_pos, min(max_pos, position))

    def move_servo_position(self, joint_name: str, position: int, speed: Optional[int] = None, acc: Optional[int] = None) -> bool:
        servo_id = int(self.servo_ids[joint_name])
        position = max(0, min(4095, int(position)))
        pos_lo = position & 0xFF
        pos_hi = (position >> 8) & 0xFF
        move_speed = int(speed if speed is not None else self.speed)
        move_acc = int(acc if acc is not None else self.acc)
        spd_lo = move_speed & 0xFF
        spd_hi = (move_speed >> 8) & 0xFF
        self.set_joint_mode(servo_id)
        self.torque_on(servo_id)
        LOGGER.info("[Serial Arm] %s servo=%s pos=%s speed=%s", joint_name, servo_id, position, move_speed)
        ok = self.bus.send_write(servo_id, 41, [move_acc, pos_lo, pos_hi, 0, 0, spd_lo, spd_hi])
        if ok:
            self.current_positions[joint_name] = position
        return ok

    def move_home(self) -> bool:
        """移动到实体标定 Home，结束后保持力矩防止机械臂下垂。"""

        if not self.home_positions:
            LOGGER.warning("未配置 arm.serial.home_positions，无法移动机械臂 Home。")
            return False

        ok = True
        for joint_name in self.home_move_order:
            if joint_name not in self.home_positions:
                continue
            ok = self.move_servo_position(
                joint_name,
                int(self.home_positions[joint_name]),
                speed=self.home_speed,
                acc=self.home_acc,
            ) and ok
            time.sleep(self.home_hold_sec)
        return ok

    def _bounded_position(self, joint_name: str, position: int) -> int:
        """按配置里的舵机安全范围裁剪目标位置。"""

        servo_range = self.servo_ranges.get(joint_name, {})
        min_pos = int(servo_range.get("min", 0))
        max_pos = int(servo_range.get("max", 4095))
        return max(min_pos, min(max_pos, int(position)))

    def _move_position_sequence(
        self,
        stage_name: str,
        positions: Dict[str, int],
        speed: int,
        acc: int,
        per_joint_delay_sec: float,
        hold_sec: float,
    ) -> bool:
        """按顺序发送一组真实舵机位置命令。"""

        LOGGER.info("[Serial Arm Dynamic Touch] stage=%s positions=%s", stage_name, positions)
        ok = True
        for joint_name in self.touch_joint_order:
            if joint_name not in positions:
                continue
            target_position = self._bounded_position(joint_name, int(positions[joint_name]))
            ok = self.move_servo_position(joint_name, target_position, speed=speed, acc=acc) and ok
            time.sleep(per_joint_delay_sec)
        time.sleep(hold_sec)
        return ok

    def execute_touch_stub(self) -> bool:
        """执行一个固定轻触动作：Home -> 小幅触碰姿态 -> Home。

        该方法用于硬件安全验证，不依赖视觉坐标和 IK。
        """

        if not self.touch_stub_positions:
            LOGGER.warning("未配置 arm.serial.touch_stub_positions，无法执行触碰测试。")
            return False

        ok = self.move_home()
        time.sleep(0.3)
        for joint_name, position in self.touch_stub_positions.items():
            ok = self.move_servo_position(
                joint_name,
                int(position),
                speed=self.touch_stub_speed,
                acc=self.touch_stub_acc,
            ) and ok
            time.sleep(0.25)
        if self.grasp_after_touch:
            ok = self.move_servo_position(
                "gripper",
                self.grasp_close_position,
                speed=self.touch_stub_speed,
                acc=self.touch_stub_acc,
            ) and ok
            time.sleep(0.4)
        time.sleep(self.touch_stub_hold_sec)
        ok = self.move_home() and ok
        return ok

    def execute_dynamic_touch(
        self,
        bbox: Tuple[int, int, int, int],
        image_size: Tuple[int, int],
        grasp: bool = False,
    ) -> Tuple[bool, Dict[str, Any]]:
        """根据视觉目标框动态生成触碰姿态。

        这是未完成精确外参标定前的实用方案：底盘先把目标大致对准，
        机械臂再根据目标在画面中的偏移和大小，对 base / elbow / wrist 做小范围修正。
        """

        dynamic_cfg = self.config.get("dynamic_touch", {})
        if not dynamic_cfg.get("enabled", True):
            ok = self.execute_touch_stub()
            return ok, {"mode": "fixed_stub"}

        if not self.touch_positions:
            LOGGER.warning("未配置 touch_positions，无法执行动态触碰。")
            return False, {"mode": "dynamic", "error": "missing touch_positions"}

        width, height = image_size
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        bbox_h = max(1, y2 - y1)
        x_error = (cx - width / 2.0) / max(1.0, width / 2.0)
        y_error = (cy - float(dynamic_cfg.get("target_center_y_ratio", 0.55)) * height) / max(1.0, height / 2.0)
        target_ratio = float(dynamic_cfg.get("target_bbox_height_ratio", 0.34))
        size_error = target_ratio - bbox_h / max(1.0, float(height))

        def clipped_offset(value: float, max_abs: float) -> int:
            return int(max(-max_abs, min(max_abs, value)))

        home_base = int(self.home_positions.get("base", 2048))
        pre_positions = dict(self.home_positions)
        pre_positions.update({name: int(pos) for name, pos in self.pre_touch_positions.items()})
        touch_positions = dict(pre_positions)
        touch_positions.update({name: int(pos) for name, pos in self.touch_positions.items()})

        touch_elbow = int(touch_positions.get("elbow_flex", self.home_positions.get("elbow_flex", 2400)))
        touch_wrist = int(touch_positions.get("wrist_flex", self.home_positions.get("wrist_flex", 1400)))

        base_pos = home_base + clipped_offset(
            x_error * float(dynamic_cfg.get("base_x_gain", -140)),
            float(dynamic_cfg.get("base_max_offset", 160)),
        )
        elbow_pos = touch_elbow + clipped_offset(
            size_error * float(dynamic_cfg.get("elbow_size_gain", 220)),
            float(dynamic_cfg.get("elbow_max_offset", 180)),
        )
        wrist_pos = touch_wrist + clipped_offset(
            y_error * float(dynamic_cfg.get("wrist_y_gain", 160)),
            float(dynamic_cfg.get("wrist_max_offset", 150)),
        )

        speed = int(dynamic_cfg.get("speed", self.touch_stub_speed))
        acc = int(dynamic_cfg.get("acceleration", self.touch_stub_acc))
        hold_sec = float(dynamic_cfg.get("hold_sec", self.touch_stub_hold_sec))
        per_joint_delay = float(dynamic_cfg.get("per_joint_delay_sec", 0.16))
        pre_hold_sec = float(dynamic_cfg.get("pre_hold_sec", 0.25))
        probe_hold_sec = float(dynamic_cfg.get("probe_hold_sec", 0.35))
        retreat_hold_sec = float(dynamic_cfg.get("retreat_hold_sec", 0.15))
        probe_steps = int(dynamic_cfg.get("probe_steps", 2))
        probe_elbow_delta = int(dynamic_cfg.get("probe_elbow_delta", 120))
        probe_wrist_delta = int(dynamic_cfg.get("probe_wrist_delta", -70))

        dynamic_touch_positions = dict(touch_positions)
        dynamic_touch_positions.update({"base": base_pos, "elbow_flex": elbow_pos, "wrist_flex": wrist_pos})
        dynamic_pre_positions = dict(pre_positions)
        dynamic_pre_positions["base"] = base_pos
        LOGGER.info(
            "[Serial Arm Dynamic Touch] bbox=%s image_size=%s errors=(x=%.3f,y=%.3f,size=%.3f) pre=%s touch=%s",
            bbox,
            image_size,
            x_error,
            y_error,
            size_error,
            dynamic_pre_positions,
            dynamic_touch_positions,
        )

        ok = self.move_home()
        time.sleep(0.2)
        ok = self._move_position_sequence(
            "pre_touch",
            dynamic_pre_positions,
            speed=speed,
            acc=acc,
            per_joint_delay_sec=per_joint_delay,
            hold_sec=pre_hold_sec,
        ) and ok
        ok = self._move_position_sequence(
            "touch",
            dynamic_touch_positions,
            speed=speed,
            acc=acc,
            per_joint_delay_sec=per_joint_delay,
            hold_sec=hold_sec,
        ) and ok

        probe_positions = []
        last_probe_positions = dict(dynamic_touch_positions)
        for probe_idx in range(probe_steps):
            probe_position = dict(dynamic_touch_positions)
            probe_position["elbow_flex"] = elbow_pos + (probe_idx + 1) * probe_elbow_delta
            probe_position["wrist_flex"] = wrist_pos + (probe_idx + 1) * probe_wrist_delta
            ok = self._move_position_sequence(
                f"probe_{probe_idx + 1}",
                probe_position,
                speed=speed,
                acc=acc,
                per_joint_delay_sec=per_joint_delay,
                hold_sec=probe_hold_sec,
            ) and ok
            last_probe_positions = probe_position
            probe_positions.append(dict(probe_position))

        if grasp or self.grasp_after_touch:
            LOGGER.info("[Serial Arm Dynamic Touch] stage=grasp_close pos=%s", self.grasp_close_position)
            ok = self.move_servo_position("gripper", self.grasp_close_position, speed=speed, acc=acc) and ok
            time.sleep(float(dynamic_cfg.get("grasp_hold_sec", 0.45)))
        if self.return_home_after_touch:
            ok = self._move_position_sequence(
                "retreat_to_pre_touch",
                dynamic_pre_positions,
                speed=speed,
                acc=acc,
                per_joint_delay_sec=per_joint_delay,
                hold_sec=retreat_hold_sec,
            ) and ok
            ok = self.move_home() and ok
        else:
            LOGGER.info("[Serial Arm Dynamic Touch] return_home_after_touch=false，机械臂保持在最后探触位：%s", last_probe_positions)
        return ok, {
            "mode": "dynamic",
            "bbox": bbox,
            "image_size": image_size,
            "x_error": round(x_error, 3),
            "y_error": round(y_error, 3),
            "size_error": round(size_error, 3),
            "pre_positions": dynamic_pre_positions,
            "touch_positions": dynamic_touch_positions,
            "probe_positions": probe_positions,
            "grasp": bool(grasp or self.grasp_after_touch),
            "return_home_after_touch": self.return_home_after_touch,
        }

    def visual_servo_step_to_target(
        self,
        bbox: Tuple[int, int, int, int],
        image_size: Tuple[int, int],
    ) -> Tuple[bool, Dict[str, Any]]:
        """根据腕部相机 bbox 做一步机械臂视觉伺服。

        这不是一次性宣称“已触碰”，而是只做一个小的真实舵机修正：
        - 目标偏左/右：转 base；
        - 目标在画面上下偏移：调 wrist_flex；
        - 目标太小：继续小幅伸出 elbow/wrist；
        调用方必须移动后重新拍腕部图像，形成闭环。
        """

        servo_cfg = self.config.get("wrist_visual_servo", {})
        width, height = image_size
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        bbox_h = max(1, y2 - y1)
        x_error = (cx - width / 2.0) / max(1.0, width / 2.0)
        y_error = (cy - float(servo_cfg.get("target_center_y_ratio", 0.56)) * height) / max(1.0, height / 2.0)
        bbox_ratio = bbox_h / max(1.0, float(height))
        min_ratio = float(servo_cfg.get("min_touch_bbox_height_ratio", 0.46))
        max_ratio = float(servo_cfg.get("too_close_bbox_height_ratio", 0.82))
        x_tol = float(servo_cfg.get("x_tolerance", 0.22))
        y_tol = float(servo_cfg.get("y_tolerance", 0.28))

        aligned_xy = abs(x_error) <= x_tol and abs(y_error) <= y_tol
        near_enough = bbox_ratio >= min_ratio
        too_close = bbox_ratio >= max_ratio
        aligned_near = aligned_xy and near_enough and not too_close

        current = dict(self.current_positions or self.home_positions)
        for joint, value in self.home_positions.items():
            current.setdefault(joint, int(value))

        def offset(name: str, delta: float, limit: int) -> None:
            current[name] = self._bounded_position(name, int(current[name] + max(-limit, min(limit, delta))))

        # base_x_gain 的符号由实体调参决定；当前沿用之前“目标在左 -> base raw 增大”的方向。
        offset("base", x_error * float(servo_cfg.get("base_x_gain", -95)), int(servo_cfg.get("base_step_limit", 100)))
        offset("wrist_flex", y_error * float(servo_cfg.get("wrist_y_gain", 90)), int(servo_cfg.get("wrist_step_limit", 90)))

        if not near_enough:
            offset("elbow_flex", int(servo_cfg.get("extend_elbow_step", 130)), int(servo_cfg.get("elbow_step_limit", 160)))
            offset("wrist_flex", int(servo_cfg.get("extend_wrist_step", -55)), int(servo_cfg.get("wrist_step_limit", 90)))
        elif too_close:
            offset("elbow_flex", -int(servo_cfg.get("retract_elbow_step", 90)), int(servo_cfg.get("elbow_step_limit", 160)))

        speed = int(servo_cfg.get("speed", self.touch_stub_speed))
        acc = int(servo_cfg.get("acceleration", self.touch_stub_acc))
        delay_sec = float(servo_cfg.get("per_joint_delay_sec", 0.12))
        LOGGER.info(
            "[Serial Arm Wrist Servo] bbox=%s image_size=%s errors=(x=%.3f,y=%.3f,ratio=%.3f) aligned_near=%s next=%s",
            bbox,
            image_size,
            x_error,
            y_error,
            bbox_ratio,
            aligned_near,
            current,
        )
        ok = self._move_position_sequence(
            "wrist_visual_servo_step",
            current,
            speed=speed,
            acc=acc,
            per_joint_delay_sec=delay_sec,
            hold_sec=float(servo_cfg.get("settle_sec", 0.18)),
        )
        return ok, {
            "mode": "wrist_visual_servo",
            "bbox": bbox,
            "image_size": image_size,
            "x_error": round(x_error, 3),
            "y_error": round(y_error, 3),
            "bbox_height_ratio": round(bbox_ratio, 3),
            "aligned_xy": aligned_xy,
            "near_enough": near_enough,
            "too_close": too_close,
            "aligned_near": aligned_near,
            "positions": dict(current),
            "stale_after_motion": True,
        }

    def active_probe_offset(self, offsets: Dict[str, int], label: str = "probe") -> Tuple[bool, Dict[str, Any]]:
        """按小幅舵机 offset 主动移动腕部相机，用于多视角采样。

        offsets 是 raw 位置偏移，例如 {"base": 80, "wrist_flex": -40}。
        该方法只做一个小动作，调用方必须动作后重新拍照，不能复用旧图像。
        """

        probe_cfg = self.config.get("active_touch_probe", {})
        current = dict(self.current_positions or self.home_positions)
        for joint, value in self.home_positions.items():
            current.setdefault(joint, int(value))

        allowed = set(probe_cfg.get("joints", ["base", "elbow_flex", "wrist_flex"]))
        max_offset = int(probe_cfg.get("max_offset_per_step", 180))
        next_positions = dict(current)
        applied_offsets: Dict[str, int] = {}
        for joint_name, raw_delta in offsets.items():
            if joint_name not in allowed:
                continue
            clipped = int(max(-max_offset, min(max_offset, int(raw_delta))))
            next_positions[joint_name] = self._bounded_position(joint_name, int(next_positions[joint_name]) + clipped)
            applied_offsets[joint_name] = clipped

        speed = int(probe_cfg.get("speed", self.touch_stub_speed))
        acc = int(probe_cfg.get("acceleration", self.touch_stub_acc))
        delay_sec = float(probe_cfg.get("per_joint_delay_sec", 0.10))
        settle_sec = float(probe_cfg.get("settle_sec", 0.18))
        LOGGER.info("[Serial Arm Active Probe] label=%s offsets=%s next=%s", label, applied_offsets, next_positions)
        ok = self._move_position_sequence(
            f"active_probe_{label}",
            next_positions,
            speed=speed,
            acc=acc,
            per_joint_delay_sec=delay_sec,
            hold_sec=settle_sec,
        )
        return ok, {
            "mode": "active_probe",
            "label": label,
            "offsets": applied_offsets,
            "positions": dict(next_positions),
            "stale_after_motion": True,
        }

    def move_single_servo(self, joint_name: str, angle_deg: float) -> bool:
        servo_id = int(self.servo_ids[joint_name])
        position = self.angle_to_position(joint_name, angle_deg)
        pos_lo = position & 0xFF
        pos_hi = (position >> 8) & 0xFF
        spd_lo = self.speed & 0xFF
        spd_hi = (self.speed >> 8) & 0xFF
        self.set_joint_mode(servo_id)
        LOGGER.info("[Serial Arm] %s servo=%s angle=%.1f pos=%s", joint_name, servo_id, angle_deg, position)
        return self.bus.send_write(servo_id, 41, [self.acc, pos_lo, pos_hi, 0, 0, spd_lo, spd_hi])

    def move_joint_angles(self, joint_angles_deg: List[float]) -> bool:
        ok = True
        for joint_name, angle in zip(self.SERVO_ORDER, joint_angles_deg):
            ok = self.move_single_servo(joint_name, angle) and ok
            time.sleep(0.15)
        return ok


class ControlAgent:
    """机械控制层：底盘跟随、机械臂 IK 与触碰。"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.hardware_mode = bool(config["system"].get("hardware_mode", False))
        self.control_cfg = config["control"]
        self.ros_cfg = config["ros"]
        self.cmd_vel_pub = None
        self.arm_client = None
        self.serial_bus: Optional[SerialServoBus] = None
        self.serial_base: Optional[SerialWheelBaseAdapter] = None
        self.serial_arm: Optional[SerialArmAdapter] = None
        self.remote_client = None
        self.remote_control_enabled = bool(config.get("robot_exec", {}).get("enabled", False)) and bool(
            config.get("robot_exec", {}).get("use_remote_control", True)
        )

        pid_cfg = self.control_cfg["base"]["pid"]
        self.linear_pid = PIDController(
            kp=float(pid_cfg["kp_linear"]),
            ki=float(pid_cfg["ki_linear"]),
            kd=float(pid_cfg["kd_linear"]),
            output_limit=float(self.control_cfg["base"]["max_linear_speed"]),
        )
        self.angular_pid = PIDController(
            kp=float(pid_cfg["kp_angular"]),
            ki=float(pid_cfg["ki_angular"]),
            kd=float(pid_cfg["kd_angular"]),
            output_limit=float(self.control_cfg["base"]["max_angular_speed"]),
        )

        if self.remote_control_enabled:
            self._init_remote_control_client()
        elif self.hardware_mode:
            self._init_hardware_interfaces()

    def _init_remote_control_client(self) -> None:
        """PC 主脑模式：通过树莓派执行器 HTTP 接口控制底盘和机械臂。"""

        try:
            from robot_client.robot_exec_client import RobotExecClient
        except ImportError as exc:
            raise RuntimeError("缺少 robot_client 模块，无法启用远程控制。") from exc

        remote_cfg = self.config.get("robot_exec", {})
        base_url = str(remote_cfg.get("base_url", "http://172.30.65.115:8788"))
        timeout_sec = float(remote_cfg.get("timeout_sec", 12))
        self.remote_client = RobotExecClient(base_url=base_url, timeout_sec=timeout_sec)
        LOGGER.info("远程控制已启用：%s", base_url)

    def _init_hardware_interfaces(self) -> None:
        """初始化 ROS Publisher、MoveIt 或厂商 SDK。"""

        # TODO: HARDWARE HOOK - 初始化 rospy/rclpy 节点。
        # TODO: HARDWARE HOOK - 创建 Twist Publisher，topic=self.ros_cfg["cmd_vel_topic"]。
        # TODO: HARDWARE HOOK - 初始化 MoveIt planning group 或机械臂 SDK client。
        LOGGER.info("准备初始化硬件控制接口：cmd_vel=%s", self.ros_cfg.get("cmd_vel_topic"))
        self._init_serial_hardware()

    def _init_serial_hardware(self) -> None:
        """初始化旧项目中的串口底盘与机械臂接口。"""

        base_cfg = self.control_cfg.get("serial_base", {})
        arm_cfg = self.control_cfg.get("arm", {}).get("serial", {})
        if not base_cfg.get("enabled", False) and not arm_cfg.get("enabled", False):
            return

        port = arm_cfg.get("port") or base_cfg.get("port")
        baudrate = int(arm_cfg.get("baudrate") or base_cfg.get("baudrate", 1000000))
        timeout_sec = float(arm_cfg.get("timeout_sec") or base_cfg.get("timeout_sec", 0.5))
        self.serial_bus = SerialServoBus(port=port, baudrate=baudrate, timeout_sec=timeout_sec)

        if base_cfg.get("enabled", False):
            self.serial_base = SerialWheelBaseAdapter(self.serial_bus, base_cfg)
        if arm_cfg.get("enabled", False):
            self.serial_arm = SerialArmAdapter(self.serial_bus, arm_cfg)

    def follow_target(self, bbox: Tuple[int, int, int, int], image_size: Tuple[int, int], depth_m: float) -> ControlStatus:
        """根据目标 bbox 控制底盘平滑跟随。

        目标：
        - bbox 横向中心接近图像中心：角速度由 angular PID 控制。
        - 目标深度接近期望跟随距离：线速度由 linear PID 控制。
        """

        width, height = image_size
        x1, y1, x2, y2 = bbox
        target_cx = (x1 + x2) / 2.0
        image_cx = width / 2.0
        center_error_px = image_cx - target_cx

        base_cfg = self.control_cfg["base"]
        tolerance = float(self.control_cfg["base"].get("target_center_tolerance_px", 35))
        angular_z = 0.0 if abs(center_error_px) < tolerance else self.angular_pid.step(center_error_px)

        follow_source = str(base_cfg.get("follow_depth_source", "depth"))
        bbox_height_ratio = max(1, y2 - y1) / max(1.0, float(height))
        target_bbox_ratio = float(base_cfg.get("target_bbox_height_ratio", 0.48))
        bbox_ratio_tolerance = float(base_cfg.get("bbox_height_tolerance_ratio", 0.08))
        linear_enabled = bool(base_cfg.get("follow_linear_enabled", True))

        if follow_source == "bbox_height":
            # 单目摄像头没有真实深度，不能再用固定 default_depth_m 判断远近。
            # 人框太小表示离得远 -> 前进；人框太大表示离得近 -> 后退。
            size_error = target_bbox_ratio - bbox_height_ratio
            if not linear_enabled or abs(size_error) < bbox_ratio_tolerance:
                linear_x = 0.0
            else:
                linear_x = self.linear_pid.step(size_error)
                min_speed = float(base_cfg.get("min_follow_linear_speed", 0.035))
                if 0.0 < abs(linear_x) < min_speed:
                    linear_x = math.copysign(min_speed, linear_x)
                linear_x *= float(base_cfg.get("follow_linear_sign", 1.0))
            depth_error_m = None
        else:
            target_depth = float(base_cfg.get("target_depth_m", 0.9))
            depth_error_m = depth_m - target_depth
            size_error = None
            linear_x = self.linear_pid.step(depth_error_m)
            linear_x *= float(base_cfg.get("follow_linear_sign", 1.0))

        self._send_base_velocity(linear_x=linear_x, angular_z=angular_z)
        return ControlStatus(
            success=True,
            message="底盘跟随速度已更新。",
            detail={
                "linear_x": round(linear_x, 4),
                "angular_z": round(angular_z, 4),
                "center_error_px": round(center_error_px, 2),
                "depth_error_m": None if depth_error_m is None else round(depth_error_m, 3),
                "follow_source": follow_source,
                "bbox_height_ratio": round(bbox_height_ratio, 3),
                "target_bbox_height_ratio": round(target_bbox_ratio, 3),
                "size_error": None if size_error is None else round(size_error, 3),
            },
        )

    def _send_base_velocity(self, linear_x: float, angular_z: float) -> None:
        """发送底盘速度。"""

        if self.remote_control_enabled and self.remote_client is not None:
            try:
                self.remote_client.base_velocity(linear_x=linear_x, angular_z=angular_z)
            except Exception as exc:
                LOGGER.warning("远程底盘速度请求失败，已忽略本次速度命令：linear_x=%.3f angular_z=%.3f error=%s", linear_x, angular_z, exc)
            return

        if self.hardware_mode:
            if self.serial_base is not None:
                self.serial_base.set_velocity(linear_x, angular_z)
                return
            # TODO: HARDWARE HOOK - 构造 geometry_msgs/Twist 并 publish 到 /lekiwi/cmd_vel。
            LOGGER.info("发布真实底盘速度：linear_x=%.3f angular_z=%.3f", linear_x, angular_z)
            return
        LOGGER.info("[Mock Base] linear_x=%.3f m/s, angular_z=%.3f rad/s", linear_x, angular_z)

    def stop_base(self) -> ControlStatus:
        """停止底盘运动。"""

        self._send_base_velocity(0.0, 0.0)
        self.linear_pid.reset()
        self.angular_pid.reset()
        return ControlStatus(True, "底盘已停止。", {})

    def approach_target_bbox(self, observation: Any) -> ControlStatus:
        """根据前视目标 bbox 执行一个短步靠近/对准动作。

        该方法只走一步：调用方必须在底盘移动后重新拍照定位，不能复用旧 observation。
        """

        if not getattr(observation, "visible", False):
            self.stop_base()
            return ControlStatus(False, "目标不可见，底盘保持停止。", {"reason": "target_not_visible"})

        image_size = getattr(observation, "image_size", (640, 480))
        width, height = image_size
        x1, y1, x2, y2 = getattr(observation, "bbox")
        bbox_h = max(1, y2 - y1)
        target_cx = (x1 + x2) / 2.0
        center_error = width / 2.0 - target_cx
        bbox_ratio = bbox_h / max(1.0, float(height))

        base_cfg = self.control_cfg.get("base", {})
        align_cfg = base_cfg.get("touch_align", {})
        center_tolerance = float(align_cfg.get("center_tolerance_px", base_cfg.get("target_center_tolerance_px", 45)))
        rotate_threshold = float(align_cfg.get("rotate_threshold_px", 180))
        target_ratio = float(align_cfg.get("target_bbox_height_ratio", base_cfg.get("target_bbox_height_ratio", 0.34)))
        ratio_tolerance = float(align_cfg.get("bbox_height_tolerance_ratio", base_cfg.get("bbox_height_tolerance_ratio", 0.06)))
        min_operable_ratio = float(align_cfg.get("min_operable_bbox_height_ratio", target_ratio))
        too_close_ratio = float(align_cfg.get("too_close_bbox_height_ratio", target_ratio + ratio_tolerance))
        approach_speed = int(align_cfg.get("approach_speed", base_cfg.get("manual_motion_speed", 150)))
        approach_duration = float(align_cfg.get("approach_duration_sec", base_cfg.get("manual_motion_duration_sec", 0.25)))
        rotate_speed = int(align_cfg.get("rotate_speed", max(60, approach_speed // 2)))
        rotate_duration = float(align_cfg.get("rotate_duration_sec", 0.18))
        lateral_speed = int(align_cfg.get("lateral_speed", approach_speed))
        lateral_duration = float(align_cfg.get("lateral_duration_sec", approach_duration))

        aligned_center = abs(center_error) <= center_tolerance
        aligned_size = bbox_ratio >= min_operable_ratio and bbox_ratio <= too_close_ratio
        too_close = bbox_ratio > too_close_ratio
        detail = {
            "camera": getattr(observation, "camera_name", ""),
            "bbox": getattr(observation, "bbox"),
            "center_error_px": round(center_error, 2),
            "bbox_height_ratio": round(bbox_ratio, 3),
            "target_bbox_height_ratio": round(target_ratio, 3),
            "min_operable_bbox_height_ratio": round(min_operable_ratio, 3),
            "too_close_bbox_height_ratio": round(too_close_ratio, 3),
            "aligned_center": aligned_center,
            "aligned_size": aligned_size,
            "too_close": too_close,
            "rotate_threshold_px": rotate_threshold,
        }

        if aligned_center and aligned_size:
            self.stop_base()
            detail["motion"] = "stop"
            return ControlStatus(True, "目标已进入机械臂近距离操作区域。", detail)

        if not aligned_center and abs(center_error) >= rotate_threshold:
            motion = "rotate_ccw" if center_error > 0 else "rotate_cw"
            speed = rotate_speed
            duration_sec = rotate_duration
        elif not aligned_center and bool(align_cfg.get("lateral_enabled", True)):
            motion = "left" if center_error > 0 else "right"
            speed = lateral_speed
            duration_sec = lateral_duration
        elif not aligned_center:
            motion = "rotate_ccw" if center_error > 0 else "rotate_cw"
            speed = rotate_speed
            duration_sec = rotate_duration
        else:
            motion = "backward" if too_close else "forward"
            speed = approach_speed
            duration_sec = approach_duration

        status = self.drive_base_motion(motion=motion, speed=speed, duration_sec=duration_sec)
        detail.update(status.detail)
        detail["motion"] = motion
        detail["stale_after_motion"] = True
        return ControlStatus(True, f"底盘已执行靠近/对准短动作：{motion}。", detail)

    def move_arm_home(self) -> ControlStatus:
        """让机械臂移动到实体标定 Home 姿态。"""

        if self.remote_control_enabled and self.remote_client is not None:
            result = self.remote_client.arm_home()
            return ControlStatus(
                success=True,
                message=str(result.get("message", "远程机械臂已移动到 Home 姿态。")),
                detail=dict(result.get("detail", {})),
            )

        if self.hardware_mode and self.serial_arm is not None:
            ok = self.serial_arm.move_home()
            return ControlStatus(
                success=ok,
                message="机械臂已移动到 Home 姿态。" if ok else "机械臂 Home 姿态执行失败。",
                detail={"home_positions": self.control_cfg["arm"]["serial"].get("home_positions", {})},
            )

        if self.hardware_mode:
            return ControlStatus(
                success=False,
                message="硬件模式下机械臂串口未初始化，不能执行 Home。",
                detail={"reason": "serial_arm_not_initialized"},
            )

        LOGGER.info("[Mock Arm Home] %s", self.control_cfg["arm"]["serial"].get("home_positions", {}))
        return ControlStatus(
            success=True,
            message="Mock 机械臂已移动到 Home 姿态。",
            detail={"home_positions": self.control_cfg["arm"]["serial"].get("home_positions", {})},
        )

    def replay_fixed_trajectory(self, trajectory_path: Optional[str] = None) -> ControlStatus:
        """回放固定工位示教轨迹。

        这是演示用的“固定盒子/固定起点”能力：不声称通用视觉定位，
        只负责把已经人工校准好的关键帧稳定复现出来。
        """

        fixed_cfg = self.config.get("demo_fixed_pickup", {})
        path_text = trajectory_path or fixed_cfg.get("trajectory_path", "fixed_trajectories/fixed_box_pickup.json")

        if self.remote_control_enabled and self.remote_client is not None:
            result = self.remote_client.fixed_trajectory(path_text)
            return ControlStatus(
                success=bool(result.get("ok", False)),
                message=str(result.get("message", "远程固定轨迹已执行。")),
                detail=dict(result.get("detail", {})),
            )

        if not self.hardware_mode:
            return ControlStatus(
                success=True,
                message="Mock 固定轨迹已回放。",
                detail={"trajectory_path": path_text, "mode": "mock"},
            )

        if self.serial_arm is None:
            return ControlStatus(
                success=False,
                message="硬件模式下机械臂串口未初始化，不能回放固定轨迹。",
                detail={"trajectory_path": path_text},
            )

        project_root = Path(__file__).resolve().parents[1]
        path = Path(path_text)
        if not path.is_absolute():
            path = project_root / path
        if not path.exists():
            return ControlStatus(
                success=False,
                message=f"固定轨迹文件不存在：{path}",
                detail={"trajectory_path": str(path)},
            )

        with path.open("r", encoding="utf-8") as file:
            trajectory = json.load(file)

        frames = trajectory.get("frames", [])
        if not isinstance(frames, list) or not frames:
            return ControlStatus(
                success=False,
                message="固定轨迹文件中没有 frames。",
                detail={"trajectory_path": str(path)},
            )

        default_order = self.control_cfg["arm"]["serial"].get(
            "fixed_demo_joint_order",
            ["shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "base", "gripper"],
        )
        default_speed = int(fixed_cfg.get("speed", self.control_cfg["arm"]["serial"].get("home_speed", 320)))
        default_acc = int(fixed_cfg.get("acceleration", self.control_cfg["arm"]["serial"].get("home_acceleration", 16)))
        default_delay = float(fixed_cfg.get("per_joint_delay_sec", 0.18))
        default_hold = float(fixed_cfg.get("hold_sec", 0.35))

        ok = True
        executed = []
        for index, frame in enumerate(frames):
            positions = frame.get("positions", {})
            if not isinstance(positions, dict):
                ok = False
                executed.append({"index": index, "label": frame.get("label", ""), "error": "positions is not dict"})
                continue

            label = str(frame.get("label", f"frame_{index:03d}"))
            order = frame.get("joint_order", default_order)
            speed = int(frame.get("speed", default_speed))
            acc = int(frame.get("acceleration", default_acc))
            delay = float(frame.get("per_joint_delay_sec", default_delay))
            hold = float(frame.get("hold_sec", default_hold))

            LOGGER.info("[Fixed Demo Trajectory] frame=%s positions=%s", label, positions)
            frame_ok = True
            for joint_name in order:
                if joint_name not in positions:
                    continue
                frame_ok = self.serial_arm.move_servo_position(
                    str(joint_name),
                    int(positions[joint_name]),
                    speed=speed,
                    acc=acc,
                ) and frame_ok
                time.sleep(delay)
            time.sleep(hold)
            ok = ok and frame_ok
            executed.append({"index": index, "label": label, "ok": frame_ok})

        return ControlStatus(
            success=ok,
            message="固定盒子示教轨迹已执行。" if ok else "固定盒子示教轨迹执行时出现失败。",
            detail={"trajectory_path": str(path), "frames": len(frames), "executed": executed},
        )

    def active_probe_arm(self, offsets: Dict[str, int], label: str = "probe") -> ControlStatus:
        """执行一次腕部主动采样动作。"""

        if self.remote_control_enabled and self.remote_client is not None:
            result = self.remote_client.arm_probe(offsets=offsets, label=label)
            return ControlStatus(
                success=True,
                message=str(result.get("message", "远程机械臂已执行主动采样动作。")),
                detail=dict(result.get("detail", {})),
            )

        if self.hardware_mode and self.serial_arm is not None:
            ok, detail = self.serial_arm.active_probe_offset(offsets=offsets, label=label)
            return ControlStatus(
                success=ok,
                message="机械臂已执行主动采样动作。" if ok else "机械臂主动采样动作失败。",
                detail=detail,
            )

        if self.hardware_mode:
            return ControlStatus(
                success=False,
                message="硬件模式下机械臂串口未初始化，不能执行主动采样。",
                detail={"reason": "serial_arm_not_initialized", "offsets": offsets, "label": label},
            )

        LOGGER.info("[Mock Active Probe] label=%s offsets=%s", label, offsets)
        return ControlStatus(
            success=True,
            message="Mock 机械臂已执行主动采样动作。",
            detail={"mode": "mock_active_probe", "offsets": offsets, "label": label, "stale_after_motion": True},
        )

    def touch_stub(self) -> ControlStatus:
        """执行固定轻触动作，用于接入视觉前的最小硬件闭环。"""

        if self.hardware_mode and self.serial_arm is not None:
            ok = self.serial_arm.execute_touch_stub()
            return ControlStatus(
                success=ok,
                message="机械臂固定轻触动作已完成。" if ok else "机械臂固定轻触动作失败。",
                detail={"touch_stub_positions": self.control_cfg["arm"]["serial"].get("touch_stub_positions", {})},
            )

        if self.hardware_mode:
            return ControlStatus(
                success=False,
                message="硬件模式下机械臂串口未初始化，不能执行触碰测试。",
                detail={"reason": "serial_arm_not_initialized"},
            )

        LOGGER.info("[Mock Touch Stub] %s", self.control_cfg["arm"]["serial"].get("touch_stub_positions", {}))
        return ControlStatus(
            success=True,
            message="Mock 机械臂固定轻触动作已完成。",
            detail={"touch_stub_positions": self.control_cfg["arm"]["serial"].get("touch_stub_positions", {})},
        )

    def touch_target_bbox(
        self,
        bbox: Tuple[int, int, int, int],
        image_size: Tuple[int, int],
        grasp: bool = False,
    ) -> ControlStatus:
        """根据视觉 bbox 执行动态触碰。"""

        if self.remote_control_enabled and self.remote_client is not None:
            result = self.remote_client.touch_bbox(bbox=bbox, image_size=image_size, grasp=grasp)
            return ControlStatus(
                success=True,
                message=str(result.get("message", "远程机械臂已执行目标操作。")),
                detail=dict(result.get("detail", {})),
            )

        if self.hardware_mode and self.serial_arm is not None:
            ok, detail = self.serial_arm.execute_dynamic_touch(bbox=bbox, image_size=image_size, grasp=grasp)
            return ControlStatus(
                success=ok,
                message=("机械臂已执行夹取动作，请观察是否夹住目标。" if grasp else "机械臂已执行触碰动作，请观察是否接触目标。") if ok else "机械臂动态操作失败。",
                detail=detail,
            )

        if self.hardware_mode:
            return ControlStatus(
                success=False,
                message="硬件模式下机械臂串口未初始化，不能执行真实触碰/夹取。",
                detail={"reason": "serial_arm_not_initialized", "bbox": bbox, "image_size": image_size, "grasp": grasp},
            )

        LOGGER.info("[Mock Dynamic Touch] bbox=%s image_size=%s grasp=%s", bbox, image_size, grasp)
        return ControlStatus(
            success=True,
            message="Mock 机械臂已根据目标位置完成夹取。" if grasp else "Mock 机械臂已根据目标位置完成动态触碰。",
            detail={"mode": "mock_dynamic", "bbox": bbox, "image_size": image_size, "grasp": grasp},
        )

    def touch_target_near(self, observation: Any) -> ControlStatus:
        """对腕部相机近距离目标执行触碰。"""

        if not getattr(observation, "visible", False):
            return ControlStatus(False, "腕部相机没有看到目标，取消触碰。", {"reason": "wrist_target_not_visible"})
        return self.touch_target_bbox(getattr(observation, "bbox"), image_size=getattr(observation, "image_size"), grasp=False)

    def grasp_target_near(self, observation: Any) -> ControlStatus:
        """对腕部相机近距离目标执行夹取。"""

        if not getattr(observation, "visible", False):
            return ControlStatus(False, "腕部相机没有看到目标，取消夹取。", {"reason": "wrist_target_not_visible"})
        return self.touch_target_bbox(getattr(observation, "bbox"), image_size=getattr(observation, "image_size"), grasp=True)

    def wrist_visual_servo_step(self, observation: Any) -> ControlStatus:
        """根据腕部相机目标框执行一步机械臂视觉伺服。"""

        if not getattr(observation, "visible", False):
            return ControlStatus(False, "腕部相机没有看到目标，机械臂不继续靠近。", {"reason": "wrist_target_not_visible"})

        bbox = getattr(observation, "bbox")
        image_size = getattr(observation, "image_size")
        if self.remote_control_enabled and self.remote_client is not None:
            result = self.remote_client.wrist_servo(bbox=bbox, image_size=image_size)
            return ControlStatus(
                success=True,
                message=str(result.get("message", "远程机械臂已执行一步腕部视觉伺服。")),
                detail=dict(result.get("detail", {})),
            )

        if self.hardware_mode and self.serial_arm is not None:
            ok, detail = self.serial_arm.visual_servo_step_to_target(bbox=bbox, image_size=image_size)
            return ControlStatus(
                success=ok,
                message="机械臂已根据腕部视觉执行一步靠近/对准。" if ok else "机械臂腕部视觉伺服失败。",
                detail=detail,
            )

        if self.hardware_mode:
            return ControlStatus(
                success=False,
                message="硬件模式下机械臂串口未初始化，不能执行腕部视觉伺服。",
                detail={"reason": "serial_arm_not_initialized", "bbox": bbox, "image_size": image_size},
            )

        LOGGER.info("[Mock Wrist Servo] bbox=%s image_size=%s", bbox, image_size)
        return ControlStatus(
            success=True,
            message="Mock 机械臂已执行一步腕部视觉伺服。",
            detail={"mode": "mock_wrist_visual_servo", "bbox": bbox, "image_size": image_size, "aligned_near": True},
        )

    def drive_base_motion(self, motion: str, speed: int = 150, duration_sec: float = 0.6) -> ControlStatus:
        """按实体标定动作名驱动底盘，主要用于硬件调试与演示。

        motion 可选值由 config.control.serial_base.motion_map 决定，
        例如 forward、backward、left、right、rotate_ccw、rotate_cw。
        """

        if self.remote_control_enabled and self.remote_client is not None:
            result = self.remote_client.base_motion(motion=motion, speed=speed, duration_sec=duration_sec)
            return ControlStatus(
                success=True,
                message=str(result.get("message", f"远程底盘动作 {motion} 已执行。")),
                detail=dict(result.get("detail", {"motion": motion, "speed": speed, "duration_sec": duration_sec})),
            )

        if self.hardware_mode and self.serial_base is not None:
            self.serial_base.drive_motion(motion=motion, speed=speed, duration_sec=duration_sec)
            return ControlStatus(
                success=True,
                message=f"底盘动作 {motion} 已执行。",
                detail={"motion": motion, "speed": speed, "duration_sec": duration_sec},
            )

        LOGGER.info("[Mock Base Motion] motion=%s speed=%s duration=%.2f", motion, speed, duration_sec)
        return ControlStatus(
            success=True,
            message=f"Mock 底盘动作 {motion} 已执行。",
            detail={"motion": motion, "speed": speed, "duration_sec": duration_sec},
        )

    def touch_point(self, point_camera_frame: Point3D) -> ControlStatus:
        """规划并执行机械臂触碰动作。"""

        point_base_frame = self._transform_camera_to_arm_base(point_camera_frame)
        ik_solution = self._solve_inverse_kinematics(point_base_frame)
        if ik_solution is None:
            return ControlStatus(False, "目标超出机械臂可达范围。", {"target": point_base_frame})

        ok = self._execute_arm_motion(ik_solution, point_base_frame)
        return ControlStatus(
            success=ok,
            message="机械臂已完成触碰动作。" if ok else "机械臂触碰动作失败。",
            detail={"target_base_frame": point_base_frame, "joints": ik_solution},
        )

    def _transform_camera_to_arm_base(self, point: Point3D) -> Point3D:
        """将相机坐标变换到机械臂基座坐标。

        当前使用简化固定外参：真实硬件阶段应使用 TF2 或标定矩阵。
        """

        x, y, z = point
        # 假设相机在机械臂基座前方 8cm、上方 12cm。
        transformed = (round(z + 0.08, 4), round(-x, 4), round(0.12 - y, 4))
        LOGGER.info("坐标变换 camera->arm_base: %s -> %s", point, transformed)
        return transformed

    def _solve_inverse_kinematics(self, target: Point3D):
        """机械臂逆运动学求解。

        软件模式给出一个可解释的简化 6 关节解；真实硬件阶段替换为 MoveIt/SDK IK。
        """

        max_reach = float(self.control_cfg["arm"].get("max_reach_m", 0.75))
        reach = math.sqrt(sum(axis * axis for axis in target))
        if reach > max_reach:
            LOGGER.warning("目标距离 %.3fm 超出最大可达 %.3fm", reach, max_reach)
            return None

        if self.hardware_mode:
            # TODO: HARDWARE HOOK - 调用 MoveIt compute_ik 或机械臂 SDK IK。
            # 当前先使用简化 IK 生成舵机角度，再由串口适配器执行。
            pass

        x, y, z = target
        shoulder = math.atan2(y, x)
        elbow = min(1.4, max(-1.4, reach))
        wrist = -0.5 * elbow
        joints = [
            round(shoulder, 4),
            round(-0.55 + z, 4),
            round(elbow, 4),
            0.0,
            round(wrist, 4),
            0.0,
        ]
        LOGGER.info("IK 解算结果 joints=%s", joints)
        return joints

    def _execute_arm_motion(self, joints, target: Point3D) -> bool:
        """执行机械臂运动并完成触碰。"""

        touch_offset = float(self.control_cfg["arm"].get("touch_offset_m", 0.04))
        if self.hardware_mode:
            # TODO: HARDWARE HOOK - MoveIt 规划到预触碰位姿。
            # TODO: HARDWARE HOOK - 末端沿目标方向前进 touch_offset_m。
            # TODO: HARDWARE HOOK - 控制夹爪/末端轻触，随后退回安全位。
            if self.serial_arm is not None:
                angles = self._ik_joints_to_servo_angles(joints)
                LOGGER.info("执行串口机械臂触碰：target=%s angles=%s", target, angles)
                return self.serial_arm.move_joint_angles(angles)
            LOGGER.info("执行真实机械臂触碰：target=%s joints=%s", target, joints)
            return True

        LOGGER.info("[Mock Arm] 移动到关节角：%s", joints)
        LOGGER.info("[Mock Arm] 沿目标方向前进 %.3fm 完成轻触，然后退回。", touch_offset)
        return True

    @staticmethod
    def _ik_joints_to_servo_angles(joints: List[float]) -> List[float]:
        """将简化 IK 输出转换成 0-180 度舵机角。

        实体联调时，如果机械臂方向相反或零位不同，优先在这里调整映射。
        """

        defaults = [90.0, 90.0, 90.0, 90.0, 90.0, 20.0]
        angles = defaults[:]
        for idx, joint in enumerate(joints[:6]):
            if abs(joint) <= math.pi * 2:
                angles[idx] = 90.0 + math.degrees(joint)
            else:
                angles[idx] = joint
        angles[5] = 20.0
        return [max(0.0, min(180.0, angle)) for angle in angles]

    def release(self) -> None:
        """释放硬件资源。"""

        if self.remote_control_enabled and self.remote_client is not None:
            try:
                self.remote_client.stop()
            except Exception as exc:
                LOGGER.warning("远程停止失败：%s", exc)
            return

        if self.serial_base is not None:
            self.serial_base.stop()
        if self.serial_bus is not None:
            self.serial_bus.close()

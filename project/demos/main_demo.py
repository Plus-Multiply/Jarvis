"""
JARVIS 主演示入口

运行方式：
    python demos/main_demo.py

默认 config.system.hardware_mode=false：
- 语音输入：终端 input()
- 语音输出：终端 print()
- 视觉输入：PC 摄像头或 Mock 图像
- 控制输出：Logger 打印底盘/机械臂动作
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def load_dotenv_if_available() -> None:
    """加载项目根目录 .env，方便 VS Code/命令行统一读取 API Key。"""

    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path)
    except ImportError:
        # 没装 python-dotenv 时使用一个轻量兜底解析器。
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            import os

            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv_if_available()

from audio_agent.audio_agent import AudioAgent  # noqa: E402
from control_agent.control_agent import ControlAgent  # noqa: E402
from orchestrator.orchestrator import Orchestrator  # noqa: E402
from vision_agent.vision_agent import VisionAgent  # noqa: E402


def load_config() -> Dict[str, Any]:
    """读取 YAML 配置文件。"""

    config_path = PROJECT_ROOT / "configs" / "config.yaml"
    with config_path.open("r", encoding="utf-8") as f:
        if yaml is not None:
            return yaml.safe_load(f)
        return _load_simple_yaml(f.read())


def _load_simple_yaml(text: str) -> Dict[str, Any]:
    """无 PyYAML 环境下的轻量 YAML 解析器。

    只覆盖本项目 config.yaml 用到的子集：缩进嵌套、标量、字符串、布尔值、
    数字和一维列表。正式项目建议安装 PyYAML。
    """

    root: Dict[str, Any] = {}
    stack = [(-1, root)]

    for raw_line in text.splitlines():
        line_without_comment = raw_line.split("#", 1)[0].rstrip()
        if not line_without_comment.strip():
            continue

        indent = len(line_without_comment) - len(line_without_comment.lstrip(" "))
        key, sep, value = line_without_comment.strip().partition(":")
        if not sep:
            continue

        while stack and indent <= stack[-1][0]:
            stack.pop()

        parent = stack[-1][1]
        if value.strip() == "":
            node: Dict[str, Any] = {}
            parent[key] = node
            stack.append((indent, node))
        else:
            parent[key] = _parse_scalar(value.strip())

    return root


def _parse_scalar(value: str) -> Any:
    """解析轻量 YAML 标量。"""

    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False
    if value in {"null", "None", "~"}:
        return None
    if value.startswith('"') and value.endswith('"'):
        return value[1:-1]
    if value.startswith("'") and value.endswith("'"):
        return value[1:-1]
    if value.startswith("[") and value.endswith("]"):
        items = [item.strip() for item in value[1:-1].split(",") if item.strip()]
        return [_parse_scalar(item) for item in items]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def setup_logging(config: Dict[str, Any]) -> None:
    """初始化日志格式。"""

    level_name = config["system"].get("log_level", "INFO")
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def main() -> None:
    """启动 JARVIS 多智能体系统。"""

    config = load_config()
    setup_logging(config)

    audio = AudioAgent(config)
    vision = VisionAgent(config)
    control = ControlAgent(config)
    orchestrator = Orchestrator(config=config, audio=audio, vision=vision, control=control)

    hardware_mode = config["system"].get("hardware_mode", False)
    print("\n========== JARVIS Multi-Agent Robot Demo ==========")
    print(f"当前模式：{'真实硬件 ROS/SDK 模式' if hardware_mode else '纯软件 Mock 模式'}")
    print("可直接输入自然语言，例如：")
    print("  - 你现在看到了什么？")
    print("  - 看着我并跟随我")
    print("  - 往前走一点 / 往右转一点")
    print("  - 帮我碰一下开关")
    print("  - 夹起那个方块")
    print("  - 把瓶子拿过来")
    print("输入 exit / quit 可退出。")
    print("===================================================\n")

    try:
        while True:
            user_text = audio.listen()
            if user_text.lower() in {"exit", "quit"}:
                audio.speak("已退出 JARVIS 演示。")
                break
            orchestrator.run_once(user_text)
    except KeyboardInterrupt:
        audio.speak("收到中断，JARVIS 已停止。")
    finally:
        control.stop_base()
        control.release()
        vision.release()


if __name__ == "__main__":
    main()

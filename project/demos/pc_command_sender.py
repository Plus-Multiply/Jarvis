"""
JARVIS PC 指令发送器。

用途：
电脑端输入自然语言文字，通过 HTTP 发给树莓派上的 JARVIS 指令服务。
这是后续“电脑麦克风 ASR -> 树莓派执行”的通信底座。

电脑端运行：
    python demos/pc_command_sender.py --url http://172.30.65.115:8777/command
"""

from __future__ import annotations

import argparse
import json
from urllib import error, request


def post_command(url: str, text: str, timeout_sec: float) -> dict:
    payload = json.dumps({"text": text}, ensure_ascii=False).encode("utf-8")
    req = request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="JARVIS PC command sender")
    parser.add_argument(
        "--url",
        default="http://172.30.65.115:8777/command",
        help="树莓派指令服务地址，默认 http://172.30.65.115:8777/command",
    )
    parser.add_argument("--timeout", type=float, default=300.0, help="等待树莓派执行完成的超时时间。")
    args = parser.parse_args()

    print("========== JARVIS PC Command Sender ==========")
    print(f"目标服务：{args.url}")
    print("直接输入任务指令。exit / quit 退出。")
    print("==============================================")

    while True:
        text = input("\n[PC 输入] 请说/输入指令：").strip()
        if not text:
            continue
        if text.lower() in {"exit", "quit"}:
            break

        try:
            result = post_command(args.url, text, args.timeout)
            print("[发送结果]", result)
        except error.URLError as exc:
            print(f"[发送失败] 无法连接树莓派服务：{exc}")
        except TimeoutError:
            print("[发送失败] 等待树莓派执行超时。")
        except Exception as exc:
            print(f"[发送失败] {exc}")


if __name__ == "__main__":
    main()

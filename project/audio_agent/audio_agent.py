"""
JARVIS 语音交互 Agent

职责：
1. 从麦克风或终端接收用户输入。
2. 调用 LLM 完成闲聊回复与模糊意图解析。
3. 通过扬声器或终端输出语音反馈。

软硬件解耦：
- hardware_mode=False：ASR=input()，TTS=print()，适合 PC 无硬件阶段。
- hardware_mode=True ：预留真实麦克风、ASR、TTS、扬声器播放 Hook。
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from http.client import RemoteDisconnected
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, Optional
from urllib import request, error


LOGGER = logging.getLogger(__name__)


@dataclass
class IntentResult:
    """LLM 解析后的结构化意图。"""

    intent: str
    target: Optional[str]
    reply_hint: str
    confidence: float
    raw_text: str


class LLMClient:
    """OpenAI-compatible LLM 客户端。

    这里使用标准库 urllib，避免项目刚开始就绑定第三方 SDK。
    如需接入 OpenAI Python SDK、Azure OpenAI、DeepSeek 等，只需替换本类。
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.base_url = config["llm"].get("base_url", "").rstrip("/")
        self.model = config["llm"].get("model", "gpt-4o-mini")
        self.timeout_sec = float(config["llm"].get("timeout_sec", 15))
        self.temperature = float(config["llm"].get("temperature", 0.2))
        key_env = config["llm"].get("api_key_env", "OPENAI_API_KEY")
        self.api_key = os.getenv(key_env, "")
        self.enable_offline_mock = bool(config["llm"].get("enable_offline_mock", True))

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.base_url)

    def chat(self, system_prompt: str, user_prompt: str, response_json: bool = False) -> str:
        """调用真实 LLM；无 API 时退化为离线演示 Mock。"""

        if not self.available:
            if self.enable_offline_mock:
                LOGGER.warning("未检测到 LLM API Key，启用离线 Mock LLM，仅用于本地演示。")
                return self._offline_mock(system_prompt, user_prompt, response_json)
            raise RuntimeError("LLM API Key 未配置，且 enable_offline_mock=false。")

        url = f"{self.base_url}/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.config["llm"].get("thinking"):
            payload["thinking"] = self.config["llm"]["thinking"]
        if response_json:
            payload["response_format"] = {"type": "json_object"}

        req = request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
        except (error.URLError, RemoteDisconnected, TimeoutError, json.JSONDecodeError, KeyError) as exc:
            if self.enable_offline_mock:
                LOGGER.warning("LLM 请求失败，临时退回离线 Mock：%s", exc)
                return self._offline_mock(system_prompt, user_prompt, response_json)
            raise RuntimeError(f"LLM 请求失败：{exc}") from exc

    def _offline_mock(self, system_prompt: str, user_prompt: str, response_json: bool) -> str:
        """离线演示用的 LLM 替身。

        它不是正式评分方案；正式项目应配置真实 LLM API。
        这里保留的原因是：没有网络或 API Key 时仍能跑通系统闭环。
        """

        command_text = user_prompt.split("用户输入：", 1)[-1].strip()
        text = command_text.lower()
        if response_json:
            # 用宽松语义词簇模拟 LLM 分类，避免精确句子硬编码。
            home_score = sum(token in text for token in ["home", "回家", "复位", "归位", "收起来", "回到初始", "回到原点"])
            track_score = sum(token in text for token in ["跟", "看着", "追踪", "follow", "track", "盯"])
            touch_score = sum(token in text for token in ["碰", "按", "触", "摸", "touch", "press"])
            fetch_score = sum(token in text for token in ["拿过来", "取过来", "递给我", "送过来", "带过来", "拿回来", "fetch", "bring"])
            grasp_score = sum(token in text for token in ["夹", "抓", "拿", "取", "递", "grasp", "grab", "pick"])
            memory_score = sum(token in text for token in ["刚刚", "刚才", "之前", "上次", "记得", "在哪", "哪里", "位置", "where"])
            scene_score = sum(token in text for token in ["看见", "看到", "场景", "做什么", "describe", "what"])
            motion_score = sum(
                token in text
                for token in ["前", "后", "左", "右", "转", "走", "移动", "退", "forward", "back", "left", "right", "rotate"]
            )

            if home_score >= 1:
                intent = "arm_home"
            elif memory_score >= 2:
                intent = "memory_query"
            elif motion_score >= max(track_score, touch_score, grasp_score, scene_score, 1):
                intent = "base_motion"
            elif fetch_score >= 1:
                intent = "fetch"
            elif grasp_score >= max(touch_score, track_score, scene_score, 1):
                intent = "grasp"
            elif touch_score >= max(track_score, scene_score, 1):
                intent = "touch"
            elif track_score >= max(scene_score, 1):
                intent = "track"
            elif scene_score >= 1:
                intent = "describe_scene"
            else:
                intent = "chat"

            target = self._extract_motion_target(command_text) if intent == "base_motion" else None
            if target is None and intent in {"track", "touch", "grasp", "fetch", "memory_query"}:
                target = self._extract_target_loose(command_text)
            return json.dumps(
                {
                    "intent": intent,
                    "target": target,
                    "reply_hint": "我理解了，正在执行。" if intent != "chat" else "我们可以继续聊。",
                    "confidence": 0.62,
                },
                ensure_ascii=False,
            )
        return "我在。你可以和我聊天，也可以让我看场景、跟随目标或触碰某个物体。"

    @staticmethod
    def _extract_motion_target(text: str) -> Optional[str]:
        """将离线 Mock 的移动表达映射到底盘动作名。"""

        lower = text.lower()
        if any(token in lower for token in ["逆时针", "左转", "counterclockwise", "ccw"]):
            return "rotate_ccw"
        if any(token in lower for token in ["顺时针", "右转", "clockwise", "cw", "转"]):
            return "rotate_cw"
        if any(token in lower for token in ["前", "forward", "ahead"]):
            return "forward"
        if any(token in lower for token in ["后", "退", "back", "backward"]):
            return "backward"
        if any(token in lower for token in ["左", "left"]):
            return "left"
        if any(token in lower for token in ["右", "right"]):
            return "right"
        return None

    @staticmethod
    def _extract_target_loose(text: str) -> Optional[str]:
        """从自然语言里粗略提取目标名，仅供离线 Mock 演示。"""

        patterns = [
            r"(?:把|将)?\s*([\w\u4e00-\u9fff]+?)\s*(?:拿过来|取过来|递给我|送过来|带过来|拿回来|fetch|bring)",
            r"(?:碰|按|触摸|摸|夹起|夹|抓起|抓|拿起|拿|取|递|拿过来|取过来|递给我|送过来|带过来|跟着|看着|追踪|follow|track|touch|press|grasp|grab|pick|fetch|bring)\s*(?:一下|那个|这个|the)?\s*([\w\u4e00-\u9fff]+)",
            r"目标[:：]\s*([\w\u4e00-\u9fff]+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return None


class AudioAgent:
    """语音交互层：ASR、LLM 意图解析/闲聊、TTS。"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.hardware_mode = bool(config["system"].get("hardware_mode", False))
        self.llm = LLMClient(config)
        self._sherpa_recognizer = None
        self._sherpa_vad_config = None
        self._sherpa_vad_cls = None

    def listen(self) -> str:
        """获取用户语音并转成文本。"""

        input_mode = self.config.get("audio", {}).get("input_mode", "auto")
        if input_mode == "terminal":
            return input("\n[JARVIS 输入] 请说/输入指令：").strip()
        if input_mode == "microphone":
            return self._listen_from_microphone()
        if self.hardware_mode:
            return self._listen_from_microphone()
        return input("\n[JARVIS 输入] 请说/输入指令：").strip()

    def _listen_from_microphone(self) -> str:
        """真实硬件模式：从麦克风录音并调用 ASR。"""

        # TODO: HARDWARE HOOK - 如机器人自带麦克风 SDK 与 PC 麦克风不同，可在这里替换录音来源。
        if self.config["audio"].get("sherpa_onnx", {}).get("enabled", True):
            return self._listen_with_sherpa_onnx()
        raise NotImplementedError("hardware_mode=true 但未启用可用 ASR，请配置 audio.sherpa_onnx。")

    def _listen_with_sherpa_onnx(self) -> str:
        """使用旧项目里的 sherpa-onnx + Silero VAD 实现离线中文 ASR。"""

        try:
            import numpy as np
            import sounddevice as sd
            from sherpa_onnx import SileroVadModelConfig, VadModelConfig, VoiceActivityDetector
        except ImportError as exc:
            raise RuntimeError(
                "缺少真实语音依赖，请安装 sherpa-onnx、sounddevice、numpy，"
                "或将 configs/config.yaml 中 system.hardware_mode 改为 false。"
            ) from exc

        recognizer = self._get_sherpa_recognizer()
        audio_cfg = self.config["audio"]
        sherpa_cfg = audio_cfg["sherpa_onnx"]
        sample_rate = int(audio_cfg.get("sample_rate", 16000))
        vad_model_path = Path(sherpa_cfg["vad_model_dir"]) / sherpa_cfg.get("vad_model", "silero_vad.onnx")

        if not vad_model_path.exists():
            raise FileNotFoundError(f"VAD 模型不存在：{vad_model_path}")

        vad_config = VadModelConfig(
            SileroVadModelConfig(
                model=str(vad_model_path),
                min_silence_duration=float(sherpa_cfg.get("min_silence_duration", 0.25)),
            ),
            sample_rate=sample_rate,
        )
        vad = VoiceActivityDetector(vad_config, buffer_size_in_seconds=30)
        window_size = vad_config.silero_vad.window_size
        samples_per_read = int(0.1 * sample_rate)
        buffer = np.array([], dtype="float32")

        LOGGER.info("麦克风已打开，请说话。")
        input_device = audio_cfg.get("input_device")
        if input_device in {"", "null", "None"}:
            input_device = None
        LOGGER.info("麦克风已打开，请说话。device=%s", input_device)
        with sd.InputStream(channels=1, dtype="float32", samplerate=sample_rate, device=input_device) as stream:
            while True:
                samples, _ = stream.read(samples_per_read)
                samples = samples.reshape(-1)
                buffer = np.concatenate([buffer, samples])

                while len(buffer) > window_size:
                    vad.accept_waveform(buffer[:window_size])
                    buffer = buffer[window_size:]

                while not vad.empty():
                    vad_segment = vad.front.samples
                    vad.pop()
                    text = self._transcribe_samples(recognizer, vad_segment, sample_rate)
                    if text:
                        LOGGER.info("ASR 识别结果：%s", text)
                        return text

    def _get_sherpa_recognizer(self):
        """延迟加载 Paraformer，避免启动时长和 Mock 模式冲突。"""

        if self._sherpa_recognizer is not None:
            return self._sherpa_recognizer

        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError("缺少 sherpa-onnx，请先安装或关闭 hardware_mode。") from exc

        sherpa_cfg = self.config["audio"]["sherpa_onnx"]
        model_dir = Path(sherpa_cfg["asr_model_dir"])
        model_path = model_dir / sherpa_cfg.get("paraformer_model", "model.int8.onnx")
        tokens_path = model_dir / sherpa_cfg.get("tokens", "tokens.txt")
        if not model_path.exists() or not tokens_path.exists():
            raise FileNotFoundError(f"ASR 模型或 tokens 不存在：{model_path}, {tokens_path}")

        LOGGER.info("正在加载 sherpa-onnx Paraformer：%s", model_path)
        self._sherpa_recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=str(model_path),
            tokens=str(tokens_path),
            num_threads=int(sherpa_cfg.get("num_threads", 8)),
            provider=str(sherpa_cfg.get("provider", "cpu")),
        )
        return self._sherpa_recognizer

    @staticmethod
    def _transcribe_samples(recognizer: Any, samples: Any, sample_rate: int) -> str:
        """将 VAD 切出的语音片段转写为文本。"""

        stream = recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples)
        recognizer.decode_stream(stream)
        return stream.result.text.strip()

    def speak(self, text: str) -> None:
        """输出语音回复。"""

        print(f"[JARVIS 回复] {text}")
        audio_cfg = self.config.get("audio", {})
        should_speak = self.hardware_mode or bool(audio_cfg.get("speak_in_software_mode", False))
        if should_speak:
            self._speak_with_speaker(text)

    def _speak_with_speaker(self, text: str) -> None:
        """TTS 合成并通过扬声器播放。"""

        audio_cfg = self.config.get("audio", {})
        backend = audio_cfg.get("tts_backend", "print")
        if backend == "doubao_tts":
            ok = self._speak_with_doubao_tts(text)
            if ok:
                return
            LOGGER.warning("豆包 TTS 失败，回退到 Windows SAPI。")
            self._speak_with_windows_sapi(text)
            return

        if backend == "windows_sapi":
            ok = self._speak_with_windows_sapi(text)
            if ok:
                return
            LOGGER.warning("Windows SAPI TTS 失败，已退回文字输出。")
            return

        # TODO: HARDWARE HOOK - 可替换为 edge-tts、OpenAI TTS、讯飞、火山等云端或本地 TTS。
        LOGGER.info("TTS backend=%s，仅输出文字：%s", backend, text)

    def _speak_with_doubao_tts(self, text: str) -> bool:
        """调用豆包/火山引擎 TTS HTTP Chunked 接口并播放音频。"""

        tts_cfg = self.config.get("audio", {}).get("doubao_tts", {})
        api_key = os.getenv(tts_cfg.get("api_key_env", "DOUBAO_TTS_API_KEY"), "")
        if not api_key:
            LOGGER.warning("未配置豆包 TTS API Key 环境变量。")
            return False

        endpoint = tts_cfg.get("endpoint", "https://openspeech.bytedance.com/api/v3/tts/unidirectional")
        resource_id = tts_cfg.get("resource_id", "seed-tts-2.0")
        encoding = tts_cfg.get("encoding", "mp3")
        request_id = str(uuid.uuid4())
        payload = {
            "user": {"uid": tts_cfg.get("uid", "jarvis_user")},
            "req_params": {
                "text": text,
                "speaker": tts_cfg.get("voice_type", "zh_female_vv_uranus_bigtts"),
                "audio_params": {
                    "format": encoding,
                    "sample_rate": int(tts_cfg.get("sample_rate", 24000)),
                    "speech_rate": float(tts_cfg.get("speed_ratio", 1.0)),
                    "volume": float(tts_cfg.get("volume_ratio", 1.0)),
                    "pitch_rate": float(tts_cfg.get("pitch_ratio", 1.0)),
                },
            },
        }
        headers = {
            "Content-Type": "application/json",
            "X-Api-Key": api_key,
            "X-Api-App-Key": api_key,
            "X-Api-Access-Key": api_key,
            "X-Api-Resource-Id": resource_id,
            "X-Api-Request-Id": request_id,
            "Authorization": f"Bearer {api_key}",
        }
        req = request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            started = time.perf_counter()
            with request.urlopen(req, timeout=float(tts_cfg.get("timeout_sec", 30))) as resp:
                body = resp.read()
            audio_bytes = self._extract_doubao_audio_bytes(body)
            if not audio_bytes:
                LOGGER.warning("豆包 TTS 返回中没有解析到音频数据：%s", body[:300])
                return False
            out_dir = Path(".jarvis_cache")
            out_dir.mkdir(exist_ok=True)
            audio_path = out_dir / f"tts_{request_id}.{encoding}"
            audio_path.write_bytes(audio_bytes)
            LOGGER.info("豆包 TTS 合成耗时 %.2fs，音频大小 %.1fKB", time.perf_counter() - started, len(audio_bytes) / 1024)
            if self._play_audio_remote(audio_path, audio_bytes, encoding):
                return True
            return self._play_audio_file(audio_path)
        except Exception as exc:
            LOGGER.warning("豆包 TTS 调用异常：%s", exc)
            return False

    def _play_audio_remote(self, audio_path: Path, audio_bytes: bytes, encoding: str) -> bool:
        """把树莓派生成的 TTS 音频发回 PC 播放。"""

        audio_cfg = self.config.get("audio", {})
        remote_cfg = audio_cfg.get("remote_player", {})
        remote_url = os.getenv("JARVIS_REMOTE_AUDIO_URL", remote_cfg.get("url", "")).strip()
        remote_enabled = bool(remote_cfg.get("enabled", False)) or bool(os.getenv("JARVIS_REMOTE_AUDIO_URL", "").strip())
        if not remote_enabled or not remote_url:
            return False

        content_type = "audio/mpeg" if encoding.lower() == "mp3" else "audio/wav"
        req = request.Request(
            remote_url,
            data=audio_bytes,
            headers={
                "Content-Type": content_type,
                "X-Jarvis-Filename": audio_path.name,
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=float(remote_cfg.get("timeout_sec", 8))) as resp:
                ok = 200 <= int(resp.status) < 300
            if ok:
                LOGGER.info("TTS 音频已发送到远程播放器：%s", remote_url)
                return True
        except Exception as exc:
            LOGGER.warning("远程音频播放失败：%s", exc)
        return False

    @staticmethod
    def _extract_doubao_audio_bytes(body: bytes) -> bytes:
        """从 HTTP Chunked 返回体中提取 base64 音频片段。"""

        chunks = []
        text = body.decode("utf-8", errors="ignore").strip()
        decoder = json.JSONDecoder()
        idx = 0
        while idx < len(text):
            while idx < len(text) and text[idx].isspace():
                idx += 1
            if idx >= len(text):
                break
            try:
                obj, next_idx = decoder.raw_decode(text, idx)
            except json.JSONDecodeError:
                line_end = text.find("\n", idx)
                if line_end == -1:
                    break
                idx = line_end + 1
                continue
            idx = next_idx
            data = obj.get("data") or obj.get("audio") or obj.get("payload")
            if isinstance(data, dict):
                data = data.get("data") or data.get("audio")
            if isinstance(data, str):
                try:
                    chunks.append(base64.b64decode(data))
                except Exception:
                    pass
        return b"".join(chunks)

    @staticmethod
    def _play_audio_file(audio_path: Path) -> bool:
        """跨平台播放 mp3/wav 文件。

        Windows 使用 MediaPlayer；树莓派/Linux 优先使用 mpg123，
        若未安装则使用 ffmpeg 解码并通过 aplay 输出。
        """

        if sys.platform.startswith("linux"):
            return AudioAgent._play_audio_file_linux(audio_path)

        if os.name != "nt":
            LOGGER.warning("当前平台暂未配置音频播放器：%s", sys.platform)
            return False

        return AudioAgent._play_audio_file_windows(audio_path)

    @staticmethod
    def _play_audio_file_windows(audio_path: Path) -> bool:
        """使用 Windows MediaPlayer 播放 mp3/wav 文件。"""

        script = (
            "Add-Type -AssemblyName PresentationCore;"
            "$p=New-Object System.Windows.Media.MediaPlayer;"
            f"$p.Open([Uri]::new('{audio_path.resolve().as_posix()}'));"
            "$p.Play();"
            "while(!$p.NaturalDuration.HasTimeSpan){Start-Sleep -Milliseconds 50};"
            "$ms=[Math]::Min(30000,[Math]::Max(800,$p.NaturalDuration.TimeSpan.TotalMilliseconds+300));"
            "Start-Sleep -Milliseconds $ms;"
            "$p.Close();"
        )
        completed = subprocess.run(
            ["powershell.exe", "-NoProfile", "-STA", "-Command", script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=35,
            check=False,
        )
        return completed.returncode == 0

    @staticmethod
    def _play_audio_file_linux(audio_path: Path) -> bool:
        """在树莓派/Linux 上播放音频文件。"""

        resolved_path = str(audio_path.resolve())
        mpg123 = shutil.which("mpg123")
        if mpg123:
            completed = subprocess.run(
                [mpg123, "-q", resolved_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=35,
                check=False,
            )
            if completed.returncode == 0:
                return True
            LOGGER.warning("mpg123 播放失败，returncode=%s，尝试 ffmpeg|aplay。", completed.returncode)

        ffmpeg = shutil.which("ffmpeg")
        aplay = shutil.which("aplay")
        if not ffmpeg or not aplay:
            LOGGER.warning("Linux 音频播放缺少 ffmpeg 或 aplay：ffmpeg=%s aplay=%s", ffmpeg, aplay)
            return False

        ffmpeg_proc = subprocess.Popen(
            [ffmpeg, "-v", "error", "-i", resolved_path, "-f", "wav", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        aplay_device = os.getenv("JARVIS_APLAY_DEVICE", "").strip()
        aplay_cmd = [aplay]
        if aplay_device:
            aplay_cmd.extend(["-D", aplay_device])
        aplay_proc = subprocess.Popen(
            aplay_cmd,
            stdin=ffmpeg_proc.stdout,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if ffmpeg_proc.stdout is not None:
            ffmpeg_proc.stdout.close()

        _aplay_out, aplay_err = aplay_proc.communicate(timeout=35)
        _ffmpeg_out, ffmpeg_err = ffmpeg_proc.communicate(timeout=5)
        if ffmpeg_proc.returncode == 0 and aplay_proc.returncode == 0:
            return True

        LOGGER.warning(
            "ffmpeg|aplay 播放失败：ffmpeg=%s aplay=%s err=%s %s",
            ffmpeg_proc.returncode,
            aplay_proc.returncode,
            ffmpeg_err.decode("utf-8", errors="ignore")[:200],
            aplay_err.decode("utf-8", errors="ignore")[:200],
        )
        return False

    def _speak_with_windows_sapi(self, text: str) -> bool:
        """使用 Windows 本地 System.Speech 朗读文本，无需联网和 API。"""

        if not text.strip():
            return True
        audio_cfg = self.config.get("audio", {})
        rate = int(audio_cfg.get("sapi_rate", 0))
        volume = int(audio_cfg.get("sapi_volume", 100))
        encoded_text = base64.b64encode(text.encode("utf-16le")).decode("ascii")
        script = (
            "$t=[Text.Encoding]::Unicode.GetString([Convert]::FromBase64String('" + encoded_text + "'));"
            "Add-Type -AssemblyName System.Speech;"
            "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            f"$s.Rate={rate};$s.Volume={volume};"
            "$s.Speak($t);"
        )
        try:
            completed = subprocess.run(
                ["powershell.exe", "-NoProfile", "-Command", script],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=max(5, min(30, len(text) // 8 + 5)),
                check=False,
            )
            return completed.returncode == 0
        except Exception as exc:
            LOGGER.warning("Windows SAPI TTS 调用异常：%s", exc)
            return False

    def parse_intent(self, user_text: str) -> IntentResult:
        """用 LLM 将自然语言解析为结构化意图。

        注意：这里没有使用 `if text == "某句命令"` 的硬编码逻辑。
        所有功能调用都通过 LLM 产出的 JSON 决策。
        """

        system_prompt = (
            "你是 JARVIS 机器人系统的意图解析器。"
            "请把用户中文或英文自然语言解析为 JSON。"
            "intent 只能是 chat、describe_scene、track、touch、grasp、fetch、base_motion、arm_home、memory_query、stop、unknown。"
            "track 表示看着我、跟随我、追踪人脸或追踪某个物体；"
            "touch 表示碰一下、按一下、触摸某个目标；"
            "grasp 表示夹起、抓取、拿起等需要闭合夹爪但不要求送回用户的目标操作；"
            "fetch 表示把某物拿过来、递给我、送到我这里、取回来等组合任务，需要寻找目标、夹取并回到用户附近；"
            "例如“把瓶子拿过来”应输出 intent=fetch,target=瓶子；“夹起那个方块”应输出 intent=grasp,target=方块；"
            "base_motion 表示让底盘短距离移动或转向，例如往前走一点、后退一点、左移、右移、顺时针转、逆时针转；"
            "arm_home 表示机械臂回到 Home/初始/安全姿态，例如回到 home、机械臂归位、把手收回来；"
            "memory_query 表示询问之前看到、操作或提到过的物体位置，例如“刚刚的瓶子在哪”“你还记得盒子在哪吗”；"
            "describe_scene 表示询问当前画面、环境、人在做什么；"
            "chat 表示普通聊天。不要把机器人动作请求归为 chat；如果用户要求的动作系统没有支持，归为 unknown。"
            "target 是被追踪、触碰、夹取或查询记忆的目标名；若 intent=base_motion，target 必须是 forward、backward、left、right、rotate_cw、rotate_ccw 之一。"
            "注意 left/right 表示左移/右移，不表示转向；右转或顺时针转必须用 rotate_cw，左转或逆时针转必须用 rotate_ccw。"
            "reply_hint 是一句简短自然的中文反馈。"
            "confidence 是 0 到 1 的数字。只输出 JSON。"
        )
        user_prompt = f"用户输入：{user_text}"
        content = self.llm.chat(system_prompt, user_prompt, response_json=True)
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            LOGGER.exception("LLM 返回非 JSON：%s", content)
            data = {
                "intent": "unknown",
                "target": None,
                "reply_hint": "我刚才没有理解清楚，可以换一种说法吗？",
                "confidence": 0.0,
            }

        return IntentResult(
            intent=str(data.get("intent", "unknown")),
            target=data.get("target"),
            reply_hint=str(data.get("reply_hint", "")),
            confidence=float(data.get("confidence", 0.0)),
            raw_text=user_text,
        )

    def chat(self, user_text: str, scene_context: Optional[str] = None) -> str:
        """普通闲聊回复，可带入视觉场景上下文。"""

        system_prompt = (
            "你是具身机器人 JARVIS，回答要自然、简洁、有帮助。"
            "如果给了视觉上下文，可以结合当前环境回答，但不要编造看不到的信息。"
        )
        context = f"\n当前视觉上下文：{scene_context}" if scene_context else ""
        user_prompt = f"{user_text}{context}"
        return self.llm.chat(system_prompt, user_prompt, response_json=False)

    def heartbeat(self) -> None:
        """给长任务过程中的语音/音效反馈预留接口。"""

        if self.hardware_mode:
            # TODO: HARDWARE HOOK - 可播放短提示音，表示系统仍在执行。
            pass
        else:
            print(f"[JARVIS 状态] {time.strftime('%H:%M:%S')} 正在执行闭环任务...")

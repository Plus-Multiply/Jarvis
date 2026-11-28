"""
JARVIS 离线语音文件 ASR 测试脚本

用法：
    python demos/test_asr_file.py path/to/audio.wav

说明：
- 使用 config.yaml 中 audio.sherpa_onnx 的 Paraformer 模型配置。
- 支持 soundfile 可读取的 wav/flac/ogg 等格式；如果安装了 librosa，也可读取更多格式。
- 这个脚本只测试“语音转文字”，不启动视觉、控制和完整 Orchestrator。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Tuple

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from audio_agent.audio_agent import AudioAgent  # noqa: E402
from demos.main_demo import load_config  # noqa: E402


def load_audio(audio_path: Path, sample_rate: int) -> Tuple[Any, int]:
    """读取音频并重采样到 ASR 需要的采样率。"""

    try:
        import librosa

        audio, sr = librosa.load(str(audio_path), sr=sample_rate, mono=True)
        return audio, sr
    except ImportError:
        pass

    try:
        import soundfile as sf
        import numpy as np

        audio, sr = sf.read(str(audio_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != sample_rate:
            raise RuntimeError(
                f"音频采样率是 {sr}Hz，但 ASR 需要 {sample_rate}Hz。"
                "请安装 librosa 以自动重采样：python -m pip install librosa"
            )
        return np.asarray(audio, dtype="float32"), sr
    except ImportError as exc:
        raise RuntimeError(
            "缺少音频读取依赖。请安装 librosa 或 soundfile：python -m pip install librosa soundfile"
        ) from exc


def main() -> None:
    if len(sys.argv) < 2:
        print("用法：python demos/test_asr_file.py path/to/audio.wav")
        raise SystemExit(1)

    audio_path = Path(sys.argv[1]).expanduser().resolve()
    if not audio_path.exists():
        raise FileNotFoundError(f"音频文件不存在：{audio_path}")

    config: Dict[str, Any] = load_config()
    sample_rate = int(config["audio"].get("sample_rate", 16000))
    agent = AudioAgent(config)
    recognizer = agent._get_sherpa_recognizer()
    audio, sr = load_audio(audio_path, sample_rate)
    text = agent._transcribe_samples(recognizer, audio, sr)

    print("========== JARVIS ASR File Test ==========")
    print(f"音频文件: {audio_path}")
    print(f"采样率: {sr}")
    print(f"识别结果: {text}")
    print("==========================================")


if __name__ == "__main__":
    main()
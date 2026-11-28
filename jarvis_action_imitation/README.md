# JARVIS 动作模仿任务包

这个文件夹对应“视觉感知、理解与多关节控制”任务。

运行流程：

```bash
conda activate lerobot
cd ~/jarvis_action_imitation
python pipeline.py --dry-run
python pipeline.py --yes
```

核心逻辑：

1. 前视摄像头拍照；
2. 调用 VLM API 判断人的手臂动作；
3. VLM 只能从 `config.yaml` 的安全动作预设中选择；
4. 串口发送舵机位置，让机械臂模仿动作。

如果某个动作不好看，优先修改 `config.yaml` 的 `arm.presets`，不要让 VLM 自由生成舵机位置。

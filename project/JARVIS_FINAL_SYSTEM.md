# JARVIS Final System

JARVIS 的最终交付不是单个取物 demo，而是一个 multi-agent 机器人系统。

主入口：

- 推荐硬件入口：`demos/pc_brain_main.py` + `demos/robot_exec_server.py`
- 树莓派硬件服务：`demos/robot_command_server.py`
- 本地/软件模式演示：`demos/main_demo.py`
- PC 文字发送器：`demos/pc_command_sender.py`
- PC 语音发送器：`demos/pc_voice_sender.py`
- PC 音频播放接收器：`demos/pc_audio_receiver.py`

调试工具：

- `demos/demo_autonomous_fetch.py`：物体操作执行器，被 Orchestrator 调用，也可单独运行调试。
- `demos/test_hardware_*.py`：硬件单元测试。
- `~/jarvis_target_positioning`：相机标定、手眼标定、校准触碰/夹取底层工具。

## 系统能力对照课程要求

### 1. 语音交互

链路：

```text
PC 麦克风/音频文件/终端输入
-> AudioAgent ASR 或文本输入
-> LLM 意图解析/聊天
-> 豆包 TTS
-> PC 远程播放或本地播放
```

示例：

```text
你好
你是谁
你现在能做什么
```

### 2. 视觉场景识别

链路：

```text
自然语言问题
-> Orchestrator: describe_scene
-> VisionAgent front camera
-> VLM 场景问答
-> AudioAgent 语音回复
```

示例：

```text
你现在看到了什么
我正在电脑上做什么
画面里有什么可以触碰
```

### 3. 视觉追踪/跟随

链路：

```text
自然语言命令
-> Orchestrator: track
-> VisionAgent 检测 person/目标 bbox
-> ControlAgent PID/视觉伺服控制底盘
-> 多帧循环
```

示例：

```text
跟着我
看着我
追踪这个人
```

### 4. 语音控制底盘动作

链路：

```text
自然语言命令
-> LLM 输出 base_motion
-> ControlAgent drive_base_motion
```

示例：

```text
往前走一点
后退一点
往右转一点
往左移一点
```

### 5. 通用触碰/夹取

触碰、夹取、取物现在统一走 Orchestrator 的系统级物体操作入口。

链路：

```text
自然语言命令
-> LLM 输出 touch/grasp/fetch
-> Orchestrator 释放主进程硬件资源
-> demo_autonomous_fetch 执行器
-> 前视相机扫视目标
-> 底盘视觉伺服靠近
-> 腕部相机多视角定位
-> jarvis_target_positioning 校准触碰/夹取
-> 可选重新找人并靠近
-> 语音反馈
```

示例：

```text
碰一下开关
碰一下瓶子
夹起那个方块
把瓶子拿过来
把方块递给我
```

## 硬件模式启动

### 推荐：PC 主脑 + 树莓派执行器

树莓派只负责硬件执行：

```bash
conda activate lerobot
cd ~/project
python demos/robot_exec_server.py --host 0.0.0.0 --port 8788
```

PC 运行完整 JARVIS 主脑：

```powershell
cd D:\study\A\project
python demos\pc_brain_main.py --robot-url http://172.30.65.115:8788 --input-mode terminal --detector yolo
```

需要电脑麦克风输入时：

```powershell
python demos\pc_brain_main.py --robot-url http://172.30.65.115:8788 --input-mode microphone --detector yolo
```

该模式下：

```text
PC: ASR / LLM / VLM / YOLO / Orchestrator / TTS
Pi: front/wrist snapshot / base motion / arm motion / gripper
```

### 备用：树莓派全量运行

### PC 端：音频播放接收器

```powershell
cd D:\study\A\project
python demos\pc_audio_receiver.py --host 0.0.0.0 --port 8765
```

### 树莓派端：JARVIS 服务

```bash
conda activate lerobot
cd ~/project
export ARK_API_KEY='YOUR_ARK_API_KEY'
export JARVIS_REMOTE_AUDIO_URL=http://172.30.65.138:8765/play
python demos/robot_command_server.py --host 0.0.0.0 --port 8777
```

### PC 端：发送命令

```powershell
cd D:\study\A\project
python demos\pc_command_sender.py --url http://172.30.65.115:8777/command --timeout 300
```

输入：

```text
你现在看到了什么
跟着我
往前走一点
碰一下瓶子
夹起瓶子
把瓶子拿过来
```

## 软件模式启动

把 `configs/config.yaml` 中：

```yaml
system:
  hardware_mode: false
```

然后运行：

```powershell
cd D:\study\A\project
python demos\main_demo.py
```

软件模式会保留同样的 Agent/Orchestrator 调度逻辑，但底盘和机械臂动作会打印 Mock 日志。

## 系统级软件自检

在没有机器人硬件或不想移动机器人时，可以先跑：

```powershell
cd D:\study\A\project
python demos\system_smoke_test.py
```

该脚本强制使用 Mock 硬件、离线意图解析和文字输出，验证以下命令都能从主 Orchestrator 入口完成调度：

```text
你现在看到了什么
往前走一点
跟着我
碰一下瓶子
夹起瓶子
把瓶子拿过来
```

通过标准：

```text
[OK] JARVIS 主系统软件自检通过
```

## 关键设计点

- 不用硬编码句子匹配：功能调用由 LLM JSON intent 解析决定。
- 前视相机负责远距离发现、场景问答、跟随和底盘靠近。
- 腕部相机负责近距离目标定位。
- 触碰/夹取不再由固定动作假装完成，而是调用已标定的底层视觉定位与校准执行器。
- demo 脚本是执行器和调试工具；最终用户入口仍然是 `robot_command_server.py` 或 `main_demo.py`。

## 最终验收建议

按下面顺序演示：

1. `你现在看到了什么`
2. `往前走一点`
3. `跟着我`
4. `碰一下瓶子`
5. `夹起瓶子`
6. `把瓶子拿过来`

如果第 6 步不稳定，也可以把它作为第二阶段扩展演示；第一阶段核心要求中的语音交互、视觉识别、追踪、触碰/夹取闭环都已经由主系统入口覆盖。

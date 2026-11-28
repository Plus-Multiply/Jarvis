# JARVIS: Multi-Agent Embodied AI Robot

**一个基于 Python、LLM/VLM 与 LeKiwi/SO101 的语音交互机器人课程项目。**

本项目将自然语言交互、视觉理解、移动底盘和机械臂控制串联起来，采用 PC 运行模型、树莓派执行硬件指令的分布式架构，探索从“听懂指令”到“观察环境并执行动作”的机器人工作流。

> 展示范围：语音对话、场景问答、底盘运动/跟随，以及固定工位机械臂动作演示。任意位置的自主抓取仍属于实验功能。以下说明区分源码实现与实体演示，不把软件返回成功视为已经接触或抓住物体。

## Demo

**[观看最终抓取 Demo](docs/demo/grasp-demo.mp4)**（MP4，约 20 MB）。如 GitHub 页面不直接播放，点击 View raw / Download 下载观看。

视频为项目作者提供的实体演示录像；视频中的一次成功演示不表示已实现任意物体、任意位置的可靠抓取。

## 功能与实现

| 功能 | 实现方式 | 当前边界 |
| --- | --- | --- |
| 语音交互 | sherpa-onnx ASR、DeepSeek 意图解析、豆包 TTS | 需自行下载 ASR 模型并配置 API |
| 场景问答 | 前视相机采图，VLM 结合问题回答 | 依赖网络及图像质量 |
| 目标识别/跟随 | YOLO / OpenCV 检测，依据目标框偏差输出底盘控制 | 视觉伺服，非 SLAM 或避障导航 |
| 底盘控制 | 三轮速度映射、串口舵机驱动、HTTP 远程执行 | 方向、速度需要按实体标定 |
| 机械臂动作 | Home、夹爪、固定工位关键帧录制/回放 | 需要真实示教轨迹；不保证通用抓取 |
| Planning | 根据意图组织找目标、靠近、操作、返回等步骤并播报 | 当前为模板式任务分解，不是任意任务自主规划器 |
| Memory | JSON 持久化场景描述、目标观测、操作事件和时间 | 历史记录，不是实时地图；物体移动后可能过期 |
| 视觉定位实验 | 内参/手眼标定、多视角选点与三角化、SO101 FK/IK | 需要验证坐标系、舵机映射和实体误差 |
| 动作模仿实验 | VLM 从预设姿态中选动作，控制机械臂执行 | 预设动作模仿，非训练得到的通用策略 |

## 架构

```text
麦克风 / 音频文件 / 文本
            |
       AudioAgent —— ASR / LLM 意图 / TTS
            |
       Orchestrator —— 状态流转 / 任务步骤 / 记忆
        /         \
 VisionAgent     ControlAgent
 YOLO / VLM      PID / 动作 / 轨迹回放
        \         /
          HTTP 局域网
               |
      Raspberry Pi Executor
      双摄像头 / 三轮底盘 / 六关节机械臂
```

模型推理放在 PC，减少树莓派计算负担；硬件执行集中在树莓派。通过 `hardware_mode` 和远程执行配置区分软件与硬件路径，便于独立调试。

## 目录

```text
project/                       主项目
  audio_agent/                 输入、意图解析、语音合成
  vision_agent/                相机、检测、场景理解
  control_agent/               底盘、机械臂、固定轨迹
  orchestrator/                调度、Planning、Memory
  robot_client/                PC 到树莓派的 HTTP 客户端
  configs/config.yaml          模型、相机、串口和演示配置
  demos/                       PC 主脑、执行器、调试入口
jarvis_target_positioning/     标定与视觉引导实验工具
jarvis_action_imitation/       预设动作模仿实验
docs/                         操作说明、演示视频入口
```

## 快速开始

建议使用 Python 3.12，并在独立环境中安装依赖：

```bash
python -m pip install -r requirements.txt
```

在 `project/.env` 中填写自己持有的密钥，格式参见 [`project/.env.example`](project/.env.example)。不要提交真实密钥。模型名称、服务地址在 `project/configs/config.yaml` 中配置，按供应商当前可用模型调整。

```dotenv
DEEPSEEK_API_KEY=
ARK_API_KEY=
DOUBAO_TTS_API_KEY=
```

### 无硬件检查

```bash
cd project
python demos/system_smoke_test.py
```

这是离线模拟调度检查，不证明实体运动、识别准确率或抓取成功。

### 实体运行

树莓派与 PC 接入同一局域网，先在树莓派启动执行器：

```bash
conda activate lerobot
cd ~/project
python demos/robot_exec_server.py --host 0.0.0.0 --port 8788
```

PC 启动主脑（以下为项目调试时的树莓派地址，部署时以设备实际 IP 为准）：

```powershell
cd project
python demos/pc_brain_main.py --robot-url http://172.30.65.115:8788
```

使用 PC 麦克风：

```powershell
python demos/pc_brain_main.py --robot-url http://172.30.65.115:8788 --input-mode microphone
```

ASR 额外依赖见 `requirements-audio.txt`，ASR/VAD 模型需单独下载到配置指定目录。PC 主脑本机播放 TTS，无需另开音频接收器；树莓派运行完整主脑时，才需要 `pc_audio_receiver.py`。

### 固定工位动作

先关闭占用同一串口的执行器，在树莓派录制：

```bash
cd ~/project
python demos/record_fixed_pickup.py
```

通过 `move` / `nudge` 调整姿态，使用 `save 姿态名` 保存关键帧，最后 `write` 写入轨迹文件。完成真实示教后再回放：

```bash
python demos/replay_fixed_pickup.py --dry-run
python demos/replay_fixed_pickup.py
```

本仓库不包含实机录制轨迹、标定数据、API 密钥和模型权重。这些文件与设备有关，缺少时相关功能不能直接复现。LeRobot 接口实验入口保留在 `reference_lerobot_action_demo.py`，raw 舵机位置与 LeRobot 归一化位置必须核对，不应直接混用。

## Planning 与 Memory 示例

```text
用户：把我旁边的瓶子给我
系统：根据 fetch 意图说明寻找、靠近、操作和返回步骤。
固定演示开启时：明确播报采用示教轨迹。

用户：刚刚的瓶子在哪？
系统：查询已保存的目标记录，返回当时的位置描述及记录时间。
```

计划播报表示任务分解，不能替代动作执行；轨迹回放表示执行预录动作，不能独立确认抓取成功。Memory 由 `project/memory/jarvis_memory.json` 保存，本地生成，不上传用户观测记录。

## 项目经历介绍

设计并实现 JARVIS 多智能体具身交互机器人原型，拆分语音、视觉、运动控制和调度职责；集成 ASR、LLM 意图解析、VLM 场景问答与 YOLO 检测；通过 PC 主脑与树莓派执行器实现模型推理与硬件控制解耦，并实现三轮底盘运动、视觉跟随、机械臂示教回放及简单任务分解和持久记忆。开展双摄像头接入、相机/手眼标定与视觉引导机械臂实验，最终以实体演示视频展示系统集成结果。

申请材料中的个人贡献请按真实分工填写；仓库保留课程/参考接口，不能全部归为个人原创。

## 说明与致谢

- LeRobot / LeKiwi 与 Feetech 舵机相关接口是硬件接入基础。
- `jarvis_target_positioning/taskbook_runtime/` 来自课程提供的 SO101 几何工具，保留原文件说明。
- 参考组提供的 LeRobot 动作接口用于接入实验，不代表本项目训练了 ACT 策略。
- 操作手册见 [`project/README.md`](project/README.md)，标定工具说明见 [`jarvis_target_positioning/README.md`](jarvis_target_positioning/README.md)。

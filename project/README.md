# JARVIS Multi-Agent Robot Final Submission

更新时间：2026-06-10

JARVIS 是一个课程项目用的具身智能多智能体机器人系统。系统目标是让用户通过自然语言/语音与机器人交互，并串联视觉理解、底盘运动、机械臂动作、语音反馈，形成一个可以现场展示的闭环原型。

当前最终提交版采用：

```text
PC 主脑
  AudioAgent: ASR/文本输入、DeepSeek 意图解析、豆包 TTS
  VisionAgent: 前视/腕部相机、YOLO/VLM 场景理解
  Orchestrator: 任务规划、记忆、状态调度
  ControlAgent: HTTP 调用树莓派执行器

树莓派执行器
  摄像头采图
  底盘串口控制
  机械臂 Home / 固定工位示教轨迹回放
```

重点说明：机械臂“拿盒子/碰盒子”最终采用固定工位示教回放方案。也就是说，机器人和小盒子放在固定相对位置，先人工录制一条可靠轨迹，现场语音触发时稳定回放该轨迹。它不是任意物体通用抓取，但能满足课程演示里“语音驱动机械臂产生触碰/夹取动作”的展示需求。

## 1. 目录结构

```text
project/
├── configs/config.yaml
├── audio_agent/audio_agent.py
├── vision_agent/vision_agent.py
├── control_agent/control_agent.py
├── orchestrator/orchestrator.py
├── robot_client/robot_exec_client.py
└── demos/
    ├── pc_brain_main.py
    ├── pc_command_sender.py
    ├── pc_audio_receiver.py
    ├── pc_robot_dashboard.py
    ├── robot_exec_server.py
    ├── record_fixed_pickup.py
    ├── replay_fixed_pickup.py
    └── reference_lerobot_action_demo.py
```

相关工具目录：

```text
D:\study\A\jarvis_target_positioning      # 手眼标定、点击触碰、多视角视觉引导工具
D:\study\A\jarvis_action_imitation        # 动作模仿扩展工具
D:\study\A\参考                           # 其他组 LeRobot/ACT 数据采集与推理参考
```

## 2. 已实现功能

### 2.1 语音/文本交互

支持：

- 终端文本输入。
- ASR 文件/麦克风测试。
- DeepSeek LLM 意图解析。
- 豆包 TTS 语音输出。
- 树莓派生成音频后发回 PC 播放。

示例：

```text
你现在看到了什么？
往前走一点
跟着我
夹起盒子
刚刚的盒子在哪？
```

### 2.2 视觉场景理解

支持：

- 前视摄像头 `/dev/video2`
- 腕部摄像头 `/dev/video0`
- VLM 场景问答
- YOLO/ONNX 常见目标检测
- PC 主脑远程获取树莓派图像

可演示：

```text
你现在看到了什么？
```

JARVIS 会读取前视摄像头画面，用 VLM 生成场景描述，并语音播报。

### 2.3 底盘运动与跟随

支持：

- 前进、后退、左移、右移、顺时针/逆时针旋转。
- 前视视觉检测人或目标，控制底盘靠近/跟随。
- Turbo 速度作为默认演示速度。

可演示：

```text
往前走一点
往右转一点
跟着我
```

### 2.4 机械臂固定工位触碰/夹取

支持：

- 机械臂 Home。
- 夹爪开合。
- 固定盒子位置的关键帧轨迹录制。
- 语音触发轨迹回放。

可演示：

```text
夹起盒子
把盒子拿过来
碰一下盒子
```

这些命令会优先走 `demo_fixed_pickup` 固定轨迹，不再依赖不稳定的通用视觉 IK。

### 2.5 Planning 任务拆解

新增 `planning` 功能。对于复杂命令，JARVIS 会先语音说明计划。

示例：

```text
把我旁边的瓶子给我
```

系统会回复类似：

```text
我会这样做：确认目标是瓶子，然后按固定工位示教轨迹执行夹取动作，然后回到示教轨迹里的收回姿态。
```

如果关闭固定轨迹，计划会变成：

```text
用前视相机寻找瓶子，然后转向并靠近目标，然后切换腕部相机重新确认目标，然后闭合夹爪夹取，然后重新寻找用户，然后移动到用户附近。
```

### 2.6 Memory 记忆

新增简单 JSON 记忆，记录最近看到或操作过的目标。

示例：

```text
夹起盒子
刚刚的盒子在哪？
```

系统会回答：

```text
我记得盒子在：固定演示工位，也就是机械臂前方预先摆放盒子的位置。
```

记忆文件：

```text
project/memory/jarvis_memory.json
```

## 3. 配置要点

核心配置在：

```text
configs/config.yaml
```

推荐最终演示配置：

```yaml
system:
  hardware_mode: true

audio:
  input_mode: "terminal"
  wake:
    enabled: false
  tts_backend: "doubao_tts"

robot_exec:
  enabled: false
  base_url: "http://172.30.65.115:8788"

demo_fixed_pickup:
  enabled: true
  trajectory_path: "fixed_trajectories/fixed_box_pickup.json"
  trigger_intents: ["touch", "grasp", "fetch"]

planning:
  enabled: true
  speak_steps: true

memory:
  enabled: true
```

PC 主脑入口 `pc_brain_main.py` 会在运行时自动启用 `robot_exec.enabled=true`，因此配置文件里可以保持 false，避免树莓派执行器递归调用自己。

## 4. 每次启动步骤

### 4.1 确认网络

PC：

```powershell
ipconfig
ping raspberrypi.local
ssh xuenming@172.30.65.115
```

当前常用地址：

```text
PC IP: 172.30.65.138
Raspberry Pi IP: 172.30.65.115
```

如果 IP 改了，需要同步改：

```text
configs/config.yaml -> robot_exec.base_url
树莓派环境变量 JARVIS_REMOTE_AUDIO_URL
```

### 4.2 启动 PC 音频接收器

PC PowerShell：

```powershell
cd D:\study\A\project
python demos\pc_audio_receiver.py --host 0.0.0.0 --port 8765
```

### 4.3 启动树莓派执行器

树莓派：

```bash
ssh xuenming@172.30.65.115
conda activate lerobot
cd ~/project
export JARVIS_REMOTE_AUDIO_URL=http://172.30.65.138:8765/play
python demos/robot_exec_server.py --host 0.0.0.0 --port 8788
```

### 4.4 启动 PC 主脑

PC 新开 PowerShell：

```powershell
cd D:\study\A\project
python demos\pc_brain_main.py
```

### 4.5 可选：打开状态面板

PC：

```powershell
cd D:\study\A\project
python demos\pc_robot_dashboard.py
```

## 5. 固定工位盒子轨迹录制

如果还没有轨迹文件，先录制：

树莓派：

```bash
conda activate lerobot
cd ~/project
python demos/record_fixed_pickup.py
```

常用命令：

```text
home                         回 Home
move <joint> <pos> [speed]   移动单个关节到 raw pos
nudge <joint> <delta>        在当前位置基础上微调
open                         打开夹爪
close                        闭合夹爪
save <label> [hold_sec]      保存当前关键帧
list                         显示关键帧
play                         回放当前内存关键帧
write                        保存到 fixed_trajectories/fixed_box_pickup.json
quit                         退出
```

推荐录制流程：

```text
home
save home
open
save open_gripper
move base <合适值>
move shoulder_lift <合适值>
move elbow_flex <合适值>
move wrist_flex <合适值>
save pre_grasp
nudge elbow_flex <小幅前探>
nudge wrist_flex <小幅下探>
save grasp_pose
close
save close_gripper
nudge elbow_flex <抬起或收回>
save lift
home
save return_home
write
```

单独测试回放：

```bash
python demos/replay_fixed_pickup.py --yes
```

## 6. 参考组代码如何使用

`D:\study\A\参考` 不是通用视觉触碰系统，而是 LeRobot/ACT 模仿学习抓取路线。

可借鉴：

- `teleop_with_cameras.py` / `teleop_dual_camera.py`：SO100 Leader 遥操作 + 双摄像头 + 底盘控制。
- `record_data_fixed.py`：采集 front/wrist 图像和动作。
- `train_act.py`：训练 ACT 模仿学习模型。
- `evaluate_pickup.py` / `run_inference.py`：加载模型并执行抓取。

不能直接拿来替代当前触碰：

- 需要训练好的模型。
- 需要动作尺度和设备路径完全匹配。
- 直接推理发送动作有硬件风险。

最终提交版采用更稳的固定工位回放；参考组代码作为第二阶段“模仿学习抓取”的扩展方向。

同时，项目已加入一个直接使用参考组动作接口的脚本：

```text
demos/reference_lerobot_action_demo.py
```

它沿用参考组的核心动作方式：

```python
client.send_action({
    "arm_shoulder_pan.pos": ...,
    "arm_shoulder_lift.pos": ...,
    "arm_elbow_flex.pos": ...,
    "arm_wrist_flex.pos": ...,
    "arm_wrist_roll.pos": ...,
    "arm_gripper.pos": ...,
    "x.vel": 0.0,
    "y.vel": 0.0,
    "theta.vel": 0.0,
})
```

如果树莓派 LeRobot / LeKiwi Host 服务正常，可以用它回放同一个固定盒子轨迹：

```powershell
cd D:\study\A\project
python demos\reference_lerobot_action_demo.py --robot-ip 172.30.65.115 --trajectory fixed_trajectories\fixed_box_pickup.json --yes
```

如果没有启动 LeRobot Host，仍然使用 `robot_exec_server.py + replay_fixed_pickup.py` 的串口控制路线。

## 7. 演示脚本建议

推荐现场演示顺序：

1. 场景识别

```text
你现在看到了什么？
```

2. 底盘运动

```text
往前走一点
往右转一点
```

3. 视觉跟随

```text
跟着我
```

4. 固定工位夹取

```text
夹起盒子
```

5. Planning

```text
把我旁边的瓶子给我
```

6. Memory

```text
刚刚的盒子在哪？
```

## 8. 进阶功能：Planning 与 Memory

本项目在基础语音、视觉、底盘和机械臂动作之外，加入了两个可作为第二阶段自由扩展展示的能力。

### 8.1 Planning 任务拆解

JARVIS 会将复杂自然语言任务拆成多个执行步骤，并用语音反馈给用户。  
例如用户说：

```text
把我旁边的瓶子给我
```

系统会解析为 `fetch` 类组合任务，并规划为：

```text
1. 确认目标是瓶子
2. 寻找/观察目标
3. 转向并靠近目标
4. 执行夹取或固定工位示教轨迹
5. 回到用户附近或回到演示收回姿态
```

如果实体动作受限，系统仍会在语音回复中体现完整任务规划，展示 JARVIS 具备高层 task planning 能力。

配置位置：

```yaml
planning:
  enabled: true
  speak_steps: true
```

### 8.2 Memory 目标记忆

JARVIS 会记录最近看到、描述或操作过的目标，并保存到 JSON 文件中。  
例如先执行：

```text
夹起盒子
```

再询问：

```text
刚刚的盒子在哪？
```

系统会根据记忆回答：

```text
我记得盒子在固定演示工位，也就是机械臂前方预先摆放盒子的位置。
```

记忆文件：

```text
project/memory/jarvis_memory.json
```

配置位置：

```yaml
memory:
  enabled: true
  path: "memory/jarvis_memory.json"
```

这两个功能可以在报告中作为第二阶段自由扩展说明：  
Planning 负责把自然语言目标拆解成机器人可执行步骤，Memory 负责让机器人具备短期上下文记忆和可追问能力。

## 9. 已知限制

- 固定工位夹取要求机器人起点和盒子位置每次一致。
- 当前系统不保证任意位置、任意物体的自主抓取。
- 视觉跟随不是 SLAM 导航，只是基于前视目标框的视觉伺服。
- 若腕俯仰舵机 `wrist_flex / ID=4` 出现松垮，应先停止机械臂大动作，只演示底盘、语音、视觉和固定轻动作。
- 展示时优先使用文本输入或稳定的音频文件输入，减少 ASR 现场噪声风险。

## 10. 项目亮点

- 保留了清晰的 Multi-Agent 架构。
- 使用 LLM 做自然语言意图解析，不依赖固定句子。
- 支持 PC 主脑 + 树莓派执行器分布式运行。
- 支持真实视觉场景问答和 YOLO 目标检测。
- 支持语音/文本驱动底盘和机械臂动作。
- 新增 Planning 任务拆解能力。
- 新增 Memory 目标位置记忆能力。
- 动作部分采用固定工位示教回放，保证现场展示稳定。

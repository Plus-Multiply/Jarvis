# JARVIS Session State - 2026-06-09

## 今日已确认完成

- 语音链路已可用：PC 端输入/麦克风输入可以驱动 JARVIS 主脑。
- 视觉链路已可用：PC 主脑可以通过树莓派执行器获取前视/腕部相机画面。
- 视觉理解已迁移到 PC：`pc_brain_main.py` 默认使用 PC 端 YOLO，并在启动时预热和打印状态。
- 视觉控制底盘已可用：通过前视目标 bbox 控制底盘跟随/靠近。
- 图形化观察已可用：`pc_robot_dashboard.py` 可显示 front/wrist 画面、执行器状态，并提供 STOP/Home/小步移动。
- 当前推荐架构已固定：

```text
PC 主脑:
ASR / LLM / VLM / YOLO / Orchestrator / TTS

树莓派执行器:
front snapshot / wrist snapshot / base motion / arm motion / gripper
```

## 当前关键设置

- PC IP: `172.30.65.138`
- 树莓派 IP: `172.30.65.115`
- 树莓派执行器端口: `8788`
- PC Dashboard 端口: `8899`
- 树莓派用户: `xuenming`
- 树莓派项目目录: `~/project`
- PC 项目目录: `D:\study\A\project`
- 树莓派 conda 环境: `lerobot`
- 树莓派串口: `/dev/ttyACM0`
- 前视摄像头: `/dev/video2`
- 腕部摄像头: `/dev/video0`, rotate `-90`
- PC 主脑速度模式: 固定 `turbo`
- PC 主脑默认视觉后端: `yolo`

启动 PC 主脑时应看到类似：

```text
视觉后端：{'backend': 'yolo', 'ultralytics': 'ok', 'warmup': 'loaded', ...}
速度模式：turbo
```

## 当前推荐启动顺序

### 1. 同步代码到树莓派

```powershell
cd D:\study\A
scp -r .\project xuenming@172.30.65.115:~/
```

### 2. 树莓派启动硬件执行器

```bash
conda activate lerobot
cd ~/project
python demos/robot_exec_server.py --host 0.0.0.0 --port 8788
```

### 3. PC 启动 Dashboard

```powershell
cd D:\study\A\project
python demos\pc_robot_dashboard.py --robot-url http://172.30.65.115:8788 --port 8899
```

浏览器打开：

```text
http://127.0.0.1:8899
```

### 4. PC 启动 JARVIS 主脑

文字输入：

```powershell
cd D:\study\A\project
python demos\pc_brain_main.py --robot-url http://172.30.65.115:8788 --input-mode terminal --detector yolo
```

麦克风输入：

```powershell
cd D:\study\A\project
python demos\pc_brain_main.py --robot-url http://172.30.65.115:8788 --input-mode microphone --detector yolo
```

## 明天主线

目标：完成“语音驱动底盘 + 机械臂”和“底盘 + 机械臂协同”。

优先顺序：

1. 语音驱动底盘动作：
   - `往前走一点`
   - `往后退一点`
   - `往左移一点`
   - `往右移一点`
   - `左转一点`
   - `右转一点`

2. 语音驱动机械臂动作：
   - `机械臂回到 Home`
   - `张开夹爪`
   - `闭合夹爪`
   - `抬起手`
   - `放低手`

3. 底盘 + 机械臂协同：
   - `靠近瓶子`
   - `靠近瓶子并伸手`
   - `夹起瓶子`
   - `夹起瓶子然后回来`

4. 完整课程演示闭环：
   - `你现在看到了什么`
   - `跟着我`
   - `往前走一点`
   - `碰一下瓶子/开关`
   - `夹起瓶子/方块`

## 明天要避免的坑

- 不再让树莓派全量跑 LLM/VLM/YOLO，树莓派只做执行器。
- 不再用固定红盒子 demo 当主流程。
- 不复用底盘移动前的旧目标坐标。
- 触碰/夹取前必须重新取腕部相机画面。
- 如果实体观察和计算结果不一致，以实体观察为准，调控制映射和机械臂 primitive。

# JARVIS Fetch Test

本页用于今天的项目主线联调：语音/文字命令触发 JARVIS 取物闭环。

## 0. 网络与地址

- PC IP: `172.30.65.138`
- Raspberry Pi IP: `172.30.65.115`
- Pi 用户: `xuenming`
- Pi 环境: `lerobot`

## 1. PC 端先开语音播放接收器

```powershell
cd D:\study\A\project
python demos\pc_audio_receiver.py --host 0.0.0.0 --port 8765
```

保持这个窗口不要关。

## 2. 先在 Pi 上跑独立自主取物演示

这个入口绕开 HTTP 长连接，适合第一轮实体观察。

```bash
conda activate lerobot
cd ~/project
export ARK_API_KEY='YOUR_ARK_API_KEY'
export JARVIS_REMOTE_AUDIO_URL=http://172.30.65.138:8765/play

python demos/demo_autonomous_fetch.py --target "瓶子" --grasp --scan-steps 8 --approach-person-steps 3 --approach-target-steps 8 --return-person-steps 3
```

观察顺序：

1. 是否能看到人并短步靠近。
2. 是否能扫视找到瓶子。
3. 是否会根据前视 bbox 靠近瓶子。
4. 是否进入腕部定位和校准夹取。
5. 是否夹取后重新找人靠近。

## 3. 再跑正式 JARVIS 指令服务

```bash
conda activate lerobot
cd ~/project
export ARK_API_KEY='YOUR_ARK_API_KEY'
export JARVIS_REMOTE_AUDIO_URL=http://172.30.65.138:8765/play

python demos/robot_command_server.py --host 0.0.0.0 --port 8777
```

## 4. PC 端发送自然语言命令

```powershell
cd D:\study\A\project
python demos\pc_command_sender.py --url http://172.30.65.115:8777/command --timeout 300
```

可测试：

```text
你看到了什么
跟着我
往前走一点
碰一下瓶子
夹起瓶子
把瓶子拿过来
```

## 5. 如果失败，按日志判断是哪一步

- 前视看不到目标：调整光照/目标进入 `/dev/video2` 视野。
- 一直扫视找不到：先单独测试 `你看到了什么`，确认 VLM/YOLO 正常。
- 腕部定位失败：目标还没进入 `/dev/video0` 腕部视野，需要增加 `approach-target-steps` 或把目标放近一些。
- 校准夹取失败：运行 `cd ~/jarvis_target_positioning && python taskbook_status.py`，确认样本还在。
- 串口不存在：检查驱动板供电和 `ls /dev/ttyACM*`。

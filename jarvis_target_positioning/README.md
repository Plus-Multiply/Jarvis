# JARVIS 任务书：基于相机引导的 SO101 机械臂目标定位系统

这不是红盒子 demo。这个文件夹只做任务书要求的底层链路：

```text
腕部相机图像
-> 相机内参
-> 手眼标定 link_T_camera
-> VLM 目标选点
-> 多视角射线三角化
-> 机械臂 IK
-> 预触碰 / 触碰 / 夹取
```

不要在以下文件不达标时宣称“已经能触碰任意物体”：

- `target_positioning_output/camera_intrinsics.json`
- `target_positioning_output/handeye_samples.json`
- `target_positioning_output/handeye_calibration.json`
- `target_positioning_output/generic_touch/generic_target_result.json`

## 0. 启动前

树莓派：

```bash
conda activate lerobot
cd ~/jarvis_target_positioning
export ARK_API_KEY='YOUR_ARK_API_KEY'
```

确认摄像头和串口：

```bash
ls /dev/video0 /dev/video2
ls /dev/ttyACM0
```

当前约定：

- 腕部相机：`/dev/video0`
- 前视相机：`/dev/video2`
- 驱动板串口：`/dev/ttyACM0`

## 1. 图形化内参标定

树莓派运行：

```bash
python web_calibrate_intrinsics.py --host 0.0.0.0 --port 8788
```

电脑浏览器打开：

```text
http://172.30.65.115:8788
```

要求：

- 棋盘格清晰完整；
- 至少 15 张有效样本；
- 让棋盘格覆盖画面不同区域、不同角度、不同远近；
- 完成后生成 `camera_intrinsics.json`；
- `rms_reprojection_error < 1.0`。

## 2. 图形化手眼采样

棋盘格必须固定不动，机械臂/腕部相机移动。

树莓派运行：

```bash
python web_handeye_sampler.py --host 0.0.0.0 --port 8790
```

电脑浏览器打开：

```text
http://172.30.65.115:8790
```

操作：

1. 点击移动到一个姿态；
2. 确认棋盘格完整可见；
3. 点击采集当前样本；
4. 至少采集 12 个有效样本；
5. 点击保存 `handeye_samples.json`。

要求：

- 棋盘格始终固定；
- 姿态之间要有明显旋转，不只是平移；
- 如果某个姿态看不到棋盘格，跳过它，不要采失败图；
- 最终有效样本建议 12-18 个。

## 3. 求解手眼标定

```bash
python solve_handeye.py
```

看输出：

- `gripper2base max_deg >= 15`
- `target2cam max_deg >= 15`
- `link_T_camera` 平移量通常应在几厘米到二十几厘米，不应是 0 或离谱大。

产物：

```text
target_positioning_output/handeye_calibration.json
```

## 4. 状态检查

每做完一步都运行：

```bash
python taskbook_status.py
```

如果有 `[NO]`，先修那个，不要继续执行触碰。

## 5. 通用目标定位 dry-run

先不动机械臂最终触碰，只定位：

```bash
python run_generic_visual_touch.py --instruction "瓶子" --dry-run --num-views 4 --camera-device /dev/video0 --camera-rotate -90
```

检查：

- VLM 选点图：`target_positioning_output/generic_touch/view_XX_selected.jpg`
- `平均射线残差 m <= 0.055`
- `水平 reach m <= 0.24`
- `目标 base 坐标 m` 不离谱
- `预触碰 raw` / `触碰 raw` 没有异常跳变

再运行：

```bash
python taskbook_status.py
```

## 6. 实体动作验证

如果 `pre-only` 发现 analytic IK 明显错误，例如小臂/腕部向下垂而不是伸向目标，不要继续运行 `run_generic_visual_touch.py --execute`。
这说明 FK/IK 舵机映射还没校准。改走“实体触碰 IK 样本标定”。

### 6.1 标定真实触碰舵机位

先确保已经有当前目标的定位结果：

```bash
python run_generic_visual_touch.py --instruction "瓶子" --dry-run --num-views 4 --camera-device /dev/video0 --camera-rotate -90
```

然后启动网页标定工具：

```bash
python web_touch_calibrator.py --host 0.0.0.0 --port 8792
```

电脑浏览器打开：

```text
http://172.30.65.115:8792
```

操作：

1. 点击“回 Home”；
2. 用每个关节的 `+10/-10/+30/-30` 小步调整机械臂；
3. 直到末端真实碰到目标；
4. 点击“保存触碰样本”；
5. 运行 `python taskbook_status.py`，确认 `实体触碰 IK 样本` 为 OK。

一个样本只保证附近可用。为了让目标位置变化后仍能执行，至少采 3 个样本：

- 左一点的目标；
- 中间目标；
- 右一点的目标；

如果时间允许，再补近/远两个样本。这样 `execute_calibrated_touch.py` 会用多样本加权插值，而不是死记一个点。

### 6.2 复用标定样本执行触碰

先停在触碰位观察：

```bash
python execute_calibrated_touch.py --pre-only
```

默认执行方法是：

```text
method=weighted
```

当样本数 >= 3 时，会自动用最近几个样本做加权插值。只有样本数不足时才退回最近邻。

如果位置正确，再执行触碰：

```bash
python execute_calibrated_touch.py
```

夹取：

```bash
python execute_calibrated_touch.py --grasp
```

如果当前目标距离最近样本太远，脚本会拒绝执行。应重新 `run_generic_visual_touch.py --dry-run` 定位当前目标，再用 `web_touch_calibrator.py` 保存新样本。

### 6.3 原 analytic IK 路线

只有当 FK/IK 校准后，才使用原路线：

```bash
python run_generic_visual_touch.py --instruction "瓶子" --reuse-last-result --execute --pre-only --allow-large-motion
```

## 7. 如果仍然碰不到，按这个顺序排查

1. `view_XX_selected.jpg` 是否选中了正确物体，而不是背景/手/边缘。
2. `taskbook_status.py` 是否全部 OK。
3. `handeye_calibration.json` 的 `link_T_camera` 是否符合相机安装方向和距离。
4. `config.yaml` 的 `arm.kinematics.joints` 零位和正负号是否需要实测校准。
5. `touch.pre_touch_offset_m` 和 `touch.touch_depth_m` 是否符合目标高度。

如果第 4 项没校准，IK 可能会算出看似合理但实体不到位的动作。这种情况不能靠调大动作掩盖，必须校准 FK/IK。

<!--
  SPDX-License-Identifier: Apache-2.0
-->

# WF_TRON2A 地形策略：部署说明

`ROBOT_TYPE=WF_TRON2A_PERCEPTIVE` 让轮足 TRON2A 用腰部深度相机边走边建高度图，自己上下台阶、过沟、过杆。

**目前只在 MuJoCo 里验证过，没有上过真机。** 真机上第一次运行前，先读完“上真机”一节。

## 组成

| 频率 | 做什么 | 代码 |
|---|---|---|
| 500 Hz | 用 IMU 和腿的关节算机身位置；把关节目标限制在力矩上限内下发 | `perceptive/odometry.py`、`controllers/PerceptiveWheelfootController.py` |
| 50 Hz | 从高度图读每个轮子周围 93 个点，拼 1025 维观测，跑策略 | `perceptive/elevation_map.py`、`perceptive/policy.py` |
| 10 Hz | 一帧深度图经高度网络变成局部高度和方差，融合进地图 | `perceptive/camera.py`、`perceptive/mapper.py` |

SDK 不提供机身位置，所以里程计是自己算的。地图固定在里程计坐标系里，只有“看到地面”到“踩上去”这一米左右的漂移有影响。

权重：`controllers/model/WF_TRON2A_PERCEPTIVE/` 下的 `policy.onnx` 和 `elevation.onnx`，由
`tools/export_perceptive_onnx.py` 从训练的 PyTorch 权重导出。来源和许可见 [`MODEL_CARD.md`](../MODEL_CARD.md)。

## 仿真

```bash
pip install numpy scipy pyyaml onnxruntime pygame mujoco
pip install limxsdk-lowlevel/python3/amd64/limxsdk-*.whl
git clone https://github.com/limxdynamics/tron2-robot-description.git ../tron2-robot-description
```

机器人模型放在别处时，把 `TRON2_DESCRIPTION` 设成它的目录。

```bash
MUJOCO_GL=egl python -m sim2sim.run table                    # 7 类障碍 x 10 级难度 x 3 个地形，约 3 分钟
MUJOCO_GL=egl python -m sim2sim.run table --kinds course     # 7 个障碍连成一条路
MUJOCO_GL=egl python -m sim2sim.run video course/6/0.5 out.mp4
MUJOCO_GL=egl python -m sim2sim.film doc                     # 重新生成 README 里的侧视动图和视频，约 1.5 分钟
python -m sim2sim.run view single_step/5/0.5                 # 开窗口，可用手柄开
```

仿真里跑的就是真机的控制器：经 SDK 的消息收发，从吊起、进站姿、放下到按键启动。默认的传感器也按真机来：位置来自腿部里程计
（`--odometry legs`），深度图是带噪声、空洞、50 ms 延迟、会拍到自己腿的 D435（`--camera d435`）。`--odometry true --camera ideal`
换成训练时的理想传感器。

### 结果（2026-12-31，指令 0.7 m/s，官方模型 34.9 kg）

| 测试 | 传感器 | 通过 |
|---|---|---|
| 平地 + 7 类障碍 x 10 级 x 3 | 真机式（默认） | **211/211**，没有摔倒 |
| 7 个障碍连成一条，30 条 | 真机式（默认） | **29/30**，1 次过矮杆后摔倒 |
| 最矮的杆（0–1 级），每个地形重复 10 次 | 腿部里程计，两种相机 | **235/240**，摔 5 次 |
| 最矮的杆（0–1 级），每个地形重复 10 次 | 仿真的真实位置，两种相机 | **239/240**，摔 1 次 |
| 相机装在 66°，且如实写进 `params.yaml` | 真机式 | 71/71 |
| 相机比 `params.yaml` 多朝下 6° / 多 2° / 少 2° | 真机式 | 各 22/22 |
| 相机比 `params.yaml` 高 2 cm / 低 2 cm | 真机式 | 各 22/22 |
| 对称符号 −1 | 真机式 | 22/22 |

腿部里程计在 1.5 s（约 0.8 m）内的漂移：水平最多 4.2 cm，竖直最多 7.4 cm（下台阶时）。实际速度 0.47–0.55 m/s。

## 上真机

1. **装相机驱动**：`pip install pyrealsense2`。读取代码只用模拟的驱动测过，没有接过真的 D435。
2. **量相机安装角。** 训练时光轴朝下 60°，而 `tron2-robot-description` 的模型里是 66°，真机是多少必须实测。机器人吊着、两个轮子都
   碰到平地、前方 1.5 m 内没有东西，然后：

   ```bash
   python3 tools/check_depth_camera.py <robot-ip>
   ```

   它不发任何指令，只告诉你俯仰、横滚、高度差多少，并给出应写进 `params.yaml` 的数值。图像上下颠倒就把 `camera: upside_down`
   设为 `true`。左右偏转在平地上看不出来，要对着箱子边缘看。
3. **空跑**：`ROBOT_TYPE=WF_TRON2A_PERCEPTIVE python3 main.py <robot-ip> --dry-run`，确认关节方向、力矩估计和 IMU 正常。
   空跑时机器人不会动，进不了站姿，所以 `L1 + △` 会被拒绝，这是正常的。
4. **吊着启动**：`L1 + ○` 进站姿，`L1 + △` 启动。没到站姿、状态没更新或没有新的深度图时，控制器会拒绝启动并说明原因。
5. **平地**：先站，再慢走、转向、后退、松杆，确认里程计和朝向都对，再试最低的台阶。全程系着保护绳。

### 手柄

- 左摇杆前后：速度，前进最多 0.7 m/s，后退最多 0.3 m/s（实际速度约为指令的 75%）。
- 右摇杆左右：转动机器人要保持的朝向；松开后保持当前朝向。
- `R1`：把要保持的朝向设为现在的朝向。
- `L1 + ×`：停止，关节只留阻尼，**机器人会坐下去**。

### 自动停止

| 情况 | 动作 |
|---|---|
| 0.1 s 没收到关节状态或 IMU | 转入阻尼 |
| 机身倾斜超过 50° | 转入阻尼 |
| 策略输出不是有限数 | 转入阻尼 |
| 0.5 s 没有新的深度图 | 速度指令归零，继续站着 |
| 两次控制更新相隔超过 10 ms | 只打印警告 |

阈值都在 `params.yaml` 的 `safety` 里。

## 已知问题

- **松杆后会慢慢后退**，约 4–5 cm/s，理想传感器下也一样，是策略自己的特性。站在台阶边时要留意。
- **矮杆**（约 7 cm 以下）常常两个轮子一起正面撞上去再滚过去，仿真里约 2% 的运行会因此摔倒。真机上先别试矮杆。
- 光滑、反光、透明或全黑的地面，D435 可能没有读数，仿真没有覆盖。
- 控制循环在 24 核台式机上中位数约 0.9 ms，跑策略的那一拍约 3–5 ms，超过 2 ms 的周期，所以那一拍会晚。策略按时钟触发，仍是
  50 Hz。机载电脑上还没测过；看到“控制循环跟不上”就要先解决算力。

## 测试

```bash
python -m unittest discover -s tests -t .
```

- `test_reference.py`：和训练代码（PyTorch）逐步比对 520 步，每个地图格子一致，腿的目标角最多差 1.4e-6 rad。
- `test_odometry.py`：腿部里程计在录下的传感器数据上的漂移和恢复。
- `test_sim.py`（要装 mujoco 和机器人模型，约 1 分钟）：启动条件、断线、倾倒、相机中断、力矩上限、自身遮挡过滤、相机检查工具。
- `test_realsense.py`：相机读取（用模拟的驱动）、重采样。

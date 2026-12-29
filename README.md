# Omega Robot 巡检比赛

**赛题 3 · 商圈智慧巡检　｜　赛题 4 · 滨江智慧巡检**

Omega Robot 由 **Ranger Air 四轮转向底盘、单柱升降平台和两套 OpenArm 七轴机械臂**组成。双臂共用滑架，末端各有夹爪和腕部相机。**主相机为胸前 RealSense D435，装在 OpenArm 双臂之间的上方，向下倾斜 15°。** 柱顶第二相机仅供选装演示。基础巡检保持固定高度，先完成通行、取景、异常上报和复巡。需要展示近距离复查时，再单独演示升降。

[下载整个仓库 ZIP](https://github.com/Roundly/omega-robot-patrol/archive/refs/heads/main.zip) · [下载整机 3D 预览](https://raw.githubusercontent.com/Roundly/omega-robot-patrol/main/models/omega-preview.glb) · [六人任务认领](docs/roles.md) · [原仿真与导航参考仓库](https://github.com/Roundly/patrol-sim-nav-examples)

![从本仓库 MuJoCo 模型渲染的 Omega Robot，在巡检姿态和升降演示中对比双臂高度](docs/omega.png)

## 三个部件的资料和下载

| 部件 | 可下载的开源资料 | 仓库内的独立仿真模型 |
| --- | --- | --- |
| **Ranger Air** | [松灵 ROS 2 驱动 · air_delta 分支](https://github.com/agilexrobotics/ranger_ros2/tree/air_delta) · [分支 ZIP](https://github.com/agilexrobotics/ranger_ros2/archive/refs/heads/air_delta.zip) · [UGV SDK](https://github.com/agilexrobotics/ugv_sdk) | [底盘 MJCF](models/parts/ranger_air.xml)，四个转向关节、四个驱动轮及对角雷达外形 |
| **升降平台** | [Enactic OpenArm Cell Lifter](https://github.com/enactic/dora-openarm-cell-lifter) · [源码 ZIP](https://github.com/enactic/dora-openarm-cell-lifter/archive/refs/heads/main.zip) · [ROS 2 CANopen / CiA 402](https://github.com/ros-industrial/ros2_canopen) | [独立升降柱 MJCF](models/parts/lift.xml)，单柱、双臂共用滑架、0.80 m 行程 |
| **OpenArm 双臂** | [官方硬件文档](https://docs.openarm.dev/) · [URDF 与网格](https://github.com/enactic/openarm_description) · [MuJoCo](https://github.com/enactic/openarm_mujoco) · [模型 ZIP](https://github.com/enactic/openarm_mujoco/archive/refs/heads/master.zip) · [ROS 2](https://github.com/enactic/openarm_ros2) | [双臂 MJCF](models/parts/openarm_pair.xml) 与 [V1 网格及许可](models/openarm/)，固定支架、夹爪、两只腕部相机 |

**升降平台的实际厂牌和型号待核实。** 表里的 Cell Lifter 和 CANopen 是控制方案参考，尚未确认与本机兼容。要看 Omega 的滑架如何带动双臂，请用本仓库的整机模型。

## 先看整机

只想看外观，可以下载上面的 GLB 文件，在支持 glTF 的查看器或 Blender 中旋转查看。要操作关节或导出轨迹，请下载整个仓库。整机与双臂的 XML 依赖 `models/openarm/` 中的网格，仓库已附带这些文件。

```sh
git clone https://github.com/Roundly/omega-robot-patrol.git
cd omega-robot-patrol
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/demo.py
```

上面使用 macOS 或 Linux 的终端命令，已用 Python 3.12 和 MuJoCo 3.3.7 做无窗口验证。Windows PowerShell 用 `.\.venv\Scripts\Activate.ps1` 激活环境。默认命令检查相机高度，将结果写入 `build/patrol.csv`，无需 ROS、显卡或实物。

| 想做的事 | 激活环境后运行 |
| --- | --- |
| 旋转查看整机、检查关节 | `python -m mujoco.viewer --mjcf=models/omega.xml` |
| 单独查看 Ranger Air | `python -m mujoco.viewer --mjcf=models/parts/ranger_air.xml` |
| 演示滑架带双臂升高 20 cm 再返回 | `python tools/demo.py --lift --viewer`，macOS 用 `mjpython tools/demo.py --lift --viewer` |
| 无窗口核对升降前后视角 | `python tools/demo.py --lift`，查看 `build/lift.csv` 的第 0、3、6 秒 |

[整机 MJCF](models/omega.xml) 按 Omega 历史方案的轮心、立柱、肩部安装点与关节布局重建，使用经过减面的 OpenArm V1 官方网格。整机巡检姿态固定在 0.60 m，升降演示上限为 0.80 m，单独的升降柱可走全行程。这里的高度是滑架相对最低位置的位移。外壳、支架、碰撞体和相机参数都作了简化。参见[平台尺寸、关节接口与适用范围](docs/robot.md)。

### 胸前与柱顶视角

默认模型有胸前 D435 和两只腕部相机。胸前相机随滑架移动，柱顶相机固定在立柱上。可用下面的命令生成双视角方案，在同一位置比较两种取景高度。

```sh
python tools/demo.py --lift --top-camera
python -m mujoco.viewer --mjcf=build/omega_top.xml
```

在 `build/lift_top.csv` 中，滑架上升 0.20 m 时胸前和腕部相机也上升 0.20 m，柱顶相机高度保持不变。脚本逐帧核对胸前 D435 的光轴俯角。支架偏移和视场角暂为仿真假设，详见[相机安装说明](docs/robot.md)。

## 赛题 3 和 4 从哪里开始

| 赛题 | 题面计分 | 对应练习 |
| --- | --- | --- |
| 3 商圈 | 自主巡查与避障、四类异常识别定位、复核工单、系统统计、安全连续运行各 20 分 | [商圈场景](examples/mall/) · [占道绕行](docs/navigation.md) · [确认、改判、误报、整改与销项](docs/events.md) |
| 4 滨江 | 巡检通行 30、异常识别 30、上报闭环 25、通信稳定 15 | [滨江场景](examples/river/) · [4 个点与 2 处障碍](docs/navigation.md) · [3 条事件与指定复查](docs/events.md) |

赛题 4 题面写明机器狗，轮式 Omega 的参赛资格需向组委会确认。断网与空地协同属于可选拓展，不计入百分制排名。

```sh
# 规划路线和生成模拟工单只需要 Python 标准库
python tools/plan.py mall --out build/mall.csv
python tools/plan.py river --out build/river.csv
python tools/event_demo.py --out build/events

# 装好 MuJoCo 后，检查整机沿路线移动和转向时是否碰到地图障碍
python tools/omega.py mall --path build/mall.csv
python tools/omega.py river --path build/river.csv
```

在 `build/` 查看两套场景的 `*_omega.xml`、位姿和接触记录 `*_trace.csv`，以及 `events/events.json`。地图、点位、事件和证据图均为合成示例。静态路径检查只覆盖给定姿态和障碍，动态避障、视觉识别及连续运行仍需分别验证。

按[六人任务清单](docs/roles.md)认领仿真、导航、视觉、运动控制、前后端或真机部署。原有的[仿真与导航示例仓库](https://github.com/Roundly/patrol-sim-nav-examples)保留了通用地图和背景素材，可独立下载作参考。

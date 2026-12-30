# 视觉导航组阶段进展与真机联调缺口汇报（v16 冻结基线）

> **汇报对象**：师兄 / 全体四组（仿真、视觉导航、运控真机、报表前后端）  
> **汇报日期**：2026-12-31（面向 **12/31 16:00 真机方案确认门** 与 **1/4 上午统一进展**）  
> **对应分支**：`feat/vision-nav`（基于 `main` `49e8fe78`，原始仓库 54 个文件 0 修改）  
> **负责范围**：视觉导航组（`docs/roles.md` B01–B05 巡检导航与指定复巡、C01–C05 视觉定位与复查闭环，外加未认领方向四“报表前后端”的本地兜底控制台）

---

## 一、核心结论（一句话版）

**所有不依赖真机硬件的视觉导航核心软件模块（v16）已全部完成、经过 14 轮独立只读对抗审计持续收敛并通过全量本地 CPU + MuJoCo 3.3.7 独立验收（402 项单元测试 + 82 项 MuJoCo 物理验收 + 双轮 8 核 200-seed 故障注入回归全部 0 失败）。**  
当前软件架构已冻结可供 1/4 前直接联调，下一步真正决定比赛成败的瓶颈全部集中在**真机底层摸底（今日 16:00 拍板）、实景 RGB-D 采集与 VLM 检测实测、以及 ROS2/松灵底盘薄适配层接入**。

---

## 二、已完成并独立验证的软件交付清单

代码全部位于新增包 [src/patrol_vn/](../src/patrol_vn/)，核心逻辑保持**纯 Python 标准库可运行**（有 NumPy 时自动启用向量化加速），原始 `models/`、`examples/`、`tools/` 共 54 个跟踪文件字节级未动。

| 模块 | 文件 | 覆盖赛题能力（B01–B05 / C01–C05 / 兜底台） |
| :--- | :--- | :--- |
| **冻结数据契约** | [contracts.py](../src/patrol_vn/contracts.py) | `PoseSample`、`MapSnapshot`、`ObservationPose`、`MotionCommand`、`MotionStatus`、`CaptureBundle`、`PatrolEvent`、`RecheckRequest/Result`、`WorkOrder`，全链路强制 `synthetic: bool` 隔离真机与仿真指标，含全量程 `binary32` 时间戳半 ULP 因果保护 |
| **几何与位姿缓存** | [geo.py](../src/patrol_vn/geo.py) | 胸前 D435i / 腕部 D405 标定外参变换、连续航向角解卷绕 `wrap_pose_sample()`、禁止跨回环/纪元插值的 `PoseBuffer` |
| **1 Hz 地图与路径规划** | [map_planner.py](../src/patrol_vn/map_planner.py) | 1 Hz 全局/局部 `MapSnapshot` 增量接入、静态底图与动态障碍分离、安全膨胀半径、`A*` 重规划与连续扫掠体校验（实测商场 `block_06/07` 净缝 `1.1662 m`、`0.56 m` 半径下两侧裕量仅 `23.1 mm`） |
| **单所有权任务状态机** | [mission_fsm.py](../src/patrol_vn/mission_fsm.py) | `GOTO/CANCEL/PAUSE/RESUME` 单所有权仲裁、巡检主游标与指定复巡 FIFO 队列无损中断恢复、取消停稳握手与退役目标审计、多源独立抑制锁存、实时看门狗、滨江凸半平面电子围栏与放行前新鲜度复验 |
| **胸前 D435i 盲区安全护栏** | [depth_guard.py](../src/patrol_vn/depth_guard.py) | 独立于 RGB/VLM 线程的原始深度近地盲区（`1.256 m`）护栏：低矮障碍前瞻锁存、底行斜向横穿保护、零缝下降物检测、多帧并发采集保序、静态墙/立柱/微偏航防误锁存与非阻塞看门狗（**定位为底盘双单线雷达的软件级 3D 补充保险，不能替代独立物理急停**） |
| **视觉 3D 定位与 M02 复查** | [vision_pipeline.py](../src/patrol_vn/vision_pipeline.py) | 可插拔检测器接口、前景 IQR 深度定位、前景-背景歧义自动拒判 `pending_review`、M02 人工改判保留 `original_category` 防止复查误销项、常规巡检时空去重、紧急事件（如落水）独立回调隔离 |
| **原子账本与兜底控制台** | [event_store.py](../src/patrol_vn/event_store.py), [console.py](../src/patrol_vn/console.py) | 临时文件 + `fsync` + `os.replace` 原子 JSON 账本、M02 多轮退单/销项与不可变证据留存、规范路径去重防复用、滨江 6 步处置流转、零前端依赖本地 Web 控制台与 REST API |
| **指标评估与回归脚本** | [evaluation.py](../src/patrol_vn/evaluation.py), [verify_mujoco_acceptance.py](../scripts/verify_mujoco_acceptance.py), [run_cpu_regression.py](../scripts/hpc4/run_cpu_regression.py) | C01 分类精度/召回/定位覆盖率/RMSE 统计（严禁混算合成与真机）、82 项 MuJoCo 3.3.7 物理验收脚本、8 核 200-seed CPU 故障注入回归脚本 |
| **接口契约与硬化规范** | [interface_contract.md](./interface_contract.md), [vision_nav_plan_v2.md](./vision_nav_plan_v2.md) | 冻结四组共享 JSON/数据结构、12/31 16:00 8 项真机决策门清单，以及 `safety_hardening_spec_v3~v16.md` 完整审计闭环记录 |

---

## 三、独立实测验证数据（v16 本地 CPU + MuJoCo 3.3.7）

> 说明：因校园网 VPN 与本地代理冲突未采用 HPC4，全部仿真与回归均在本地多核 CPU + MuJoCo 3.3.7 下串行独立复验通过。全部仿真数据均显式标记 `synthetic=True`，不与真机实测指标混同。

| 验证项目 | 运行环境 / 规模 | 实测结果 |
| :--- | :--- | :--- |
| **全量单元测试（完整依赖）** | Python 3.12.16 + NumPy 2.6.0 + MuJoCo 3.3.7 | **402 / 402 通过（0 失败，0 跳过）**，耗时 `203.1 s` |
| **零依赖标准库测试** | 系统 Python 3（无 NumPy/MuJoCo） | **402 / 402 通过（0 失败，43 可选依赖跳过）**，耗时 `5.8 s` |
| **MuJoCo 3.3.7 物理验收** | `scripts/verify_mujoco_acceptance.py`（82 项） | **82 / 82 全部通过**（`mj_ray` 解析射线最大误差 `0.231 μm`） |
| **商场 & 滨江全路线碰撞检查** | 商场 6 点位 `2,616` 位姿；滨江 6 点位 `1,336` 位姿 | **均 0 碰撞**（含 5,046 帧连续航向轨迹解卷绕验证） |
| **静态墙 & 墙+立柱防误锁存** | exact + 1 mm 深度量化双编码 | **4,800 次墙扫掠（130,560 帧）0 误锁存；192 次墙+柱 0 误锁存** |
| **微偏航暂停防误锁存** | ±110°、`0.001°` 步长（含顶角/地板背景/无位姿） | **16,304+ 条历史 0 误锁存；所有消失与平移对照 100% 立即锁存** |
| **低矮障碍 & 300 Hz 斜向横穿** | 含 3 mm 静止邻物、0 mm 零缝下降板、3 帧并发采集 | **全部受保护轨迹 0 轮子碰撞**（对应无制动对照均产生数百帧碰撞） |
| **单帧 CPU 时延（640×480, 100 帧）** | 本地 CPU（无 GPU） | **`DepthGuard` p50 `4.06 ms`（max `5.38 ms`）；`VisionPipeline` p50 `1.49 ms`（max `2.08 ms`）** |
| **非阻塞看门狗 & 存盘期急停** | 4,072 离散外侧点并发负载 / 300 ms 存盘阻塞 | **Watchdog max `0.064 ms`（调度总延迟 `6.58 ms`）；存盘期 `CANCEL` 下发 `0.002 ms`** |
| **8 核 200-seed 故障注入回归** | seed `4217–4416`，`.venv` 与 `stdlib` 各跑一轮 | **双轮均 602 / 602 通过（402 单测 + 200 随机故障重放，0 失败）** |
| **真实 TCP HTTP 兜底台联调** | 本地 `127.0.0.1` 真实套接字回环 | 1 µs 锁竞争下 10/10 新鲜心跳接收、独立时钟故障精确取消、排队复巡激活、陈旧证据/越界路径别名均正确返回 409/404 |
| **原始仓库洁净度** | `git diff main -- models/ examples/ tools/` | **54 / 54 原始文件 0 修改**，无临时产物与凭据残留 |

> **说明（关于对抗硬化收口）**：我们在 v3–v16 间进行了 14 轮独立只读对抗审计（`MapPlanner`/`Geo`/`VisionPipeline` 已连续 5+ 轮 0 缺陷；v16 完整修复了第 14 轮查出的全部 14 项并发心跳、极限横穿、零缝下降板与持久化边界问题并通过我方全量独立复验）。考虑到距离 12/31 16:00 真机决策门与 1/4 联调时间紧迫，软件层主动在 v16 冻结收口，将全部精力转向真机适配与实景视觉识别。

---

## 四、当前仍被真机/赛务约束、必须尽快推进的 4 项硬缺口

以下 4 项**无法通过本地纯 CPU 仿真替代**，是接下来 1/1–1/4 及赛前冲刺的真正关键路径：

### 1. 今日（12/31）16:00 真机方案决策门（请 syg / cyj 实测填回）
完整 8 项清单见 [interface_contract.md 第一节](./interface_contract.md)，其中最卡架构的 4 项为：
1. **唯一运动所有权**：松灵 Ranger Air 到底开放高层目标点导航还是 `cmd_vel`？取消/恢复后底盘自带双单线雷达避障是否仍生效？
2. **定位与 1 Hz 地图机制**：建完赛场图后能否**冻结静态地图（纯定位模式）**？1 Hz 地图与位姿的协议格式、位姿实际频率（Hz）、时间戳基准及回环/定位质量标志是什么？
3. **外参标定与物理包络**：胸前 D435i 与双腕 D405 相对 `base_link` 的实测标定外参 `(x, y, z, pitch)`（未标定 1° 俯角误差在 3 m 处即产生 ~17 cm 纵向定位误差）、整机含双臂收拢实测外接半径、真实制动距离与**独立物理急停**响应时间。
4. **组委会规则确认**：赛题 4（滨江，题面写机器狗）是否正式允许**轮式 Omega** 参赛？滨江走失/滞留的官方判定阈值是多少？

### 2. 真实 RGB-D 实景感知与 VLM / 检测模型实测（比赛拉分核心）
- 目前 `VisionPipeline` 已打通可插拔 `Detector` 接口并在合成回放上验证了 3D 定位与防误销项逻辑，但**尚无真实 D435i/D405 采集的商场/滨江实景评测数据**。
- 需在确定车载算力（是否 Jetson AGX Thor）与赛场能否连公网后：
  - 决策云端 VLM API vs 本地量化 VLM + 轻量检测器（如 YOLO）分级推理方案；
  - 用真机实采 5 类商圈目标（通道占用、杂物堆放、地面脏污或积水、配电柜等设施外观异常）与滨江目标样本，跑 `evaluate_c01()` 产出真机 `synthetic=False` 准确率、召回率、3D 定位误差与端到端延迟基线。

### 3. ROS2 / 松灵底盘薄适配层（1/1–1/3 联调）
- 待今日 16:00 拿到 syg/cyj 的真机 Topic/SDK 协议后，在 `src/patrol_vn/` 外围补写薄适配节点：
  - 订阅底盘 1 Hz 地图、位姿、执行反馈，转入 `MapSnapshot` / `PoseSample` / `MotionStatus`；
  - 订阅胸前 D435i 原始深度流接入 `DepthGuard`（真机模式必须传入标定外参、锁死升降高度反馈及可信单调时钟）；
  - 下发 `MissionFSM.drain_commands()` 到唯一运动执行端并实测取消停稳握手与制动距离。

### 4. 方向四（报表前后端及数据上传）归属与官方接口
- 方向四目前仍为**待定**。视觉导航组提供的 [console.py](../src/patrol_vn/console.py) 已可作为本地演示与工单闭环兜底台直接运行；请师兄确认是否需要有人专门承接美化大屏，以及赛题要求的“数据上传”是否存在官方指定平台 API 格式。

---

## 五、本地一键复现命令（供仿真组/运控组验证）

```bash
cd omega-robot-patrol

# 1. 完整依赖单元测试（402 项，0 跳过）
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests

# 2. 零依赖标准库单元测试（402 项，43 可选依赖跳过）
PYTHONPATH=src python3 -m unittest discover -s tests

# 3. MuJoCo 3.3.7 全量 82 项物理验收
PYTHONPATH=src .venv/bin/python scripts/verify_mujoco_acceptance.py

# 4. 8 核 200-seed 故障注入回归
PYTHONPATH=src .venv/bin/python scripts/hpc4/run_cpu_regression.py \
  --out build/local_sim/cpu_check --seeds 200 --seed 4217 --workers 8
```

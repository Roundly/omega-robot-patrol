# Omega Robot 视觉导航组最终技术方案（v2 · 对抗审核修订版）

> **版本演进**：基于 `docs/vision_nav_plan_v1.md` 经 **6.3astra（`gpt-6.3-astra`）** 对抗审核后全面重构。  
> **核心策略调整**：采纳对抗审核裁决——**砍掉约 2/3 过度设计与高风险前提假设**，把 12 月 31 日 16:00 明确为**硬件架构决策门**，在 1 月 4 日联调前用精简、高可靠、经对抗测试验证的 8 个核心模块拿下完整得分闭环（赛题 3 视觉导航核心 40 分 + 工单闭环支撑；赛题 4 视资格确认推进）。

---

## 1. 对抗审核核心缺陷与 v2 修订对照

| 审核等级 | v1 致命缺陷（6.3astra 指出） | v2 根治方案 |
| :--- | :--- | :--- |
| **P0.1 范围爆炸** | 19 个模块 + 双导航架构 + 双 VLM + D405 臂控 + 自定义 BI，89 小时内必崩 | 精简为 **8 个紧致核心模块**；D405/臂控与第二 VLM 移出 1/4 关键路径；只做固定观察位 + 单活跃复巡 + 极简事件台 |
| **P0.2 运控权冲突** | `GoalNavAdapter` 与 `VelocityAdapter` 掩盖了控制归属权冲突，可能出现取消延迟与恢复竞态 | 12/31 16:00 **只选定唯一运动所有权**；引入单调递增 `goal_id`、命令回执、实测停稳判定、超时看门狗与锁存安全抑制（软件暂停不冒充安全级急停） |
| **P0.3 D435i 盲区漏洞** | 胸前 D435i 离地 ~1.036 m、下俯 15°、58° VFOV → 下沿 44°，**近地盲区 1.26 m**，10 cm 障碍在 1.15 m 即消失，远早于 0.65 m 停车线；若对齐 RGB（42° VFOV）盲区更扩至 1.61 m | 1) 改用**原生深度流**（不做窄 RGB 裁剪）；2) **盲区锁存机制**：障碍进入 `<1.26 m` 盲区或深度突失时锁存 `BLIND_ZONE_STOP`，绝不因 3 帧空洞误放行；3) 停车距离按 $v t_{\text{react}} + v^2/(2a_{\text{eff}}) + d_{\text{margin}}$ 参数化，明确声明仅为**辅助 3D 监测**，不替代独立安全急停 |
| **P0.4 1 Hz SLAM 差分失效** | SLAM 地图动态扩边改变 `origin`/宽度会导致数组直减全图误报；2 帧确认慢至 1–2 s | 建图后**优先冻结静态地图**做纯定位；若接收实时 1 Hz 地图，必须校验 `map_epoch` 与米制网格配准，原点/维度不兼容时**拒绝盲减并重置临时障碍层**；1 Hz 仅做路线级监督，不承担高速防撞 |
| **P0.5 位姿跳变与虚构坐标** | 静止回环 20 cm/0.1 s = 2 m/s 逃过 3 m/s 阈值，插值造出 10 cm 假位移；未区分 `odom` 与 `map` 跳变 | 引入 **`localization_epoch`**，严禁跨重定位/回环插值；支持 `odom + map_correction` 分离；优先在**停稳观察位**采集；地图大改时自动失效旧复巡坐标并保留原图证据 |
| **P0.6 状态机竞态与缺 yaw** | 递归压栈无法处理复巡中再接复巡、复巡遇障、老回调误签收；`waypoints.json` 无 `yaw`；`visited_set` 无法处理合法重复过点 | 拆为**双正交维度**：`MissionMode (PATROL/RECHECK)` + `MotionState`；同一时刻最多 1 个活跃复巡 + FIFO 队列/幂等 `request_id`；全局安全抑制跨模式生效且恢复原模式；账本改用 `(run_id, route_index, waypoint_id)`；补齐显式观察位 `yaw_rad` 与滨江障碍通过检查点 |
| **P0.7 滨江安全与资格** | 题面写机器狗，资格未定；临水双单线 2D 雷达易发生沿护栏纵滑/水面无回波退化 | 资格确认前以**商圈为第一优先级**；滨江明确禁行电子围栏与陆侧安全退距，禁止向无防护岸边自主绕行，定位退化立即安全停机 |
| **P1.1 积水反光深度灾难** | 积水 80% 无效深度 + 20% 镜面反射假深度会骗过 15% 比例与 IQR 滤波，输出自信的错误坐标 | **按类别定制 3D 定位**：`地面脏污或积水` 强制使用**局部干地平面射线求交**（绝不用积水内部反射深度）；`落水` 不依赖立体深度、直接方位角+河段紧急上报；**未标定外参绝不晋升为确认坐标**，一律 `pending_review` |
| **P1.2 VLM 高延迟脱节** | 1–5 s 延迟在 0.5 m/s 巡检下车已走出 2.5 m，异步返回时状态早已变化 | 采用**定点停稳抓拍 + 不可变 `CaptureBundle`**（在采图瞬间冻结 `capture_id`、位姿、图幅、标定版本、任务上下文）；推理异步带截止时间，彻底隔离出运动安全环 |
| **P1.3 滨江语义规则漏洞** | 1.5 m 圈内不同路人接力会误判滞留；`落水` 缺专门升级流程 | `滞留人员` 改为**个体 ID 跨帧追踪 + 断联失效重置**；`走失儿童` 按组委会规则标疑似+人工复核；`落水` 设独立高速紧急通道（图像序列+河段方位，禁止靠近水边） |
| **P1.4 去重与复查覆盖漏洞** | 1.0–1.8 m 之间无定义；复查模式无条件吞掉新发现异常；检测不到就被当成已整改 | 使用**不确定度感知关联**（消除未定义区间）；复查结果为三态 **`still_abnormal / cleared / unobservable`**（遮挡绝不算销项！）；复查期间发现**新独立异常不抑制**，正常新建事件 |
| **P1.5 规划连通性与性能** | 商圈 `block_06/07` 对角缝仅 1.1662 m（0.56 m 半径仅余 23.1 mm/边），5 cm 步长直接无解；曼哈顿启发式对 8 邻域不可采纳；视线剪枝破坏离墙安全 | **保留仓库验证过的 2.5 cm/0.56 m 静态连通基线并缓存静态膨胀**；8 邻域严格使用 **Octile 启发式**；局部重规划限域计算；做连续线段扫掠碰撞校验，绝不为了绕通而偷偷缩减安全半径 |
| **P1.6 `event_demo` 校验误判** | 原 `event_demo.validate()` 强制要求 3 条滨江完结流程且图片文本含 `SYNTHETIC`，真实 JPEG 必炸 | 定义**真实在线运行契约**（`Observation / Event / Review / WorkOrder / RecheckRequest / RecheckResult / MissionFeedback`），完整支持 M02 多次整改退单与幂等提交；原 `event_demo.py` 仅作静态夹具兼容测试 |
| **P2.1–P2.3 HPC4 与验收** | HPC4 为鲲鹏 ARM 集群，无头 MuJoCo 需先测 `MUJOCO_GL=osmesa`；MuJoCo 深度已是米制不可二次转换；真值应对标物体**可见前表面**而非中心；纯 Python 30 Hz 深度处理未实测 | HPC4 作业先跑单节点 OSMesa 冒烟脚本，失败自动回退纯软件/解析几何测试；深度安全罩支持 NumPy 向量化并带帧新鲜度看门狗；验收指标改为**按类别定位精度 + 有效定位覆盖率 + 16 项对抗故障注入回归测试** |

---

## 2. 精简后的最终模块架构（8 个核心模块）

保留原仓库 `models/`、`examples/`、`tools/` 不动，在 `src/patrol_vn/` 中实现全部无约束核心：

```text
omega-robot-patrol/
├── docs/
│   ├── vision_nav_plan_v1.md        # 初稿（归档对比）
│   ├── vision_nav_plan_v2.md        # 本最终执行方案
│   ├── interface_contract.md        # 四组冻结接口契约 + 12/31 硬件决策门清单
│   └── progress_report_for_senior.md# 给师兄的阶段进度与缺口报告
├── src/patrol_vn/
│   ├── contracts.py                 # 冻结数据模型、单位制校验、M02多轮复查/R01六步结构
│   ├── geo.py                       # SE(2)/SE(3) 变换、omega.xml D435i外参模型、带epoch的PoseBuffer
│   ├── map_planner.py               # 静态膨胀缓存 + origin/epoch安全对齐 + 2.5cm连通保留A*(Octile) + 连续碰撞检查
│   ├── depth_guard.py               # 原生FOV 3D辅助障碍监测 + 1.26m盲区锁存 + 参数化制动距离 + 新鲜度看门狗
│   ├── mission_fsm.py               # 双正交状态机(Mission×Motion) + 单活跃复巡FIFO/幂等 + 唯一访问账本 + 过期goal_id拒收
│   ├── vision_pipeline.py           # CaptureBundle + 按类定制3D定位(含积水地平面求交) + 滞留/落水规则 + 三态复查 + 去重
│   ├── event_store.py               # 原子JSON持久化、scene+id防串单、幂等复巡请求、C01评测器(合/实隔离)
│   └── console.py                   # 极简标准库HTTP API与单页调试台（E岗待定兜底）
├── scripts/hpc4/
│   ├── setup_env.sh                 # 鲲鹏/Linux HPC4 环境搭建与依赖检测
│   ├── smoke_mujoco_osmesa.py       # HPC4 单节点 OSMesa 离屏深度+前表面真值冒烟测试
│   ├── run_cpu_regression.py        # HPC4 多核并行故障注入与动态回放脚本
│   ├── submit_hpc4.slurm            # Slurm 作业脚本（控制线程防超订、先冒烟后批测）
│   └── sync_and_submit.sh           # 一键同步与提交脚本（需校园网/VPN）
└── tests/
    └── test_adversarial_suite.py    # 16项确定性对抗故障注入回归测试（本地秒级运行，不跑重型仿真）
```

---

## 3. 核心设计关键规格（编码直接以此为准）

### 3.1 `contracts.py` — 冻结在线运行契约
- **强制单位**：米（`m`）、秒（`s`）、弧度（`rad`）。
- **核心实体**：
  - `ObservationPose(waypoint_id, scene, x_m, y_m, yaw_rad, settle_xy_m=0.15, settle_yaw_rad=0.15, settle_time_s=0.5, is_obstacle_checkpoint=False)`
  - `CaptureBundle(capture_id, timestamp_s, scene, waypoint_id, route_index, image_ref, depth_ref, base_pose, map_epoch, localization_epoch, calibration_version, calibrated, elevator_h_m, mission_mode, parent_event_id, recheck_request_id, synthetic)`
  - `PatrolEvent`：含不可变 `original_capture`、`category`、`sub_category`（区分 `地面脏污`/`地面积水`）、`target_xy_m`、`loc_status (verified|pending_review)`、`loc_method`、`uncertainty_m`、`recheck_pose`、`review`、`work_order`（含多轮 `attempts[]`）、`steps[]`（滨江六步）。
  - `RecheckRequest(request_id, event_id, scene, attempt_no, recheck_pose, target_xy_m, expected_category)`（按 `request_id` 严格幂等）。
  - `RecheckResult(request_id, event_id, attempt_no, capture_id, image_ref, outcome, reason, time_s)`，其中 `outcome ∈ {"still_abnormal", "cleared", "unobservable"}`。
  - `MissionFeedback(run_id, mission_mode, motion_state, active_goal_id, current_occurrence, remaining_occurrences, active_recheck_id, queued_recheck_ids, blockage_reason, safety_latched)`。

### 3.2 `geo.py` — 坐标变换与防跳变 `PoseBuffer`
- 按 `models/omega.xml` 精确建模默认胸前 `chest_d435` 变换链（`base_link -> carriage(elevator_h) -> chest_d435_mount(pitch=+15°) -> chest_d435`），同时支持加载实测标定覆盖矩阵并显式携带 `calibrated: bool` 标志。
- `PoseBuffer`：
  - 每帧位姿绑定 `localization_epoch` 与单调时间戳；
  - `query(t_query)` **绝不跨 `localization_epoch` 插值**；
  - 检出 `stale`（超 `max_age_s`）、`gap`（超 `max_gap_s`）、`epoch_mismatch`、`velocity_jump` 时返回结构化错误而非猜测位姿；
  - 独立支持 `odom + map_correction` 分离模式，避免回环跳变污染短时插值。

### 3.3 `map_planner.py` — 保留基线连通性的安全在线规划器
- **地图对齐与 epoch 防护**：每个地图快照携带 `(map_epoch, origin_xy, resolution, width, height)`。接收新 1 Hz 地图时：
  - 若 `origin` 或尺寸变化，按物理米制坐标重叠区域对齐，或若 `map_epoch` 变化则判定为不兼容变化并**重置临时动态障碍层**，绝不做盲目数组相减；
  - 静态先验障碍的膨胀掩码按 `(map_epoch, radius_m, divisions)` **缓存复用**，仅对局部新增动态障碍增量叠加。
- **连通性保护**：默认维持经仓库验证的 `radius=0.56 m` 与 `divisions=8`（2.5 cm 步长，确保 `examples/mall` 中 `block_06/07` 仅 1.1662 m 的对角缝仍可通行），支持 8 邻域 **Octile 启发式**（严格可采纳且禁止切对角墙）+ 连续线段密采样扫掠碰撞验证（步长 ≤ 2.5 cm），规划失败返回 `START_BLOCKED / GOAL_BLOCKED / NO_PATH / MAP_INCOMPATIBLE` 且不覆盖诊断信息。

### 3.4 `depth_guard.py` — 盲区锁存的 3D 辅助安全监测
- 显式基于相机参数计算近地几何盲区 $x_{\text{blind}}$（默认模型 `1.256 m`）；
- 仅使用原生深度流参数（支持可选 NumPy 向量化加速 + 纯 Python 兼容路径）；
- **帧新鲜度看门狗**：深度帧年龄超过 `max_depth_age_s`（如 0.25 s）直接输出 `FAULT_STALE_DEPTH`（安全侧停机，绝不当作畅通）；
- **盲区锁存逻辑**：若上一时刻在近距警戒区（如 `[x_blind, x_blind + 0.50 m]`）检测到有效障碍，随后该扇区深度突然全空/无效或障碍消失，立即置 **`STOP_BLIND_LATCHED`**，必须由显式清除条件（如倒退验证清空、独立外部雷达确认或人工复位）才可解除；
- 停止距离按 $d_{\text{stop}} = \max(d_{\text{min\_hw}}, v t_{\text{react}} + v^2 / (2 a_{\text{eff}}) + d_{\text{margin}})$ 动态计算。

### 3.5 `mission_fsm.py` — 双正交状态机与唯一执行账本
- **状态正交分离**：`MissionMode ∈ {PATROL, RECHECK}` 与 `MotionState ∈ {IDLE, MOVING, SETTLING, INSPECTING, YIELDING, REPLANNING, BLOCKED_HOLD, FAULT}`。
- **唯一访问账本**：路线中的每个计划停靠生成唯一键 `(run_id, route_index, waypoint_id)`；重复经过 `P2` 不会勾掉未到的 `P3`；滨江支持显式 `is_obstacle_checkpoint=True` 检查点记录。
- **复巡串行化与幂等**：
  - 同一时刻最多 1 个 `active_recheck`；
  - 重复 `request_id` 幂等返回当前状态/结果，不重复排队；
  - 复巡期间收到新复巡请求 → 入 FIFO `recheck_queue`（或按配置返回 `busy`），绝不破坏当前复巡与已挂起的巡检游标。
- **全局安全抑制与过期回调拒收**：
  - 任何运动状态收到安全抑制（含 `RECHECKING` 中遇障）立即切入 `YIELDING`；障碍解除后**精准恢复原 `MissionMode`（复巡回 `RECHECKING`，巡检回 `PATROLLING`）**；
  - 每次下发导航目标分配单调递增 `goal_id`，取消后到达的旧 `goal_id` 完成回调一律丢弃；
  - **无图障碍防死循环**：若 2D 地图未显示障碍但深度安全罩连续触发 `max_replan_retries`（默认 2 次）同路径阻塞，强制进入 `BLOCKED_HOLD(reason="unmapped_3d_obstacle")` 而非无限循环重规划。

### 3.6 `vision_pipeline.py` — 不可变 `CaptureBundle`、按类定制 3D 定位与三态复查
1. **采图即绑定**：抓取瞬间构造不可变 `CaptureBundle`，无论 VLM 1 秒还是 5 秒后返回，均严格按 bundle 内保存的位姿、epoch、任务上下文归属结果。
2. **按类定制 3D 定位**：
   - **未标定守卫**：`bundle.calibrated == False` → 强制 `loc_status = "pending_review"`, `review_reason = "uncalibrated_extrinsics"`（绝不晋升确认坐标）；
   - **`地面脏污或积水`**：不信任异常区域内部反光深度！用周围干地深度拟合局部地平面（或使用已标定地平面 $z=0$），求 bbox 下沿/中心校准射线与地平面交点；若交点超有效距离或斜率/倾角误差超限，降级 `pending_review`；
   - **`杂物堆放` / `通道占用` / `设施外观异常` / `包裹占道`**：前景深度聚类 + IQR 去噪 + 地平面约束（`包裹占道` 额外校验与通道多边形边界的交集，不在通道内不报占道）；
   - **`落水`**：可见光急报通道，直接输出方位角 + 河段编号 + 多帧证据序列，`urgent=True`，**不依赖立体深度，严禁触发向水边靠近**；
   - **`滞留人员`**：基于个体跟踪 ID（空间+外观关联）统计连续停留时长，中间断联超 `max_gap_s` 重置计时，杜绝不同路人接力误报；
   - **`走失儿童`**：满足配置规则时标 `suspected_unattended_child` + `pending_review` 提示人工核查。
3. **不确定度感知去重与非抑制三态复查**：
   - 合并判据采用**联合定位不确定度阈值** $d \le k \cdot \sqrt{\sigma_1^2 + \sigma_2^2 + d_{\text{base}}^2}$（消除 1.0–1.8 m 真空带），且跨 `map_epoch` 不盲目合并；
   - 复查捕获时：仅当视线可见且目标区域未被遮挡时才能根据检测给出 `still_abnormal` 或 `cleared`；若目标区域深度/视觉被遮挡，强制输出 **`unobservable`**（绝不把“没看见”当“已整改”！）；
   - **非抑制原则**：复查期间画面里若同时检出**新的无关类别/远距离异常**，正常走新事件流程上报，不静默丢弃。

### 3.7 `event_store.py` & `console.py` — 持久工单存储与极简联调台
- 事件主键强制作用域隔离 `(scene, event_id)`，彻底防止商圈 `P1` 与滨江 `P1` 串单；
- 完整实现 M02 多轮复查闭环（第 1 次 `still_abnormal` 退回整改 → 第 2 次 `cleared` 销项，首次原图与每次复查图均不可变留存）与 R01 六步流程 + 指定复查；
- C01 评测器输出：**每类 Precision/Recall、每类有效定位覆盖率（防止靠全标 `pending_review` 刷低 RMSE）、真实 vs 合成强制分表、错例清单**。

---

## 4. 验收测试矩阵（16 项对抗故障注入回归测试）

全部在 `tests/test_adversarial_suite.py` 中以确定性纯 Python 自动化验证（不跑重型仿真循环）：
1. 复巡 A 进行中收到复巡 B → 正确排队/拒收，不损毁巡检游标与 A 状态；
2. 丢失 ACK 后重发相同 `request_id` → 严格幂等无重复复巡；
3. 复巡途中出现障碍随后消失 → 全局安全抑制暂停复巡，解除后恢复**复巡**而非误回主巡检；
4. 仅 D435i 可见的悬空/无图障碍 → 有界重试后进入 `BLOCKED_HOLD(unmapped_3d_obstacle)`，不死循环；
5. 巡检途中地图 `origin` / 尺寸变化 → 正确物理对齐或重置临时障碍层，不产生幽灵墙；
6. 采图与推理之间发生回环/epoch 跳变 → 拒绝跨 epoch 插值，旧坐标标失效，保留原图；
7. 积水反光（80% 无效深度 + 20% 错误反射深度）→ 走地平面射线求交而不输出反射假坐标；未标定时强制 `pending_review`；
8. VLM 推理晚 5 秒返回且任务已切点/切模式 → 按 `CaptureBundle` 绑定到原采图上下文，不串单；
9. P2 被重复访问两次而 P3 未到 → 唯一发生账本保证 P3 仍在 `pending`；
10. 复巡视角被遮挡看不到目标 → 返回 `unobservable`，绝不误标 `cleared`；
11. M02 工单经历两次整改复查（首退二销）→ 首次证据图及两次复查图全部可追溯、统计准确；
12. 相机/定位/网络断流 → 看门狗触发明确故障/安全保持，不沿用过期数据；
13. 10 cm 障碍物由 1.4 m 逼近至 1.0 m（进入 D435i 1.26 m 盲区消失）→ 深度安全罩**锁存停车**不误放行；
14. 复查配电柜期间同视野发现新通道占用 → 配电柜归属复查结果，新异常独立建单不被吞掉；
15. 真实 `examples/mall/map.pgm` 0.56 m 半径全路线规划（含 `block_06/07` 窄对角缝）连通且通过连续扫掠碰撞检查；
16. 过期 `goal_id` 迟到完成回调被丢弃 + 商圈 `P1` 与滨江 `P1` 严格隔离不串单。

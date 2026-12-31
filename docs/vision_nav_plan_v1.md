# Omega Robot 视觉导航组详细技术方案（v1 待对抗审核版）

> **适用范围**：广东具身智能应用场景揭榜巡回大赛（广州天河站）——赛题 3（商圈智慧巡检）、赛题 4（滨江智慧巡检）  
> **负责模块**：视觉导航组（对应 `docs/roles.md` 中 **B 岗：自主导航与复巡 B01–B05** 与 **C 岗：视觉识别与异常定位 C01–C05**）  
> **编写日期**：2026-12-30  
> **核心原则**：在**零硬件约束**的前提下，先完成所有算法、状态机、3D 定位、去重关联、接口契约、联调看板与 HPC4 仿真验证套件；硬件与组委会待确认项通过可插拔适配器（HAL）与配置化参数完全隔离，确保 12/31 摸底后可直接接入、1/4 统一进展前全链路可验收。

---

## 1. 竞赛计分对齐与现实约束边界

### 1.1 视觉导航承担的赛题分数与验收基线
根据仓库 `README.md` 与 `docs/roles.md`：
- **赛题 3（商圈智慧巡检）**：直接承担 **自主巡查与避障（20 分）+ 四类异常识别定位（20 分）**，并向上支撑 **复核工单与复巡（20 分）**、**安全连续运行（20 分）**。
- **赛题 4（滨江智慧巡检）**：直接承担 **巡检通行（30 分）+ 异常识别（30 分）**，并向上支撑 **上报闭环与指定复查（25 分）**。
- **工程硬性验收条线**：覆盖 `docs/roles.md` 的 **B01–B05**（建图定位、全点防漏、动态避障与重规划、指定复巡续巡、滨江不跳点）与 **C01–C05**（样本与误漏报台账、商圈四类异常、滨江三类异常、目标 3D 定位与待复核降级、去重与复查留底）。

### 1.2 现有硬件实情与约束隔离矩阵
结合目前已知的实车硬件状态：
- **底盘**：松灵轮式平台配双单线激光雷达；**底盘闭源未提供底层二开**，扫描栅格地图以 **1 Hz** 传输至上位机。
- **视觉传感器**：胸部主相机 **RealSense D435i**（固定在滑架上方，俯角约 15°）；双臂末端各装 1 只 **RealSense D405**（7–50 cm 近距高精度被动双目 RGB-D）。

| 类别 | 无约束、本阶段 100% 完成 | 被约束、通过 HAL/配置隔离（待确认后接入） |
| :--- | :--- | :--- |
| **导航与状态机** | `PoseBuffer` 时序查验、任意原点 `map.yaml/pgm` 加载、1 Hz 地图差分障碍检测、8 邻域代价图 A\* 在线重规划、路径抽稀、全点防漏与中断/指定复巡状态机、滨江不跳点流程 | 松灵底盘真实通讯协议（ROS 2 / 私有 SDK）、底盘控制模式（高层目标点 vs `cmd_vel`）、位姿实际刷新率、室外双单线底盘定位退化摸底 |
| **3D 安全与视觉** | D435i 深度图转 `base_link` 3D 安全罩（补单线雷达悬空/低矮盲区）、VLM 双后端识别框架（云端 API / 本地 VLM / Mock）、商圈 4 类 + 滨江 4 候选规则与滞留时序跟踪、像素+深度→地图 3D 反投影、时空去重与复查图绑定、C01 误漏报评测器 | D435i/D405 实车标定内外参、车载计算平台算力（是否 Thor）及赛场联网状态（决定云端还是本地 VLM）、是否开放单臂接口触发 D405 近距精检 |
| **联调与验证** | 四组接口契约、兼容 `tools/event_demo.py` 的本地服务与轻量调试看板、纯 Python 单元测试、**HKUST-GZ HPC4 多核 CPU 批处理仿真与 MuJoCo 离屏渲染脚本** | 组委会对赛题 4 轮式 Omega 参赛资格、走失/滞留官方触发阈值、定位误差容差、真实赛场 SLAM 建图与现场光照微调 |

> **仿真算力策略**：严格**不在本地跑重型仿真循环**。本地仅运行毫秒级纯 Python 单元测试；大规模 2D 动态闭环压测与 MuJoCo CPU 离屏渲染（RGB + Depth 真值验证）统一打包为 Slurm 作业，待接通校园网/VPN 后提交至 HKUST-GZ HPC4 多核 CPU 集群执行。

---

## 2. 系统总体架构与目录规划

在 `omega-robot-patrol` 仓库中新增模块化 Python 包 `src/patrol_vn/`（不破坏现有 `tools/` 与 `models/`），核心算法层仅依赖 **Python 标准库（+ 可选 `numpy`）**，保证在 macOS、HPC4 Linux、Jetson AGX Thor 上零依赖冲突运行：

```text
omega-robot-patrol/
├── docs/
│   ├── vision_nav_plan_v1.md        # 本技术方案（对抗审核输入）
│   └── interface_contract.md        # 四组联调接口契约（A/B/C/D/E/F 对齐）
├── src/patrol_vn/
│   ├── core/
│   │   ├── schemas.py               # 统一数据模型、单位制校验、event_demo.py 兼容导出
│   │   ├── transforms.py            # SE(2)/SE(3) 刚体变换、光学坐标系转换、滑架高度补偿
│   │   └── pose_buffer.py           # B01：时间戳位姿环形缓冲、插值、过期/跳变检测
│   ├── nav/
│   │   ├── grid_map.py              # 任意 origin/resolution PGM/YAML 加载 + 1 Hz 地图差分与 TTL 滤波
│   │   ├── planner.py               # 升级版在线重规划：距离场惩罚 + 8 邻域 A* + 视线抽稀 + 诊断码
│   │   ├── depth_safety.py          # D435i 3D 前向安全罩（去地面 + 扇区最近障碍 + 滞回状态）
│   │   ├── patrol_fsm.py            # B02–B05：全点巡查、动态让行/绕行、无路保单、压栈指定复巡
│   │   └── adapters.py              # 底盘 HAL 抽象（GoalNavAdapter / VelocityAdapter / MockAdapter）
│   ├── vision/
│   │   ├── taxonomy.py              # 赛题 3/4 类别词典、主类归一（脏污/积水）、安全分级与派单映射
│   │   ├── detector.py              # 可插拔识别器（OpenAI兼容 VLM / 本地 VLM / MockReplay）
│   │   ├── temporal_rules.py        # 滨江“滞留人员”跨帧跟踪计时、“走失儿童”规则过滤、不确定度二次触发
│   │   ├── localizer.py             # C04：bbox 中值深度 + IQR 滤波 -> 地图 3D 目标坐标 + pending_review 降级
│   │   ├── deduplicator.py          # C05：时空聚类去重 + 复查图绑定原事件（保留首次原图）
│   │   └── evaluator.py             # C01：样本清点、合成/实测隔离、FP/FN 误漏报台账自动生成
│   ├── bridge/
│   │   ├── pipeline.py              # 视觉导航端到端编排器（连接 nav + vision + storage）
│   │   ├── event_store.py           # 原子持久化、去重防串单（scene+id）、兼容 event_demo.py 导出
│   │   └── web_console.py           # 标准库 HTTP 轻量联调看板（在 E 岗待定期间直接可演示闭环）
│   └── sim/
│       ├── cpu_grid_sim.py          # 轻量 2D 闭环场景回放器（模拟 1 Hz 封路/行人/复巡指令）
│       └── mujoco_offline_eval.py   # HPC4 用：MuJoCo CPU 离屏渲染 RGB+Depth 验证 3D 定位误差
├── scripts/hpc4/
│   ├── setup_env.sh                 # HPC4 虚拟环境初始化（mujoco + numpy）
│   ├── run_cpu_suite.slurm          # HPC4 Slurm 多核 CPU 批量压测与渲染脚本
│   └── sync_and_submit.sh           # 一键同步代码至 hpc4 并提交/回收结果脚本
└── tests/                           # 纯 Python 快速单元测试（不跑仿真循环，秒级验收）
```

---

## 3. 核心模块详细技术设计

### 3.1 坐标、单位制与数据契约（`core/`）
1. **统一单位制**：长度一律 **米（m）**，时间一律 **单调秒/Unix 秒（s）**，角度一律 **弧度（rad，归一化至 $[-\pi, \pi]$）**。所有外部角度输入（如点位表度制）必须在入口显式转换。
2. **三类位姿严格区分**（回应 `docs/robot.md` 硬要求）：
   - `base_pose = (x, y, yaw, ts)`：拍图瞬间机器人在 `map` 系下的底盘位姿；
   - `target_xy_m = (tx, ty)`（附 `target_z_m` 与 `uncertainty_m`）：异常目标本身在 `map` 系下的真实位置；
   - `recheck_pose = (rx, ry, ryaw)`：后续复巡允许安全停车并再次拍到目标的观察位姿。
   - **禁止**在缺深度或外参缺失时将 `base_pose` 写入 `target_xy_m`；必须置 `target_xy_m = None`, `loc_status = "pending_review"`, `review_reason = "<明确原因>"`。
3. **事件与工单 Schema 向前兼容 `tools/event_demo.py`**：
   - 保留 `id`, `synthetic`, `category`, `location: {scene, waypoint, offset_xy_m}`, `time_s`, `image`, `review`, `steps`；
   - 新增结构化字段：`sub_category`（区分 `地面脏污` vs `地面积水`）、`target_xy_m`、`base_pose`、`recheck_pose`、`loc_status`、`confidence`、`source_sensor`、`map_version`、`observation_count`、`recheck_images[]`；
   - 导出模块提供 `export_event_demo_compat()`，可一键生成通过原仓库 `event_demo.validate()` 结构的兼容包，实现与未来 E 岗前后端零摩擦对接。
4. **合成与实测硬隔离**：所有数据结构和评测报告强制携带 `synthetic: bool`，评测器拒绝把 `synthetic=True` 与 `synthetic=False` 混算指标。

### 3.2 时间戳位姿缓冲（`core/pose_buffer.py`，对应 B01）
- 维护按时间戳单调递增的环形队列（默认保留最近 30 秒，容量 3000 帧）。
- 提供 `query(t_query, max_age_s=0.5, max_gap_s=0.25)`：
  - 若 `t_query` 落在相邻两帧 `[t0, t1]` 且 `t1 - t0 <= max_gap_s`：对 `(x, y)` 线性插值，对 `yaw` 做最短弧角插值；
  - 若 `t_query` 略晚于最新帧但在 `max_age_s` 内：返回带 `status="extrapolated_recent"` 或 `stale` 标记；超过 `max_age_s` 返回 `status="stale"` 报错；
  - **跳变守卫**：相邻两帧等效线速度超过 `max_speed_mps`（如 3.0 m/s）或角速度超过 `max_yaw_rate`（如 4.0 rad/s）时标记 `jump_detected`，供上层停止定位写库并触发安全降级（应对滨江室外双单线底盘飘移！）。

### 3.3 1 Hz 动态栅格地图差分与在线重规划（`nav/grid_map.py`, `nav/planner.py`，对应 B02/B03/B05）
现有 `tools/plan.py` 存在四个致命短板，本方案全部根治：
1. **支持真实 SLAM 地图元数据**：移除原脚本 `origin == [0, 0, 0]` 的硬编码，完整支持任意 `origin = [ox, oy, oyaw]`、任意 `resolution`、三态占用阈值（`occupied_thresh`, `free_thresh`, `negate`），并把未知区域（unknown）默认视为不可通行障碍，提供 `world_to_grid` / `grid_to_world` 往返一致性自检。
2. **1 Hz 地图差分与防抖滤波**：
   - 将静态先验地图 `static_occ` 与松灵底盘每秒上报的 1 Hz 实时栅格 `live_occ` 逐格比对；
   - 对新增动态占用格维护**确认计数 + TTL 寿命**（例如连续 2 帧确认才写入临时封路层，清除后保持 `ttl_s = 3.0s` 衰减），避免单线雷达单帧噪点或路过行人引起全局路径高频来回震荡。
3. **升级规划算法（距离场惩罚 + 8 邻域 A\* + 视线抽稀）**：
   - 保留可调保守包络半径（默认 `0.56 m`，实车测量后可配）并做精确障碍膨胀；
   - 在自由空间内计算简易距离场惩罚（贴近障碍边距 0.25 m 内附加软代价），引导机器人尽量走走廊中线而非擦墙；
   - 8 邻域 A\*（直线代价 1，对角代价 $\sqrt{2}$，且禁止切角穿过对角障碍），搜索后用**无碰撞视线剪枝（Line-of-Sight Shortcut）**抽稀拐点，再按固定步长（如 0.10 m）重采样输出参考轨迹；
   - 规划失败时返回结构化诊断结果（`START_BLOCKED` / `GOAL_BLOCKED` / `NO_PATH` / `OUT_OF_BOUNDS`），绝不覆写旧有效路径。

### 3.4 胸部 D435i 前向 3D 安全罩（`nav/depth_safety.py`，弥补双单线雷达盲区）
由于双单线雷达只扫描单一水平高度，且松灵地图仅 1 Hz，动态安全与悬空障碍防护由胸部 D435i（30 Hz）承担：
1. **快速下采样 3D 投影**：对对齐深度图做步长采样（如 4×4 或 8×8，纯 CPU 单帧耗时 < 5 ms），剔除无效深度（`<= 0.25 m` 或 `>= 3.5 m`），经内参反投影并通过外参 `T_base_cam(elevator_h)`（含 -15° 俯角）转换到 `base_link` 坐标系。
2. **高度带通滤波 + 噪点抑制**：
   - 仅保留高度 $z \in [0.08\text{ m}, 1.65\text{ m}]$ 的点（自动滤掉地面与高空吊顶），并剔除机身自遮挡区域（如双臂收拢包络箱内点）；
   - 按 2D 粗网格（0.10 m）做最小点数门限过滤（如每格 $\ge 5$ 点才算有效障碍），消除深度边缘飞点。
3. **三扇区安全分级 + 滞回防抖**：
   - 划分左（$+15^\circ \sim +45^\circ$）、中（$-15^\circ \sim +15^\circ$）、右（$-45^\circ \sim -15^\circ$）扇区，计算各扇区最近障碍距离 $d_{\min}$；
   - 距离 `< d_stop`（如 0.65 m，且连续 2 帧）→ `STOP_OBSTACLE`；`< d_slow`（如 1.35 m）→ `SLOW`；解除需满足 `> d_stop + hysteresis`（如 0.85 m）且持续 3 帧，防止临界点反复启停。

### 3.5 巡检与指定复巡状态机（`nav/patrol_fsm.py`，对应 B02/B03/B04/B05）
1. **严格点位账本（B02 防漏点 / B05 不跳点）**：
   - 维护 `planned_ids: list[str]`、`visited_records: list[VisitRecord]`、`visited_set: set[str]`、`pending_ids: list[str]`；
   - 只有当机器人满足**位置误差 $\le \epsilon_{xy}$ 且朝向误差 $\le \epsilon_{\theta}$ 且停稳持续 $\ge t_{\text{settle}}$** 时，才将当前目标从 `pending_ids` 移入 `visited_set`；重复途经某点只追加日志，绝不减少未访问点计数。
2. **全工况状态转移**：
   - `PATROLLING` → 收到 D435i `STOP_OBSTACLE` 或底盘受阻 → `YIELDING`（发暂停/让行指令并计时）；
   - 若在 `yield_timeout_s`（如 5 s）内清空 → 回到 `PATROLLING`；
   - 若超时仍受阻或 1 Hz 地图检测到当前路段被占 → `REPLANNING` 调用在线规划器绕行；
   - 若重规划返回 `NO_PATH` / `GOAL_BLOCKED` → 进入 `BLOCKED_HOLD`（**安全停车、保留 `pending_ids` 未完任务、记录阻断原因**）；持续监听 1 Hz 地图变化，一旦走廊重开自动恢复 `REPLANNING -> PATROLLING`！
3. **指定复巡压栈/弹栈（B04 核心）**：
   - 在任何非故障状态下收到 `RecheckRequest(event_id, recheck_pose, target_xy_m, scene)`：
     1. 将当前主巡检进度压栈 `saved_stack.push(current_target, pending_ids)`；
     2. 切入 `RECHECKING` 状态，规划前往 `recheck_pose`；
     3. 若 `recheck_pose` 被完全封死，记录 `recheck_status="unreachable"` 及具体原因并回报给 E 岗，按策略自动弹栈继续原任务；
     4. 到达 `recheck_pose` 停稳后，触发 `INSPECTING(mode="recheck", parent_event_id=event_id)` 拍复查图并上报；
     5. 复查完毕自动弹栈恢复原 `pending_ids` 继续巡检，**无跳点、无丢点**。
4. **双模式底盘 HAL 适配（`nav/adapters.py`）**：
   - `GoalNavAdapter`：针对松灵闭源仅支持“发目标点/取消/暂停”的情况，按路径关键拐点分段下发目标点，由上位机 3D 安全罩随时 `pause/cancel`；
   - `VelocityAdapter`：若明天摸底发现开放速度控制，则交由运控组 D 岗做纯追踪/轨迹跟踪；
   - `MockChassisAdapter`：用于纯 CPU 闭环与单元测试。

### 3.6 视觉异常识别、规则复核与双层感知（`vision/detector.py`, `vision/temporal_rules.py`，对应 C02/C03）
1. **双后端可插拔架构（兼顾准确度与断网风险）**：
   - 统一 `BaseDetector.detect(frame, scene, active_categories) -> list[RawDetection]`；
   - **后端 1：`OpenAICompatibleVLMDetector`**（同时支持云端 API 及 Jetson Thor 本地 `vLLM/Ollama` 部署的 `Qwen2.5-VL` 等开源 VLM，仅切换 `base_url` 与 `model`！）：采用严格 JSON Schema 提示词，强制返回 `category`, `sub_category`, `bbox_xyxy_norm`, `confidence`, `evidence_text`, `needs_closeup`；
   - **后端 2：`MockReplayDetector`**（读离线标注/规则触发，供纯 CPU 联调与回归测试零费用、确定性运行）。
2. **严格对齐两赛题类别与归一化规则**：
   - **赛题 3（商圈）**：`通道占用`、`杂物堆放`、`地面脏污或积水`（子标签强制区分 `地面脏污` / `地面积水` 以验证覆盖率，主类统一上报 `地面脏污或积水`）、`设施外观异常`；
   - **赛题 4（滨江）**：候选集 `包裹占道`、`滞留人员`、`落水`、`走失儿童`（支持配置文件按组委会抽选动态启用 3 类）。
3. **非单帧外观类异常的规则守卫（应对 C03 硬要求）**：
   - **滞留人员**：通过 `TemporalRuleEngine` 对同一地图区域（半径默认 1.5 m）内持续观测到的人员建立追踪轨迹，**只有连续停留时长 $\ge T_{\text{loiter}}$（默认 15 s，可配）** 才升格为有效异常事件，杜绝把正常路人误报成滞留；
   - **走失儿童**：结合规则检查（识别为儿童 + 周围安全半径内无陪同成人 + 持续帧确认 $\ge N$ 帧），任何一项证据不足时自动标 `loc_status/review_status = "pending_review"` 并写明原因，不武断告警。
4. **不确定性二次复核与 D405 钩子**：
   - 当检测置信度处于灰区 `[0.45, 0.72)` 时，请求状态机微调朝向/重拍一帧做双视角一致性核对；
   - 预留 `CloseupProbeHook`：若后续运控开放单臂，调用臂端 D405 抵近 20–40 cm 精拍，并附加 D405 近距深度阶跃判据（如配电柜门缝深度差）。

### 3.7 像素 → 地图 3D 目标定位（`vision/localizer.py`，对应 C04）
严格按 `docs/robot.md` 变换链 `map -> base_link -> carriage(elevator_h) -> camera_optical` 实现：
1. 根据采图时间戳 `frame.timestamp_s` 调用 `PoseBuffer.query(t_img)` 获取 `base_pose`；若 `status != "ok"`，立即降级 `pending_review(reason="pose_unavailable_or_stale")`；
2. 对检测 `bbox` 向内收缩 30% 取中心 ROI（避开背景像素穿透），过滤无效深度（`0`、`NaN`、超出传感器有效量程：D435i `[0.30, 5.0]` m / D405 `[0.07, 0.55]` m）；
3. 对有效深度集合做 **IQR 四分位距去噪** 后取中值深度 $Z_c$（若有效像素占比 `< 15%`，降级 `pending_review(reason="insufficient_valid_depth")`）；
4. 针孔反投影得光学系三维点：
   $$X_{\text{opt}} = \frac{(u - c_x) Z_c}{f_x}, \quad Y_{\text{opt}} = \frac{(v - c_y) Z_c}{f_y}, \quad Z_{\text{opt}} = Z_c$$
5. 转换至相机标准右手系（前 X / 左 Y / 上 Z）→ 乘随滑架高度更新的 `T_base_cam(elevator_h)` → 乘 `T_map_base(x, y, yaw)` → 得异常目标在地图系中的真实坐标 `(target_x, target_y, target_z)` 与相对最近航点的 `offset_xy_m`；
6. 若外参标记为 `calibrated=False`，结果显式携带 `calibration_warning=True`（防止拿建模估计外参冒充实测精度）。

### 3.8 事件时空去重与复查关联（`vision/deduplicator.py`，对应 C05）
1. **去重策略**：
   - 新异常在 `(scene, category)` 相同的前提下，若与现有未关闭事件的 `target_xy_m` 距离 $\le d_{\text{merge}}$（默认 1.0 m）且时间差 $\le \Delta t_{\text{merge}}$（默认 120 s），合并为同一事件：不新建 ID、不重复派单，仅累加 `observation_count`、更新 `last_seen_s`，并在新帧置信度更高且清晰度更好时更新代表图；
   - 若定位为 `pending_review`（无精确 `target_xy_m`），退化为 `(scene, waypoint, category)` + 短时间窗去重，避免刷屏；
   - 距离大于分离阈值（如 $\ge 1.8$ m）的相邻同类异常明确拆分为两条独立事件。
2. **复查绑定策略**：
   - 当巡检处于 `RECHECKING(parent_event_id)` 模式时，检测结果无论是否仍有异常，**一律不创建新事件**，而是作为新一条 `RecheckRecord(time_s, image, still_abnormal, confidence, target_xy_m)` 追加到 `parent_event_id` 的历史数组中，**严格保留首次证据原图与原始时间戳不被覆盖**。

### 3.9 样本评测器与轻量联调看板（`vision/evaluator.py`, `bridge/web_console.py`）
- **C01 自动评测台账**：读取标注集清单与检测输出，自动按类别统计样本数、TP/FP/FN、定位误差（若提供 GT 坐标）、错例图片索引，并输出 Markdown 验收报告，强制区分 `synthetic` 与 `real`。
- **轻量联调看板（兜底待定的第 4 方向前后端）**：用 Python 标准库 `http.server` + 单文件 HTML 提供：事件列表（防商圈/滨江 P1 串单）、人工确认/改判/误报按钮、一键下发指定复巡指令、初检图 vs 复查图并排对照、成单数/整改数/销项率实时统计。

---

## 4. HPC4 远程 CPU 验证与本地验收策略

1. **本地（绝不跑仿真）**：仅跑 `python3 -m unittest discover -s tests`，覆盖坐标系变换、位姿插值/过期/跳变、1 Hz 地图差分、8 邻域 A\* 绕行与不可达诊断、D435i 安全罩过滤、全点防漏/中断复巡状态机、3D 像素反投影误差、时空去重与复查留底、事件 Schema 校验（总耗时 < 2 秒）。
2. **HKUST-GZ HPC4 多核 CPU 集群（接通校园 VPN 后一键跑）**：
   - 作业 1（多核并发 2D 动态压测）：在 32 核 CPU 上并行跑 100 组随机封路、动态行人横穿、双路禁行、随机事件中断复巡的压力测试，验证 0 碰撞、0 漏点、0 跳点、100% 恢复；
   - 作业 2（MuJoCo CPU 离屏渲染闭环）：加载 `models/omega.xml` + `mall/river` 场景，用 `mujoco.Renderer` 渲染 `chest_d435` 彩色图与深度图，端到端测试 `depth_safety` 与 `TargetLocalizer` 对已知障碍物体的地图坐标反投影误差（目标 RMSE < 5 cm）。

---

## 5. 验收清单（对照 `docs/roles.md`）

| 角色条款 | 对应代码模块 | 自动化验收标准 |
| :--- | :--- | :--- |
| B01 建图与定位 | `core/pose_buffer.py`, `nav/grid_map.py` | 栅格↔地图往返零误差；时间戳插值误差 < 1 cm；过期/跳变 100% 检出 |
| B02 商圈全点巡查 | `nav/patrol_fsm.py` | 全点到达记录完整；人工注入重复过点时未到点仍保留在 `pending_ids` |
| B03 动态避障 | `nav/depth_safety.py`, `nav/planner.py`, `nav/patrol_fsm.py` | 行人让行 0 碰撞；封路触发绕行；全封进入 `BLOCKED_HOLD` 保留任务且解封续巡 |
| B04 指定复巡 | `nav/patrol_fsm.py` | 中断压栈→返观察位→回传复查→弹栈续巡；观察位封死准确返回不可达原因 |
| B05 滨江通行 | `nav/patrol_fsm.py` | 4 点 + 2 处障碍 + 终点无跳点，处置暂停恢复不丢点 |
| C01 样本与判据 | `vision/evaluator.py` | 输出分类样本数、误报/漏报统计与错例集，合成/实测强制分表 |
| C02 商圈四类异常 | `vision/taxonomy.py`, `vision/detector.py` | 四类全覆盖，脏污与积水分子标签统计、主类归一，含正常对照不误报 |
| C03 滨江可见光识别 | `vision/temporal_rules.py`, `vision/detector.py` | 候选类可配，滞留人员需跨时间窗确认，走失规则证据不足标 `pending_review` |
| C04 抓拍与定位 | `vision/localizer.py` | 像素+深度→地图真坐标误差 < 5 cm（仿真真值）；缺深度/位姿过期标待复核，绝不填车体坐标 |
| C05 去重与复查 | `vision/deduplicator.py`, `bridge/event_store.py` | 连续多帧只报 1 单；相邻目标拆单；复查图绑定原事件且保留首次证据图 |

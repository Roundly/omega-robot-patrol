# 四组联调接口契约与 12/31 真机决策门清单

> **目的**：冻结仿真组（lyy, ssy）、视觉导航组（cyj, syg, ljy）、运控/真机部署组（syg, cyj）以及报表前后端组（待定）之间的最小共享接口，并列出 12 月 31 日 16:00 前必须拍板的真机摸底清单。

---

## 一、12 月 31 日 16:00 真机决策门清单（交 syg / cyj 实测填回）

以下 8 项决定最终真机架构选型，请在 12/31 16:00 前逐项确认实测结果：

| 序号 | 必须核实的真机问题 | 为什么是架构生死线 | 实测结论（待填） |
| :---: | :--- | :--- | :--- |
| **1** | 松灵底盘到底开放了哪些控制接口？（仅高层目标点导航？还是 `cmd_vel` 速度控制？取消/暂停是否同步生效？） | **只能选唯一运动所有权**，决定由底盘原生跑局部避障还是由 D 岗接管连续控制 | `[ ] 目标点  [ ] cmd_vel  [ ] 其他:` |
| **2** | 下发主机指令、取消或恢复后，底盘原生双单线雷达避障是否仍然生效？ | 防止主机与底盘抢控制权或避障失效 | `[ ] 生效  [ ] 失效  [ ] 待测` |
| **3** | 1 Hz 地图和车体位姿的协议、消息格式、位姿实际频率（Hz）、时间戳来源及定位质量/回环标志？ | 决定能否停稳采图、是否跨回环插值以及 1 Hz 地图是否需要坐标配准 | `协议: ____  位姿Hz: ____` |
| **4** | 建完赛场地图后，松灵底盘是否支持**冻结静态地图（纯定位模式）**？ | 若可冻结地图，可彻底避免 SLAM 扩边与回环污染事件坐标 | `[ ] 支持  [ ] 不支持` |
| **5** | 整机实测外轮廓（含双臂收拢与夹爪）、制动距离及**独立物理急停**响应时间？ | 胸前 D435i 有 1.26 m 近地盲区，软件暂停不能替代安全级急停 | `外接半径: ___m  制动: ___m` |
| **6** | 胸前 D435i 与腕部 D405 的真实型号、可用流配置、标定内参及相对 `base_link` 实测外参 `(x, y, z, pitch)`？ | 未标定 1° 俯角误差在 3 m 处会带来 ~17 cm 纵向定位误差 | `已标定: [ ] 是  [ ] 否` |
| **7** | 车载算力平台型号（是否 Jetson AGX Thor）、OS/ROS2/Python 版本及**比赛现场是否允许公网调用 VLM API**？ | 决定视觉走云端 VLM API 还是 Thor 本地量化 VLM | `算力: ____  公网: [ ] 可 [ ] 否` |
| **8** | **组委会答复**：赛题 4（滨江，题面写机器狗）是否允许轮式 Omega 参赛？滨江走失/滞留官方判定标准是什么？ | 决定 1/1–1/4 的投入优先级与滨江规则参数 | `资格: [ ] 确认可赛 [ ] 否 [ ] 待复` |

---

## 二、冻结跨组数据契约（1 月 4 日联调统一口径）

> **全局单位约定**：位置一律 **米（m）**、时间一律 **秒（s）**、航向一律 **弧度（rad，`[-pi, pi]`）**。所有数据结构与顶层上报/复巡载荷强制携带 `synthetic: bool`（人工复核与滨江步骤在未显式传入时校验或继承所属事件的同源标记，严禁跨源混用），严禁把合成测试结果混入真机实测指标。

### 2.1 导航 ↔ 运控/真机（B ↔ D/F）
1. **位姿输入 `PoseSample`** 使用 `{timestamp_s, x_m, y_m, yaw_rad, localization_epoch, frame_id: "map", synthetic, odom_pose?: {x_m, y_m, yaw_rad}, quality_ok: bool, unwrapped_yaw_rad?}`。连续航向轨迹用 `geo.wrap_pose_sample()` 接入，保留原值用于角速度检查。
2. **地图输入 `MapSnapshot`** 使用 `{scene, map_id?, map_epoch, revision, timestamp_s, resolution_m, width, height, origin: [ox, oy, oyaw], coverage_mode: "full"|"partial", data_encoding, static_frozen: bool, synthetic}`。场景、地图标识和纪元须与底图一致。每次更新的版本号和时间戳均须严格递增。局部图只能清除实际覆盖范围内的动态障碍。
3. **观察位点表 `ObservationPose`**：`{waypoint_id, scene, x_m, y_m, yaw_rad, settle_xy_m, settle_yaw_rad, settle_time_s, is_obstacle_checkpoint, synthetic}`
4. **单所有权控制指令 `MotionCommand`**：`{goal_id, command_type: "GOTO"|"PAUSE"|"CANCEL"|"RESUME", target_pose?, path_xy?, max_speed_mps, issued_at_s, synthetic}`
5. **执行反馈 `MotionStatus`**：`{goal_id, state: "ACK"|"MOVING"|"SUCCEEDED"|"CANCELLED"|"ABORTED"|"STOPPED", standstill_verified: bool, timestamp_s, synthetic, reason?}`

调用 `on_status(status, received_at_s=...)`、`observe_pose(pose, received_at_s=...)` 和 `finish_recheck(result, now_s=...)` 时传入本地单调时钟的接收时刻；若已配置 `clock` 或任务已与实时 `time.monotonic()` 对齐，截止时间与新鲜度判定一律取显式接收时刻与当前实时单调时钟的较大值（同时按接收时刻是否早于先前已处理的本地时刻区分历史乱序回调，避免获取锁期间微秒级时钟推进误拒新鲜实时回调；被拒收的历史回调不得清除已建立的实时对齐；已建立或偏离主机单调时钟的仿真回放不得被主机开机时长误对齐），否则沿用最近一次本地时刻。测量和证据时间戳不能推进任务时钟。所有状态迁移入口（含 `replan()`、`request_recheck()`、`finish_recheck()`、`drain_commands()` 以及 `EventStore`/HTTP 任意写入口的持久化故障抑制/恢复与地图失效）在配置可信时钟（无论绑定在 `MissionFSM`、`EventStore` 还是 HTTP 服务上）或已与实时单调时钟对齐时，均在实际提交/放行时刻（`replan()` 须在路径物化与校验完成之后，`EventStore`/HTTP 须在获取 `mission_lock` 之后，滨江 `GOTO` 在 `drain_commands()` 放行前须复验位姿新鲜度）采样可信单调时钟并与显式 `now_s` 取较大值，防止规划耗时、锁竞争或 `fsync` 延迟回溯取消时刻、绕过超时截止时间或放行过期滨江指令。回调到达时先检查截止时间，积压超过 `status_timeout_s` 的状态不能刷新心跳。适配层序列化 `MotionStatus.timestamp_s` 与 `RecheckResult.time_s` 时须保留完整 IEEE-754 float64 或未截断的原始 binary32 数值（不得经短十进制四舍五入截断）；对任意正时间戳区间内落在 binary32 网格上的非显式 float64 值均按 `[t - half_ulp, t + half_ulp]` 保守区间比较，不设 1024 s 下限豁免。

取消后，原目标进入 `CANCEL_PENDING`。同一目标的 `STOPPED`、`CANCELLED` 或 `ABORTED` 必须携带 `standstill_verified=True`，其最早可能采样时刻 `t - half_ulp` 不得早于取消请求，且必须严格晚于取消前已见状态及取消后被拒状态的最晚可能采样时刻 `t + half_ulp`。状态机按 `goal_id` 持续保留全部已取消及正常完成目标的审计记录（按最早可能停稳时刻记录）：若任意已退役目标在停稳区间或更晚时刻（`motion_latest >= standstill_earliest`）再次报出 `MOVING`/未验证状态，尚未发出后续目标的取消目标须撤销停稳接收、按原取消时刻恢复 `CANCEL_PENDING` 并继续超时升级；已发出后续目标或已正常完成的目标须立即触发 `FAULT/ESTOP_ESCALATION`。超时进入 `FAULT` 并登记 `ESTOP_ESCALATION`。执行中的目标在同一时间区间出现运动/未验证证据（含乱序未验证 `ACK`、`MOVING`、`SUCCEEDED(False)`、`STOPPED(False)`）与停稳证据时，运动/未验证证据优先；无论乱序未验证反馈与静置位姿谁先到达，任何早于或等于已知运动/未验证时刻的位姿均不得开启静置计时，须从最新停稳时刻之后重新计满 `settle_time_s`；活跃目标在整个生命周期内保留首次停稳时间戳与首次容差内静置位姿时间戳（不受有序/乱序运动撤销或静置重启清除），无论终态失败、插队运动、停稳反馈或静置位姿按何种顺序到达，任何落在首次停稳或首次静置位姿较早边界及之后的乱序 `ABORTED`/`CANCELLED` 均立即触发 `CONTROLLER_FAULT` 并取消当前目标。

集成控制器用 `store.mission_lock` 串行化任务回调，用 `store.drain_commands()` 取指令。账本读写须在释放该锁后调用，以便存盘期间仍能派发 `CANCEL`。

各安全来源分别调用 `inhibit(reason, source=...)` 和 `clear_inhibit(source)`。`release_hold()` 默认只解除 `MAP_BLOCKED`。尚有抑制时禁止下发 `GOTO`。滨江任务启动前须提供围栏及新鲜的起点位姿，真机还须明确设置 `river_approved=True`。

真机调用 `DepthGuard.reset(confirmation, now_s=...)` 时须显式传入复位当下的可信单调时钟读数，省略将抛出 `ValueError`。复位后只接受采集时刻严格晚于复位时间、历史帧时间、最近接收时间和看门狗时间的帧。仿真可省略复位时间，仍保留其他时间限制。

`VisionPipeline` 对每条紧急事件独立调用 `on_urgent`。回调异常会写入日志并累加 `urgent_callback_failures`，同步和异步路径都会继续通知其余事件，并在 `VisionResult` 中保留全部紧急事件。

### 2.2 仿真 ↔ 视觉导航（A ↔ B/C）
仿真组（lyy, ssy）输出验证样例时，每张渲染图须配套一条 JSON 元数据：
```json
{
  "capture_id": "sim_mall_0001",
  "synthetic": true,
  "scene": "mall",
  "waypoint_id": "P2",
  "timestamp_s": 12.5,
  "rgb_path": "images/sim_mall_0001_rgb.png",
  "depth_path": "images/sim_mall_0001_depth.npy",
  "base_pose": {"x_m": 5.7, "y_m": 6.1, "yaw_rad": 0.0},
  "elevator_h_m": 0.60,
  "camera_name": "chest_d435",
  "intrinsics": {"fx": 608.0, "fy": 608.0, "cx": 320.0, "cy": 240.0, "width": 640, "height": 480},
  "gt_annotations": [
    {"category": "设施外观异常", "sub_category": "配电柜门未闭", "surface_xyz_map_m": [6.8, 6.1, 0.9], "state": "abnormal"}
  ]
}
```
> 注意：真值位置请导出**可见前表面坐标 `surface_xyz_map_m`**，避免与障碍物几何中心对比产生米级伪误差。

### 2.3 视觉导航 ↔ 前后端与工单（B/C ↔ E，暂由视觉导航提供极简兜底台）
1. **事件上报 `POST /api/events`**（幂等键：`scene + event_id`）：
   - 保留 `id, synthetic, category, sub_category, location: {scene, waypoint, offset_xy_m}, time_s, image`；
   - 新增：`target_xy_m, loc_status ("verified"|"pending_review"), loc_method, review_reason, recheck_pose, confidence, map_epoch, original_capture, review, work_order, steps`。
2. **人工复核 `POST /api/events/{scene}/{event_id}/review`**：
   - `decision ∈ {"确认", "改判", "误报"}`，改判保留原类别 `original_category` 与新类别 `category`，有效事件自动创建工单。
3. **发起指定复巡 `POST /api/rechecks`**（幂等键：`request_id`）：
   - `{request_id, event_id, scene, attempt_no, recheck_pose, target_xy_m, expected_category, synthetic, map_epoch?, original_category?}`；
   - 若对应事件经过人工`改判`，服务端自动关联并保留 `original_category`；调用方执行视觉复查时须使用 `mission.active_recheck`（或接口返回的增补请求）或同步传入 `EventStore.events()`，复查阶段在目标可见（`target_visible=True`）、位姿与地图纪元一致且定位有效时，在目标位置再次检出改判前原类别或改判后类别均判 `still_abnormal`（不误销项、不重复建单），仅在目标区清晰可见且无上述目标/方位遮挡时方可判 `cleared`；常规巡检传入有效活跃历史事件且同场景/同源/同 `map_epoch` 且双方已验证定位并在默认 `120 s` 关联窗口内时，再次经过同一位置亦合并至原事件不重复告警；
   - `EventStore` 永久保留不可变图像引用（`image_ref`），物理图像文件留存与归档由调用方/存储目录负责；
   - 若正在执行其他复巡或任务处于安全锁定/故障抑制状态，按 FIFO 入队并返回 `queued`，绝不覆盖当前复巡或在抑制期间下发新 `GOTO`。
4. **回传复查结果 `POST /api/rechecks/{request_id}/result`**：
   - `{request_id, event_id, attempt_no, capture_id, image_ref, outcome: "still_abnormal"|"cleared"|"unobservable", reason, time_s, synthetic}`；
   - 支持 M02 多轮整改退单与销项，首次证据图与每轮复查图均不可变留存。无论是车载模式还是外部派发模式，复查证据最早可能采样时刻（含全量程 binary32 半 ULP 保护）不得早于对应复巡真实派发/激活时刻（且排队复巡在进程内真实激活后不得被提交时刻回写覆盖），`image_ref` 严禁 `..` 越界回返并在配置 `image_root` 时按解析后规范物理路径去重（拒绝 `./after.jpg`、`../smoke/rgb.png` 及符号链接复用）。未知 `request_id` 返回 HTTP 404，证据与当前任务冲突返回 HTTP 409。
5. **实时任务状态 `GET /api/mission/status`**：
   - 返回 `MissionFeedback`（当前模式、运动状态、已完成/剩余点位、活跃与排队复巡、阻断原因、安全锁存状态及全部抑制来源 `active_inhibits`）。
6. **恢复持久化 `POST /api/system/recover-persistence`**
   - 发送 JSON 对象 `{}`。服务重新写入并同步账本，成功解除 `PERSISTENCE_FAULT` 时返回 `{"recovered": true}`。无此抑制时返回 `{"recovered": false}`。存盘失败返回 HTTP 500 并保留抑制。其他安全抑制继续有效，车载任务须单独恢复运动。

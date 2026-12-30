# Omega Robot 视觉导航组安全加固规格（v3 · 清除全部审计 P0/P1 软件缺陷）

> **目标**：逐条根治 6.3astra 本地仿真审计报告中复现的全部 **P0（P0-01 至 P0-09 可软件解决项）**、**P1（P1-01 至 P1-10）** 及关键 **P2** 缺陷，并将每个 MuJoCo 反例固化为强制回归测试，直至通过下一轮 6.3astra 严格对抗审计且软件侧零 P0/P1 缺陷。

---

## 1. `src/patrol_vn/depth_guard.py` 加固规格（解决 P0-01 / P0-02 / P0-03 / P0-08 / P1-01 / P1-02 / P1-10）

1. **P0-01 长条低矮障碍物前沿保护（绝不靠“消失”才停车）**：
   - 新增机器人前伸包络参数 `x_front_m=0.32`（显式计入防护距离）；
   - 防护距离公式升级为：
     $$d_{\text{protect}} = x_{\text{front}} + v T_{\text{e2e}} + \frac{v^2}{2 a_{\text{cons}}} + \epsilon_{\text{geom}} + \epsilon_{\text{track}} + d_{\text{reserve}}$$
   - **底沿裁剪 / 可见边界提前抑制**：
     - 对每个位于走廊内的有效障碍点 `(x, y, z)`，按该高度对应的可见近界 `x_vis(z) = blind_zone_m(height_m=z)` 计算保护边界 `x_clip_stop(z) = max(d_protect, x_vis(z) + visibility_margin_m)`（默认 `visibility_margin_m=0.15 m`）；
     - 只要低矮障碍进入 `x <= x_clip_stop(z)`（或在图像最底部 `bottom_edge_rows` 如末 8 行出现 `z >= min_height_m` 的走廊障碍像素），**立即触发 `STOP_BLIND_APPROACH` 并锁存**，无论箱子纵深是 20 cm、60 cm 还是 100 cm，前沿均在距前轮 >0.8 m 时即刹停锁存，绝不撞轮！
2. **P0-02 量程上限、单位校验、走廊空间覆盖率与畸形帧防护**：
   - 显式增加 `min_range_m=0.25`、`max_range_m=5.0`、`max_unit_sanity_m=50.0`、`far_clip_m=None`；
   - 仅将 `min_range_m <= d <= max_range_m` 的像素计为有效测距；若全帧有效非零像素中位数超过 `max_unit_sanity_m`（且非已知背景远平面）或全帧全远背景（如 95 m / 1000 m 单位错误）或仅单角落有 1 像素，一律不得放行 `CLEAR`；
   - **走廊三扇区（左/中/右）最小有效覆盖率校验**：统计深度帧中几何上预期投射到前方可观走廊带（`x ∈ [x_blind_m + 0.05, min(max_range_m, 3.5)]`, `|y| <= half_width_m`）的像素集合，要求总有效覆盖率 `>= min_corridor_coverage`（默认 0.25）且左/中/右三扇区均满足最小覆盖率（默认 0.10），否则返回 **`FAULT_INVALID_DEPTH`**（`stop=True`）；`process_points()` 同样要求有效在量程点数达标且覆盖走廊，否则 `FAULT_INVALID_DEPTH`；
   - **畸形输入安全失效**：传入错误维度/形状（如 `(480, 640, 1)`）或非法 dtype 时，**必须先记录 `self._last = GuardDecision("FAULT_MALFORMED_DEPTH", ...)` 并锁存故障**，确保后续 `watchdog()` 也返回停机，绝不残留旧 `CLEAR`！
3. **P0-03 滑架高度与标定互锁**：
   - 增加 `locked_elevator_h_m=0.60`、`elevator_tol_m=0.005`、`require_calibrated=None`（当 `synthetic=False` 默认 `True`）；
   - `process()` / `process_points()` 接收 `elevator_h_m`（可选，默认 `None`；当传入实测高度偏离 `locked_elevator_h_m` 超过容差，或 `elevator_moving=True` 时，立即返回 **`FAULT_ELEVATOR_MISMATCH`** 且保留已有盲区锁存！当 `require_calibrated=True` 且 `not camera.calibrated` 时立即返回 **`FAULT_UNCALIBRATED`**）；
   - 当明确启用运动态互锁（`require_elevator_feedback=True`）时，`elevator_h_m=None` 也直接禁止通行。
4. **P1-01 原地转向防误锁（自运动补偿 + 区分侧向出画与盲区消失）**：
   - `process()` / `process_points()` 接受可选 `pose: Optional[Pose2D]`；
   - 若提供 `pose`，通过 `SE2(curr).inverse() @ SE2(prev)` 将上一帧记录的近距障碍点转换到当前 `base_link` 坐标系：
     - 若预测点因自转落到相机水平视场外（`|atan2(y, x)| > hfov/2 - margin`）或离开当前行进走廊（`|y| > half_width_m`），判定为**可解释的侧向旋转出画**——保留到短时自运动局部记忆但不误触发 `STOP_BLIND_LATCHED`！
     - 只有预测点仍在水平视场内却落入下沿近地盲区（或未解释的近场消失）时才触发 `STOP_BLIND_LATCHED`；
   - 即使调用方未传 `pose`，对于**高大墙面/完全可见区障碍**（不在近地低矮盲区边缘，且位于最外侧边缘条带），不因单侧出画误锁死。
   - **验收反例**：在 `examples/mall` `(5.7, 6.1)` 静态墙旁 1°/帧 30 Hz 原地转弯 `0° -> 90°`，全程 **0 次误触发 `STOP_BLIND_LATCHED`**！
5. **P1-02 `reset()` 保留单调时间戳水位**：
   - 维护永不回退的 `_watermark_s` 与 `_reset_after_s`；`reset(confirmation, now_s=None)` 后绝不清空水位，任何 `timestamp_s <= _watermark_s`（如重放 `t=0.00` 的旧清场帧）必须返回 `FAULT_STALE_DEPTH`。
6. **P1-10 默认强制向量化与性能**：
   - `use_numpy` 默认为 `"auto"`（有 NumPy 自动启用；新增 `require_vectorized: bool = False`，当 `synthetic=False` 且未显式关闭时默认 `True`，无 NumPy 启动即报明确错误，绝不静默降级为 139 ms 标量慢路径）。

---

## 2. `src/patrol_vn/mission_fsm.py` & `src/patrol_vn/event_store.py` 加固规格（解决 P0-04 / P0-05 / P0-06 / P0-09）

1. **P0-04 独立多原因安全抑制与统一运动授权门**：
   - 将单一布尔锁替换为 `active_inhibits: dict[str, str]`（键如 `DEPTH_BLIND`、`DEPTH_INVALID`、`MAP_BLOCKED`、`LOCALIZATION_STALE`、`CAMERA_STALE`、`NETWORK_STALE`、`CONTROLLER_FAULT`、`CANCEL_PENDING`、`MAP_INVALIDATED`、`PERSISTENCE_FAULT`、`RIVER_GEOFENCE`、`ESTOP_ACTIVE`）；
   - `safety_latched` 改为只读派生属性 `bool(self.active_inhibits)`，`MissionFeedback` 新增 `active_inhibits: Tuple[str, ...]`；
   - `inhibit(reason, now_s=None, *, source="EXTERNAL")` **在任何状态（含 `BLOCKED_HOLD` / `FAULT`）下都必须登记该 `source`**，绝不忽略新故障；
   - `release_hold(now_s)` 仅清除 `"MAP_BLOCKED"`（或指定 source），`resume(now_s)` 仅在 `active_inhibits` 全部清空且无 `CANCEL_PENDING` 时才能通过统一门控 `_can_authorize_motion()` 下发新 `GOTO`！
2. **P0-05 `CANCEL_PENDING` 停稳握手与本地单调时钟防未来时间戳**：
   - `_cancel(now_s)` 将原 `active_goal_id` 移入 `cancel_pending_goal_id` 并登记 `"CANCEL_PENDING"` 抑制；
   - 在 `CANCEL_PENDING` 期间，接收该 `cancel_pending_goal_id` 的 `STOPPED` / `CANCELLED` / `ABORTED` 回执，只有当 `standstill_verified=True` 时才清除 `"CANCEL_PENDING"`；仍坚决拒收已取消目标的 `SUCCEEDED`；
   - 若取消超时未收到停稳确认，登记 `"ESTOP_ESCALATION"` 并切入 `FAULT`；
   - `on_status(status, *, received_at_s=None)`：严格校验 `status.timestamp_s <= received_at_s + max_clock_skew_s`（默认 0.05 s），**拒收未来时间戳 ACK**，心跳超时一律按本地单调时钟计算。
3. **P0-06 `EventStore` 存盘失败绝不回滚安全停机**：
   - 任何涉及安全停机的操作（如 `invalidate_map`）：**先在 `self.mission` 上立即执行不可逆安全停机与取消指令**，再执行账本持久化 `_save()`；
   - 若 `_save()` 抛出 `OSError`（磁盘满/IO 异常），仅回滚账本内存索引，**绝不把 `mission` 回滚回 `MOVING` 或清空 `CANCEL`/安全抑制**，而是额外向 `mission` 登记 `"PERSISTENCE_FAULT"` 后再抛出异常！
4. **P0-09 滨江路径与围栏严格约束**：
   - `scene == "river"` 下禁止下发空 `path_xy` 的 `GOTO`（除非明确校验直线段两端及采点均在 `river_fence` 安全半平面内且 `river_approved=True`）。

---

## 3. `src/patrol_vn/map_planner.py` 加固规格（解决 P0-07 / P1-08 / P1-09）

1. **P0-07 地图身份绑定与局部快照不擦除视域外障碍**：
   - `MapSnapshot` 新增 `scene: str`、`map_id: Optional[str] = None`、`revision: int = 0`、`coverage_mode: str = "full"`（`"full"` 或 `"partial"`）；
   - `update_snapshot()` 严格校验 `scene`、`map_id` 一致与 `revision / timestamp_s` 单调递增（跨场景如滨江快照喂给商圈规划器一律返回 `MAP_INCOMPATIBLE`）；
   - 当更新快照未完整覆盖静态地图范围（或 `coverage_mode == "partial"`）时，**仅更新/清除落在该快照实际观测覆盖窗口内的栅格**，覆盖窗口外已有动态障碍必须完整保留！
2. **P1-09 适配层航向归一化**：
   - 提供 `wrap_pose_sample()` / 轨迹适配工具，自动将连续累加航向归一化至 `[-π, π]`（同时保留原始未卷绕航向供角速度计算），实测可无错摄入整份 `build/mall_trace.csv`（全部 5,046 行含 840 行大角度行）。

---

## 4. `contracts.py` / `geo.py` / `vision_pipeline.py` / `evaluation.py` 加固规格（解决 P1-03 / P1-04 / P1-05 / P1-06 / P1-07 / P1-10 / P2-04 / P2-05）

1. **P1-03 全栈 NumPy 标量兼容**：
   - 所有数值校验函数统一接受 `numbers.Real`（排除 `bool`）并强制归一化为原生 Python `float`；整数/索引/epoch 接受 `numbers.Integral`（排除 `bool`）并归一化为原生 `int`；
   - `SE3` 内部所有矩阵元素强制转为原生 `float`；确保 `np.float32/np.float64/np.int64` 及 NumPy 4×4 标定矩阵贯通 `Pose2D -> CaptureBundle -> Detection -> VisionPipeline -> EventStore -> JSON` 全链路无报错。
2. **P1-04 消除前景 <15% 选中背景墙误销项**：
   - `_foreground()` 使用 NumPy 向量化加速（消除 37 ms Python 循环），`submit()` 用 `depth.copy()` 替代慢速 `tuple(map(tuple, ...))`；
   - 显式检测**前景/背景双峰歧义**：若 ROI 内存在距离更近、占比虽低于 15% 但达到最小前景证据（如 `>= 3%` 或 `>= 10` 像素）的合理近景簇，且与更远的主导背景簇相差 `> 0.45 m`，**严禁跳选背景簇标 `verified`**，必须返回 `foreground_background_ambiguity` 降级 `pending_review`；
   - 复查模式下：只要帧内存在与目标类别一致且处于目标方位角/区域的检测（即便因遮挡/双峰歧义降为 `pending_review`），**严禁输出 `cleared`**，必须返回 `unobservable`（或 `still_abnormal`）！
3. **P1-05 积水局部干地平面拟合 + 诚实不确定度传播**：
   - 实现 `fit_local_ground_plane()`：当传入有效深度图时，自动取积水 bbox 外围干地环带像素反投影至 `base_link`，做鲁棒平面拟合（剔除离群点、校验内点数/残差/坡度 `<= max_slope_rad`），拟合失败降级 `pending_review`；若未提供深度图才回退至显式标定平面；
   - 将俯角误差不确定度（$|\partial x/\partial\theta| = h\csc^2\theta$）真实计入 `uncertainty_m`！
4. **P1-06 C01 评测器增加空间匹配上限与分位数指标**：
   - `evaluate_c01()` 支持 `max_match_dist_m`（如默认 `None` 兼容旧统计，同时始终输出 `localized_within_tol`（默认 `tol_m=0.5`）、`median_error_m`、`p95_error_m`、`max_error_m`），并支持按 `max_match_dist_m` 限制匿名匹配，防止 100 m 偏移仍算完美 TP！
5. **P1-07 滨江 VLM 完整链路 + `落水` 急报永不崩溃 + 置信度与 `needs_closeup` 门控**：
   - **`落水` 急报优先防崩**：在 `VisionPipeline._event()` 中对 `落水` 绕过非必要几何强校验，若外参/滑架高度异常（如 `0.80001`）捕获异常、置 `bearing_rad=None`、`review_reason="urgent_visual_alert_geometry_invalid"`，**仍第一时间触发 `on_urgent` 回调并返回紧急事件**；
   - 增加 `min_confidence=0.35` 门控（`confidence < min_confidence` 不得产生 `verified` 坐标，默认过滤或标 `pending_review`）；`needs_closeup=True` 时不得晋升 `verified`，强制 `pending_review(reason="needs_closeup")`；
   - `OpenAICompatibleVLMDetector` 支持 `image_root: Optional[Path]` 相对路径解析（解决 P2-04），并可选解析 `unaccompanied` 字段；在 `vision_pipeline.py` 中提供轻量可插拔 `SpatialTracker`（当检测器未自带 `track_id` 时，基于帧间地图坐标/图像框关联分配临时跟踪 ID），使 VLM 输出也能真实跑通 `滞留人员` / `走失儿童` 时序规则！
6. **P2-05 同帧重复检测抑制（NMS）**：
   - 同一帧内同类别高 IoU（默认 `>= 0.5`）重叠检测先做同帧去重抑制，再进入定位与跨帧事件关联。

---

## 5. 可复现 MuJoCo 验收脚本与强制回归测试

1. 在仓库新增 `scripts/verify_mujoco_acceptance.py`（解决 P2-03），一键复现并校验所有硬核 MuJoCo 反例并写入 `build/local_sim/mujoco_acceptance_report.json`：
   - 10 cm 高、纵深 **20 cm / 60 cm / 100 cm** 三个低箱以 0.5 m/s 逼近 → **三者全部在碰撞前停稳锁存、0 轮子接触**；
   - 滑架实际 0.75 m vs Guard 期望 0.60 m → **立即 `FAULT_ELEVATOR_MISMATCH`、0 碰撞**；
   - 商圈 `(5.7, 6.1)` 静墙旁 1°/帧 30 Hz 原地转弯 `0° -> 90°` → **0 次误触发 `STOP_BLIND_LATCHED`**；
   - 全 95 m / 单像素 / 1000 m / 畸形 `(480,640,1)` 深度帧 → **100% 返回 FAULT、0 次 `CLEAR`**；
   - 15×15（14.29%）前景 + 3.5 m 背景墙复查 → **绝不返回 `cleared`，绝不定位到 3.56 m**；
   - 8 邻域 `MapPlanner` 商圈（2616 位姿）与滨江（1336 位姿）MuJoCo 零接触验证 + 5046 行 `mall_trace.csv` 航向归一化摄入验证；
   - 全链路 NumPy 标量 + NumPy 4×4 标定矩阵 → `VisionPipeline` → `EventStore` → JSON 往返验证；
   - `DepthGuard`（向量化）与 `VisionPipeline`（NumPy ROI）实测 p50/p95/max 延迟。
2. 在 `tests/` 中新增所有 P0/P1 故障反例单元测试，保证 `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v` 全部通过！

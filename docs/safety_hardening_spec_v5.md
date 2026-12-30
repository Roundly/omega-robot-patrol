# Omega Robot 视觉导航组安全加固规格（v5 · 清零 Round-3 最后 5 P0 + 8 P1 + 1 P2）

> **目标**：彻底清零 Round-3 对抗审计复现的全部 **5 项 P0、8 项 P1 与 1 项 P2** 软件缺陷，并将全部反例固化至 `tests/` 与 `scripts/verify_mujoco_acceptance.py`，在 Round-4 独立审计中达成 **`SOFTWARE GO（0 P0, 0 P1, 0 P2 软件缺陷）`**。

---

## 1. 剩余 5 项 P0 缺陷精确修复规格

### P0-01 — 第二个高位表面掩盖低位障碍进入盲区（`depth_guard.py`）
- **根因**：每个 10 cm XY 格仅保留最高 `z`（`top = max(z)`），且 `_lost()` 仅按 XY 邻近匹配，未检查垂直高度一致性，导致 `(1.075, -0.45, 0.75)` 的静止小方块掩盖了下方 50 cm 移动障碍落入下沿盲区。
- **修复**：
  1. 将障碍栅格追踪升级为 **3D 垂直分层单元 `(ix, iy, iz)`**（垂直层高如 `0.20 m`），绝不让高位表面覆盖同 XY 列的低位障碍；
  2. `_lost()` 的邻域匹配必须同时满足 XY 容差与**垂直高度容差 `abs(h.z - old.z) <= z_match_m`（如 0.16 m）**，且若 `old` 已投影至下沿盲区（`v >= height - bottom_edge_rows` 或 `zo <= min_range_m`），绝不允许任何更高处的邻居表面取消该盲区锁存。
- **强制反例**：−52° / −45° / +45° 移动 50×4×50 cm 障碍 + 静止高位方块（含 −1° 偏航步进），有/无 pose 共 6+2 种组合全部正确锁存 `STOP_BLIND_LATCHED`，**0 次前轮接触**。

### P0-02 — 紧贴走廊外沿（如 `|y|=0.5616 m`）向内切入的障碍落入底沿被丢弃（`depth_guard.py`）
- **根因**：`hits` 虽采集至 `_tracking_width`，但 `_near` 仅保留 `|y| <= half_width_m`，导致 35 cm 高、0.70 m/s 侧入障碍在 `|y|=0.56163 m` 处连续 4 帧向内逼近后落入底沿 `(30.5, 479.5)` 时被丢弃，最终撞左前轮。
- **修复**：
  1. 在走廊两侧增加**侧向切入追踪缓冲带** `half_width_m < |y| <= half_width_m + lateral_buffer_m`（如 `0.35 m`）；
  2. 对缓冲带内近距障碍跨帧追踪其横向位移趋势（向内切入：`abs(y_curr) < abs(y_prev) - 1e-3`），若估算其在制动/反应时间窗内的横向投影进入 `|y| <= half_width_m + lateral_margin_m` 且在近底沿/下沿消失，**立即触发并锁存 `STOP_BLIND_LATCHED`**；静态位于走廊外侧不向内移动的物体不触发误停。
- **强制反例**：35 cm 高、−52° / −45° / +45°、0.70 m/s 侧入障碍（有/无 pose 共 6 组合）全部锁停，**0 次前轮接触**。

### P0-03 — 中断或失败的深度采集刷新了过期 `CLEAR` 的时间戳（`depth_guard.py`）
- **根因**：`_update()` 在 `measure(required)` 完成前提前写了 `self._last_s = t`，导致迭代器抛 `OSError` 或阻塞时 `watchdog()` 仍返回过期 `CLEAR`。
- **修复**：
  1. **严禁**在 `measure(required)` 成功完成前更新 `self._last_s`；
  2. 捕获 `measure(required)` 期间的任意异常（含 `OSError` / 迭代器中断），立即发布 `self._decision("FAULT_ACQUISITION_FAILED", required)`（`stop=True`，若此前已有有效深度/近距障碍则置 `self.latched = True`），不刷新 `_last_s`；
  3. 若需向调用方传播异常，必须先完成上述故障发布；同时确保正在阻塞中的未完成采集绝不会延长旧 `CLEAR` 的有效寿命。

### P0-04 — 队列延迟处理的 `MOVING` 回调被 `received_at_s < now` 拦在取消水位更新之前（`mission_fsm.py`）
- **根因**：`on_status()` 第 409 行在更新 `_cancel_status_watermark_s` 前就因 `received_at_s < now` 返回 `False`，导致稍后到达的过期 `STOPPED/CANCELLED/ABORTED(1.20)` 越过 `MOVING(1.30)` 放行 `GOTO 2`。
- **修复**：
  - 对于匹配 `cancel_pending_goal_id` 且来源/时钟偏移合法的回调：即使 `received_at_s < now`（因事件队列晚处理），只要其为合法运动证据（含 `MOVING`）且 `status.timestamp_s > self._cancel_status_watermark_s`，**先更新 `_cancel_status_watermark_s = status.timestamp_s`**，再按原截止线/单调规则返回，确保后续任何早于 `1.30` 的 `STOPPED/CANCELLED/ABORTED` 全部被拒收！

### P0-05 — 目标切换操作擦除了已到期的控制器超时截止线（`mission_fsm.py`）
- **根因**：`replan()`、`complete_observation()`、`finish_recheck()`、`observe_pose()`、`request_recheck()` 均未先调用 `_controller_deadline_expired(now)`，导致在 ACK/心跳超期后立即切换目标会重置计时器并下发 `GOTO 2`。
- **修复**：
  - 在**所有**会退役、替换、结算或完成受监督目标的入口（`replan`、`complete_observation`、`finish_recheck`、`observe_pose`、`request_recheck` 及 `_dispatch`）顶部，**统一先推进本地时钟并执行 `_controller_deadline_expired(now)`**；一旦检测到超期立即切入 `FAULT + CONTROLLER_FAULT` 并拒绝该切换，绝不下发新 `GOTO`。

---

## 2. 剩余 8 项 P1 + 1 项 P2 精确修复规格

### P1-01 — 2,400 组静墙纯旋转扫频（44.4% 误锁）彻底清零（`depth_guard.py`）
- **根因分析**：
  1. 在 `0.55–1.20 m` 静墙旁按 `1°–10°/帧` 纯旋转时，离散单元采样边界跳动、顶部视锥出画（`v < 0`）或旋转角较大时单帧像素跨越了 1% 边框容差，导致同一连续墙面上的个别采样点被误判为“盲区消失”；
  2. **关键约束**：修复绝不能通过“旋转时一律忽略下沿丢失”实现，必须与 **P0-01（−45° 移动障碍 + −1° 偏航步进）** 同时通过！
- **精确几何修复**：
  1. **顶沿出画排除**：经 `delta` 投影至相机系后，若 `v < 0`（从相机**上沿**出画）且同一 `(x, y)` 下方仍可见同一墙面，属于顶沿裁剪，绝非近地盲区丢失；
  2. **连续表面支持匹配（替代脆性单点/1% 边框匹配）**：
     - 有 `pose` 时：利用 `delta` 将上一帧障碍点变换到当前 `base_link` 得 `(x, y, old.z)` 及光学像素 `(u, v)`：
       - 若预测点仍处于水平视锥内，除精确 3D 邻点匹配外，若当前帧在同一连续水平/垂直表面片内（同垂直层 `|z - old.z| <= z_tol`、且该点落在相邻已见表面点构成的连续线段/局部平面距离 `<= surface_tol` 内），判定为**同一连续墙面采样重离散**而非消失；
       - 若预测点经纯旋转移出左/右视锥（`u < 0` 或 `u >= width`）且未落入下沿盲区，判定为合法侧向出画；
       - 若为**纯原地旋转**（`speed_mps == 0` 且 `hypot(delta.x, delta.y) < 1e-3` 且 `|delta.yaw_rad| > 1e-4`）且预测点仅因相机前伸偏置 `0.183 m` 滑出下沿，**仅当该点所在连续墙面（离 `base_link` 距离未缩小且 `x_base > x_front_m`）仍在当前帧中可见并保持 `STOP_OBSTACLE` 支撑**时，不升级为永久 `STOP_BLIND_LATCHED`；一旦存在车体平移（`speed_mps > 0` 或 `hypot(delta.x, delta.y) >= 1e-3`）或目标非连续墙面而彻底消失（如 P0-01 −45° + −1° yaw），仍 100% 锁存 `STOP_BLIND_LATCHED`！
     - 无 `pose` 时：当 `speed_mps == 0` 且旋转中连续墙面平移出左/右视场，按最大合法单帧转角（如 10°/帧，对应 `edge_px ≈ 0.14 * width`）允许左/右边框出画（要求**严格远离底沿**且墙面在相邻条带连续可见，并校验无局部障碍向心逼近），同时对纯原地旋转中仍可见连续墙面（顶部/相邻像素仍有同一高度段强支撑）避免离散采样抖动误锁。
- **强制验收**：在 `scripts/verify_mujoco_acceptance.py` 或测试中实跑覆盖 Round-3 全部参数范围（距离 `0.55..1.20 m`、高度 `0.50..1.80 m`、步进 `1°..10°`、正反转、有/无 pose）的静墙旋转扫频 → **0 次误锁**，同时 P0-01（含 −1° 偏航步进与高位干扰盒）与 P0-02 全部 **100% 锁存、0 轮子接触**！

### P1-02 — 扩展一像素边界浮点舍入（`−1.796e-16` vs `0.0`）导致误 `cleared`（`vision_pipeline.py`）
- 在投影目标区域与检测框边界的所有不等式比较中统一加入 `1e-9` 弧度 / `1e-9` 归一化像素包容容差（如 `lo - 1e-9 <= target <= hi + 1e-9`），确保 `settle_xy_m=0` 下的镜像 1 像素案例稳定返回 `unobservable / target_bearing_occupied`。

### P1-03 — 重叠儿童 ID 被 NMS 抑制前未重置陪同状态（`vision_pipeline.py`）
- 在执行同帧 NMS **之前**，先扫描全部原始检测：对所有带 `track_id` 且 `unaccompanied is False` 的儿童检测，立即重置/清除其对应 `track_id` 的无陪同计数（无论置信度高低、`needs_closeup` 真假或是否与另一框重叠 74%）。

### P1-04 — 非法标定帧上检测器抛错绕过了时序追踪清理（`vision_pipeline.py`）
- 在 `VisionPipeline.process()` 中，**先构建/校验 `_View` 并在 `view.reason is not None` 时立即清理/隔离时序追踪状态**，再调用 `self._detect(bundle)`！这样即使检测器在未标定帧上抛出异常，旧追踪连续帧也已被彻底阻断。

### P1-05 — VLM 响应中兄弟字段畸形导致合法 `落水` 紧急报警丢失（`vision_pipeline.py`）
- 在 `OpenAICompatibleVLMDetector.detect()` 中逐条解析 `rows`：先宽容提取所有合法 `落水` 项；若存在至少 1 条合法 `落水`，则忽略/隔离畸形的兄弟记录（如越界 bbox 或 `null` confidence 的 `包裹占道`）并正常返回有效检测列表，保证 `on_urgent` 回调与 `VisionResult` 永不丢失；若响应中无合法 `落水` 且存在畸形项，仍严格抛出 `ValueError("invalid detector response")`。

### P1-06 — 大偏移旋转混合精度（`float32`）局部地图被拒（`map_planner.py`）
- 将整数格对齐容差由固定 `1e-4` 格升级为随位移累积自适应的精度容差：
  `tol_cells = max(1e-4, 5e-7 * (abs(gx) + abs(gy) + width + height))`（上限 `5e-3` 格，在 7.5 cm 分辨率下仅 `0.375 mm`），并在浮点旋转矩阵差异检验中同步兼容 float32 航向误差（`abs(wrap_angle(live_yaw - base_yaw)) <= 1e-5`），确保 `720×720`、`float32(0.075)`、`float32(radians(170))` 偏移 `(700, 700)` 的合法局部图稳定通过对齐，同时仍严格拒绝真实错位/旋转不一致地图。

### P1-07 & P1-08 — 持久化失败与恢复一致性（`event_store.py`）
- **P1-07（并发安全否决后回滚保存失败导致重启现 `销项`）**：
  - 对 `finish_recheck()` 等需要任务门控确认的提交，先在 `mission_lock` 下做**预检查并原子提交任务门控**（或先验证无安全否决后再写盘）；若任务已接受而磁盘写入失败，则置 `self._dirty = True` 并登记 `PERSISTENCE_FAULT`；若写盘后发生并发否决且补偿回滚写盘失败，将磁盘标记为 `self._dirty = True`（记录权威内存回滚态），禁止 `clear_persistence_fault()` 在成功把权威内存状态刷新落盘前清除故障！
  - 更优设计：**在 `finish_recheck()` 中，先持 `mission_lock` 校验并原子完成 `mission.finish_recheck(result)`，只有 `mission` 真正接受后才将 `销项` 写入账本与磁盘！** 这样彻底消除“先写盘 `销项` 再被并发安全否决”的窗口！如果后续写盘失败，则保留已提交内存状态 + `self._dirty = True` + `PERSISTENCE_FAULT`，待 `clear_persistence_fault()` 重试写盘成功后完全一致！
- **P1-08（外部 `invalidate_map` 存盘失败后 `clear_persistence_fault()` 复活旧地图复巡）**：
  - 在 `invalidate_map()` 中，将 `_epochs`、`_invalidated`、受影响事件的坐标清除作为**不可逆内存状态**与 `mission.discard_rechecks/invalidate_map` 保持同步（存盘失败时**不再回滚**地图失效后的 `_epochs` / `_invalidated` / 清空坐标，而是设 `self._dirty = True` 并登记 `PERSISTENCE_FAULT`）；
  - 后续调用 `clear_persistence_fault()` 时，将包含已失效 map-2 状态与已作废请求的权威内存刷新落盘，重启后绝不复活旧 map-1 请求与旧坐标！

### P2-01 — `float32(0.35)` 置信度输出钳位（`vision_pipeline.py`）
- 当检测通过 `confidence >= min_confidence - 1e-6` 门控且 `confidence < min_confidence` 时，将输出事件的 `confidence` 显式钳位为 `float(self.min_confidence)`（`0.35`），确保下游严格 `>= 0.35` 比较完全一致。

---

## 3. 验收标准
1. 所有 14 项反例全部写入 `tests/test_v5_*.py` 与 `scripts/verify_mujoco_acceptance.py`；
2. `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v` 与 stdlib `PYTHONPATH=src python3 -m unittest discover -s tests -v` 全绿；
3. `PYTHONPATH=src .venv/bin/python scripts/verify_mujoco_acceptance.py` 全绿（含 2,400 组静墙旋转扫频 0 误锁 + P0-01 高位盒与偏航步进 0 接触 + P0-02 35 cm 侧入 0 接触）；
4. `PYTHONPATH=src .venv/bin/python scripts/hpc4/run_cpu_regression.py --out build/local_sim/cpu_v5 --workers 8 --replays 200 --seed 4217` 0 失败；
5. 仓库卫生：`tests/patrol_vn` 与 `MUJOCO_LOG.TXT` 不存在，原 `models/`、`examples/`、`tools/` 零修改。

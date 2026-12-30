# Omega Robot 视觉导航组安全加固规格（v6 · 终极清零最后 6 P0 + 3 P1）

> **当前状态**：Round-4 独立审计确认 **P2 已清零（0 项）**，且 `contracts.py`、`geo.py`、`map_planner.py`、`event_store.py`、`evaluation.py`、`console.py` 全部通过审查。仅剩 **3 个文件**（`depth_guard.py`、`mission_fsm.py`、`vision_pipeline.py`）中的 **6 项 P0 + 3 项 P1** 边界缺陷，本轮做根因级清零。

---

## 1. `src/patrol_vn/depth_guard.py`（解决 P0-R4-01、P0-R4-02、P0-R4-03、P1-R4-01）

### 1.1 P0-R4-01 & P1-R4-01 — 侧向缓冲带多目标独立追踪 + 持续向内位移判据
- **根因**：`_lateral_loss()` 将每侧所有外部点坍缩为单一最内沿代表，导致（a）静止外部方块（`|y|=0.57 m`）覆盖掉真正向内切入的移动障碍（`|y|=0.5616 m`），引发碰撞；（b）静止斜向 +45° 外墙随车体前进在底沿采样产生 9 mm 抖动，被误判为向内移动造成误锁。
- **修复**：
  1. 在侧向缓冲带（`half_width_m < |y| <= half_width_m + lateral_buffer_m`）内按 3D 空间邻域维护**多个独立物体追踪轨迹**（绝不整侧坍缩为 1 个点），每条轨迹独立记录首帧锚点 `(x0, y0, z0, t0)`、最近帧最小 `|y|` 与最后位置；
  2. 有 `pose` 时将轨迹转换到统一世界/自运动补偿坐标系判定真实向内运动；无 `pose` 时跟踪每个独立 3D 簇的整体 `min |y|`（而非单个漂移像素），仅当独立轨迹满足**持续向内位移 `|y_anchor| - |y_curr| >= 0.025 m` 且估算向内速度 `>= 0.12 m/s` 且预测进入走廊 `|y_pred| <= half_width_m + margin`** 并在底沿消失时才触发 `STOP_BLIND_LATCHED`；
  3. 静止的斜向外部方块（`+45°`、`|y_min|=0.570 m`）无论直行还是旁有移动目标，都不会产生误锁，也不再掩盖旁边的 35 cm 移动侧入障碍！

### 1.2 P0-R4-02 — 墙面旋转豁免必须证明“消失点与上方连续墙面共面且垂直连通”
- **根因**：`_wall_turn()` 仅因帧内存在另一处 `clipped` 表面（如位于 `(0.903, 0.330, 0.4775)` 的分离高位条带），就豁免了位于 `(0.880, 0.210, 0.175)` 处的独立 35 cm 低障碍消失，且未能拦住向下移动的障碍。
- **修复**：
  1. 纯旋转墙面豁免**必须针对每个消失点 `old = (x, y, z)` 逐点验证**：
     - 仅在纯原地旋转（`speed_mps == 0` 且有 pose 时平移 `< 1e-3 m`、`abs(dyaw) > 1e-4`）下允许评估；
     - 必须在当前帧中、且在 `old` 旋转后位置 `(x_pred, y_pred)` 的**局部紧邻位置**（横向与法向距离均 `<= 0.05 m`，绝不跨 12 cm 借用远处条带！）存在**垂直连续紧贴上方**的墙面支撑（即存在垂直间隙 `<= 0.08 m` 且向上延伸连续高度 `>= 0.20 m` 的同一墙面）；
     - 若目标在消失前存在**高度下降**（`z` 持续减小，向下移动障碍）或目标位置紧邻上方无共面连续墙体，**一律锁存 `STOP_BLIND_LATCHED`**！
  2. 同时保持原有 2,400 组静墙纯旋转扫频（65,280 帧）**0 误锁**。

### 1.3 P0-R4-03 — 采集提交时刻原子二次校验（防止阻塞采图覆盖过期故障或 `reset()`）
- **根因**：时间戳和 `reset()` 资格只在 `measure()` 前检查，导致采图迭代器阻塞 0.32 s 或采图期间发生 `reset(now_s=1.15)` 时，完成后的陈旧结果覆盖了更新的 `FAULT_STALE_DEPTH` 或重置水位。
- **修复**：
  1. 为 `DepthGuard` 引入内部 `threading.RLock` 与单调递增的代数计数器 `self._generation`（每次 `reset()`、`watchdog()` 发布故障或正常提交时递增）；
  2. 在 `_update()` 入口加锁快照 `start_gen` 与开始单调墙钟 `start_mono = time.monotonic()`，随后**不持锁**执行 `measure(required)`；
  3. 采集完成准备提交时重新加锁二次校验：
     - 若 `time.monotonic() - start_mono > self.max_depth_age_s`（采集自身阻塞超时），或 `self._generation != start_gen`（期间发生了 `reset()` 或 `watchdog()` 故障），或 `timestamp_s <= max(self._watermark_s, self._reset_after_s)` → **拒绝提交该过期帧，保留既有故障/重置水位并返回 `FAULT_STALE_DEPTH`**，绝不返回 `CLEAR` 或推进 `_last_s`！

---

## 2. `src/patrol_vn/mission_fsm.py`（解决 P0-R4-04、P0-R4-05、P0-R4-06）

### 2.1 P0-R4-04 — 活跃目标阶段同样保留延迟队列中的 `MOVING` 证据与水位
- **根因**：目前仅对 `cancel_pending_goal_id` 保留了延迟队列 `MOVING` 证据，对 `active_goal_id` 仍直接丢弃 `received_at_s < now` 的 `MOVING` 回调，导致已恢复移动的目标仍留在 `INSPECTING` 被 `complete_observation` 签收，或在取消前丢失 `1.34` 的运动水位。
- **修复**：
  1. 为 `active_goal_id` 维护 `_active_status_watermark_s`（在 `_cancel()` 时继承 `self._cancel_status_watermark_s = max(cancel_issued_s, self._active_status_watermark_s)`）；
  2. 在 `on_status()` 中，对于匹配 `active_goal_id`、来源合法且对**实际接收时间 `receipt_ref = received_at_s if received_at_s is not None else now`** 满足时钟偏移校验的回调：即使 `received_at_s < now`（队列延迟送达），只要是 `MOVING` 或 `standstill_verified=False` 且 `status.timestamp_s > self._active_status_watermark_s`，**必须先更新 `_active_status_watermark_s` 并立即撤销 `SETTLING/INSPECTING` 停稳状态（回退为 `MOVING`，清空 `_stopped_s / _settled_since / _inspection_s`）**！

### 2.2 P0-R4-05 — `inhibit()` 入口同样先评估已到期的控制器截止线
- **根因**：`inhibit()` 先调用 `_stop()` 退役目标，未评估该目标的 ACK / 心跳 / 目标超时，导致后续清除外部抑制后下发 `GOTO 2` 且丢失 `CONTROLLER_FAULT`。
- **修复**：在 `inhibit()` 顶部推进本地时钟后，**先执行 `self._controller_deadline_expired(now)`**，再登记新的外部抑制源并执行 `_stop()`，确保已过期的 `CONTROLLER_FAULT` 不会被外部抑制抹掉。

### 2.3 P0-R4-06 — `observe_pose()` 按实际接收时间 `received_at_s` 校验未来时钟偏移
- **根因**：用已被看门狗推进的 `self._clock_s` 而非实际 `received_at_s` 校验位姿未来偏移，导致 `t=10.12, received_at_s=10.01` 的超偏安全位姿被接受并推进 `_latest_pose`，进而丢弃了真实越界位姿 `t=10.10, received_at_s=10.12`。
- **修复**：在 `observe_pose(pose, *, received_at_s=None)` 中，若提供了 `received_at_s`，**严格用 `received_at_s`（而非 `self._clock_s`）校验 `pose.timestamp_s > received_at_s + self.max_clock_skew_s`**；超偏位姿立即触发 `FAULT / pose_future_timestamp` 且**绝不更新 `_latest_pose`**！

---

## 3. `src/patrol_vn/vision_pipeline.py`（解决 P1-R4-02、P1-R4-03）

### 3.1 P1-R4-02 — Float32 镜像 1 像素边界容差提升至 float32 安全级别
- 将复查投影目标区域与检测框边界比较的包容容差从 `1e-9` 提升至 **`1e-5` 归一化坐标 / `1e-5 rad`**（约 640 px 下 `0.006 px`，完全覆盖 IEEE-754 float32 在所有常见分辨率下的量化误差 `318.999996` vs `319`，同时不影响真实空旷区判清）。

### 3.2 P1-R4-03 — 不完整 VLM 响应禁止将无关复查工单误判 `cleared` 销项
- `OpenAICompatibleVLMDetector.detect()` 返回自定义 `tuple` 子类（如 `_DetectionBatch(tuple)`，100% 保持可迭代兼容），附加属性 `incomplete: bool` 与 `dropped_count: int`；
- 当响应中存在合法 `落水` 且丢弃了任意畸形兄弟项（如 `confidence: null` 的 `包裹占道`）时，置 `incomplete = True`；
- `VisionPipeline.process()` 与异步 `submit()` 均透传并检查 `getattr(detections, "incomplete", False)`：若 `incomplete is True` 且当前处于复查模式且未确认 `still_abnormal`，**严禁返回 `cleared`**，强制输出 **`outcome = "unobservable"`, `reason = "incomplete_detector_response"`**（同时正常触发并交付 `落水` 紧急事件与回调）！

---

## 4. 验收要求
1. 将上述全部 **6 项 P0 + 3 项 P1** 精确反例固化至 `tests/test_v6_closure.py` 与 `scripts/verify_mujoco_acceptance.py`；
2. `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests` 与 stdlib `python3` 全绿；
3. `PYTHONPATH=src .venv/bin/python scripts/verify_mujoco_acceptance.py` 全绿（含 2,400 组静墙矩阵 0 误锁、P0-R4-01 外部静块+移动侧入 0 接触、P0-R4-02 旋转分离上条+低障碍/下落障碍 0 接触、P1-R4-01 静态 +45° 外部斜块直行 0 误锁）；
4. `run_cpu_regression.py --workers 8 --replays 200 --seed 4217` 0 失败；无残留 `tests/patrol_vn` 或 `MUJOCO_LOG.TXT`。

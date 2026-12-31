# Omega Robot 视觉导航组安全加固规格（v4 · 清零 Round-2 全部 10 P0 + 6 P1 + 9 P2）

> **目标**：逐条根治 6.3astra Round-2 对抗审计复现的全部 **10 项 P0、6 项 P1 与 9 项 P2 软件缺陷**，将每一个 Round-2 反例固化进 `tests/` 与 `scripts/verify_mujoco_acceptance.py`，确保下一轮 6.3astra 独立对抗审计达成 **`SOFTWARE GO（0 P0, 0 P1 软件缺陷）`**。

---

## 1. P0 缺陷清零规格（P0-R01 ~ P0-R10）

1. **P0-R01（高大/斜向障碍落入下沿盲区后解除停车导致前轮碰撞）+ P1-R01（静态墙纯旋转 17°/67°/6°/65° 误锁）**：
   - 在 `src/patrol_vn/depth_guard.py` 中移除“高障碍不锁存”特例；追踪近距障碍的真实三维点 `(x, y, z)` 及像素 `(u, v)`（不限高度）。
   - **统一相机视锥几何判据**：
     - 当提供 `pose: Pose2D` 时，将上一帧近距障碍点经 `SE2(curr).inverse() @ SE2(prev)` 变换至当前 `base_link`，再经 `self.camera.inverse()` 投影至当前相机光学系 `(xo, yo, zo)` 与归一化像面 `(u_norm, v_norm)`：
       - 若预测点仍位于视锥内，改用**连续空间邻域匹配**（`hypot(dx, dy) <= match_tol`，彻底消除 20 cm 离散条带边界迁移造成的旋转误锁！）；
       - 仅当预测点满足**正向侧向旋转出画证据**（因自转 `|dyaw| > 1e-4` 明确移出左/右水平边界，且远离下沿盲区边界 `v_norm < v_max - lower_margin`）时，才允许不触发盲区锁存（仍保留短时自运动局部记忆）；
       - 只要预测点接近或越过**下沿垂直边界（`v_norm >= v_max - lower_margin`）**、或 `zo <= min_range_m`、或在水平视锥内部无解释消失，**无论障碍高度是 5 cm 还是 50 cm、是否斜向，一律立即锁存 `STOP_BLIND_LATCHED`**！
     - 当未提供 `pose` 时，通过**相邻条带连续范围匹配** + **严格左/右像素边框出画（同时远离底边像素行且非 `x <= d_req` 内消失）**区分静墙纯转与下沿消失；任何从图像内部或底边消失的近距障碍一律锁存 `STOP_BLIND_LATCHED`。
   - **强制验收反例**：
     - 50×4×50 cm、−52° 与 −45° 斜向侧入障碍（0.70 m/s 侧入，车 0.25 m/s）→ 有/无 `pose` 两种模式下进入下沿后均锁存 `STOP_BLIND_LATCHED`，**0 次前轮接触**；
     - 4 组纯旋转静墙（1.60 m @ 0.70 m 0→90°；1.60 m @ 0.60 m 0→90°；1.60 m @ 0.60 m 10°→1°；0.60 m @ 0.70 m 50°→75° 无 pose）→ **0 次误锁**！

2. **P0-R02（全遮罩 `np.ma.MaskedArray` 放行 `CLEAR`）**：
   - 在 `depth_guard.py` 与 `vision_pipeline.py` 中显式检测 `np.ma.isMaskedArray`，将所有被遮罩元素替换为 `np.nan` 后再参与全部有效性、单位检查、覆盖率与障碍计算；全遮罩深度帧必须返回 `FAULT_INVALID_DEPTH`。

3. **P0-R03（物理不可能点云如 `[(2., y, ±999.)]` 满足走廊覆盖）**：
   - `DepthGuard.process_points()` 必须将输入点通过 `self.camera.inverse()` 变换至相机光学系 `(xo, yo, zo)`，仅当满足真实光学量程 `min_range_m <= zo <= max_range_m`、真实相机欧氏距离 `<= max_range_m * 1.25`、位于实际相机视锥内且高度 `z ∈ [-0.25, 3.0]` 时，才计入有效覆盖率。

4. **P0-R04（非法 `speed_mps=NaN/inf` 抛错后 `watchdog()` 仍返回旧 `CLEAR`）**：
   - 在 `_update()` 最前面校验 `speed_mps`；非法时**先将 `self._last` 覆写为 `FAULT_INVALID_SPEED`（`stop=True`）并置故障态**，再抛出 `ValueError`（或返回故障），确保 `watchdog()` 绝不返回过期的 `CLEAR`。

5. **P0-R05（过期 `STOPPED/CANCELLED/ABORTED` 回执早于更新的 `MOVING` 证据却放行 `GOTO 2`）**：
   - 在 `mission_fsm.py` 中为 `cancel_pending_goal_id` 维护单调递增的 `_cancel_status_watermark_s`（在 `_cancel` 初始化，并在收到该 goal 的任何合法时间戳回调——**包括 `MOVING` 回调**——时更新水位）；任何 `timestamp_s < _cancel_status_watermark_s` 的 `STOPPED / CANCELLED / ABORTED` 一律拒收，不得清除 `CANCEL_PENDING`！

6. **P0-R06（不可信的位姿/复查时间戳推进可信任务时钟 `_clock_s`）**：
   - 严格分离**可信本地单调主机时钟 `_clock_s`** 与外部测量/证据时间戳：
     - 仅允许由显式本地参数 `now_s` / `received_at_s` 推进 `_clock_s`，**严禁**由 `pose.timestamp_s`、`status.timestamp_s` 或 `result.time_s` 推进 `_clock_s`；
     - 外部测量/结果时间戳若超过可信本地时钟 `> _clock_s + max_clock_skew_s`（当本地时钟或 `now_s`/`received_at_s` 有效时），直接拒收（位姿切入安全故障，复查结果返回 `False`），绝不发出时间戳为 `1,000,000 s` 的 `GOTO` 或闭环工单！

7. **P0-R07（积压陈旧 `MOVING` 回调绕过心跳超时，迟到 ACK 抹掉已过期 ACK 截止线）**：
   - 在 `on_status(status, *, received_at_s=None)` 中：
     1. **先校验已到期截止线**（ACK 超时、status 心跳超时、cancel 超时），若已过期立即触发对应 `FAULT` 并返回 `False`，绝不被迟到回调抹掉；
     2. **校验回调自身测量年龄**：若 `now - status.timestamp_s > self.status_timeout_s`（例如 `now=10 s` 收到 `t=0.20 s` 的陈旧状态），**拒收且不刷新心跳水位**，确保心跳看门狗正常触发！

8. **P0-R08（延迟到达的滨江越界/降级位姿被 `t < _issued_s` 提前丢弃）**：
   - 在 `observe_pose()` 中将**安全判定（`quality_ok=False`、`frame_id != "map"`、`localization_epoch` 跳变、`river_fence` 越界）**提前至 `t < _issued_s` 过滤之前执行（只要位姿是新到达且不早于上一次安全位姿）；安全通过后再按 `t >= _issued_s` 判断目标到点停稳！

9. **P0-R09（处于既有 `BLOCKED_HOLD` 时调用 `replan(failure="NO_PATH")` 丢失 `MAP_BLOCKED` 抑制）**：
   - 在 `MissionFSM.replan()` 入口处**先登记 `failure`（写入 `active_inhibits["MAP_BLOCKED"]`）**，再做状态相关的重规划/下发判断，确保任何独立抑制解除后不会在无路状态下误发 `GOTO`。

10. **P0-R10（同步磁盘持久化持有 `store.lock` 阻塞并发安全 `CANCEL` 指令派发）**：
    - 在 `EventStore` 中将**短临界区安全状态/指令锁（`mission_lock`，零磁盘 I/O）**与**持久化 I/O 锁（`_io_lock`，串行化 JSON 序列化与 `fsync`）**彻底分离：
      - `feedback()`、`drain_commands()`、`invalidate_map()` 的安全停机写入 `mission` 仅持微秒级 `mission_lock`，**在释放 `mission_lock` 后再执行磁盘写入与 `fsync`**；
      - 并发压测：在 `_save()` 人为阻塞 300 ms 期间，另一线程调用 `drain_commands()` 必须在 **< 20 ms** 内拿到 `CANCEL` 指令！

---

## 2. P1 缺陷清零规格（P1-R01 ~ P1-R06）

1. **P1-R01**：已与 P0-R01 合并根治，4 组静墙旋转全部 0 误锁。
2. **P1-R02（窄/偏心前景 12.5% 被 15% 边缘裁剪裁光，且 1 像素偏差漏匹配导致误销项）**：
   - `_foreground()` 必须在**完整 bbox（不先裁掉 15% 边缘）**上扫描近景深度簇，只要存在有效近景支持（`>= 3%` 或 `>= 10` 像素）且与背景墙跳变 `> 0.45 m`，即返回 `foreground_background_ambiguity`（`pending_review`），绝不验证到背景墙！
   - 复查匹配改用**投影目标区域 + 定位/检测不确定度外扩容差**（而非单像素精确命中），彻底杜绝 1 像素偏移导致的误 `cleared` 销项。
3. **P1-R03（时序追踪带入未标定/错标定/矛盾陪同帧）**：
   - 凡 `view.reason is not None`（未标定、标定版本不匹配、epoch 过期、几何无效），一律不向 `LoiterTracker`/`SpatialTracker` 累积有效追踪进度并清理/隔离对应轨迹；
   - 凡 `走失儿童` 出现 `unaccompanied is False`（即使 `needs_closeup=True` 或低置信度），**必须在任何提前返回前立即重置该儿童连续无陪同计数**。
4. **P1-R04（同帧混有 `落水` 与另一异常时，后者抛错阻断 `VisionResult` 返回）**：
   - `VisionPipeline.process()` 先处理并保护 `落水` 紧急事件；每个非紧急检测的定位与处理均隔离捕获数值/深度/数组异常（降级为该检测的 `pending_review`），**确保已生成的 `VisionResult` 与 `落水` 紧急事件 100% 返回**！
5. **P1-R05（C01 评测器误读预测字典里残留的 GT 字段 `surface_xyz_map_m`）**：
   - 真值与预测坐标提取完全分离：预测记录仅允许读取 `target_xy_m`；若预测字典残留 `surface_xyz_map_m` 字段，直接抛出 `ValueError("prediction contains ground-truth field surface_xyz_map_m")`。
6. **P1-R06（float32/float64 混合分辨率与旋转原点误报 `MAP_INCOMPATIBLE`）**：
   - `map_planner.py` 使用 `math.isclose(rel_tol=1e-5, abs_tol=1e-6)` 比较分辨率，并将旋转/平移原点整格对齐容差放宽至 `1e-4` 格（兼容 IEEE-754 float32 量化误差，同时继续拒绝真实错位地图）。

---

## 3. P2 工程与卫生清零规格（P2-R01 ~ P2-R09）

- **P2-R01**：修复 `scripts/verify_mujoco_acceptance.py` 中的 `mj_multiRay` 射线几何（与标量 `mj_ray` / 精确解析深度交叉校验，误差 `< 1 mm`），并把全部 Round-2 反例（P0-R01 斜向 50 cm 障碍、P1-R01 4 组静墙转弯、P1-R02 12.5% 窄前景复查、P0-R10 300 ms 存盘非阻塞取消）加入验收脚本；
- **P2-R02**：`contracts.py` / `geo.py` / `vision_pipeline.py` 对 `±π`、`[0.60, 0.80]`、`min_confidence` 边界增加 float32 量化容差 `1e-6` 并钳位至合法区间；
- **P2-R03**：`map_planner.py` 将 `PlanResult.path_xy` 端点强制转为原生 Python `float`，确保 `json.dumps(asdict(plan))` 永不报 `TypeError`；
- **P2-R04**：`evaluation.py` 匿名匹配改为确定性最优最小代价二分匹配（消除输入顺序依赖）；
- **P2-R05**：`VisionPipeline.__init__` 校验 `river_segments` 键值均为非空 `str`；
- **P2-R06 & P2-R07**：`console.py` 对未知 `request_id` 上报结果返回 `404`；新增 `EventStore.clear_persistence_fault()` 与 `POST /api/system/recover-persistence` 显式恢复接口；
- **P2-R08 & P2-R09**：删除残留符号链接 `tests/patrol_vn` 与 `MUJOCO_LOG.TXT`。

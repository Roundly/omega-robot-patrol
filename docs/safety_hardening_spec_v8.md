# Omega Robot 视觉导航组安全加固规格（v8 · 不变量级终极清零 Round-6 全部 5 P0 + 6 P1 + 2 P2）

> **目标**：从数学与架构不变量层面一次性根治 Round-6 审计找出的全部 **5 项 P0、6 项 P1 和 2 项 P2** 缺陷（不靠调参凑用例），确保 Round-7 独立审计一次达成 **`SOFTWARE GO（0 P0, 0 P1, 0 P2 软件缺陷）`**。

---

## 1. `src/patrol_vn/depth_guard.py`（解决 P0-R6-01、P0-R6-02、P0-R6-03、P1-R6-01、P1-R6-02）

1. **P1-R6-02（释放看门狗锁竞争，O(1) 临界区）**：
   - 严禁在持有 `self._lock` 期间执行任何点云关联、聚类或墙面拟合计算！
   - 仅在入口持锁做 O(1) 状态快照（`_reset_generation`、前帧追踪只读副本），所有测量与关联计算在**无锁**状态下完成，提交时再持锁做 O(1) 新鲜度/代数校验并原子交换状态引用；同时限制侧向缓冲追踪仅对近距低沿关键簇建索引（不再对 4,072 个散乱外点建 1,655 个重型 Python 连通分量），保证 10 ms `watchdog()` 永不阻塞（延迟 `< 2 ms`）！
2. **P0-R6-03（未传 `now_s` 的 `reset()` 必须吸收 `_watchdog_s`）**：
   - `reset(confirmation, now_s=None)` 中必须将 `_reset_after_s = max(_reset_after_s, _watermark_s, _watchdog_s or -math.inf, float(now_s) if now_s is not None else -math.inf)`，杜绝复位前积压帧通过校验。
3. **P0-R6-01（早合并丢失向内切入证据：`X=1.083 m` 间距 22.6 mm）+ P1-R6-01（静墙 + 偏置立柱 `Y=0.71/0.70/0.72 m` 及 `3°/5°` 旋转误锁）**：
   - **彻底解决早合并**：将侧向缓冲带聚类半径收紧至严格小于 20 mm（如 `<= 15 mm` 体素/邻域，22.6 mm 物理分离绝不合并！），并且即使发生接触合并，**保留所有前驱成员（包括 0 步初始锚点）的最外沿 `|y|` 谱系**，绝不丢弃尚无先验步数的成员锚点！
   - **彻底消除静墙+立柱旋转误锁**：
     - 侧向切入追踪在有 `pose` 时必须先经 `delta` 做**自运动旋转补偿**，只认世界/自运动补偿系下的真实向内平移（静止立柱随车自转的 `|y|` 减小是零真实位移，绝不触发 `lateral-loss`！）；
     - 无 `pose` 且 `speed_mps == 0`（纯原地旋转）时，禁止将旋转扫过侧向视场的静止立柱误判为向内切入或下沉表面；
     - 局部垂直墙面检查使用严格局部邻域，且对独立静止立柱随纯旋转从左右侧出画（`u < 0` 或 `u >= width`，远离底边）不做误锁！
   - **强制验收**：`X=1.083 / 1.085 / 1.088 / 1.090 / 1.105 m` 全部 **0 碰轮**；静止立柱 6 组表（`0.65/0.72`、`0.65/0.71`、`0.65/0.70`、`0.72/0.72` 及 `1°/3°/5°`）+ 全量 2,400 组静墙矩阵全部 **0 误锁**！
4. **P0-R6-02（采样下沉 3.919 mm 逃过 4 mm 阈值 + 59 mm 垂直空隙被上方挡板误豁免）**：
   - **双保险根治**：
     1. 墙面旋转豁免的**垂直连通空隙阈值收紧至 `<= 0.025 m`（25 mm）**（真实连续墙面相邻像素垂直间隙 `< 10 mm`，绝不把上方相隔 59 mm 空气间隙的独立挡板当成连续墙面！）；
     2. 累计下降阈值下调至 `z_anchor - z_curr >= 0.0025 m`（2.5 mm，且跨 ≥ 3 帧单调非增，稳定捕获 `3.919 mm` 与 10 mm 薄板慢降，同时绝不误伤静态 0 mm 墙面）。

---

## 2. `src/patrol_vn/mission_fsm.py`（解决 P0-R6-04、P0-R6-05、P1-R6-03）

1. **P0-R6-04（float32 同时间戳 `MOVING(False)` 被严格 `>` 丢弃）**：
   - 延迟队列中对 `active_goal_id` 的运动/失停稳证据（`MOVING`、`standstill_verified=False`、`ABORTED`、`CANCELLED`），时间戳判定改为 **`status.timestamp_s >= self._active_status_watermark_s`**（包容同 float32 时间戳！），立即撤销 `SETTLING/INSPECTING` 停稳态并按需登记 `CONTROLLER_FAULT`。
2. **P0-R6-05（重放取消前的同 float32 时间戳 `STOPPED` 放行 `GOTO 2`）**：
   - 在 `_cancel(now_s)` 时记录取消前已观测到的最新状态时间戳 `_pre_cancel_stamp_s` 以及当前目标已观测到的历史终态签名集合（或要求取消后的停稳确认必须满足 **严格晚于取消前最大状态时间戳 `status.timestamp_s > _pre_cancel_stamp_s` 且非取消前已见状态的重复重放**；当取消前有同时间戳 `STOPPED`/`MOVING` 发生时，同戳 `STOPPED` 视为歧义/重放一律拒收，必须等待严格更新的取消后停稳时间戳！）。
3. **P1-R6-03（同 float32 时间戳越界位姿保留 `INSPECTING`）**：
   - 在 `observe_pose()` 中，当新位姿时间戳与 `self._pose_s` 相等（`t == self._pose_s`，float32 同戳冲突）且位姿本身已超出观察位容差（`xy_err > settle_xy_m` 或 `yaw_err > settle_yaw_rad`）时，**必须立即撤销 `INSPECTING` 状态（退回 `SETTLING` 并清空 `_settled_since / _inspection_s`）**，严禁继续允许 `complete_observation()`！

---

## 3. `src/patrol_vn/vision_pipeline.py`（解决 P1-R6-04、P1-R6-05）

1. **P1-R6-04（惰性解码迭代器在迭代后才置 `incomplete=True`）**：
   - 在 `ReplayDetector.__init__` / `detect()` 与 `VisionPipeline.process()` 中，**先完整消费迭代器得到 `items = tuple(detections)`，再读取 `getattr(detections, "incomplete", False)` 与 `dropped_count`**，确保惰性解码器在尾部发现畸形兄弟项后设置的 `incomplete=True` 100% 被捕获！
2. **P1-R6-05（失败的可选 `existing_events` 迭代器阻断已就绪的 `落水` 报警）**：
   - 在 `VisionPipeline.process()` 中，先完成并触发所有 `落水` 紧急事件和 `on_urgent` 回调；将 `existing_events` 的消费包裹在独立异常隔离块中（消费失败时退化为空历史并继续返回包含紧急事件的 `VisionResult`，绝不吞掉已就绪的 `落水` 报警！）。

---

## 4. `src/patrol_vn/map_planner.py` & `src/patrol_vn/event_store.py`（解决 P1-R6-06、P2-R6-01、P2-R6-02）

1. **P1-R6-06（大地图 6400 格上累积分辨率/航向误差导致 5.04 mm 漏碰）**：
   - `update_snapshot()` 除检查原点对齐外，新增**整幅地图最坏角点米制漂移上限校验**：
     - `abs(live.resolution_m - base.resolution_m) * max(live.width, live.height) <= 1e-3`（整图最大累积缩放偏差 `<= 1 mm`）；
     - `abs(wrap_angle(live_yaw - base_yaw)) * max(live.width, live.height) * base.resolution_m <= 1e-3`（整图最大累积旋转偏差 `<= 1 mm`）；
     - 满足 720×720 float32 合法图（累积偏差 `< 0.01 mm`）继续通过，同时坚决拒绝 6,400 格 `0.05` vs `0.04999901`（累积偏差 `6.34 mm > 1 mm`）的漂移图！
2. **P2-R6-01（`swept_clear()` 接受 `bool` 和数字字符串）**：
   - `swept_clear()` 改用与 `contracts.py` 一致的严格有限实数归一化（拒绝 `bool` 与 `str`，接受 `int/float/numbers.Real` 并转为原生 `float`）。
3. **P2-R6-02（`EventStore.review()` / `river_step()` 混合精度时间戳比较漏检 20 ms 倒退）**：
   - 在 `EventStore.review()` 与 `river_step()` 入口先将 `time_s` 归一化为原生 64 位 Python `float`，再与事件历史时间戳做单调比较。

---

## 5. 验收要求
- 在 `tests/test_v8_closure.py` 与 `scripts/verify_mujoco_acceptance.py` 中固化全部 **13 项 Round-6 反例**（含 `X=1.083 m`、plate center `0.44475 m` + 10 mm 薄板、6 组静墙+立柱位置/步长、4,072 外点看门狗非阻塞 `< 20 ms`、float32 时间戳同戳冲突、惰性 replay、6,400 格大地图漂移拒收）；
- 全部单测（venv + stdlib）、全部 MuJoCo 验收（含 2,400 组静墙矩阵 0 误锁）、200 组 8 核 CPU 回归 0 失败；无残留 `tests/patrol_vn` 或 `MUJOCO_LOG.TXT`。

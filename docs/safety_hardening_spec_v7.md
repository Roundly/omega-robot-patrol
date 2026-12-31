# Omega Robot 视觉导航组安全加固规格（v7 · 彻底清零 Round-5 全部 6 P0 + 5 P1 + 2 P2）

> **目标**：从机制层一次性消除 Round-5 独立审计暴露的最后 **6 项 P0、5 项 P1 和 2 项 P2** 软件缺陷，并固化全部反例，在 Round-6 独立审计中达成 **`SOFTWARE GO（0 P0, 0 P1, 0 P2 软件缺陷）`**。

---

## 1. 6 项 P0 根因级修复规格

1. **P0-R5-01（侧向外部静止块距移动障碍 29.6 mm 触发体素合并，丢失向内切入历史导致 29 次碰轮，`depth_guard.py`）**：
   - 在侧向缓冲带追踪中实施**合并谱系继承（Union-of-Provenance）**：每条追踪轨迹维护 `approaching` 标志、最早外沿锚点 `max_abs_y` 与历史最小 `|y|`；当两个临近簇发生临时合并（或重分裂）时，合并后的簇**必须继承所有组成前驱轨迹中最保守的向内运动历史（`approaching |= prev.approaching`、`max_abs_y = max(prev.max_abs_y)`、以及最近向内速度）**，绝不因旁侧静止块贴近 29.6 mm 而擦除已建立的 7 帧向内切入史！
2. **P0-R5-02（0.030 m/s 慢速下降板每次仅降 1 mm 逃过单帧 2 mm 阈值，随后上板后退放行撞轮，`depth_guard.py`）**：
   - 为每个被追踪表面维护**多帧累计顶部高度锚点 `z_anchor`**（首次关联到的顶高，跨帧沿用而非每帧重置）；只要累计下降量 `z_anchor - z_curr >= 0.004 m`（4 mm，覆盖连续 4 帧 1 mm/帧的慢降），即标记该目标 `descending = True`，**永久禁止其触发墙面旋转豁免**！静态墙 `z_anchor - z_curr ≈ 0`，不受影响。
3. **P0-R5-03（入参帧龄 + 处理耗时之和超过 `max_depth_age_s` 仍放行 `CLEAR`，`depth_guard.py`）**：
   - 在提交时刻严格校验**总帧龄**：`total_age_s = (now_s - timestamp_s) + (time.monotonic() - start_mono)`；凡 `total_age_s > self.max_depth_age_s` 一律返回 `FAULT_STALE_DEPTH` 且不推进 `_last_s`！
4. **P0-R5-04（`np.float32(1000000.0)` 混合精度时钟减法抹掉 280 ms 帧龄，`depth_guard.py`）**：
   - 在 `process()`、`process_points()`、`watchdog()`、`reset()` 入口**第一时间**将 `timestamp_s` 与 `now_s` 归一化为原生 Python 64 位 `float`，后续全部帧龄与水位计算严禁使用 `np.float32` 参与减法。
5. **P0-R5-05（活跃目标延迟队列中的 `ABORTED` / `CANCELLED` 终态故障被丢弃，`mission_fsm.py`）**：
   - 在 `on_status()` 针对 `active_goal_id` 的延迟回调分支（`received_at_s < now`）中，除保留 `MOVING` / `not standstill_verified` 外，**同样保留合法的 `ABORTED` / `CANCELLED` 终态故障证据**：推进 `_active_status_watermark_s`、撤销 `SETTLING/INSPECTING` 并立即登记 `CONTROLLER_FAULT` + 停机！
6. **P0-R5-06（`np.float32(1000000.0)` 接收时间戳绕过滨江围栏与取消互锁，`mission_fsm.py`）**：
   - 在 `on_status()`、`observe_pose()`、`watchdog()` 及所有公开入口**统一在入口处一次归一化 `received_at_s = float(received_at_s)` 与 `now_s = float(now_s)`**，后续所有偏移校验与队列排序一律使用归一化后的 Python 64 位 `float`。

---

## 2. 5 项 P1 + 2 项 P2 根因级修复规格

7. **P1-R5-01（静态墙旁 1 根无关立柱破坏全局墙面拟合导致 11° 误锁，`depth_guard.py`）**：
   - 取消全帧全局单墙面拟合，改为**局部邻域面片拟合**：仅取消失点预测位置 `(x_pred, y_pred)` 水平紧邻半径内（如 `<= 0.25 m` 且高度相邻）的点拟合局部垂直墙面，彻底隔离远处无关立柱（如 `(0.65, 0.72, 0.40)`）的干扰！
8. **P1-R5-02（高频 10 ms `watchdog()` 轮询不断递增 `_generation` 饿死 30/30 正常帧，`depth_guard.py`）**：
   - 将 `_reset_generation` 与重复 `watchdog()` 故障汇报解耦：仅在 `reset()` 或实际安全状态变更时递增 `_reset_generation`，**严禁**在已处于 `FAULT_STALE_DEPTH` 的重复 `watchdog()` 轮询中递增 `_reset_generation`！提交时校验 `_reset_generation == start_reset_gen`、`timestamp_s > max(_watermark_s, _reset_after_s)` 且 `total_age_s <= max_depth_age_s`，既杜绝过期/重置前帧混入，又彻底消除看门狗轮询饿死！
9. **P1-R5-03（`ReplayDetector` 丢失 `_DetectionBatch.incomplete` 标记导致复查误销项，`vision_pipeline.py`）**：
   - `ReplayDetector.__init__()` 保留输入批次的 `incomplete` 与 `dropped_count` 元数据，返回 `_DetectionBatch(..., incomplete=..., dropped_count=...)`，保证离线回放与在线 VLM 行为完全一致。
10. **P1-R5-04（异步 `submit()` 冻结异常可选深度图前抛错，压制了 `落水` 紧急报警，`vision_pipeline.py`）**：
    - `VisionPipeline.submit()` 安全包裹可选 `depth_m` 冻结过程：若深度含 `None` 行或迭代器抛 `OSError`/`TypeError`，捕获并存为异常深度占位对象而非阻断推理调度，确保 `落水` 急报回调与 `VisionResult` 照常交付、依赖深度的兄弟项安全降级 `pending_review`。
11. **P1-R5-05（大坐标 `500000 m` 处 `float32` 路径在 `swept_clear()` 中因 32 位精度舍入漏检 5 mm 碰撞，`map_planner.py`）**：
    - 在 `swept_clear()`、`plan()` 及相关几何辅助入口将路径点坐标统一归一化为原生 Python 64 位 `float` 后再执行所有减法与碰撞扫掠计算，消除大坐标 float32 精度坍塌。
12. **P2-R5-01（`watchdog()` / `invalidate_map()` 先报传感器过期/地图失效而漏记已到期的 `CONTROLLER_FAULT`，`mission_fsm.py`）**：
    - 在 `watchdog()` 与 `invalidate_map()` 退役目标前先执行 `_controller_deadline_expired(now)`，确保已过期的 ACK/心跳/目标超时一定同时登记 `CONTROLLER_FAULT`。
13. **P2-R5-02（`scripts/verify_mujoco_acceptance.py` 补全 v6 + v7 全部回归测试校验）**：
    - 在验收脚本中纳入 `test_v6_closure` 与新增 `test_v7_closure`（涵盖全部 13 项 Round-5 反例），并加入上述 3 组新 MuJoCo 反例（`X=1.090 m` 侧向合并、`0.030 m/s` 慢降板 + 后退上板、静墙 + 无关立柱旋转）。

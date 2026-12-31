# Safety Hardening Specification v11 (Round-9 Structural Invariant Closure)

> **Source**: Independent Round-9 read-only audit of `v10` by `6.3astra` (`SOFTWARE NO-GO`: all 6 Round-8 regressions passed, 0 hygiene issues, **3 P0 + 4 P1 structural software defects** + 1 ordinary-patrol `改判` dedup integration improvement).
> **Goal**: Replace every remaining single-record or fixed-constant limit with its clean general invariant so Round-10 independent read-only audit achieves **`SOFTWARE GO`** (0 P0, 0 P1).
> **Strict Boundaries**: Do NOT modify tracked files under `models/`, `examples/`, or `tools/`. Do NOT edit `docs/progress_report_for_senior.md`. Keep pure-stdlib fallback working under system `python3`. Never create `tests/patrol_vn` or `MUJOCO_LOG.TXT`.

---

## 1. Structural Root-Cause Fixes (v11)

### P0-R9-01 & P0-R9-02 — Dynamic ego-displacement association gate & clipped-edge approach velocity (`src/patrol_vn/depth_guard.py`)
- **Failures**:
  1. Single dropped depth frame (omitting frame 12, 13, or 14) on `+45°` crossing (`0.25 m/s`, lateral `0.45 m/s`, `y0 = 0.657`, `3 mm` separation) makes `ego_dx = 16.667 mm > fixed LATERAL_LINK_M (15 mm)` -> breaks `overlaps()`, loses anchor, causes **30 wheel-contact frames**.
  2. Continuous 30 Hz faster crossing (`robot 0.46 m/s`, lateral `0.80 m/s`, `y0 = 0.630`, `3 mm` separation) makes `ego_dx = 15.333 mm > 15 mm` -> causes **43 wheel-contact frames**.
  3. Continuous 30 Hz slower angled crossing (`robot 0.25 m/s`, lateral `0.35 m/s`, `y0 = 0.605`, `±45°`, `3 mm` separation) has 9 consecutive inward steps (`619.598 -> 589.617 mm`, `30.0 mm` travel!), but bottom-row perspective clipping reduces apparent lateral velocity to `0.09994 m/s < hardcoded 0.12 m/s` -> causes **28 wheel-contact frames**.
- **Structural Fixes**:
  1. **Ego-scaled association gate in `_lateral_loss` (`overlaps` & `recover` & `support`)**:
     - When an exterior edge is clipped at the camera's lower frustum (`x = x_blind(z)`), moving the robot forward by `ego_dx` (`abs(delta.x_m)` when `delta is not None`, else `abs(dx)`) shifts the camera's lower clipping intersection along the obstacle surface by `ego_dx` in `+x` relative to the ego-projected prior point `old`!
     - Scale the longitudinal association tolerance with the elapsed ego displacement: e.g. `x_tol = min(self.MATCH_M, max(self.LATERAL_LINK_M, ego_dx + self.LATERAL_CELL_M))` (and when a single frame is dropped or `dt` spans multiple frames, scale `y_tol` for moving-edge continuation by `min(self.MATCH_M, max(self.CELL_M, abs(advance) + self.CELL_M))` and `slack` accordingly), while keeping `not static(p)` strictly enforced so pre-existing stationary-neighbor voxels are ALWAYS excluded!
     - Also ensure `recover()` uses the same ego-scaled `overlaps` when linking across a dropped frame or fast step, AND ensure `static(p)` properly projects prior points across `dt` (`delta` or `dx = speed * dt`).
     - Wait: verify when `tr.missing_since_s` or a dropped frame occurs (e.g., frame 11 -> frame 13, `dt = 66.7 ms` within `max_depth_age_s = 250 ms`), `ego_dx` uses the actual `dt = t - prior.timestamp_s` (so `0.25 * 0.0667 = 16.67 mm`, `0.46 * 0.0333 = 15.33 mm`, `0.50 * 0.0667 = 33.33 mm` all stay cleanly inside `x_tol <= MATCH_M`!).
  2. **Physics-based clipped-edge approach velocity threshold (`depth_guard.py:1193-1195`)**:
     - Replace the arbitrary `velocity >= 0.12` floor with a realistic lower floor (`velocity >= 0.04` or `0.05` m/s) paired with the existing `steps >= 2`, `travel >= 0.025`, and braking-horizon corridor-entry check `abs(edge.y) - velocity * horizon <= self.half_width_m + self.CELL_M` (keeping `steps >= 2` and `travel >= 0.025 m` so stationary objects with `0` steps / `0` travel NEVER trigger!).
     - Note: for an angled obstacle clipped at the bottom row, `0.35 m/s` true lateral speed minus `0.25 m/s` robot speed yields `0.10 m/s` apparent velocity, which comfortably clears `0.05 m/s` AND `0.5896 - 0.10 * 0.5625 = 0.533 <= 0.60`, latching cleanly at frame 16 with **0 wheel contacts**!
  3. **Verification**: All three counterexamples (dropped frame 12 / 13 / 14; `0.46 m/s + 0.80 m/s`; `0.25 m/s + 0.35 m/s` mirrored `±45°`; all 8 vectorized modes + scalar/stdlib replay) latch on the loss frame with **0 wheel contacts**, and all stationary controls retain **0 false blind latches**.

### P0-R9-03 — Multi-cancellation audit map (`src/patrol_vn/mission_fsm.py`)
- **Failure**: Storing only one `_last_cancelled_goal_id` causes a second cancellation (`CANCEL 2` -> verified stop) to overwrite Goal 1's audit record, so 14 subsequent `MOVING` reports from Goal 1 are silently ignored and `resume()` emits `GOTO 3`.
- **Structural Fix**:
  1. Replace the single scalar `_last_cancel_*` fields with a dictionary **`self._cancelled_goals: dict[int, tuple[float, float, float, float]] = {}`** mapping `goal_id -> (standstill_s, issued_s, pre_stamp_s, reject_stamp_s)`.
  2. Every verified cancellation standstill inserts/updates `self._cancelled_goals[status.goal_id]`.
  3. In `on_status()`, whenever `trusted and motion` arrives for ANY `goal_id in self._cancelled_goals` (other than current `cancel_pending_goal_id`) with `status.timestamp_s >= record.standstill_s`:
     - If `self.active_goal_id is not None` OR `self.cancel_pending_goal_id is not None` OR **`status.goal_id < self._sequence`** (meaning a subsequent goal was already issued after that cancelled goal!): immediately escalate `self._stop(MotionState.FAULT, "cancelled_goal_still_moving", now, "ESTOP_ESCALATION")`!
     - Otherwise (no newer goal was ever issued since `status.goal_id` was cancelled): revoke the accepted standstill, restore `cancel_pending_goal_id = status.goal_id` with its original `issued_s`, `pre_stamp_s`, and advanced `_cancel_reject_stamp_s`, restore `CANCEL_PENDING` inhibit/state, and immediately run `_check_cancel_timeout()`.
  4. Verify multi-cancellation handover sequences (2+ sequential cancellations, float64 and float32, standalone and integrated with `EventStore` + HTTP M02 interruption) immediately escalate `FAULT` / `ESTOP_ESCALATION` and refuse `GOTO 3`.

### P1-R9-01 — Stationary pause tolerance to micro-yaw (`55° → 55.001°`) & 1 mm single-pixel quantization flips (`src/patrol_vn/depth_guard.py`)
- **Failure**: Canonical wall/post turn `54°, 55°, 55.001°, 56°..110°` OR a single pixel flipping `910 -> 911 mm` during an exact stationary pause permanently false-latches because:
  1. Lines 1317–1323 check `len(tracks.near) < len(prior.near)` (broken whenever 1 pixel shifts by 1 mm across a 40 mm voxel boundary, merging two adjacent voxels into one!) and require `<= 2 mm` distance against voxel-reduced `strips` (where voxel representatives can be up to `CELL_M` apart on the same static surface!).
  2. Line 862 checks `abs(after.normal - local.normal) <= 1e-4` for `without_pose` `stationary` detection, which fails when 1 pixel flips `910 -> 911 mm` or yaw shifts `0.001°`.
- **Structural Fix**:
  1. Remove the brittle `len(tracks.near) < len(prior.near)` and `2 mm` voxel-representative check in lines 1314–1323.
  2. Keep `paused` ONLY excusing `was_hidden` (points already in `prior.occluded`, carried forward under `STOP_OBSTACLE`). All visible `prior.near` points go through the standard ego-compensated `(x, y)` visibility check in the main loop (using tight `tolerance = self.CELL_M` during `paused` so a real disappearing obstacle still latches immediately, while a 1 mm / `0.001°` voxel-boundary merge onto an adjacent static voxel within `CELL_M` on the same surface succeeds cleanly!).
     - *(Double-check)*: Verify all 80 Round-9 translation and visible-obstacle disappearance controls during pauses STILL latch immediately! If a small visible obstacle sits next to a wall, note `bottom` z-check and `CELL_M` (or checking `old` against `frame.wall_points` / `strips` within `CELL_M`) keeps every disappearance control latching immediately.
  3. In `_wall_turn` (line 860–865), relax `without_pose` `stationary` normal agreement slightly for 1 mm quantization / micro-jitter (e.g., `abs(math.remainder(after.normal - local.normal, math.tau)) <= 0.003` when `abs(after.distance - local.distance) <= 0.002` and `abs(after.top - local.top) <= 0.002`) so a 1-pixel `910 -> 911 mm` flip or `0.001°` yaw jitter during a pause is cleanly classified as `stationary` (or small pure turn) rather than a false latch!
  4. Verify `54°, 55°, 55.001°, 56°..110°` AND single-pixel `910 -> 911 mm` stationary pause across all 16 combinations (mirrored, pose/no-pose, exact/1 mm, synthetic/real) reach `CLEAR` by `110°` with 0 false latches, AND all 80 translation/disappearance controls still latch immediately!

### P1-R9-02 — Paused low-wall turn without pose losing `was_turning` memory (`src/patrol_vn/depth_guard.py`)
- **Failure**: Static `0.56 m` wall at `0.666 m`, no pose, 1 mm depth, yaw `[5, 4, 3, 2, 2, 1, 0, -1]°` (and exact-depth `0.60 m` wall at `0.625 m`) permanently latches at resumed `1°`, because the duplicate `2° -> 2°` frame sets `turning = False` (`changing == False`), so on resumed `2° -> 1°` the narrow horizontal wall sliver (`span < 0.16 * width`) sees `was_turning == False` and fails `_patch_turn`.
- **Structural Fix**:
  1. Add `turn_memory: bool = False` on `_Tracks`.
  2. When `speed == 0`, `delta is None`, `solid` (`prior.solid and frame.solid`), `(prior.turning or prior.turn_memory)` is `True`, and the visible horizontal wall patch matches statically (`before is not None and after is not None`, `overlap`, `abs(after.top - before.top) <= 0.002`, unchanged `left/right/low/radii` within quantization tolerance — i.e., a genuine stationary pause on the intact wall sliver!), set `tracks.turn_memory = True` (while keeping `tracks.turning = False` on the pause frame itself!).
  3. Pass `was_turning = prior.turning or prior.turn_memory` into `_patch_turn()` so when rotation resumes (`2° -> 1°`), the resumed changing sliver is recognized as continuing the established turn!
  4. Also check that on the pause frame `2° -> 2°` itself, `was_hidden` / `wall_hold` / `solid` points remain safely held under `STOP_OBSTACLE` without latching.
  5. Verify `[5, 4, 3, 2, 2, 1, 0, -1]°` (1 mm `0.56 m @ 0.666 m` and exact `0.60 m @ 0.625 m`, plus multi-frame pauses and mirrored directions) passes with 0 false latches, while descending plates / detached strips / translating obstacles still latch!

### P1-R9-03 — Out-of-order intervening `ABORTED` / `CANCELLED` during settling window (`src/patrol_vn/mission_fsm.py`)
- **Failure**: After verified `SUCCEEDED` (`0.0 s`) and `STOPPED` heartbeat (`+500 ms`), an out-of-order `ABORTED` or `CANCELLED` stamped `+437.5 ms` is discarded by `status.timestamp_s < watermark`, allowing inspection to complete and emit `GOTO 2`.
- **Structural Fix**:
  1. In `on_status()` at `mission_fsm.py:508-512`, when `watermark is not None and status.timestamp_s < watermark`:
     - If `status.state in ("ABORTED", "CANCELLED")` AND (`(self._settled_since is not None and status.timestamp_s >= self._settled_since)` OR `(self._standstill_started_stamp_s is not None and status.timestamp_s >= self._standstill_started_stamp_s)`):
       - Halt immediately via `self._stop(MotionState.BLOCKED_HOLD, status.reason or status.state, now, "CONTROLLER_FAULT")` (revoking `SETTLING`/`INSPECTING` and issuing `CANCEL`!), matching ordered failure semantics!
  2. Preserve `test_v7_closure.py:241` (`CANCELLED` at `0.19 < _standstill_started_stamp_s (0.20)` remains ignored as pre-standstill).

### P1-R9-04 — Out-of-order in-window out-of-tolerance `PoseSample` (`src/patrol_vn/mission_fsm.py`)
- **Failure**: During `SETTLING`/`INSPECTING`, a delayed pose stamped `+437.5 ms` with a `0.16 m` position excursion (or yaw excursion `> settle_yaw_rad`) delivered at `+510 ms` after a `+500 ms` pose is discarded at `t < self._latest_pose.timestamp_s`, allowing `GOTO 2` at `+520 ms`.
- **Structural Fix**:
  1. In `observe_pose()`, BEFORE returning `False` on `t < self._latest_pose.timestamp_s` (or `t < self._pose_s`):
     - If `self.state in (MotionState.SETTLING, MotionState.INSPECTING)` and `target is not None` and `not self.safety_latched` and `self._stopped_s is not None` and `t >= self._stopped_s` and `(self._settle_after_s is None or t >= self._settle_after_s)` and `(self._settled_since is not None and t >= self._settled_since)`:
       - Check safety/degradation (`not pose.quality_ok or pose.frame_id != "map"` or epoch mismatch or river fence violation -> fault!) AND check settlement tolerance (`outside = hypot(x - target.x, y - target.y) > target.settle_xy_m or abs(remainder(yaw - target.yaw, tau)) > target.settle_yaw_rad`).
       - If `outside`: revoke `INSPECTING` back to `SETTLING`, reset `self._settled_since = None` and `self._inspection_s = None`, and advance `self._settle_after_s = max(self._settle_after_s or -math.inf, self._pose_s if self._pose_s is not None else t)` so a fresh continuous `target.settle_time_s` settling window is required after the excursion!
  2. In-tolerance delayed poses still safely return `False` without advancing `_latest_pose` or `_pose_s`.

### Bonus Integration Closure (Round-9 §5) — Ordinary patrol dedup after `改判` (`src/patrol_vn/vision_pipeline.py`)
- In `associated(a, b, ...)`, match categories using each event's category set (`{e.category}` plus `{e.review.original_category}` when `e.review and e.review.decision == "改判"`) so ordinary patrol passes over an unchanged reclassified hazard merge into the existing event instead of spawning a duplicate original-category alert at zero displacement.

---

## 2. Mandatory Regression & Acceptance Expansion

1. Add `tests/test_v11_closure.py` covering all 7 defects + bonus `associated()` reclassification dedup thoroughly (vectorized & scalar, exact & 1 mm, float32 & float64, dropped frames 12/13/14, `0.46/0.80` & `0.25/0.35` crossings, multi-cancellation handover, `55°→55.001°` & `910→911 mm` pauses, `[5,4,3,2,2,1,0,-1]°` low wall, out-of-order `ABORTED`/`CANCELLED`, out-of-order XY & yaw pose excursions, and patrol dedup after `改判`).
2. Extend `scripts/verify_mujoco_acceptance.py`:
   - Add `v11_dropped_and_speed_crossings` (dropped frames 12/13/14, `0.46 m/s + 0.80 m/s`, `0.25 m/s + 0.35 m/s` mirrored `±45°`, exact & 1 mm, both pose & synthetic modes) -> **0 wheel contacts**.
   - Add `v11_pause_jitter_and_low_wall` (`54, 55, 55.001, 56..110°` & `910 -> 911 mm` pixel flip across all 16 combinations + `[5,4,3,2,2,1,0,-1]°` low wall `0.56 m @ 0.666 m` 1 mm & `0.60 m @ 0.625 m` exact) -> **0 false latches**.
   - Register `test_v11_closure` in `CLOSURE_MODULES`.

## 3. Acceptance Gate for v11
- `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests`: 100% pass, 0 failures, 0 errors, 0 skips.
- `PYTHONPATH=src python3 -m unittest discover -s tests`: 0 failures, 0 errors (stdlib-only intact).
- `PYTHONPATH=src .venv/bin/python scripts/verify_mujoco_acceptance.py`: ALL checks PASS.
- `PYTHONPATH=src .venv/bin/python scripts/hpc4/run_cpu_regression.py --out build/local_sim/cpu_v11 --seeds 200 --seed 4217 --workers 8`: 0 failures, 0 skips (run sequentially, never concurrently with acceptance).
- Hygiene: `test ! -e tests/patrol_vn && test ! -e MUJOCO_LOG.TXT`, `git diff --stat` empty (54 tracked files unchanged).
- Independent **Round-10 read-only audit by `6.3astra`** returns **`SOFTWARE GO`**.

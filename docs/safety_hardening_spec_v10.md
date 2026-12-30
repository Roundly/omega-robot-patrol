# Safety Hardening Specification v10 (Round-8 Closure Plan)

> **Source**: Independent Round-8 read-only audit of `v9` by `6.3astra` (`SOFTWARE NO-GO`: 6/6 Round-7 specified regressions passed, 0 hygiene issues, **2 P0 + 4 P1 genuine operational software blockers**).
> **Goal**: Close all 6 blockers at their root causes cleanly so Round-9 independent read-only audit achieves **`SOFTWARE GO`** with 0 P0 and 0 P1 software defects.
> **Strict Boundaries**: Do NOT modify tracked files under `models/`, `examples/`, or `tools/`. Do NOT edit `docs/progress_report_for_senior.md`. Keep pure-stdlib fallback working under system `python3`. Never create `tests/patrol_vn` or `MUJOCO_LOG.TXT`.

---

## 1. Root-Cause Fixes Required (v10)

### P0-R8-01 — Stationary neighbor concealing slower/angled crossing obstacle (`src/patrol_vn/depth_guard.py`)
- **Failure**: Moving box `0.50 × 0.04 × 0.35 m`, yaw `+45°`, center `(0.833, max(0, 0.657 - 0.45*t), 0.175)`, 3 mm in front of stationary neighbor `(1.236918831, 0.610, 0.175)` at robot speed `0.25 m/s` (30 Hz) is visible for 5 frames (`617.60 -> 611.60 -> 605.61 -> 597.61 -> 591.62 mm`, true travel `25.98 mm >= 25 mm`), then enters the blind zone at frame 16. Because `support` selection at `depth_guard.py:1110-1115` minimizes `abs(abs(p.y) - expected)` instead of selecting the innermost (`abs(p.y)`) valid non-static edge, it picks `593.61 mm` (`23.98 mm < 25 mm`), leaving `approaching=False` and causing **30 wheel-contact frames** (also reproduces at `0.65 m/s`, `y0 = 0.755 m`, both encodings, both pose modes, both synthetic modes, and scalar replay).
- **Root-Cause Requirement**:
  1. Among all candidate points `p` in `cluster.points` that pass `overlaps(old, p)`, `abs(p.y) <= abs(old.y) + 0.01`, `not static(p)`, and the inward-consistency gate around `expected`:
     - Allow realistic inward-prediction slack for 1-frame voxel-quantization velocity noise (e.g., `abs(abs(p.y) - expected) <= max(self.LATERAL_LINK_M, 0.5 * abs(tr.inward_mps) * (t - seen_s) + self.LATERAL_CELL_M)` while still rejecting far-inward stationary-neighbor jumps), AND
     - **Select the INNERMOST edge (`key=lambda p: (abs(p.y), p.x, -p.v)`)** rather than the point closest to `expected`!
  2. Verify BOTH Round-8 counterexamples (`+45°` & mirrored `-45°`, `0.45 m/s, y0=0.657` AND `0.65 m/s, y0=0.755`, 3 mm separation, exact & 1 mm depth, both pose modes, both synthetic modes, plus scalar replay) latch on frame 16 with **0 wheel contacts**, while all 56 stationary controls (and stationary neighbor at all 5 exterior X positions) have **0 false blind latches**.

### P0-R8-02 — Cancellation losing contradictory motion evidence after accepting an older stop (`src/patrol_vn/mission_fsm.py`)
- **Failure**: At `B = 1,000,000` (float32 tick = `62.5 ms`), Goal 1 reports `MOVING` at `+15 ms`, `DEPTH_BLIND` issues `CANCEL 1` at `+50 ms`, older verified `STOPPED(True)` sampled at `+40 ms` (float32 `1000000.0625`) arrives at `+70 ms` and clears `cancel_pending_goal_id = None`. Then `MOVING(False)` sampled at `+60 ms` (same float32 `1000000.0625`) plus 19 more `MOVING` reports through `+1.25 s` are silently ignored; clearing `DEPTH_BLIND` and calling `resume()` emits **`GOTO 2`** while Goal 1 is still moving.
- **Root-Cause Requirement**:
  1. Preserve the last cancelled goal's audit record (`_last_cancelled_goal_id`, `_last_cancel_issued_s`, `_last_cancel_standstill_s`, `_last_cancel_pre_stamp_s`, `_last_cancel_reject_stamp_s`) after accepting standstill!
  2. In `on_status()`, if a trusted (non-future, matching `synthetic`) status arrives for `status.goal_id == self._last_cancelled_goal_id` with contradictory evidence (`status.state == "MOVING"` or `not status.standstill_verified`) AND `status.timestamp_s >= self._last_cancel_standstill_s` (note `>=` catches both same float32 tick AND any newer timestamp!):
     - **If no new goal has been dispatched (`self.active_goal_id is None`)**: revoke the accepted standstill! Restore `self.cancel_pending_goal_id = status.goal_id`, restore the **original `self._cancel_issued_s = self._last_cancel_issued_s`** (so `cancel_timeout_s` still escalates to `FAULT` + `ESTOP_ESCALATION` on the original deadline!), restore `self.active_inhibits["CANCEL_PENDING"] = "awaiting_verified_standstill"`, restore `self._pre_cancel_stamp_s = self._last_cancel_pre_stamp_s`, advance `self._cancel_reject_stamp_s = max(self._last_cancel_reject_stamp_s, self._last_cancel_standstill_s, status.timestamp_s)`, set `self.state = MotionState.CANCEL_PENDING` if currently `YIELDING` (never demoting `FAULT` or `BLOCKED_HOLD`), and immediately evaluate cancel-timeout escalation (`now - self._cancel_issued_s > self.cancel_timeout_s` -> `FAULT` + `ESTOP_ESCALATION`).
     - **If a new goal was already dispatched (`self.active_goal_id is not None`)**: immediately escalate via `self._stop(MotionState.FAULT, "cancelled_goal_still_moving", now, "ESTOP_ESCALATION")` so concurrent motion of a cancelled goal halts the newly dispatched goal immediately.
  3. Genuinely older delayed reports for `_last_cancelled_goal_id` with `status.timestamp_s < self._last_cancel_standstill_s` remain safely ignored.

### P1-R8-01 — 1 mm quantized static-wall matrix false-latching (32/2,400 sweeps) (`src/patrol_vn/depth_guard.py`)
- **Failure**: Running the full 2,400-sweep static-wall matrix (heights `0.5, 0.6, 0.8, 1.6, 1.8 m` × distances `0.55..1.2 m` × steps `1..10°` × forward/reverse × with/without pose) with 1 mm quantized depth yields **32/2,400** false-latching sweeps (e.g. `0.60 m` wall at `0.55 m`, `0° -> 1°`, `prior.solid=True, frame.solid=True, turning=True`), because 1 mm depth rounding shifts the sampled `z` of a flat horizontal wall top by `+0.52 mm` across a 40 mm voxel, violating `h.z <= old.z + 1e-6` at `depth_guard.py:1347`.
- **Root-Cause Requirement**:
  1. In `_lost()` at `depth_guard.py:1346-1350`, when `solid` (`prior.solid and frame.solid`, i.e., both consecutive frames are single unbroken continuous rasters with zero depth jumps/breaks) and `old not in prior.descending`: allow `h.z <= old.z + 0.002` (2 mm) for 1 mm depth quantization jitter across the solid top/face, while keeping the strict `1e-6` / `0.0001` threshold whenever `not solid` (preserving 100% strictness on all detached-strip, descending-plate, and multi-object scenes!).
  2. Add `static_wall_matrix_1mm` (all **2,400 sweeps, 65,280 frames** under 1 mm quantized depth) to `scripts/verify_mujoco_acceptance.py` and verify **0/2,400 false blind latches** for BOTH exact and 1 mm encodings, while all descending-plate and detached-strip checks (exact & 1 mm) still latch with 0 wheel contacts.

### P1-R8-02 — Pausing mid-turn during wall/post sweep causes permanent false latch (`src/patrol_vn/depth_guard.py`)
- **Failure**: Rotating past wall `(1.60, 1.00)` + post `(0.65, 0.72, 0.40)` with a stationary pause `54°, 55°, 55°, 56° .. 110°` causes a permanent `STOP_BLIND_LATCHED` on the duplicate `55°` frame (exact & 1 mm, both pose modes, both synthetic modes, 10 Hz & 30 Hz, scalar & vectorized), because `prior.occluded` loses its `turning=True` exemption when yaw does not change.
- **Root-Cause Requirement**:
  1. When `was_hidden` (`old` from `prior.occluded`, already holding `STOP_OBSTACLE`) AND `not translating` (`speed == 0` and no translation in `delta`):
     - If `delta is not None and abs(delta.yaw_rad) <= 1e-4` (explicit stationary pose pause), OR
     - If `delta is None` (`without_pose`) and the visible wall/frame is stationary (`tracks.wall is not None and prior.wall is not None` with unchanged wall normal/distance/top within quantization tolerance, i.e., zero apparent turn and no shrinkage/loss of visible near hits):
     - **Carry `old` forward in `tracks.occluded[self._cell(x, y, old.z)] = _Hit(x, y, old.z, u, v)`** (retaining `STOP_OBSTACLE`, never releasing to `CLEAR` while hidden and never false-latching to `STOP_BLIND_LATCHED`!).
  2. Any translation while `prior.occluded` is non-empty STILL latches immediately (`if prior.occluded and translating: return True`). Any disappearance of visible `prior.near` points or descending points during a stationary pause STILL latches immediately!
  3. Verify `54°, 55°, 55°, 56° .. 110°` (single-frame and multi-frame pauses, mirrored sides, exact & 1 mm, both pose modes, both synthetic modes, 10 Hz & 30 Hz, scalar & vectorized) holds `STOP_OBSTACLE` during the pause and reaches `CLEAR` cleanly by `110°`.

### P1-R8-03 — Out-of-order intervening motion bypassing continuous settling interval (`src/patrol_vn/mission_fsm.py`)
- **Failure**: After establishing `SETTLING` with poses from `0.0 s` and receiving a newer verified `SUCCEEDED(True)` stamped at `+500 ms`, receiving a delayed `MOVING(False)` stamped at `+437.5 ms` is discarded because `0.4375 < watermark (0.500)`. A subsequent pose at `+520 ms` enters `INSPECTING` and lets `complete_observation()` emit `GOTO 2` despite intervening motion only `82.5 ms` earlier.
- **Root-Cause Requirement**:
  1. Track `self._standstill_started_stamp_s` (controller timestamp when the current standstill/settling window began, reset to `None` on `_dispatch()` and on motion) and `self._settle_after_s` (minimum pose timestamp required to begin a fresh settling window, initialized to `None` on `_dispatch()`).
  2. In `on_status()`, when `status.goal_id == self.active_goal_id` AND `status.timestamp_s >= self._issued_s` AND `watermark is not None and status.timestamp_s < watermark`:
     - If `status.state == "MOVING"` or (`status.state in ("SUCCEEDED", "STOPPED")` and `not status.standstill_verified`):
       - Advance `self._active_motion_stamp_s = max(self._active_motion_stamp_s, status.timestamp_s)`.
       - If `self.state in (MotionState.SETTLING, MotionState.INSPECTING)` AND (`(self._settled_since is not None and status.timestamp_s >= self._settled_since)` OR `(self._standstill_started_stamp_s is not None and status.timestamp_s >= self._standstill_started_stamp_s)`):
         - Keep the newer verified standstill at `watermark` valid (`self.state = MotionState.SETTLING`),
         - **Revoke `INSPECTING`**, reset `self._settled_since = None` and `self._inspection_s = None`,
         - Advance `self._standstill_started_stamp_s = watermark` and `self._settle_after_s = max(self._settle_after_s or -math.inf, watermark)` so `observe_pose()` requires fresh consecutive in-tolerance poses starting at `t >= watermark` for the full `target.settle_time_s`!
  3. Preserve `test_v7_closure.py` behavior where an older `CANCELLED` (`0.19 < watermark 0.20`, `< _standstill_started_stamp_s`) is still rejected.

### P1-R8-04 — M02 closing unchanged hazard (`销项`) after human reclassification (`改判`) (`src/patrol_vn/contracts.py`, `event_store.py`, `vision_pipeline.py`, `mission_fsm.py`, `console.py`)
- **Failure**: After detecting `通道占用`, operator reclassifies (`改判`) it to `杂物堆放` and dispatches a designated recheck. When the robot observes the unchanged pile and the detector again predicts `通道占用` at the exact same coordinates, `VisionPipeline` only matches `expected_category == "杂物堆放"`, so it returns `RecheckResult(outcome="cleared")` (closing the work order as `销项`!) while spawning a duplicate `通道占用` event at 0 m displacement.
- **Root-Cause Requirement**:
  1. Add optional `original_category: Optional[str] = None` to `RecheckRequest` (default `None`, backwards-compatible with all existing callers and JSON payloads; validated with `_names` when set; rejected if `"落水"` in `MissionFSM.validate_recheck` and `EventStore.request_recheck`; preserved through `EventStore` JSON persistence and `console.py` serialization/deserialization).
  2. In `EventStore.request_recheck(req)`:
     - If `e.review and e.review.decision == "改判"`: auto-populate `original_category = e.review.original_category` when `req.original_category is None` (before the idempotency check, mirroring `map_epoch`), or raise `Conflict` if an explicit `req.original_category` does not match `e.review.original_category`.
     - If `e` was NOT reclassified (`not e.review or e.review.decision != "改判"`): raise `Conflict` if `req.original_category` is provided and differs from `e.category`.
  3. In `VisionPipeline._process()`:
     - Build `expected_categories = {expected}` for the active recheck; add `normalize_category(recheck.original_category)[0]` if set AND add `normalize_category(old.review.original_category)[0]` if the parent event in `prior` has `old.review and old.review.decision == "改判"`.
     - Match recheck detections against `category in expected_categories` (setting `matched = True` -> `still_abnormal / target_detected` and suppressing duplicate event creation at the target coordinates, or `uncertain = True` -> `unobservable` if coordinates are unresolved).
     - Also check `normalize_category(row.category)[0] in expected_categories` in the NMS-suppressed `covers_bearing` fallback (`outcome="unobservable", reason="target_bearing_occupied"`).
  4. Verify full M02 workflow (both sync & async, calibrated & synthetic, with & without `existing_events`, and integrated with `EventStore` + `MissionFSM` + `console`):
     - Detector returns original class `通道占用` at target -> `still_abnormal`, NO duplicate event, work order `退回整改`.
     - Detector returns reviewed class `杂物堆放` at target -> `still_abnormal`, NO duplicate event, work order `退回整改`.
     - Target area empty -> `cleared`, work order `销项`.
     - Target area empty + distant `通道占用` elsewhere -> original `cleared` (`销项`) AND distant event created as new event.

---

## 2. Mandatory Regression & Acceptance Expansion

1. Add `tests/test_v10_closure.py` covering all 6 Round-8 findings thoroughly (vectorized & scalar, exact & 1 mm depth, float32 & float64, sync & async, calibrated & synthetic, `EventStore` + `MissionFSM` + `console` M02 roundtrip).
2. Extend `scripts/verify_mujoco_acceptance.py`:
   - Add `v10_neighbor_crossing`: both Round-8 counterexamples (`0.45 m/s, y0=0.657` and `0.65 m/s, y0=0.755`, `+45°` & `-45°`, 3 mm separation, exact & 1 mm, both pose & synthetic modes) -> **0 wheel contacts**.
   - Add `static_wall_matrix_1mm`: full **2,400-sweep (65,280-frame)** static-wall matrix under **1 mm quantized depth** -> **0/2,400 false blind latches**.
   - Add `v10_paused_wall_post_turn`: `54°, 55°, 55°, 56° .. 110°` (single & multi-frame pauses, mirrored sides, exact & 1 mm, both pose & synthetic modes, 10 Hz & 30 Hz) -> **0 false blind latches, reaches `CLEAR` by `110°`**.
   - Register `test_v10_closure` in `CLOSURE_MODULES`.

## 3. Acceptance Gate for v10
- `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests`: 100% pass, 0 failures, 0 errors, 0 skips.
- `PYTHONPATH=src python3 -m unittest discover -s tests`: 0 failures, 0 errors (stdlib-only intact).
- `PYTHONPATH=src .venv/bin/python scripts/verify_mujoco_acceptance.py`: ALL checks PASS (0 wheel contacts, 0/2,400 exact & 0/2,400 1 mm static-wall false latches, 0/96 exact & 0/96 1 mm wall/post false latches, 0 paused-turn false latches, non-blocking watchdog < 2 ms call / < 20 ms scheduling).
- `PYTHONPATH=src .venv/bin/python scripts/hpc4/run_cpu_regression.py --out build/local_sim/cpu_v10 --seeds 200 --seed 4217 --workers 8`: 0 failures, 0 skips.
- Hygiene: `test ! -e tests/patrol_vn && test ! -e MUJOCO_LOG.TXT`, `git diff --stat` empty (all 54 tracked files unchanged).
- Independent **Round-9 read-only audit by `6.3astra`** returns **`SOFTWARE GO`**.

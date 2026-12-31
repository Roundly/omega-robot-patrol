# Safety Hardening Specification v9 (Round-7 Closure Plan)

> **Source**: Round-7 independent read-only audit of `v8` by `6.3astra` (`SOFTWARE NO-GO`: 13/13 Round-6 regressions passed, 0 hygiene issues, **3 P0 + 2 P1 software blockers** + 1 integration-defensive note in `vision_pipeline.py`).
> **Goal**: Close all 5 remaining software blockers and the `on_urgent` callback isolation gap at their root causes without regressing any of the 250 existing unit tests, 59 MuJoCo acceptance checks, 2,400 static-wall sweeps, or stdlib-only compatibility.
> **Strict Boundaries**: Do NOT modify tracked files under `models/`, `examples/`, or `tools/`. Keep `src/patrol_vn/` pure-stdlib compatible when NumPy is absent.

---

## 1. Root-Cause Fixes Required (v9)

### P0-R7-01 — Stationary neighbor concealing a crossing obstacle (`src/patrol_vn/depth_guard.py`)
- **Failure**: A moving crossing box (`0.50 × 0.04 × 0.35 m`, yaw `-45°`, center `(0.833, -max(0, 0.775 - 0.70*t), 0.175)`) passes `11.081 mm` in front of a stationary neighbor (`(1.245, -0.610, 0.175)`, half-extents `(0.21, 0.04, 0.175)`) at robot speed `0.25 m/s` (30 Hz). The moving obstacle merges with the stationary neighbor and establishes `approaching=True` by frame 13, then enters the blind zone at frame 16. Because `overlaps(old, p)` in `_lateral_loss` allows up to `LATERAL_LINK_M (15 mm)` in X and `CELL_M (40 mm)` in Y/Z across all points in the merged cluster, the stationary neighbor's pre-existing static surface inherits `continued` / `moving_edge` at frame 16 (and stays glued to the neighbor until frame 68), causing **23 MuJoCo wheel-contact frames** (both exact depth and 1 mm quantized depth, both pose modes).
- **Root-Cause Requirement**:
  1. **Pre-existing static surface exclusion for moving-constituent continuation**:
     - Project prior frame exterior points into the current base frame (`delta.apply((q.x, q.y))` when `delta is not None`, else `(q.x - dx, q.y, q.z)`).
     - Build a fast local spatial index (bucketed by `LATERAL_CELL_M` or `LATERAL_LINK_M`) over the prior exterior points so lookup remains O(1) per candidate point (keeping watchdog and frame latency well within budget).
     - Classify a current exterior point `p` as **pre-existing static surface** if there is a projected prior point `q_proj` within `LATERAL_CELL_M` (`8 mm`) in `(x, y, z)` such that `p` is neither closer in front than `q_proj` (`p.x >= q_proj.x - 0.002`) nor further inward toward the corridor than `q_proj` (`abs(p.y) >= abs(q_proj.y) - 0.002`).
     - When continuing a moving constituent (`tr.moving_edge is not None`, `len(sources) > 1`, OR `tr.approaching` — including if an unmerged approaching track is linked to a stationary cluster via `recover()` or center matching), a pre-existing static surface point MUST NOT satisfy `continued` visibility or increment `inward_steps`, nor hijack `moving_edge`.
     - Furthermore, when a single cluster already contains both a stationary neighbor and newly appearing non-static points from the first frame (e.g., already within `LATERAL_LINK_M` on frame 0), track the non-static constituent's `moving_edge` separately rather than collapsing it onto the stationary cluster's `edge`.
     - For any `track` with `track.approaching` or `track.moving_edge is not None`, disappearance check MUST use `visible = (i in continued)` (not merely `bool(children[i])`), so a stationary neighbor remaining in `children[i]` can never mask the moving constituent's disappearance into the blind zone.
  2. **Verification Matrix**:
     - Exact Round-7 scenario (`11.081 mm` separation, both exact and 1 mm quantized depth, both pose modes, `synthetic=False` with calibrated camera & `synthetic=True`): **latches by frame 16, 0 wheel contacts**.
     - Additional separations (`3 mm`, `6 mm`, `11 mm`, `14 mm`, `25 mm`) + mirrored `+y` (`+45°`) crossing + slow inward approach (`0.15 m/s`–`0.25 m/s`) + already-merged-on-first-frame geometry: **0 wheel contacts**.
     - Stationary controls (stationary neighbor alone, stationary `+45°` exterior box at all 5 X positions `1.083..1.105 m`, stationary neighbor + stationary exterior box, and all static wall/post sweeps): **0 false blind latches**.

### P0-R7-02 — Reordered `STOPPED` releasing cancellation under float32 timestamp ties (`src/patrol_vn/mission_fsm.py`)
- **Failure**: At `B = 1,000,000` (float32 tick = `62.5 ms`), after `CANCEL 1`, a controller `MOVING(False)` sampled at `B+60 ms` arrives before an older `STOPPED(True)` sampled at `B+40 ms`. Both round to `1000000.0625`. Because the `cancel_pending_goal_id` branch only checks `status.timestamp_s < self._cancel_status_watermark_s`, the older same-tick `STOPPED(True)` passes and releases `CANCEL_PENDING` (emitting `GOTO 2`). Also reproduces when a delayed `STOPPED(True)` is rejected after cancellation and then replayed at the same tick.
- **Root-Cause Requirement**:
  - Maintain `_cancel_reject_stamp_s` (reset to `-math.inf` in `_cancel()`).
  - Inside the `status.goal_id == self.cancel_pending_goal_id` branch (i.e., after rejecting future timestamps `> receipt + max_clock_skew_s` and mismatched `synthetic`):
    - Whenever a status is NOT an immediately accepted live verified standstill — specifically whenever `delayed` is `True`, OR `status.state not in ("STOPPED", "CANCELLED", "ABORTED")`, OR `not status.standstill_verified` — advance `_cancel_reject_stamp_s = max(self._cancel_reject_stamp_s, status.timestamp_s)`.
    - Require **`status.timestamp_s > self._cancel_reject_stamp_s`** (strictly greater) before accepting any verified standstill that clears `CANCEL_PENDING`.
  - Keep valid same-tick cancellation working when no prior pre-cancel status, motion, or delayed rejection occurred at that timestamp (e.g., `CANCEL` at `t=1.0`, immediate fresh `STOPPED(True)` at `t=1.0` when `_pre_cancel_stamp_s < 1.0`).

### P0-R7-03 — Reordered `SUCCEEDED` / `STOPPED` restoring settlement during same-tick motion (`src/patrol_vn/mission_fsm.py`)
- **Failure**: For an active goal, a previously unseen `SUCCEEDED(True)` sampled at `B+40 ms` arrives after `MOVING(False)` sampled at `B+60 ms` (both float32 `1000000.0625`). Because the guard at `mission_fsm.py:465-469` required `status.timestamp_s <= seen`, the unseen reordered `SUCCEEDED(True)` bypassed the check, entered `SETTLING` -> `INSPECTING`, and allowed `complete_observation()` to emit `GOTO 2`.
- **Root-Cause Requirement**:
  - Motion evidence MUST take unconditional precedence over every ambiguous same-tick standstill transition, regardless of arrival order or whether that standstill signature was previously observed.
  - Maintain `_active_motion_stamp_s` (reset to `-math.inf` in `_dispatch()`).
  - Whenever an active-goal status (after future-timestamp / synthetic / goal_id / `< _issued_s` / `< watermark` checks) carries motion/failure/unverified-stop/delayed veto evidence — specifically `status.state == "MOVING"` OR `status.state in ("ABORTED", "CANCELLED")` OR `not status.standstill_verified` OR `delayed` — advance `_active_motion_stamp_s = max(self._active_motion_stamp_s, status.timestamp_s)`.
    - *(Check carefully)*: Preserve the legitimate two-step arrival sequence where `ACK(False, t0)` or `SUCCEEDED(False, t0)` precedes a strictly newer `STOPPED(True, t1 > t0)` — since `t1 > t0`, `t1 > _active_motion_stamp_s` holds cleanly! And verify no existing test sends `ACK(False, t0)` + `SUCCEEDED(True, t0)` at the exact same timestamp `t0` (if an existing test does send `ACK(False, t0)` at `t0` without `MOVING`, check whether `ACK` should veto same-tick `SUCCEEDED`: note `ACK` means acknowledged/started moving, so in `test_motion.py` / `test_v*` check all `ACK` calls first — only `MOVING`, `ABORTED`, `CANCELLED`, unverified `STOPPED`/`SUCCEEDED`, and `delayed` need to veto, or all `not standstill_verified` if all existing tests use distinct timestamps; confirm against the full 250-test suite).
  - Reject any active-goal standstill transition (`status.state in ("SUCCEEDED", "STOPPED") and status.standstill_verified`) whenever `status.timestamp_s <= self._active_motion_stamp_s` (strictly greater required!).

### P1-R7-01 — Reverse and mirrored wall/post turns false-latching (exact & 1 mm quantized depth) (`src/patrol_vn/depth_guard.py`)
- **Failure**: Expanding the 4 post locations across mirrored sides (`±y`), outward and return sweeps (`0°→90°`, `90°→0°`, `0°→-90°`, `-90°→0°`), `1°/3°/5°` steps, and both pose modes yields **18/96** false-latching histories with exact analytical depth and **41/96** with 1 mm quantized depth (D435i `uint16` mm format).
- **Two Root Causes Identified**:
  1. **Lateral-bottom corner exit of vertical posts (`_continuous_faces` + `_lost`)**:
     - When a vertical post exits through the bottom-left (`u ≈ 0.5..3.5, v ≈ 479.5`) or bottom-right (`u ≈ width-3.5..width-0.5, v ≈ 479.5`) image corner during a turn, perspective lean carries the post across `u = 0` or `u = intr.width - 1` before `_continuous_faces` finishes walking 12 rows upward, causing `old in prior.faces` to evaluate `False` and `continuous` to become `False`.
     - **Fix**: In `_continuous_faces`, allow an upward continuous-depth trace to succeed if it runs without any depth discontinuity all the way until reaching the lateral image boundary (`col == 0` or `col == intr.width - 1` with `>= 1` upward continuous step, OR starting directly on the lateral boundary column `col in (0, intr.width - 1)` when `row > 0` and the adjacent upper border pixel has continuous depth), while still strictly rejecting detached floating/descending plates in the image interior (which terminate on a depth jump/void in the interior, NOT at `u = 0` or `u = width - 1`)!
     - Also ensure `occluded` corner points of a static post rotating cleanly past `abs(y) > self.half_width_m` or exiting the FOV (`u < 0` or `u >= intr.width`) clear cleanly rather than lingering or latching.
  2. **1 mm depth quantization fragility in wall plane fitting (`_wall_patch`, `_patch_turn`, `_wall_support`)**:
     - Fitting a 2D line from only 2 points (`face[0]` and farthest `b`) amplifies 1 mm RealSense quantization noise (`±0.5 mm` per endpoint over a ~`0.16–0.21 m` patch -> `~0.006 rad` normal error), tripping hardcoded `0.002 m` / `0.002 rad` thresholds and flipping `turning=False` mid-sweep.
     - **Fix**: Replace the 2-point line fit in `_wall_patch` with a **2D orthogonal total-least-squares (PCA/covariance) line fit** over all points in `face` (closed-form 2×2 eigen-solution, pure stdlib `math`), checking that the patch span (`sqrt(lambda_max)` or max projection spread) exceeds `MATCH_M`, and calibrate plane/distance/angle tolerances for 1 mm depth quantization (e.g., plane residual `<= 0.004 m`, distance invariance `<= 0.005 m`, yaw consistency `abs(turn - delta.yaw_rad) <= 0.012 rad` when `delta is not None`, and `_wall_support` plane residual `<= 0.004 m`), while strictly preserving rejection of curved/mixed/detached obstacles, non-zero translation, and all descending-plate / detached-strip / oblique-crossing safety checks!
- **Verification Matrix**:
  - Full **96-case** extended wall+post matrix (4 post coordinates × 2 mirrored sides × outward & return sweeps × `1°/3°/5°` steps × `with_pose`/`without_pose`): **0/96 false latches under BOTH exact depth AND 1 mm quantized depth**, AND follow-through past `-90°` to `-110°` returns `CLEAR` without lingering latch!
  - Existing 2,400-sweep static-wall matrix (65,280 frames): **0 false blind latches**.
  - All descending-plate (0.5 mm & 10 mm) and detached-strip checks: **all still latch with 0 wheel contacts** (both exact and 1 mm quantized depth!).

### P1-R7-02 — Untimed `reset()` admitting pre-reset frames between watchdog ticks (`src/patrol_vn/depth_guard.py`)
- **Failure**: When a frame is processed with `now_s = 5.283 ms` (between watchdog ticks) and untimed `reset("radar_clear")` is called at `7.305 ms`, `_reset_after_s` only absorbed `_watermark_s` (`timestamp_s`) and `_watchdog_s` (`0.135 ms`), omitting the frame receipt time `now_s = 5.283 ms` — allowing a queued pre-reset clear frame captured at `2.214 ms` to pass as `CLEAR`.
- **Root-Cause Requirement**:
  1. Track `self._receipt_watermark_s` (initialized to `-math.inf`, never rewound by `_clear_history()`).
  2. Update `self._receipt_watermark_s = max(self._receipt_watermark_s, now_s)` under `self._lock` in `_update()` whenever `_finite(now_s) and now_s >= 0` (including when frames fail/stale/commit) and in `watchdog(now_s)` whenever `_finite(now_s) and now_s >= 0`.
  3. In `reset(confirmation, now_s=None)`:
     - In real mode (`not self.synthetic`), **require an explicit trusted `now_s` timestamp**: if `now_s is None`, raise `ValueError("trusted reset timestamp required in real mode")`.
     - In both synthetic and real modes, advance:
       `self._reset_after_s = max(self._reset_after_s, self._watermark_s, self._watchdog_s, self._receipt_watermark_s, now_s if now_s is not None else -math.inf)`.
  4. Document this real-mode `reset(confirmation, now_s=...)` contract in `docs/interface_contract.md` (§2.1).

### P2-R7-01 (Integration Defense) — Non-throwing `on_urgent` callback isolation (`src/patrol_vn/vision_pipeline.py`)
- **Failure**: If `self.on_urgent(event)` raises an exception on the first of two distinct `落水` detections, the exception aborts processing: the second emergency callback is never attempted and no `VisionResult` is returned (sync and async).
- **Root-Cause Requirement**:
  - In `VisionPipeline._urgent()`, wrap `self.on_urgent(event)` in `try ... except Exception:` — log the error via `logging.getLogger(__name__).exception(...)` and increment an observable counter `self.urgent_callback_failures` (initialized to `0` on `VisionPipeline`) without aborting `process()` or `submit()`.
  - Every emergency detection MUST still attempt `on_urgent(event)` independently, preserve its `PatrolEvent(urgent=True, ...)`, and return the full `VisionResult` synchronously and asynchronously.

---

## 2. Mandatory Regression & Acceptance Expansion

1. Add `tests/test_v9_closure.py` covering every v9 defect (including scalar + NumPy backends where applicable, exact + 1 mm quantized depth, sync + async `VisionPipeline`, float32 + float64 `MissionFSM`, and real-mode `DepthGuard.reset`).
2. Extend `scripts/verify_mujoco_acceptance.py` to include:
   - `v9_neighbor_crossing`: the exact Round-7 `11.081 mm` stationary-neighbor crossing (exact & 1 mm quantized depth, both pose modes, `synthetic=False` calibrated) PLUS tighter separation (`3 mm`/`6 mm`) & mirrored `+45°` crossing + stationary-neighbor-alone control -> **0 wheel contacts, 0 false latches**.
   - `v9_wall_post_matrix_96`: full 96-case extended wall/post sweep matrix (4 posts × 2 mirrored sides × outward & return × `1°/3°/5°` × `with_pose`/`without_pose`) under **BOTH exact depth AND 1 mm quantized depth** -> **0/96 false latches each**, plus `-90° → -110°` follow-through returning `CLEAR`.
   - `v9_descending_1mm`: verify all 4 descending-plate cases still latch with **0 wheel contacts** even under 1 mm quantized depth (proving the TLS plane-fit tolerances didn't weaken descending-plate safety!).
   - `v9_closure` unit module included in `CLOSURE_MODULES`.
3. Update `docs/interface_contract.md` briefly with the real-mode `DepthGuard.reset(confirmation, now_s=...)` requirement and non-fatal `on_urgent` notifier isolation.

## 3. Acceptance Gate for v9
- `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests`: 100% pass, 0 failures, 0 errors, 0 skips.
- `PYTHONPATH=src python3 -m unittest discover -s tests`: 0 failures, 0 errors (stdlib-only fallback intact).
- `PYTHONPATH=src .venv/bin/python scripts/verify_mujoco_acceptance.py`: ALL checks PASS (`0` wheel contacts, `0/96` exact & `0/96` 1 mm wall+post false latches, `0/2400` static-wall false latches, watchdog non-blocking latency < 2 ms call / < 20 ms scheduling-inclusive).
- `PYTHONPATH=src .venv/bin/python scripts/hpc4/run_cpu_regression.py --out build/local_sim/cpu_v9 --seeds 200 --seed 4217 --workers 8`: 0 failures, 0 skips.
- Hygiene: `test ! -e tests/patrol_vn && test ! -e MUJOCO_LOG.TXT`, `git diff --stat` empty (all 54 tracked files unchanged).
- Independent **Round-8 read-only audit by `6.3astra`** returns **`SOFTWARE GO`**.

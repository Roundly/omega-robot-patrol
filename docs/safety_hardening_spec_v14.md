# Vision-Navigation Safety Hardening Spec v14 (Round-12 Closure)

> **Author**: Antigravity (Planner & Acceptance Owner)  
> **Implementer**: `6.3astra` (OpenAI Codex CLI, `--write`)  
> **Source Audit**: Independent Round-12 Read-Only Engineering Audit on v13 (5 P0 + 2 P1 software defects + 1 replay-harness clock-isolation improvement).  
> **Hard Constraints**:
> 1. Zero edits to any of the 54 originally tracked files in `models/`, `examples/`, `tools/`.
> 2. Core `src/patrol_vn/` and `tests/` must pass under BOTH `.venv/bin/python` (NumPy + MuJoCo 3.3.7) and stdlib-only `python3` (`PYTHONPATH=src`).
> 3. Preserve repository hygiene: no `tests/patrol_vn`, no `MUJOCO_LOG.TXT`.
> 4. Preserve ALL existing v1–v13 passing invariants (including 4,800 static-wall sweeps / 130,560 frames, 192 wall/post sweeps, 160+ stationary crossing controls, 240 slow-drift controls, 160 pause disappearance/translation controls, watchdog latency, and mall/river routes).

---

## 1. Confirmed P0 Defects to Close

### P0-R12-01 — Confirmed Crossing Motion Forgotten Across Quantized Plateaus
- **Target**: `src/patrol_vn/depth_guard.py` (`_lateral_loss`: `check_step`, continuation loop, held branch, loss check).
- **Root Cause**: On frame 14 of `0.25/0.29 m/s, y0=0.600 m` (and `0.25/0.28 m/s, y0=0.585 m`, `+45°`, 3 mm neighbor), `check_step()` establishes `guard_loss=True` via independent prior-ray free-space proof (`prior_surface(edge) is False`). On frame 15, the sampled edge stays on a 1-frame quantized plateau (`inward_step` is `False`), `guard_loss` is reset to `False` at the start of the cluster iteration without inheriting `tr.guard_loss`, and on frame 16 the obstacle disappears into the lower blind zone while `track.guard_loss` is `False` → stays `CLEAR` → 182–187/901 wheel contacts at 300 Hz.
- **General Fix Required**:
  1. Treat `guard_loss` as monotonic crossing evidence on a track: once a constituent establishes `guard_loss=True` (or `provisional=True`), preserve `guard_loss=True` across subsequent non-reversing frames (including 1-frame or multi-frame quantized plateaus where sampled `|y|` holds within quantization tolerance `abs(support.y) <= abs(old.y) + 0.005`, merges with stationary neighbors, and brief held clipped views in `_Approach(...)`) until positive evidence resolves the crossing (clear outward reversal `abs(edge.y) > abs(old.y) + 0.01`, or safe tracking by the normal in-corridor monitor).
  2. When a fused (`shared`) component tracks an explicit `moving_edge`, compute its inward speed from `max(lineage_inward_mps, travel / (t - started_s))` rather than freezing velocity to a stale pre-merge rate.
  3. Preserve `guard_loss=tr.guard_loss` (and `provisional=tr.provisional`) on the clipped-view `held` `_Approach(...)` branch so a momentarily unobserved non-blind clipped view cannot erase prior protection either.
  4. Remember: `guard_loss` NEVER emits `STOP_OBSTACLE` while the obstacle remains visible; it ONLY prevents forgetting a proven-moving bottom-clipped obstacle when it vanishes into the blind zone.
- **Acceptance**:
  - `0.25/0.29 m/s, y0=0.600 m` and `0.25/0.28 m/s, y0=0.585 m` (`±45°`, 3 mm stationary neighbor, exact + 1 mm depth, with/without pose, synthetic `True`/`False`, vectorized + scalar replay, 300 Hz contact sampling): **0 wheel contacts**, latches at or before physical disappearance (frame 16).
  - All 160+ stationary crossing controls and 240 fully-visible slow-drift controls: **0 false stops, 0 false latches**.

### P0-R12-02 — Remove Remaining Speed Cliff (`0.12 m/s`) on Urgent Bottom-Clipped Braking
- **Target**: `src/patrol_vn/depth_guard.py` (`_lateral_loss`: `check_step` and bottom-clipped `motion`/`approaching` confirmation).
- **Root Cause**: On `0.50/0.67 m/s, y0=0.6118 m, +45°` with 3 mm stationary neighbor (phase 0), frame 6 measures `3.996 mm` (`0.11987 m/s`) inward travel at the bottom row inside `reaction_limit`, predicting corridor entry within `horizon`, with independent prior-ray free-space proof (`prior_surface(edge) is False`, `guard_loss=True`). Line 1169 (`rate >= self.VISIBLE_INWARD_MPS`, `0.12 m/s`) suppressed `provisional=True` until frame 7 → 616/901 wheel contacts at 300 Hz (10.34 mm penetration). Merely lowering `0.12` to `0.05` would leave an identical cliff at `0.0499 m/s`.
- **General Fix Required**:
  1. In `check_step(old, edge, seen_s)` (which already enforces `not tracks.turning`, `edge.v >= intr.height - 1`, `inward_step` with `step > 0.001 m`, and `abs(edge.y) - rate * horizon <= self.half_width_m + self.CELL_M`):
     - Compute `free_space = (prior_surface(edge) is False)` (all 4 bracketing rays strictly inside the prior frame's FOV observed empty space `> WALL_RESIDUAL_M = 4 mm` behind `edge`).
     - Set `guard_loss = True` whenever `free_space` (removing the arbitrary `0.05 m/s` cliff when independent free-space proof exists; keep `rate >= CLIPPED_INWARD_MPS` only if needed when free-space proof is absent).
     - Set `provisional = True` whenever `edge.x <= reaction_limit` AND (`rate >= self.VISIBLE_INWARD_MPS` OR `free_space`).
  2. For bottom-clipped tracks (`clipped`) with `steps >= 2` and `guard_loss` (independent free-space proof) whose predicted trajectory enters the corridor (`abs(edge.y) - velocity * horizon <= self.half_width_m + self.CELL_M`), confirm `approaching = True` even when oblique bottom-row clipping understates average `velocity` below `CLIPPED_INWARD_MPS` (while preserving `VISIBLE_TRAVEL_M` + `VISIBLE_INWARD_MPS` for all non-clipped visible tracks and preserving `CLIPPED_INWARD_MPS` when `prior_surface` is unavailable, e.g., XYZ `process_points()`).
- **Acceptance**:
  - `0.50/0.67 m/s, y0=0.6118 m` (both `±45°`, plus adjacent `y0` / speed probes down to ~1.5 mm apparent first-step travel, 3 mm neighbor, exact + 1 mm, both pose modes, both synthetic modes, vectorized + scalar, 300 Hz contact check): brakes on frame 6 (`provisional` before loss), **0 wheel contacts**.
  - `0.25 m/s` crossings (where `edge.x > reaction_limit`) preserve existing loss-frame behavior and 0 wheel contacts.
  - All 160+ stationary crossing controls (including `0.50 m/s` with 3 mm neighbor) and all 240 fully-visible slow-drift controls: **0 false stops, 0 false latches**.

### P0-R12-03 — Detached Descending Plate Must Never Inherit Upper-Panel Height/Voxel Under 1 mm Quantization
- **Target**: `src/patrol_vn/depth_guard.py` (`_falling_points`, `_lost`).
- **Root Cause**: A 10 mm descending plate (`x=0.802 m`, initial top `0.447 m`, `-0.030 m/s`) sits below a coplanar upper panel (`z=0.670 m`, half-height `0.22 m` → bottom at `0.450 m`) moving laterally at `1.20 m/s` after frame 4 during `2° -> 0.25°` yaw. Under 1 mm optical-Z quantization, the upper panel's bottom edge rounds down to `0.4497 m`, entering the same `15 cm` Z-voxel `[0.30, 0.45)` as the plate and overwriting `frame.hits[cell]` (max-Z). In `_falling_points()`, `top = frame.hits[cell]` had `top.z - h.z = 0.0047 <= 0.01`, so `h` inherited the upper panel's `top` (even though `top in frame.faces`!), resetting `z_anchor` and `z_frames` and discarding the plate's true exposed top. Consequently `tracks.descending` remained empty at frame 3, `_wall_support` excused the missing plate at frame 4, and frame 29 returned `CLEAR` → 672 wheel contacts on subsequent `0.05 m/s` translation.
- **General Fix Required**:
  1. In `_falling_points()`, a non-face candidate `h` (`h not in frame.faces`) MUST NEVER inherit a `frame.hits[cell]` sample that belongs to `frame.faces` or is disconnected from `h` across an air gap/depth discontinuity.
  2. When `frame.depth_m is not None` and `not frame.solid`: for each non-face candidate `h`, trace directly upward in `frame.depth_m` from `(int(h.v), int(h.u))` along contiguous depth pixels (`abs(d - depth) < 0.01`, testing `col, col-1, col+1` — guaranteed `< 12` rows because 12+ connected rows are already placed in `frame.faces` by `_continuous_faces`!) to locate the detached object's **own true exposed top** pixel `(top_row, top_col)` and compute its exact 3D height `top_z`. This completely bypasses voxel collisions with any upper panel!
  3. Never select a `parent` from `prior.faces`. Store `z_anchor` and `z_frames` (and the tracked top height if separate from `h.z`) keyed by `h` (as well as the non-face `top` hit if distinct) so the plate's history is never lost on the next frame's `prior.near` lookup.
  4. Handle 1 mm optical-depth quantization cleanly: allow sub-millimetre single-frame quantization jitter (`<= 0.0005 m` relative to `parent`'s top height, provided `top_z <= anchor + 0.0005 m`) without resetting `anchor`/`count`, while still requiring cumulative net descent `anchor - top_z >= 0.0025 - 1e-7` over `count >= 3` frames (or `parent in prior.descending`), so stationary quantized surfaces (which oscillate `±0.5 mm` without net `2.5 mm` drop) never false-trigger.
- **Acceptance**:
  - 10 mm descending plate (`x=0.802`, `top=0.447`, `-0.030 m/s`) + upper panel (`z=0.670`, `upper_size=(0.001, 0.30, 0.22)` moving laterally at `1.20 m/s` after frame 4) under BOTH `2° -> 0.25°` yaw AND decaying yaw + gradual forward acceleration, exact + 1 mm depth, both pose modes, both synthetic modes, vectorized + scalar: latches on plate disappearance (frame 4), remains `STOP_BLIND_LATCHED` through frame 30+, **0 wheel contacts**.
  - All 4,800 static-wall sweeps (exact + 1 mm), 192 wall/post sweeps (exact + 1 mm), and existing `v6`/`v7`/`v8`/`v9` descending tests: **0 false latches, 0 regressions**.

### P0-R12-04 — `MissionFSM.replan()` Backdates Cancellation Before Path Materialization
- **Target**: `src/patrol_vn/mission_fsm.py` (`_commit_time`, `replan`, and state-transition methods).
- **Root Cause**: `replan()` sampled `now_s = self._time(now_s)` BEFORE `path = tuple(map(_pair, path_xy))` and reused that stale timestamp in `self._cancel(now_s)`. When planning/materialization took 25 ms (`+20 ms -> +45 ms`) and the controller sampled `STOPPED` at `+35 ms` while goal 1 was still active, `CANCEL` carried `+20 ms`, causing the pre-cancellation stop at `+35 ms` to be accepted and `GOTO 2` to be issued.
- **General Fix Required**:
  1. Add `_commit_time(self, now_s)` on `MissionFSM`: if explicit `now_s` is provided, validate it (`_real(now_s, low=0)`); if a live trusted clock is active (`self._clock is not None` or `self._monotonic_aligned`), sample `live = self._live_now()` and advance using `live if now_s is None else max(now_s, live)` (preserving caller-driven determinism when no live clock is active and never mutating `_monotonic_aligned` from historical callbacks).
  2. In `MissionFSM.replan(path_xy=(), *, mapped=False, failure=None, now_s=None)`:
     - Validate explicit `now_s` if provided (keep original `caller_now_s = now_s`).
     - Check entry deadline/state eligibility (`failure` handling, `expired`, valid state, non-None `target`) before materializing `path_xy`.
     - Materialize and validate `path = tuple(map(_pair, path_xy))` **BEFORE** calling `_cancel()`.
     - Re-sample `commit_now = self._commit_time(caller_now_s)` **AFTER** `path` is materialized!
     - Re-check `self._controller_deadline_expired(commit_now)` (if planning crossed a controller deadline, fault and return `None` without dispatching); otherwise pass `commit_now` to `self._cancel(commit_now)`, `_stop()`, `_river_path_ok()`, and `_dispatch()`.
  3. Apply `_commit_time(now_s)` consistently to ALL state-transition entrypoints (`start`, `request_recheck`, `can_finish_recheck`, `finish_recheck`, `complete_observation`, `inhibit`, `resume`, `release_hold`, `invalidate_map`, `replan`), while keeping `on_status()` and `observe_pose()` preserving separate `(receipt, now)` semantics for delayed/historical callback detection.
- **Acceptance**:
  - Deterministic lazy-path reproduction (`+20 ms` start, `+35 ms` `STOPPED`, `+45 ms` path ready, `+60 ms` feedback) AND real `MapPlanner` mall P4→F + live monotonic clock + independent controller thread on both interpreters and both `synthetic` modes: `CANCEL` is stamped at `+45 ms` (post-planning commit time), `+35 ms` `STOPPED` is rejected, NO `GOTO 2` until a post-`+45 ms` verified standstill arrives.

### P0-R12-05 — M02 Result Submission Bypasses Controller Deadline Under Lock Contention
- **Target**: `src/patrol_vn/console.py`, `src/patrol_vn/event_store.py`, `src/patrol_vn/mission_fsm.py`.
- **Root Cause**: `console.py` sampled `now = clock()` BEFORE acquiring `store._io_lock` and `store.mission_lock`; `EventStore.finish_recheck()` did not accept `clock` or sample the live clock under `mission_lock`; and `MissionFSM.can_finish_recheck()` / `finish_recheck()` did not bound explicit `now_s` by the live trusted clock. Thus 15 ms of ledger contention allowed a `1001.990 s` timestamp to bypass the 2.0 s `status_timeout_s` at `1002.005 s` and emit HTTP 200 + `GOTO 2` instead of HTTP 409 + `FAULT` + `CANCEL 1`.
- **General Fix Required**:
  1. In `EventStore.finish_recheck(self, result: RecheckResult, *, now_s=None, clock=None)`:
     - Validate `now_s` (`_real(now_s, low=0)` if not None) and `clock` (must be callable if not None, else `ValueError`).
     - Inside `with self.mission_lock:`, sample `active_clock = self._clock if clock is None else clock`; compute `live_now = _real(active_clock(), low=0) if active_clock is not None else self.mission._live_now()`; compute `commit_now = live_now if now_s is None else (max(now_s, live_now) if live_now is not None else now_s)`.
     - Pass `now_s=commit_now` into `self.mission.finish_recheck(result, now_s=commit_now)`.
  2. Apply the same `clock=None` + `max(now_s, live_now)` sampling inside `with self.mission_lock:` in `EventStore.invalidate_map()`.
  3. In `console.py` (`POST /api/rechecks/{id}/result`): pass `clock=clock` directly to `self.store.finish_recheck(RecheckResult(**body), clock=clock)` instead of pre-sampling `now = clock()` before `_io_lock` (keeping `if clock is None and self.store._external: clock = monotonic`).
  4. Combined with `_commit_time(now_s)` in `MissionFSM.can_finish_recheck` / `finish_recheck`, ALL three call paths (HTTP endpoint, `EventStore.finish_recheck`, and direct `MissionFSM.finish_recheck`) enforce deadlines at the committed transition instant.
- **Acceptance**:
  - Last controller heartbeat at `1000.000 s` (`status_timeout_s = 2.0`), caller/HTTP timestamp `1001.990 s`, 15 ms `_io_lock` contention so transition executes at `1002.005 s`: ALL paths (HTTP `POST /api/rechecks/{id}/result`, direct `EventStore.finish_recheck`, direct `MissionFSM.finish_recheck` with live clock / monotonic alignment) reject with HTTP 409 / `Conflict` / `False`, transition to `FAULT` (`CONTROLLER_FAULT`), enqueue `CANCEL 1`, and emit NO `GOTO 2`. Verified on both interpreters, both `synthetic` modes, and live TCP HTTP loopback.

---

## 2. Confirmed P1 Defects to Close

### P1-R12-01 — Stationary Micro-Yaw Still Causes Permanent False Latches
- **Target**: `src/patrol_vn/depth_guard.py` (`_wall_turn`, `_lost`, `_update`).
- **Root Cause**: Two linked issues exposed by the 8,080-history `0.001°` micro-yaw sweep (60 exact + 1 quantized false latches):
  1. During `visible_pause` (e.g., `54 -> 54.995 -> 55.000°` and `-54 -> -55.006 -> -55.011°`, exact, both pose modes), `_pause_depth_matches()` ALREADY confirmed at full unreduced pixel resolution (`|measured - zo| <= 0.1 mm`) that the exact stationary wall surface was still physically present. Yet lines 1586–1604 only skipped the reduced-voxel lookup for occluded/silhouette pixels, forcing direct matches through coarse 4 cm voxel reduction + `h.z <= old.z + 0.002` height filtering, which falsely rejected pixels that slid across a 4 cm voxel boundary (`x = 1.1200`).
  2. When `prior.occluded` was empty (e.g., `54 -> 54.952 -> 54.953°`, 1 mm, without pose), `_wall_turn` gated `stationary = True` on `prior.occluded` and `_lost` gated `paused` on `bool(prior.occluded)`, so a stationary robot with `occluded == {}` bypassed `_pause_depth_matches()` completely, allowing a 1 mm depth rounding at `z = 0.0403 m -> 0.0395 m` (below `min_height_m = 0.04 m`) to trigger a permanent false latch.
- **General Fix Required**:
  1. In `_wall_turn`: detect a stationary wall (`stationary = True` when `speed == 0`, `not turning`, `delta is None`, local/after normals within `0.003 rad`, distance within `0.002 m`, top within `0.002 m`) **regardless of whether `prior.occluded` is non-empty**.
  2. In `_lost`: define `still = not translating and not turning and (stationary if delta is None else abs(delta.yaw_rad) <= 1e-4)`; keep `paused = bool(prior.occluded) and still` (for holding `tracks.occluded`); define `visible_pause = still and not was_hidden and seen_s == t`.
  3. In `_update`: call `self._remember_silhouettes(frame.depth_m, intr, tracks)` whenever `frame.depth_m is not None` and `tracks.near` is non-empty and (`tracks.occluded` or `tracks.turning` or `speed_mps == 0.`) so silhouette flanks are captured even before occlusion starts.
  4. In `_lost`, inside `if visible_pause:` when `frame.depth_m is not None`:
     - Call `self._pause_depth_matches(frame.depth_m, u, v, zo, intr, old, prior)`; if `False`, immediately `return True`.
     - If `True` and `old not in prior.descending`: **`continue`** directly! (The unreduced raw depth image has already verified the physical surface at full pixel resolution with 4 mm optical depth tolerance; coarse voxel reduction / floor-threshold rounding must NOT override it.)
     - When `old in prior.descending`, retain strict descending height verification (never excuse a descending surface).
     - When `frame.depth_m is None` (XYZ point clouds), retain the existing unreduced `wall_points` / `WALL_RESIDUAL_M` verification.
- **Acceptance**:
  - Minimal repros (`54 -> 54.995 -> 55.000°`, `-54 -> -55.006 -> -55.011°`, `54 -> 54.952 -> 54.953°`) AND dense `0.001°` micro-yaw sweep (8,080 histories: 4,040 exact + 4,040 1 mm, plus vectorized & scalar verification): **0 false latches**, all clear at ±110°.
  - All 160 disappearance (`missing_post`) and translation (`±1 mm, ±5 mm`) controls: **160/160 immediate latches**.

### P1-R12-02 — Deferred Terminal Failures Remain Pose-Order Dependent
- **Target**: `src/patrol_vn/mission_fsm.py` (`_reset_goal_arrival`, `_check_deferred_failure`, `on_status`, `observe_pose`).
- **Root Cause**: `on_status()` reconsidered `self._deferred_failure` when an earlier controller standstill lowered `_first_standstill_stamp_s`, but `observe_pose()` did NOT reconsider `self._deferred_failure` when an in-tolerance pose established or lowered `_first_settled_pose_s`. Thus within the permitted 50 ms clock skew (`SUCCEEDED(True)` at `+250 ms` arriving at `+210 ms`, `ABORTED`/`CANCELLED` at `+220 ms`, in-tolerance pose at `+210 ms`), `Pose then Failure` faulted with `CANCEL 1` while `Failure then Pose` succeeded and emitted `GOTO 2`.
- **General Fix Required**:
  1. Track `self._first_stopped_s` per active goal (reset only in `_reset_goal_arrival()`, updated to `min(self._first_stopped_s, now)` when standstill is first established for the active goal).
  2. Add `_check_deferred_failure(self, now)`: if `self._deferred_failure is not None` and `self._in_standstill_window(self._deferred_failure.timestamp_s, terminal=True)`, invoke `self._stop(MotionState.BLOCKED_HOLD, prior.reason or prior.state, now, "CONTROLLER_FAULT")` and return `True`.
  3. Call `_check_deferred_failure(now)` BOTH when `on_status()` lowers `_first_standstill_stamp_s` AND when `observe_pose()` accepts a valid, in-tolerance pose (`t >= self._issued_s` and `self._first_stopped_s is not None and t >= self._first_stopped_s`) that establishes or lowers `_first_settled_pose_s` — covering BOTH ordered and out-of-order in-tolerance poses (without letting an out-of-order pose mutate `_latest_pose`, `_pose_s`, or `_settled_since`, and without triggering safety faults on unrelated historical stale poses when there is no deferred failure).
- **Acceptance**:
  - All arrival permutations of `{SUCCEEDED(+250 ms at +210 ms), ABORTED/CANCELLED(verified & unverified, +220 ms), Pose(+210 ms), Pose(+230 ms)}` across both `synthetic` modes and `float`/`float32` encodings produce identical `CONTROLLER_FAULT` / `BLOCKED_HOLD` / `CANCEL 1` (never `GOTO 2`).
  - Failures strictly earlier than BOTH `_first_standstill_stamp_s` and `_first_settled_pose_s` remain out-of-scope (`no fault`).

---

## 3. Regression Harness Isolation & Required Test Coverage

1. **Deterministic Clock Isolation in `scripts/hpc4/run_cpu_regression.py`**:
   - In `replay(seed)`, pass a deterministic simulated clock (`clock=lambda: sim_now[0]`) to `MissionFSM` and advance `sim_now[0]` at each replay step so parallel stdlib/venv CPU replays NEVER collide with host `time.monotonic()` boot uptime.
2. **New Unit Test Suite `tests/test_v14_closure.py`**:
   - Must run cleanly under BOTH `.venv/bin/python` and stdlib-only `python3` (gating NumPy-only tests cleanly via `HAS_NUMPY`).
   - Must explicitly cover all 7 Round-12 items (`P0-R12-01` through `P0-R12-05`, `P1-R12-01`, `P1-R12-02`) including:
     - Monotonic `guard_loss` survival across quantized plateaus + outward-reversal release control.
     - Urgent bottom-clipped provisional braking below `0.12 m/s` (down to ~`0.04 m/s`) with prior-ray free-space proof + stationary & visible slow-drift controls.
     - Detached descending plate sharing a voxel with a continuous upper panel under 1 mm quantization.
     - Lazy-path `replan()` + real `MapPlanner` mall P4→F + live clock + thread-sampled `STOPPED`.
     - `EventStore.finish_recheck()`, HTTP `POST /api/rechecks/{id}/result`, and direct `MissionFSM.finish_recheck()` deadline enforcement under `_io_lock` contention (both `synthetic` modes).
     - Micro-yaw pause raw-pixel verification with and without `prior.occluded` + disappearance/translation controls.
     - Full pose/failure arrival permutations (`Pose then Failure`, `Failure then Pose`, out-of-order earlier pose) for `ABORTED` and `CANCELLED`, verified and unverified, `float` and `float32`, both `synthetic` modes.
3. **Expanded MuJoCo Acceptance Checks in `scripts/verify_mujoco_acceptance.py`**:
   - Add `v14_plateau_and_urgent_crossings`: 300 Hz MuJoCo crossing verification covering `0.25/0.29 m/s, y0=0.600`, `0.25/0.28 m/s, y0=0.585`, and `0.50/0.67 m/s, y0=0.6118` (`±45°`, 3 mm neighbor, exact + 1 mm, both pose modes, both synthetic modes, vectorized + scalar) + stationary controls → **0 wheel contacts, 0 false stops**.
   - Add `v14_descending_plate_1mm_yaw`: MuJoCo verification of the 10 mm descending plate (`x=0.802, top=0.447, -0.030 m/s`) + moving upper panel (`z=0.670, 1.20 m/s` after frame 4) with `2° -> 0.25°` yaw (and decaying yaw + gradual translation control) under exact & 1 mm depth, vectorized + scalar → latches at frame 4, stays latched through frame 30+, **0 wheel contacts**.
   - Add `v14_dense_micro_yaw_pause`: MuJoCo verification covering the minimal repros (`54->54.995->55.000°`, `-54->-55.006->-55.011°`, `54->54.952->54.953°`) AND a dense `0.001°` sweep (exact + 1 mm, both pose modes, both synthetic modes, plus scalar verification on the minimal repros) + all 160 disappearance/translation controls → **0 false latches, 160/160 immediate control latches**.
   - Keep `CLOSURE_MODULES` updated to include `test_v14_closure.py`.

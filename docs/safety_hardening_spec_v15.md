# Vision-Navigation Safety Hardening Spec v15 (Round-13 Closure)

> **Author**: Antigravity (Planner & Acceptance Owner)  
> **Implementer**: `6.3astra` (OpenAI Codex CLI, `--write`)  
> **Source Audit**: Independent Round-13 Read-Only Engineering Audit on v14 (6 P0 + 5 P1 software defects + 1 test-fixture clock sensitivity).  
> **Hard Constraints**:
> 1. Zero edits to any of the 54 originally tracked files in `models/`, `examples/`, `tools/` (`git diff --stat` must stay empty).
> 2. Core `src/patrol_vn/` and `tests/` must pass under BOTH `.venv/bin/python` (NumPy + MuJoCo 3.3.7) and stdlib-only `python3` (`PYTHONPATH=src`).
> 3. Preserve repository hygiene: no `tests/patrol_vn`, no `MUJOCO_LOG.TXT`.
> 4. Preserve ALL existing v1–v14 passing invariants (4,800 static-wall sweeps / 130,560 frames, 192 wall/post sweeps, 160+64 stationary crossing controls, 240 slow-drift controls, 16,208+ micro-yaw pauses, 160 pause disappearance/translation controls, watchdog latency, mall/river routes, deterministic CPU replay clock isolation).

---

## 1. Confirmed P0 Defects to Close

### P0-R13-01 — Prior-Ray Free-Space Evidence Must Establish Protection Even When Apparent Edge `|y|` Is Stationary
- **Target**: `src/patrol_vn/depth_guard.py` (`_lateral_loss`: `prior_surface`, `inward_step`, `check_step`, continuation loops).
- **Root Cause**: Along a `+45°` face moving inward at speed $v_y$ while the robot advances at $v_x$, the bottom-row clipping intersection moves at apparent lateral speed $v_y - v_x$. When $v_y \approx v_x$ (`0.50/0.55 m/s y0=0.5959`, `0.50/0.50 m/s y0=0.575`, `0.25/0.25 m/s y0=0.575`, `±45°`, 3 mm neighbor), the sampled edge `|y|` initially does not decrease (`step <= 0.001`), so `inward_step()` returns `False`, `check_step()` is never called, and the moving constituent is ignored or swallowed by the stationary neighbor — even though `prior_surface(edge)` independently observes unobstructed free space (e.g., `38.16 mm` clearance at frame 6) strictly inside the prior frame's FOV!
- **General Fix Required**:
  1. Have `prior_surface(p)` return the unobstructed free-space clearance (`min(d - zo) > WALL_RESIDUAL_M`) when all 4 bracketing rays strictly inside the prior FOV are clear (or keep a companion helper `prior_clearance(p) -> Optional[float]` while `prior_surface(p)` stays `True`/`False`/`None`).
  2. For a bottom-clipped non-outward edge (`not tracks.turning`, `p.v >= intr.height - 1`, `abs(p.y) <= abs(old.y) + 0.002`), treat independent prior-ray free-space closure (`clearance is not None`, proving matter entered previously empty space by `> WALL_RESIDUAL_M = 4 mm`) as a verified motion step EVEN when apparent `abs(old.y) - abs(p.y) <= 0.001`!
  3. In `check_step(old, edge, seen_s, clearance=None)`: compute `apparent_rate = max(0., abs(old.y) - abs(edge.y)) / dt`, and when `clearance is not None`, compute effective closing rate `eff_rate = max(apparent_rate, clearance / dt)` for the corridor reachability test `abs(edge.y) - eff_rate * horizon <= self.half_width_m + self.CELL_M`. Set `free_space = True`, and if `edge.x <= reaction_limit`, set `provisional = True` immediately!
  4. Apply this uniformly across ALL three continuation paths in `_lateral_loss`: merged/tracked (`support`), already-merged exposed front (`tip`), and unshared single-parent (`edge`), ensuring `moving_edge` is preserved (never dropped on `not count and tr.moving_edge is None`), `steps` advances on each verified free-space closure frame (so frame 1 triggers `provisional` inside `reaction_limit` and `guard_loss` everywhere, and frame 2 confirms `approaching` with `eff_rate`!).
  5. Note: Stationary controls (exact + 1 mm, any speed, any angle, with/without 3 mm neighbor) NEVER satisfy `prior_surface(p) is False` (`clearance` is always `None`), and fully-visible slow-drift controls (`p.v < intr.height - 1`) remain untouched.
- **Acceptance**:
  - `0.50/0.55 m/s y0=0.5959 m`, `0.50/0.50 m/s y0=0.575 m`, `0.25/0.25 m/s y0=0.575 m` (`±45°`, 3 mm neighbor, exact + 1 mm, both pose modes, both synthetic modes, vectorized + scalar, 300 Hz contacts): **0 wheel contacts** (with `0.50/0.55` braking at frame 6).
  - All existing stationary crossing controls (160 + 64 + new matched controls) and 240 fully-visible slow-drift controls: **0 false stops, 0 false latches**.

### P0-R13-02 — Detached Descending Plate Starting With Sub-Pixel / Flush Gap to Upper Panel
- **Target**: `src/patrol_vn/depth_guard.py` (`_falling_points`, `_Tracks`).
- **Root Cause**: Moving the 10 mm plate + upper panel forward by `0.4 mm` (`x = 0.802 -> 0.8024 m`) puts the `3.0 mm` vertical air gap (`0.447 -> 0.450 m`) strictly between ray rows 474 and 475 at frame 0 (row 475 hits the plate's top face at `0.75155 m` vs row 474 at `0.74879 m`, zero empty pixels between them). Consequently frame 0 classifies the plate in `frame.faces`, discarding its frame-0 anchor (`0.4466 m`). When the air gap opens at frame 1 (`0.4458 m`), only `1.854 mm` of descent remains before disappearance at frame 4 (`< 2.5 mm` threshold), causing frame 29 `CLEAR` → 672 wheel contacts.
- **General Fix Required**:
  1. In `_falling_points()`, handle **flush/sub-pixel detachment** from a continuous face cleanly: when a non-face candidate `h` (`h not in frame.faces`) has NO non-face parent in `prior.z_top`, check whether `nearby` contains a coplanar prior-face sample `old in prior.faces` (`math.hypot(x - h.x, y - h.y) <= 0.025` and `top_z - jitter <= old.z <= top_z + 0.005`, preferring the closest `old.z >= top_z - jitter`).
  2. When seeded from such a `prior.faces` split, initialize `anchor = max(old.z, top_z)`, `count = 2` (accounting for the connected prior frame + the newly detached frame), and record the initial post-detachment top `detach_top = top_z` in `tracks.z_detach_top[h]` (propagated unchanged to monotone descendants).
  3. For tracks seeded from `prior.faces` (`detach_top is not None`), require **BOTH** the cumulative drop `count >= 3 and anchor - top_z >= 0.0025 - 1e-7` **AND** genuine post-detachment descent `detach_top - top_z >= 0.0015 - 1e-7` before marking `tracks.descending.add(h)`.
     - Why this is airtight: a static wall/post pixel that momentarily detaches due to yaw or 1 mm quantization oscillates by `<= ±0.5 mm` after detachment (`detach_top - top_z << 1.5 mm`) and can NEVER false-trigger; a genuinely descending plate (even starting with a `0.0 mm` flush gap or at `x = 0.8024 m`) drops `1 mm/frame` after detachment (`1.85–2.0 mm >= 1.5 mm`) and is marked `descending` by frame 3 → immediate `STOP_BLIND_LATCHED` on frame 4!
- **Acceptance**:
  - `x = 0.8020 m`, `0.8024 m`, and `0.8028 m` (10 mm plate, top `0.447 m`, `-0.030 m/s`, upper panel `z = 0.670 m`, `2° -> 0.25°` yaw and gradual schedules, exact + 1 mm, both pose modes, both synthetic modes, vectorized + scalar): latches on frame 4, stays latched through frame 36, **0 wheel contacts**.
  - All 4,800 static-wall sweeps (exact + 1 mm) and 192 wall/post sweeps (exact + 1 mm): **0 false latches**.

### P0-R13-03 — Concurrent Depth Acquisition Must Never Discard a Newer Obstacle or Lose an Overlapped Obstacle
- **Target**: `src/patrol_vn/depth_guard.py` (`_update`).
- **Root Cause**: When a clear read at `1.030 s` and an obstacle read at `1.060 s` overlap and `1.030 s` publishes first, `superseded()` sees `self._tracks is not prior` and discards the **newer** `1.060 s` obstacle read without re-associating against the new `self._tracks` or updating `self._last` — leaving `watchdog()` reporting `CLEAR` and causing 372 wheel contacts on subsequent disappearance. Symmetrically, if a newer clear read (`1.060 s`) publishes before an overlapping older obstacle read (`1.030 s`), silently discarding the older obstacle read could hide a briefly visible obstacle that vanished into the blind zone.
- **General Fix Required**:
  1. Split decode (`frame, intr = measure(required)`) from association (`tracks, lost = _associate(frame, intr, prior, ...)`) inside `_update()`.
  2. At publication under `self._lock`:
     - Check hard invalidation FIRST: `self._reset_generation != start_reset_gen` or `self._generation != start_gen` or `t <= self._reset_after_s` or `max(total_age_s, self._watchdog_s - t) > self.max_depth_age_s`. (Preserve existing stale/reset semantics.)
     - If **strictly newer** (`t > self._watermark_s`) AND `self._tracks is not prior`: do **NOT** discard `frame`! Refresh `prior = self._tracks`, release `self._lock` (keeping `watchdog()` non-blocking!), re-run ONLY the lightweight association on the already-decoded `frame` against the updated `prior`, and re-acquire `self._lock` to publish! (Repeat if another intermediate frame won while re-associating, bounded naturally by `max_depth_age_s`.)
     - If **older overlapped read** (`t <= self._watermark_s`, same `reset_gen` and `start_gen`): if `frame` observed ANY safety-relevant hazard (`not frame.valid` or `frame.approach` or `frame.clipped` or any corridor-near hit in `frame.hits`/`frame.lower_edges`), fail closed by latching `self.latched = True` and updating `self._decision("STOP_BLIND_LATCHED", max(required, self._last.d_req_m))` so a briefly visible obstacle from an overlapping older read can NEVER disappear silently! Only a hazard-free older read returns `FAULT_STALE_DEPTH` to its caller without disturbing the newer `CLEAR` state.
- **Acceptance**:
  - Overlapping clear `1.030 s` + obstacle `1.060 s` (both completion orders!) and the 1 mm MuJoCo 10 mm plate replay: `watchdog()` reflects the obstacle stop, subsequent disappearance latches `STOP_BLIND_LATCHED`, **0 wheel contacts**.
  - Existing `v8_watchdog` non-blocking latency (`< 2 ms` call, `< 20 ms` delay) and reset/expiry preemption tests continue passing 100%.

### P0-R13-04 — Explicit Callback `received_at_s` Must Not Hide Live Clock Deadlines (+ Fix Synthetic Monotonic Auto-Align Sensitivity)
- **Target**: `src/patrol_vn/mission_fsm.py` (`_local_times`).
- **Root Cause**: `_local_times(received_at_s)` returned `receipt, self._time(receipt)` without incorporating `self._live_now()`. When `mission_lock` delayed processing of a callback carrying explicit `received_at_s = 1001.990` until live clock `1002.005 s`, `now` stayed `1001.990`, bypassing `status_timeout_s` (2.0 s), `cancel_timeout_s`, and river pose freshness (`260 ms` vs `250 ms`). Additionally, when a synthetic test started with explicit unaligned timestamps (`0, 0.25, 0.5`) and host `time.monotonic()` happened to be `0.48–0.51 s`, `abs(0.5 - time.monotonic()) <= 0.05` accidentally flipped `_monotonic_aligned = True` (`tests/test_motion.py:50`).
- **General Fix Required**:
  1. In `_local_times(received_at_s)`: sample `live = self._live_now()` whenever a live clock is configured or `_monotonic_aligned` is active, and compute `now = self._time(receipt if live is None else max(receipt, live))` while returning the distinct `(receipt, now)` tuple!
     - Thus if `receipt = 1001.990 < live = 1002.005`, `now` advances to `1002.005`, `_controller_deadline_expired(1002.005)` immediately faults with `CANCEL 1`, `_check_cancel_timeout()` escalates overdue cancellations, `_river_path_ok(..., now)` enforces true pose age, AND `delayed = (receipt < now)` accurately flags the delayed callback!
  2. Guard `_monotonic_aligned` auto-detection against synthetic-replay collision with host boot uptime: track `self._explicit_clock_diverged` (set `True` if a non-historical explicit timestamp differs from `time.monotonic()` by `> 0.05` before alignment was ever established; once diverged, do NOT auto-flip `_monotonic_aligned = True` if synthetic timestamps later drift across boot uptime, while still allowing a genuine monotonic session whose very first explicit tick matches `time.monotonic()` within `0.05` to align and preserving `test_v13_closure.py`'s historical-callback invariance!).
- **Acceptance**:
  - Contended `on_status(..., received_at_s=1001.990)` processed at live `1002.005 s` (M02 inspection deadline, cancel-timeout handover, and 260 ms river pose freshness): ALL reject/fault cleanly (`HTTP 409`, `FAULT`, `CANCEL`, no `GOTO 2`).
  - `tests/test_motion.py` passes identically when `time.monotonic()` is patched to `0.48`, `0.51`, and `0.56` s!

### P0-R13-05 — Remove Below-1024 s Exemption on Binary32 Timestamp Causality Protection
- **Target**: `src/patrol_vn/contracts.py` (`_float32_half_ulp`, `MotionStatus.__post_init__`), `src/patrol_vn/mission_fsm.py` (`on_status`).
- **Root Cause**: `mission_fsm.py:591` only applied `_float32_half_ulp(status.timestamp_s)` when `status.timestamp_s >= 1024.`. A verified `STOPPED` sampled at `1000.000040 s`, encoded as binary32 (`1000.00006103515625`), and serialized through JSON bypassed `CANCEL` issued at `1000.000050 s` (even in real mode!), violating `docs/interface_contract.md:37`.
- **General Fix Required**:
  1. In `contracts._float32_half_ulp(ts)`: return `0.0` when `ts == 0.0` (nonnegative timestamps cannot round up from `< 0`).
  2. In `contracts.MotionStatus.__post_init__`: record `_timestamp_exact_f64 = (dtype is not None and dtype.itemsize >= 8)` alongside `_timestamp_half_ulp_s`.
  3. In `mission_fsm.py` (`on_status` cancel-pending check): remove `and status.timestamp_s >= 1024.`! Whenever `not status._timestamp_exact_f64`: compute `half_ulp = status._timestamp_half_ulp_s or _float32_half_ulp(status.timestamp_s)` across ALL positive timestamps `(0, +inf)`. (Recall `_float32_half_ulp` already returns `0.0` for any float64 strictly off the binary32 grid, and `status._timestamp_exact_f64` preserves `half_ulp = 0.0` for explicit in-process `np.float64`.)
  4. Update obsolete same-tick binary32-grid assertions in `tests/test_motion.py`, `tests/test_v13_closure.py` (and any legacy unit test passing a plain Python float on the binary32 grid equal to `cancel_issued_s > 0`, e.g., `0.5 == 0.5` or `1.0 == 1.0`) to reflect the universal earliest-possible-sample invariant across all magnitudes.
- **Acceptance**:
  - `1000.000040 -> binary32 JSON 1000.00006103515625` vs `CANCEL 1000.000050` (and across sub-1024 magnitudes like `1.0`, `10.0`, `100.0`, `1000.0`, real & synthetic): REJECTED, no `GOTO 2`.
  - Off-grid float64 (`1000.000050` at `1000.000050`) and explicit `np.float64(1.0)` at `1.0`: ACCEPTED.

### P0-R13-06 — `EventStore` Persistence Failures Must Sample `EventStore._clock` Under `mission_lock`
- **Target**: `src/patrol_vn/event_store.py` (`_persist_committed`, `_transaction`, `clear_persistence_fault`, `invalidate_map`), `src/patrol_vn/mission_fsm.py` (`discard_rechecks`).
- **Root Cause**: `_persist_committed()`, `_transaction()`, `clear_persistence_fault()`, and `invalidate_map()` called `self.mission.inhibit(...)`, `self.mission.resume()`, and `self.mission.discard_rechecks(...)` without passing `now_s=self._commit_time(self.mission, None, None)`. When the trusted clock was configured on `EventStore` alone (not on `MissionFSM`), a save failure at `1000.045 s` stamped `CANCEL 1` at `1000.000 s`, allowing a pre-cancellation `STOPPED` at `1000.035 s` to be accepted!
- **General Fix Required**:
  1. In `EventStore`, pass `now_s=self._commit_time(self.mission, None, None)` to EVERY mission mutation inside `with self.mission_lock:` (`inhibit` in `_persist_committed` and `_transaction`, `resume` in `clear_persistence_fault`, and `discard_rechecks` in `invalidate_map`).
  2. Add optional `now_s=None` to `MissionFSM.discard_rechecks(invalidated, now_s=None)` and forward `self._commit_time(now_s)` to `self._next_target(...)`.
- **Acceptance**:
  - Clock configured ONLY on `EventStore`; mission starts at `1000.000 s`, save failure injected at `1000.045 s`: `CANCEL 1` carries `1000.045 s`, pre-cancellation `STOPPED` at `1000.035 s` is rejected, persistence recovery + resume only issues `GOTO 2` after a post-`1000.045 s` verified standstill!

---

## 2. Confirmed P1 Defects to Close

### P1-R13-01 — Isolated Top/Corner Silhouette Pixel Permanently Latches on `0.001°` Micro-Yaw
- **Target**: `src/patrol_vn/depth_guard.py` (`_remember_silhouettes`, `_pause_depth_matches`).
- **Root Cause**: On static wall `(1.60, 1.0)` + post `(0.65, 0.72, 0.40)` at `52° -> 52.698° -> 52.697°`, pixel `(row=245, col=355)` is a vertical silhouette at the post's top corner (`z=0.8000 m`, row `244` above is background `1.349 m`, row `246` below is post `0.865 m`, while horizontal neighbors `(245, 354)` and `(245, 356)` are both background). Because `_remember_silhouettes` only checked horizontal `(0, ±1)` neighbors, `old` was not recorded in `prior.silhouettes`, so a `0.001°` yaw that shifted the post's top edge 0.003 px downward permanently latched all 16 mode combinations through `110°`.
- **General Fix Required**:
  1. In `_remember_silhouettes`: evaluate ALL 4 symmetric pixel-neighborhood axes strictly inside the image bounds:
     - Horizontal: `((0, -1), (0, +1))` (requires `0 < col < intr.width - 1`)
     - Vertical: `((-1, 0), (+1, 0))` (requires `0 < row < intr.height - 1`)
     - Diagonals: `((-1, -1), (+1, +1))` and `((-1, +1), (+1, -1))` (requires `0 < row < intr.height - 1` and `0 < col < intr.width - 1`)
     Record every axis `(dr1, dc1, d1, dr2, dc2, d2)` satisfying `min(|center - d1|, |center - d2|) < 0.01 and max(|center - d1|, |center - d2|) > 0.05`.
     - Note: Bottom-row pixels (`row == intr.height - 1`) CANNOT acquire vertical or diagonal flanks, preserving strict blind-zone bottom-edge protection!
  2. In `_pause_depth_matches`: for `old in prior.silhouettes` (and `old not in prior.descending`), accept if ANY recorded axis `(dr1, dc1, d1, dr2, dc2, d2)` has BOTH flanks unchanged (`matches(row+dr1, col+dc1, d1)` and `matches(row+dr2, col+dc2, d2)`), center now joined to the opposite face (`abs(measured - other) < 0.01`), and the foreground/old surface still directly verified on its flank (`measured < zo` or `matches(row+dr1, col+dc1)` or `matches(row+dr2, col+dc2)`).
- **Acceptance**:
  - `52° -> 52.698° -> 52.697°` (and mirrored `-52° -> -52.698° -> -52.697°`, exact + 1 mm, both pose modes, both synthetic modes, vectorized + scalar — all 16 mode combinations): **0 false latches**, clears by `±110°`.
  - All 160 disappearance (`missing_post`) and translation (`±1 mm, ±5 mm`) controls (plus `missing_post` at `52.698°`!): **100% immediate latches**.
  - All descending-plate regressions (including `P0-R13-02`): **0 regressions**.

### P1-R13-02 — Deferred Terminal Failure Lost When Intervening `MOVING` Precedes `SUCCEEDED`
- **Target**: `src/patrol_vn/mission_fsm.py` (`_record_goal_pose`, `on_status`).
- **Root Cause**: When `MOVING(False, .255)` arrives before `SUCCEEDED(True, .250)` (both received at `.210`), `SUCCEEDED(.250)` is `out_of_order` (`0.250 < 0.255`) and returns early at line 627 without setting `_first_stopped_s` or draining `_pending_pose_stamps` (which held `Pose(.210)`). Later, a fresh `SUCCEEDED(.300)` sets `_first_stopped_s = .300` and discards `Pose(.210)`, causing 640/1,920 permutations to miss `ABORTED/CANCELLED(.220)` and emit `GOTO 2`.
- **General Fix Required**:
  1. In `_record_goal_pose(stamp, now)`: while `self._first_stopped_s is None`, retain ALL valid in-tolerance target pose stamps (`stamp >= self._issued_s`) in `self._pending_pose_stamps` without prematurely pruning against `now` (cleared in `_reset_goal_arrival()`).
  2. In `on_status()`, right where `standstill` updates `self._first_standstill_stamp_s` (BEFORE the `if out_of_order:` early return!): ALSO record/lower `self._first_stopped_s` using `receipt` (`if self._first_stopped_s is None or receipt < self._first_stopped_s: self._first_stopped_s = receipt`), fold all `self._pending_pose_stamps` with `s >= self._first_stopped_s` into `self._first_settled_pose_s`, and call `self._check_deferred_failure(now)`!
- **Acceptance**:
  - ALL **1,920 permutations** (5! × 2 failure states × 2 verified × 2 encodings × 2 synthetic modes, or full 1,920 sweep per interpreter) of `{SUCCEEDED(True, .250), MOVING(False, .255), ABORTED/CANCELLED(.220), Pose(.210), Pose(.230)}` received at `.210` followed by fresh `SUCCEEDED` + settled poses: **1,920/1,920** identically produce `CONTROLLER_FAULT`, `BLOCKED_HOLD`, `CANCEL 1`, NO `GOTO 2`!

### P1-R13-03 — Out-of-Order `MOVING` Before `Pose` Permits Premature Inspection (`467 ms < 500 ms`)
- **Target**: `src/patrol_vn/mission_fsm.py` (`observe_pose`, `_record_intervening_motion`).
- **Root Cause**: When `SUCCEEDED(.250)` arrives at `.210`, then out-of-order `MOVING(False, .245)` arrives BEFORE `Pose(.211)`, `_settled_since` is still `None` when `MOVING(.245)` runs, so `_record_intervening_motion` does not advance `_settle_after_s`. Then `Pose(.211)` starts `_settled_since = .211` BEFORE the known motion at `.245`, allowing `Pose(.712)` to enter `INSPECTING` only `467 ms` after `.245` instead of the required `500 ms`!
- **General Fix Required**:
  - In `observe_pose()`, whenever `settling` and `not outside`, check whether active motion on this goal is already known at or after `t` (`self._active_motion_stamp_s >= t`)! If so, `t` CANNOT begin an uninterrupted dwell across `_active_motion_stamp_s`: restart settlement after `max(self._active_status_watermark_s or t, self._active_motion_stamp_s)` (`self._restart_settlement(...)`) and return `False`, making `Motion then Pose` strictly identical to `Pose then Motion`!
- **Acceptance**:
  - Both `Pose(.211) then MOVING(.245)` AND `MOVING(.245) then Pose(.211)` after `SUCCEEDED(.250)`, followed by poses `.263, .405, .601, .712`, stay in `SETTLING` (requiring a pose at `>= .763` to reach `INSPECTING` — full `500 ms` dwell after motion!). Tested across both interpreters and both `synthetic` modes.

### P1-R13-04 — External M02 Recheck Accepts Evidence Predating Dispatch
- **Target**: `src/patrol_vn/event_store.py`, `src/patrol_vn/mission_fsm.py`, `src/patrol_vn/console.py`.
- **Root Cause**: In external mode (`not self.route`), `MissionFSM.can_finish_recheck` skipped `self._inspection_s` and neither `EventStore` nor `MissionFSM` recorded the request's dispatch/activation timestamp, allowing a request dispatched at `100 s` to close with `time_s = 21 s` (79 s older than dispatch).
- **General Fix Required**:
  1. In `MissionFSM`: track `_recheck_since_s[request_id]` initialized to the dispatch commit time `now_s` on `request_recheck()` (and advanced to `max(existing, activation_now_s)` when activated from `recheck_queue`). In `can_finish_recheck()`, enforce `result.time_s >= self._recheck_since_s[r.request_id]` in BOTH external and onboard modes!
  2. In `EventStore`: record and persist `dispatched_s[request_id]` in the JSON ledger (backward-compatible default `{}` on load) whenever `commit_now is not None` at dispatch, restore it into `self.mission._recheck_since_s` on load, and enforce `result.time_s >= dispatched_s` inside `finish_recheck()` (raising `Conflict` -> HTTP 409)!
  3. In `console.py`: apply the SAME default clock rule (`if clock is None and self.store._external: clock = monotonic`) consistently on `POST /api/rechecks` as on `POST /api/rechecks/{id}/result`!
  4. In `tests/test_adversarial_suite.py` `ConsoleTests`: configure a deterministic clock (`clock=lambda: 20.`) matching its synthetic `time_s = 21, 22` fixtures (preserving line 445's future-timestamp check).
- **Acceptance**:
  - External M02 request dispatched at `100 s` (via direct `MissionFSM`, `EventStore` including after disk reload, and HTTP `POST /api/rechecks`) rejects `result.time_s = 21 s` with `False` / `Conflict` / HTTP 409 across both interpreters and both `synthetic` modes, and accepts `result.time_s >= 100 s`!

### P1-R13-05 — Duplicate Local Evidence Reference Bypassed via Path Alias (`after.jpg` vs `./after.jpg`)
- **Target**: `src/patrol_vn/event_store.py` (`_canonical_image_ref`, `finish_recheck`).
- **Root Cause**: `finish_recheck` compared `result.image_ref` via raw string equality, so attempt 1 using `"after.jpg"` allowed attempt 2 using `"./after.jpg"` (or `"dir/../after.jpg"`, `".//after.jpg"`), closing the work order with the identical local evidence file.
- **General Fix Required**:
  - Add `_canonical_image_ref(ref: str) -> str` in `event_store.py`: for URI-like strings (`scheme://...`), normalize the URL path via `posixpath.normpath`; for relative/local file references, replace `\` with `/` and normalize with `posixpath.normpath` (stripping leading `./`, duplicate `//`, and redundant `dir/../` segments) while keeping the original `image_ref` string intact on the stored record for idempotency/serialization.
  - Compare `_canonical_image_ref(result.image_ref)` against `_canonical_image_ref(e.original_capture.image_ref)` and all prior `_canonical_image_ref(r.image_ref)` in `order.attempts`, rejecting aliases with `Conflict` (HTTP 409).
- **Acceptance**:
  - Reusing `"./after.jpg"`, `"sub/../after.jpg"`, `".//after.jpg"`, or `"./orig.jpg"` against `"after.jpg"` / `"orig.jpg"` returns `Conflict` / HTTP 409 on both direct `EventStore` (including after reload) and HTTP console, across both interpreters and both `synthetic` modes.

---

## 3. Required Test Coverage & MuJoCo Acceptance Additions

1. **New Unit Test Suite `tests/test_v15_closure.py`** (passes under BOTH `.venv/bin/python` and stdlib-only `python3`):
   - Covers ALL 11 Round-13 items (`P0-R13-01..06`, `P1-R13-01..05`) plus `test_motion.py`-style monotonic uptime sensitivity at `0.48 / 0.51 / 0.56 s`.
   - Includes full 1,920-permutation test for `P1-R13-02`, both orders for `P1-R13-03`, concurrent overlapped `DepthGuard` reads (both completion orders) for `P0-R13-03`, below-1024 binary32 JSON causality for `P0-R13-05`, `EventStore`-only clock persistence failure for `P0-R13-06`, external dispatch timestamp enforcement + reload for `P1-R13-04`, and path-alias deduplication for `P1-R13-05`.
2. **New MuJoCo Acceptance Checks in `scripts/verify_mujoco_acceptance.py`** (and add `test_v15_closure` to `CLOSURE_MODULES`):
   - `v15_zero_step_free_space_crossings`: 300 Hz MuJoCo crossings for `0.50/0.55 m/s y0=0.5959`, `0.50/0.50 m/s y0=0.575`, `0.25/0.25 m/s y0=0.575` (`±45°`, 3 mm neighbor, exact + 1 mm, both pose modes, both synthetic modes, vectorized + scalar) + matched stationary controls → **0 wheel contacts, 0 false stops**.
   - `v15_flush_detached_plate_1mm`: MuJoCo 10 mm descending plate at `x = 0.8024 m` (and `0.8020 m`, `0.8028 m`) + moving upper panel (`z = 0.670 m`) under `2° -> 0.25°` yaw & gradual schedules (exact + 1 mm, vectorized + scalar) → latches at frame 4, stays latched through frame 36, **0 wheel contacts**.
   - `v15_concurrent_overlap_obstacle`: 1 mm MuJoCo replay of overlapped `1.030 s` clear + `1.060 s` briefly visible 10 mm plate (both completion orders) → `STOP_OBSTACLE` then `STOP_BLIND_LATCHED`, **0 wheel contacts**.
   - `v15_top_corner_silhouette_pause`: MuJoCo `52° -> 52.698° -> 52.697°` (mirrored `±52°`, exact + 1 mm, both pose modes, both synthetic modes, vectorized + scalar — all 16 mode combinations) clearing through `±110°` + disappearance & translation controls at `52.698°` latching immediately → **0 false latches, 100% control latches**.

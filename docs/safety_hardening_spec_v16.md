# Vision-Navigation Safety Hardening Spec v16 (Round-14 Closure)

> **Author**: Antigravity (Planner & Acceptance Owner)  
> **Implementer**: `6.3astra` (OpenAI Codex CLI, `--write`)  
> **Source Audit**: Independent Round-14 Read-Only Engineering Audit on v15 (7 P0 + 7 P1 software defects + 1 test-fixture uptime sensitivity).  
> **Hard Constraints**:
> 1. Zero edits to any of the 54 originally tracked files in `models/`, `examples/`, `tools/` (`git diff --stat` must stay empty).
> 2. Core `src/patrol_vn/` and `tests/` must pass under BOTH `.venv/bin/python` (NumPy + MuJoCo 3.3.7) and stdlib-only `python3` (`PYTHONPATH=src`).
> 3. Preserve repository hygiene: no `tests/patrol_vn`, no `MUJOCO_LOG.TXT`.
> 4. Preserve ALL existing v1–v15 passing invariants (4,800 static-wall sweeps / 130,560 frames, 192 wall/post sweeps, 160+64+192 stationary crossing controls, 240 slow-drift controls, 16,208+ micro-yaw pauses, 160 pause disappearance/translation controls, watchdog latency < 2 ms call / < 20 ms delay, mall/river routes, deterministic CPU replay isolation).

---

## 1. Confirmed P0 Defects to Close

### P0-R14-01 — Outward Apparent Edge Suppresses Genuine Prior-Ray Free-Space Crossing Evidence
- **Target**: `src/patrol_vn/depth_guard.py` (`_lateral_loss`: `check_step`, `gate`, `support`, unshared/new-cluster branches).
- **Root Cause**: On a `+45°` crossing with $v_y < v_x$ (`ego = 0.50 m/s, lat = 0.35 m/s, y0 = 0.55 m`, `±45°`, 3 mm neighbor), the bottom-row clipping intersection slides outward at $v_x - v_y = 0.15\text{ m/s}$ (`585.62 -> 589.62 mm`, `+4 mm`). Line 1181 gated `prior_clearance(edge)` on `abs(edge.y) <= abs(old.y) + .002`, discarding `447.625 mm` of independently verified prior-ray free-space clearance → 474 wheel contacts at 300 Hz.
- **General Fix Required**:
  1. Remove the `abs(edge.y) <= abs(old.y) + .002` gate from `prior_clearance(edge)` in `check_step()`! Whenever `clipped` (`not tracks.turning and edge.v >= intr.height - 1`), evaluate `clearance = prior_clearance(edge)` unconditionally — because all 4 bracketing prior rays strictly inside the prior FOV seeing depth `> zo + WALL_RESIDUAL_M` is a pure physical proof that matter entered previously unobstructed empty space (never triggered by stationary surfaces or outward-retreating inner faces of an object).
  2. In `gate()` / `overlaps()` / `support` / unshared outward-reversal check (`step < -.01`): allow a bottom-clipped oblique face moving outward apparently due to $v_x > v_y$ (up to `ego_dx`) to remain associated and trigger `check_step()` whenever `prior_clearance(p)` is non-None (so `step < -.01` does NOT reset a crossing that has independent prior-ray free-space clearance!).
  3. Also evaluate `prior_clearance(edge)` on a brand-new bottom-clipped cluster (`not sources`) when `prior.lower_depth` already exists and `abs(edge.y) - (clearance / dt) * horizon <= self.half_width_m + self.CELL_M`, setting `free_space = True` (and `provisional = True` if `edge.x <= reaction_limit`) while preserving 0 false stops on all stationary controls (recall `prior_clearance` returns `None` for objects entering from below the prior bottom row).
- **Acceptance**:
  - `_neighbor_run(3, side, .35, angled_y=.55, ego_speed=.50, loss_frame=None, contact_hz=300)` for `side in (-1, 1)`, exact + 1 mm, both pose modes, both synthetic modes, vectorized + scalar (32 histories): brakes at frame 6, **0 wheel contacts**.
  - All stationary controls (including matched `ego=0.50 m/s` controls) and 240 visible slow-drift controls: **0 false stops, 0 false latches**.

### P0-R14-02 — Stationary Neighbor Inherits a Confirmed Moving Track
- **Target**: `src/patrol_vn/depth_guard.py` (`_associate` `lower_depth` strip, `_lateral_loss` `prior_surface` / `support` / plateau fallback).
- **Root Cause**: On `+45°, 3 mm neighbor, ego=0.405 m/s, lat=0.45 m/s, y0=0.575 m`, frame 9 confirms the moving slider (`x=0.8951, y=0.5956, v=479.5`). On frame 10 all slider pixels vanish, leaving the stationary neighbor (`x=0.9027, y=0.5847`). Because `tracks.lower_depth` only stored `bottom_edge_rows = 8` rows (`472..479`), the neighbor's prior pixel at `x=0.9162` (row ~471) fell above `lower_depth`, so `prior_surface(p)` returned `None`, `_static_surface` missed it, and `support` jumped `+7.6 mm` backward onto the stationary neighbor — delaying braking from frame 10 to frame 41 → 457 wheel contacts.
- **General Fix Required**:
  1. Expand `tracks.lower_depth` strip height from `self.bottom_edge_rows` (8 rows) to `min(intr.height, max(24, 3 * self.bottom_edge_rows))` (24 rows) and allow `prior_surface()` / `prior_clearance()` to query any pixel projecting inside the stored strip (up to `len(prior.lower_depth)` rows from the bottom), so stationary neighbors up to `~15 cm` past the bottom edge are directly verified as `prior_surface(p) == True` (`static(p) == True`)!
  2. Tighten bottom-clipped moving-edge continuation (`support` and `tr.guard_loss` plateau fallback):
     - On a bottom-row moving constituent (`old.v >= intr.height - 1`), reject `support` candidates that jump backward onto a different surface behind the bottom-row intersection (`p.x > old.x + .004` when `p.v < intr.height - 1`), unless `prior_clearance(p)` independently proves free-space motion at `p`!
     - On the `tr.guard_loss` quantized-plateau fallback (lines 1272–1277), require that the candidate is NOT proven stationary (`not prior_surface(p)`) OR sits at the exact bottom-clipped edge (`abs(p.x - old.x) <= .002 and abs(p.y - old.y) <= .002 and p.v >= intr.height - 1`, NOT `old.x - dx` which tracks a stationary world object!).
- **Acceptance**:
  - `+45°` and `-45°`, 3 mm neighbor, `ego=0.405 m/s, lat=0.45 m/s, y0=0.575 m` (exact + 1 mm, both pose modes, both synthetic modes, vectorized + scalar, 300 Hz): latches at frame 10 (disappearance), **0 wheel contacts**.
  - All P0-R12-01 plateau cases (`0.25/0.29 y0=0.600`, `0.25/0.28 y0=0.585`) and all stationary controls: **0 wheel contacts, 0 false stops**.

### P0-R14-03 — Physically Flush Descending Plate Releases the Inhibit
- **Target**: `src/patrol_vn/depth_guard.py` (`_lost` line 1684 `_wall_support` guard).
- **Root Cause**: With upper-panel center at `0.667 m` (physically flush `0.0 mm` gap to `0.447 m` plate) or `0.668 m` (`1.0 mm` gap) at `x = 0.8024 m`, the plate stays fused to `frame.faces` through frame 2, detaches for only 1 frame at frame 3 (`old not in prior.faces`, `prior.solid == False`), and vanishes at frame 4. Line 1684 called `_wall_support()` WITHOUT checking whether `old` was actually part of a continuous face (`continuous`, i.e., `prior.solid or old in prior.faces`), allowing the upper panel 3 mm above to excuse the detached plate's disappearance → `CLEAR` at frame 29 → 668 wheel contacts!
- **General Fix Required**:
  - In `_lost()` at line 1684 (`if bottom:`): require `(continuous or frame.solid is None)` before `_wall_support()` may excuse a bottom-edge disappearance! (Recall `continuous` at line 1603 is `solid or (turning and delta is not None and frame.solid is not None and (prior.solid or old in prior.faces or was_hidden))` — so continuous static walls and continuous static posts keep full `_wall_support` coverage, while ANY detached non-face surface on a raster that disappears into the lower blind zone beneath an upper wall immediately latches `STOP_BLIND_LATCHED` even if it was only visibly detached for 1 frame!)
- **Acceptance**:
  - `_plate_yaw_case(gradual, quantized, .8024)` with upper-panel center at `0.667 m` (0 mm flush!), `0.668 m` (1 mm), and `0.670 m` (3 mm), exact + 1 mm, both pose modes, both synthetic modes, vectorized + scalar: latches on frame 4 and stays latched through frame 36+, **0 wheel contacts**.
  - All 4,800 static-wall sweeps (exact + 1 mm), 192 wall/post sweeps (exact + 1 mm), and all 16,208+ micro-yaw pauses: **0 false latches**.

### P0-R14-04 — Overlapping Acquisitions Lose a Briefly Visible Crossing When a Third Frame Intervenes
- **Target**: `src/patrol_vn/depth_guard.py` (`_clear_history`, `_publish`, `_update`).
- **Root Cause**: When frames 14 and 15 both start from `prior = T13`, frame 14 completes, frame 16 starts and completes, and frame 15 finishes last (within its lease): frame 15 evaluated `hazard` against the obsolete snapshot `T13` instead of its true chronological predecessor `T14`, returning `FAULT_STALE_DEPTH` while leaving `watchdog()` `CLEAR` → 196 wheel contacts.
- **General Fix Required**:
  1. Maintain a small bounded chronological history `self._history = deque(maxlen=8)` of published `(timestamp_s, tracks)` entries inside `DepthGuard` (cleared in `_clear_history()` and updated in `_publish()`).
  2. In `_update()`, when a non-invalidated, non-expired read finishes with `t <= self._watermark_s` (an older overlapped frame completing out of order):
     - Look up the latest published snapshot `predecessor` in `self._history` with `predecessor.timestamp_s < t`.
     - If `predecessor is None` (older than the 8-frame history window): fail closed (`STOP_BLIND_LATCHED`) if `frame` has any obstacle/lateral/invalid hazard (`not frame.valid or frame.hits or frame.lateral`).
     - If `predecessor is not prior`: release `self._lock`, re-associate `frame` against its TRUE predecessor `predecessor` (`tracks, lost = self._associate(frame, intr, predecessor, ...)`), recompute `hazard` (including any `tracks.approaches` with `guard_loss` or `approaching` or `provisional`, or any bottom-clipped `frame.lateral` cluster from `tracks` that is no longer present in the latest published `self._tracks`!), re-acquire `self._lock`, and if `not invalidated() and not expired and hazard`, latch `self.latched = True` and commit `self._decision("STOP_BLIND_LATCHED", max(required, self._last.d_req_m))`!
- **Acceptance**:
  - `+45°`, 3 mm neighbor, `ego=0.25, lat=0.30, y0=0.610`: frames 0–13 serial, start 14 & 15, complete 14, start & complete 16, complete 15 → latches `STOP_BLIND_LATCHED`, watchdog reports stop, **0 wheel contacts** across all 8 vectorized + 8 scalar modes!
  - Harmless overlapped clear-ground frames (`no hits, no lateral, valid`) still return `FAULT_STALE_DEPTH` without disturbing `CLEAR`.
  - `v8_watchdog` non-blocking latency (`< 2 ms` call, `< 20 ms` delay) preserved.

### P0-R14-05 — HTTP-Only Persistence Clock Backdates Cancellation
- **Target**: `src/patrol_vn/console.py`, `src/patrol_vn/event_store.py`.
- **Root Cause**: When the trusted clock is configured exclusively on `make_server(store, clock=...)`, `POST /api/events`, `POST /api/events/.../review`, and `POST /api/events/.../steps` did not forward `clock=clock` to `EventStore.add/review/river_step`, and `_persistence_fault()` passed `clock=None` to `_commit_time()`, stamping `PERSISTENCE_FAULT` `CANCEL 1` at `1000.000` instead of `1000.045`.
- **General Fix Required**:
  - Add optional `clock=None` parameter (validated with `_validate_time(None, clock)`) to `EventStore.add()`, `review()`, `river_step()`, `_transaction()`, `_persist_committed()`, and `_persistence_fault()`, forwarding `clock=clock` to `_commit_time(self.mission, None, clock)` on every persistence inhibit!
  - Forward `clock=clock` from EVERY `POST` route in `console.py` (`add`, `review`, `river_step`, `request_recheck`, `finish_recheck`, `clear_persistence_fault`).
- **Acceptance**:
  - Clock configured ONLY on `make_server(store, clock=...)`; save failure on `POST /api/events` (and `review`, `river_step`, `request_recheck`, `finish_recheck`) at `1000.045 s`: `CANCEL 1` carries `1000.045 s`, pre-cancel standstill at `1000.035 s` is rejected, recovery + resume requires post-`1000.045 s` standstill!

### P0-R14-06 — Mixed-Precision Feedback Conceals Motion After Standstill
- **Target**: `src/patrol_vn/mission_fsm.py` (`on_status`, `_RetiredGoal`, `_revoke_cancel_standstill`).
- **Root Cause**: Half-ULP protection was applied only to `status.timestamp_s - half_ulp < self._cancel_issued_s`, while `_pre_cancel_stamp_s`, `_cancel_reject_stamp_s`, `_retired_goals[goal_id].standstill_s`, and `_active_motion_stamp_s` compared raw rounded timestamps. Thus binary32 `STOPPED` (`B+.040 -> B+.0625`) + float64 `MOVING` (`B+.060`) authorized `GOTO 2` in BOTH arrival orders!
- **General Fix Required**:
  - Introduce interval helper `_status_bounds(status) -> tuple[float, float]`: compute `half_ulp = 0.0 if status._timestamp_exact_f64 else (status._timestamp_half_ulp_s or _float32_half_ulp(status.timestamp_s))`, returning `(earliest_s, latest_s) = (status.timestamp_s - half_ulp, status.timestamp_s + half_ulp)`.
  - Apply conservative interval bounds consistently to EVERY motion-vs-standstill comparison:
    1. Pre-cancel observation (`_observed_status_stamp_s`) and rejected cancel-pending status (`_cancel_reject_stamp_s`): record `latest_s` (`ts + half_ulp`)!
    2. Cancel-pending verified standstill acceptance: require `earliest_s >= self._cancel_issued_s` AND `earliest_s > self._pre_cancel_stamp_s` AND `earliest_s > self._cancel_reject_stamp_s`!
    3. Retired goal record (`_retired_goals[goal_id]`): store `standstill_s = earliest_s` (and `reject_stamp_s` using `latest_s`); when retired-goal `motion` arrives, trigger revocation / `ESTOP_ESCALATION` whenever `latest_s >= record.standstill_s`!
    4. Active-goal conflict check: record `latest_s` in `_active_motion_stamp_s`, and reject standstill whenever `earliest_s <= self._active_motion_stamp_s`!
- **Acceptance**:
  - `B = 1_000_000`, `CANCEL` at `B+.010`, binary32 `STOPPED` (`B+.040 -> B+.0625`) + float64 `MOVING` (`B+.060`) in BOTH arrival orders, AND reverse mixed-precision (float64 `STOPPED` + binary32 `MOVING`), across both interpreters and both `synthetic` modes: NEVER authorizes `GOTO 2` (rejects standstill or escalates `ESTOP_ESCALATION`)!

### P0-R14-07 — Persistence Delay Releases a Stale River Navigation Command
- **Target**: `src/patrol_vn/mission_fsm.py` (`drain_commands`), `src/patrol_vn/event_store.py` (`drain_commands`, `finish_recheck`).
- **Root Cause**: `EventStore.finish_recheck` queued river `GOTO 2` at `1000.245 s` (pose age `245 ms`), withheld it during a `15 ms` directory sync, and released it via `drain_commands()` at `1000.260 s` without revalidating pose freshness (`260 ms > 250 ms`!).
- **General Fix Required**:
  1. In `MissionFSM.drain_commands(self, now_s=None)`: when a live clock is active or explicit `now_s` is provided, compute `now = self._commit_time(now_s)`. Before releasing any queued `GOTO` for `self.active_goal_id`, check `not self._controller_deadline_expired(now)` and, if `c.target_pose.scene == "river"`, re-check `self._river_path_ok(c.path_xy, now)`. If expired or stale, invoke `self._stop(MotionState.BLOCKED_HOLD, "river_geofence", now, "RIVER_GEOFENCE")` (suppressing the stale `GOTO` and emitting `CANCEL` instead!).
  2. In `EventStore.drain_commands(self, *, now_s=None, clock=None)`: inside `with self.mission_lock:`, pass `now_s=self._commit_time(self.mission, now_s, clock)` to `self.mission.drain_commands(now_s=...)`!
  3. Also in `EventStore.finish_recheck`'s `finally:` block (when releasing `_publishing_result = False` under `self.mission_lock`), re-check river pose freshness / deadlines at `self._commit_time(self.mission, None, clock)` so `feedback()` immediately reflects `BLOCKED_HOLD` even before `drain_commands()` is called!
- **Acceptance**:
  - Approved, fenced river mission, last pose `1000.000 s`, result accepted `1000.245 s`, directory sync finishes at `1000.260 s`: `drain_commands()` at `1000.260 s` does NOT release `GOTO 2` (emits `CANCEL 2`, state `BLOCKED_HOLD` / `RIVER_GEOFENCE`), across both interpreters and both `synthetic` modes!

---

## 2. Confirmed P1 Defects to Close

### P1-R14-01 — Horizontal Floor Background Flank Differs by `31.72 mm > 10 mm` During Micro-Yaw Pause
- **Target**: `src/patrol_vn/depth_guard.py` (`_pause_depth_matches`).
- **Root Cause**: With wall height `0.60 m` (instead of `1.60 m`) on `52° -> 52.698° -> 52.697°`, the upper flank `(244, 355)` sees the distant horizontal floor (`3.8547 m`, `z = 0.000 m`), while `(245, 355)` sees the same floor at `3.8230 m` (`z = 0.000 m`, `31.72 mm` closer in optical depth due to shallow `-15°` incidence). Line 1558's `abs(measured - other) < .01` rejected the floor match, permanently latching 6/8 modes through `110°`.
- **General Fix Required**:
  - In `_pause_depth_matches()` (lines 1556–1561), check whether `measured` at `(row, col)` joined the opposite flank `other` at `(row + dr_other, col + dc_other)` via EITHER:
    1. `abs(measured - other) < .01` (front-facing / vertical background face), **OR**
    2. Horizontal-plane continuity when `dr_other != 0`: compute `z_other = tz + other * dz(row + dr_other, col + dc_other)` and `z_meas = tz + measured * dz(row, col)` and verify `abs(z_meas - z_other) <= self.WALL_RESIDUAL_M` (`4 mm`, proving both pixels lie on the exact same horizontal plane such as the floor `z = 0` or a horizontal top)!
  - Keep ALL existing flank-unchanged and foreground-still-present checks (`matches(r+dr1, c+dc1, d1)`, `matches(r+dr2, c+dc2, d2)`, `measured < zo or same_surface(dr1, dc1) or same_surface(dr2, dc2)`) untouched!
- **Acceptance**:
  - `wall=(0.60, 1.0)` + `post=(0.65, ±0.72, 0.40)` at `±(52° -> 52.698° -> 52.697°)` (all 16 modes, exact + 1 mm, vectorized + scalar): **0 false latches**, clears by `±110°`; disappearance & translation controls: **100% immediate latches**.

### P1-R14-02 — Unresolved Sliver Overwrites Resolved Stationary Vertical Wall in `_wall_turn()`
- **Target**: `src/patrol_vn/depth_guard.py` (`_wall_turn`).
- **Root Cause**: On `wall=(1.60, 1.0)`, mirrored post, unposed `-77° -> -78° -> -77.995°`, the first candidate patch (`ordered[n//2]`) on the 1.60 m vertical wall already set `stationary = True` (`normal` change `0.000087 rad <= 1e-4`). The loop then continued to `ordered[-1]` (a 1-pixel sliver with `normal = None`), whose `_patch_turn` returned `(True, None)`, overwriting `tracks.wall` and returning `turning = True, delta = None, stationary = False` → permanent false latch!
- **General Fix Required**:
  - In `_wall_turn()`:
    1. Never let an unresolved sliver (`after.normal is None or local.normal is None`) overwrite `tracks.wall` once a resolved vertical face (`normal is not None`) has been found, and NEVER return `(True, None, patch, False)` from an unresolved sliver when a resolved vertical face has ALREADY established `stationary = True`!
    2. Evaluate resolved-normal patches before considering unresolved `normal is None` slivers (e.g., defer any `normal is None` turning match until after all candidate patches are checked, and only take it if no resolved face succeeded or proved `stationary = True`).
- **Acceptance**:
  - Mirrored post, `wall=(1.60, 1.0)`, unposed `±(77° -> 78° -> 77.995°)` (exact + 1 mm, both synthetic modes, vectorized + scalar): **0 false latches**, clears by `±110°`.
  - All 4,800 static-wall sweeps, 192 wall/post sweeps, and low-wall paused sweeps: **0 regressions**.

### P1-R14-03 — Live Clock Tick (`+1 µs`) During Callback Handling Falsely Marks Fresh Callbacks Delayed (+ Fix `test_adversarial_suite.py` Uptime Sensitivity)
- **Target**: `src/patrol_vn/mission_fsm.py` (`_local_times`, `on_status`, `observe_pose`).
- **Root Cause**: In v15, `_local_times(received_at_s)` returned `receipt, max(receipt, live)` and line 592 tested `delayed = receipt < now or ...`. Whenever `live` ticked by even `1 µs` between sampling `receipt` and acquiring `mission_lock`, EVERY fresh callback (`ACK`, `MOVING`, `STOPPED`, `SUCCEEDED`) had `receipt < now` → `delayed = True` → 0/10 accepted → `ack_timeout` / `ESTOP_ESCALATION`! Separately, in `tests/test_adversarial_suite.py:125-133`, when host `time.monotonic()` happened to be `0.11–0.14 s`, the first explicit synthetic timestamp (`0.1 s`) flipped `_monotonic_aligned = True` and never cleared it when later synthetic timestamps jumped away from host uptime.
- **General Fix Required**:
  1. In `_local_times(received_at_s)`: capture `prev_clock_s = self._clock_s` BEFORE advancing `self._clock_s` (return `(receipt, now, historical)` where `historical = receipt < prev_clock_s`!).
     - Use `now = self._time(receipt if live is None else max(receipt, live))` for **ALL deadlines** (`_controller_deadline_expired(now)`, `_check_cancel_timeout()`, `now - status.timestamp_s > self.status_timeout_s`, river `now - pose.timestamp_s <= max_pose_age_s`) — preserving 100% of `P0-R13-04`!
     - Define `delayed = historical or now - status.timestamp_s > self.status_timeout_s or now - receipt > self.status_timeout_s`! Thus a `1 µs` (or `5 ms`) lock wait on a fresh callback (`receipt >= prev_clock_s` and within deadlines) is NOT falsely flagged as delayed, while a historical out-of-order callback (`receipt < prev_clock_s`) or an expired callback IS still rejected!
     - When updating heartbeat `self._status_s` on a non-delayed callback, store `receipt` (`min(receipt, now)`) so lock wait never inflates heartbeat freshness.
  2. When `self._clock is None` and `self._monotonic_aligned` was auto-detected: if a subsequent non-historical explicit tick (`receipt >= prev_clock_s`) diverges from `time.monotonic()` by `> 0.25 s` (leaving historical callbacks `receipt < prev_clock_s` untouched!), clear `self._monotonic_aligned = False` and set `self._explicit_clock_diverged = True` — eliminating accidental host-uptime collision on `tests/test_adversarial_suite.py:125-133` at `0.11 / 0.14 s` while preserving `test_v13_closure.py`'s historical-callback invariance!
- **Acceptance**:
  - Explicit receipt `t`, live clock `t + 1 µs` (and `t + 5 ms`), 10 fresh `ACK`/`MOVING` callbacks + fresh `CANCEL`/`STOPPED` handovers: **10/10 accepted**, zero spurious timeouts or escalations!
  - `P0-R13-04` contended expired heartbeat (`receipt = 1001.990`, `live = 1002.005`) STILL rejected (`FAULT`, `CANCEL 1`, HTTP 409)!
  - `tests/test_adversarial_suite.py` passes with `time.monotonic()` patched to `0.09, 0.11, 0.14, 0.16 s`, and `tests/test_motion.py` passes at `0.48, 0.51, 0.56 s`!

### P1-R14-04 — Out-of-Order Unverified `ACK` Fails to Revoke Settlement
- **Target**: `src/patrol_vn/mission_fsm.py` (`on_status` lines 631–636).
- **Root Cause**: Line 632 only checked `status.state == "MOVING" or (status.state in ("SUCCEEDED", "STOPPED") and not status.standstill_verified)`, omitting unverified `ACK` even though line 581 defines `motion = status.state == "MOVING" or not status.standstill_verified`. Thus `SUCCEEDED(.500)` followed by out-of-order `ACK(False, .4375)` permitted inspection at `.510` (only `72.5 ms` after contrary evidence).
- **General Fix Required**:
  - In `on_status()` inside `if out_of_order:`, replace lines 632–634 with `if motion and not failure: self._record_intervening_motion(status.timestamp_s, watermark)` so EVERY non-failure unverified status (`ACK`, `MOVING`, `SUCCEEDED(False)`, `STOPPED(False)`) revokes settlement symmetrically in both orders!
- **Acceptance**:
  - Settlement at `0`, poses through `.375`, `SUCCEEDED(.500)` then `ACK(False, .4375)` (and reverse order), pose `.510`: BOTH orders stay `SETTLING` (require full 500 ms dwell after `.500`, NO `GOTO 2` at `.510`), across both interpreters and both `synthetic` modes.

### P1-R14-05 — `_recover_activation()` Clobbers Live Activation Time With Submission Time
- **Target**: `src/patrol_vn/event_store.py`, `src/patrol_vn/mission_fsm.py`.
- **Root Cause**: Queuing M02 under an inhibit at `100 s` put `request_id` in `EventStore._awaiting_activation`. When the mission later cleared the inhibit and activated M02 at `105.5 s`, `mission._recheck_since_s[key]` was already `105.5 s`, yet submitting valid evidence captured at `106.0 s` at wall time `106.1 s` triggered `_recover_activation()`, which overwrote `105.5` with `106.1` and rejected valid evidence with HTTP 409!
- **General Fix Required**:
  1. Track `self._recheck_activated: set[str]` in `MissionFSM` (adding `req.request_id` whenever `req` becomes `active_recheck` in `_next_target()` with a real activation timestamp, NOT during unactivated crash replay!).
  2. In `EventStore`: distinguish `_needs_recovery_tick` (requests loaded from disk still in `_awaiting_activation`, whose true activation time was lost to a crash) from live in-process queued requests!
     - In `_recover_activation()`: if `req.request_id in self.mission._recheck_activated` and `req.request_id not in self._needs_recovery_tick`, do **NOT** advance `since[key]` to submission time `tick` — simply call `self._record_activation()` to persist the true activation timestamp (`105.5 s`) and discard from `_awaiting_activation`!
     - Only when `req.request_id in self._needs_recovery_tick` (crash-recovered without a persisted activation time) advance `since[key] = max(since[key], tick)`!
- **Acceptance**:
  - Queue M02 under inhibit at `100 s`, activate via `clear_inhibit`/`resume` at `105.5 s`, capture evidence at `106.0 s`, submit via HTTP / `EventStore` at `106.1 s`: returns **HTTP 200** and closes the order cleanly!
  - Evidence at `105.0 s` (`< 105.5 s` activation) is STILL rejected with **HTTP 409**, and crash-recovered unactivated requests STILL require recovery tick!

### P1-R14-06 — Parent-Reentry Path Alias (`../smoke/rgb.png` vs `rgb.png`) Bypasses Deduplication
- **Target**: `src/patrol_vn/event_store.py`, `src/patrol_vn/console.py`.
- **Root Cause**: `_canonical_image_ref("../smoke/rgb.png")` stayed `"../smoke/rgb.png"` (`!= "rgb.png"`), while `console._evidence` resolved `(Path("build/local_sim/smoke") / "../smoke/rgb.png").resolve()` to the exact same 5,710-byte file `build/local_sim/smoke/rgb.png`!
- **General Fix Required**:
  1. In `event_store.py`:
     - Add optional `image_root=None` parameter to `EventStore.__init__` and `finish_recheck(..., image_root=None)` (passed by `console.py` from `self.server.image_root`).
     - In `_canonical_image_ref(ref, image_root=None)`:
       - For local/relative references (no `scheme://`), normalize via `posixpath.normpath(ref.replace("\\", "/"))`.
       - Reject any local `image_ref` with upward parent traversal (`norm == ".." or norm.startswith("../")` or `".."` segments escaping root) in `EventStore.finish_recheck` (raising `Conflict` -> HTTP 409) AND in `console._evidence` (raising `KeyError` -> HTTP 404)!
       - When `image_root` is provided, ALSO compare `str((Path(image_root).resolve() / norm).resolve())` so even symlinks inside `image_root` pointing to the same physical file are detected as duplicates and rejected with `Conflict` / HTTP 409!
- **Acceptance**:
  - With `image_root = build/local_sim/smoke`, submitting `rgb.png` then `../smoke/rgb.png` (or symlink to `rgb.png`, or `./rgb.png`, or `sub/../rgb.png`) returns **HTTP 409 / `Conflict`**, and `/api/evidence?ref=../smoke/rgb.png` returns **HTTP 404**!

### P1-R14-07 — Binary32-Rounded `RecheckResult.time_s` Bypasses Dispatch/Inspection Freshness Bound
- **Target**: `src/patrol_vn/contracts.py`, `src/patrol_vn/vision_pipeline.py`, `src/patrol_vn/mission_fsm.py`, `src/patrol_vn/event_store.py`.
- **Root Cause**: `RecheckResult.time_s` lacked binary32 half-ULP protection. A capture sampled at `1000000.032 s` (18 ms before dispatch at `1000000.050 s`) rounded UP through binary32 to `1000000.0625 s` and closed the work order with HTTP 200!
- **General Fix Required**:
  1. In `contracts.py`: record `_time_exact_f64` (`dtype is not None and dtype.itemsize >= 8`) and `_time_half_ulp_s` (`_float32_half_ulp(ts)` if `binary32` else `0.0`) on `CaptureBundle` and `RecheckResult` (exact same mechanism as `MotionStatus`!), and expose helper `_earliest_result_time_s(result)` = `result.time_s - (0. if result._time_exact_f64 else (result._time_half_ulp_s or _float32_half_ulp(result.time_s)))` across ALL positive timestamps `(0, +inf)` (no `1024 s` cliff!).
  2. In `vision_pipeline.py` (around lines 941–944): pass the capture timestamp preserving `binary32` / `exact_f64` precision when building `RecheckResult` (copying `cap._time_half_ulp_s` / `cap._time_exact_f64` if `cap.timestamp_s` came from `np.float32`!).
  3. In `mission_fsm.py` (`can_finish_recheck`) AND `event_store.py` (`finish_recheck`): compare `_earliest_result_time_s(result)` against `self._recheck_since_s[r.request_id]`, `self._inspection_s`, `earliest`, `self._dispatched_s`, and `e.steps[-1].time_s`!
  4. Update any legacy synthetic test that passed an exact plain-Python binary32-grid `RecheckResult.time_s` literally equal to `inspection_s` / `dispatched_s` (e.g., `3.5 == 3.5` in `test_motion.py:58`) to pass a strictly post-settlement/post-dispatch timestamp (e.g. `3.501`) or explicit `np.float64`.
- **Acceptance**:
  - Dispatch at `1000000.050 s` (and sub-1024 control `1000.000050 s`), binary32 capture `1000000.032 -> 1000000.0625` (via `VisionPipeline`, direct `EventStore`, `MissionFSM`, and HTTP JSON): returns **HTTP 409 / `Conflict` / `False`**!
  - Off-grid float64 (`1000000.050`, `1000000.080`) and explicit `np.float64`: returns **HTTP 200**!

---

## 3. Required Test Coverage & MuJoCo Acceptance Additions

1. **New Unit Test Suite `tests/test_v16_closure.py`** (passes under BOTH `.venv/bin/python` and stdlib-only `python3`):
   - Covers ALL 14 Round-14 items (`P0-R14-01..07`, `P1-R14-01..07`) plus `test_adversarial_suite.py` uptime sensitivity at `0.09, 0.11, 0.14, 0.16 s`!
2. **New MuJoCo Acceptance Checks in `scripts/verify_mujoco_acceptance.py`** (and add `test_v16_closure` to `CLOSURE_MODULES`):
   - `v16_outward_and_neighbor_crossings`: 300 Hz MuJoCo crossings for `0.50/0.35 m/s y0=0.55` (`±45°`, 3 mm neighbor, 32 histories) AND `0.405/0.45 m/s y0=0.575` (`±45°`, 3 mm neighbor, 32 histories) + matched stationary controls → **0 wheel contacts, 0 false stops**.
   - `v16_physically_flush_descending_plate`: MuJoCo 10 mm descending plate at `x = 0.8024 m` with upper-panel center at `0.667 m` (0 mm flush!) and `0.668 m` (1 mm gap), exact + 1 mm, both pose modes, both synthetic modes, vectorized + scalar → latches at frame 4 through frame 36+, **0 wheel contacts**.
   - `v16_three_frame_overlap_crossing`: MuJoCo 3-frame overlapped crossing (`+45°`, 3 mm neighbor, `0.25/0.30, y0=0.610`, frames 0–13 serial, start 14 & 15, finish 14, start & finish 16, finish 15, exact + 1 mm, vectorized + scalar) → latches `STOP_BLIND_LATCHED`, **0 wheel contacts**.
   - `v16_floor_flank_and_unposed_sliver_pause`: MuJoCo `wall=(0.60, 1.0)` + `post=(0.65, ±0.72, 0.40)` at `±(52° -> 52.698° -> 52.697°)` AND `wall=(1.60, 1.0)` mirrored post unposed `±(77° -> 78° -> 77.995°)` clearing through `±110°` + disappearance & translation controls → **0 false latches, 100% control latches**.

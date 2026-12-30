# Safety Hardening Specification v12 (Round-10 Closure Plan)

> **Source**: Independent Round-10 read-only audit of `v11` by `6.3astra` (`SOFTWARE NO-GO`: all 7 Round-9 regressions + bonus patrol dedup passed, 0 hygiene issues, 0 Vision/MapPlanner/EventStore work-order defects, **4 P0 + 2 P1 final architectural blockers**).
> **Goal**: Close all 6 blockers cleanly at their root architectural invariants so Round-11 independent read-only audit achieves **`SOFTWARE GO`** (0 P0, 0 P1).
> **Strict Boundaries**: Do NOT modify tracked files under `models/`, `examples/`, or `tools/`. Do NOT edit `docs/progress_report_for_senior.md`. Keep pure-stdlib fallback working under system `python3`. Never create `tests/patrol_vn` or `MUJOCO_LOG.TXT`.

---

## 1. Root-Cause Architectural Fixes (v12)

### P0-R10-01 — Clipped-edge approach confirmation below fixed 25 mm (`src/patrol_vn/depth_guard.py`)
- **Failure**: On a bottom-clipped crossing (`±45°`, 3 mm stationary neighbor), omitting frame 11 or 15 at `0.25 / 0.45 m/s` (`~20 mm` inward travel) OR a continuous 30 Hz crossing at `0.25 / 0.33 m/s` (9 frames, 8 consecutive inward steps, `21.99 mm` inward travel, `0.0824 m/s`, passing velocity & braking-horizon checks) fails the fixed `travel >= 0.025` threshold and causes **26–30 wheel-contact frames**.
- **Root-Cause Fix**:
  - Distinguish minimum travel for bottom-clipped edges (`clipped == True`, where every point is non-static and right on the blind-zone boundary) vs fully visible exterior edges (`not clipped`):
    - Fully visible exterior edge (`not clipped`): keep `travel >= 0.025` and `velocity >= self.VISIBLE_INWARD_MPS (0.12 m/s)` (preserving existing slow-drift rejection).
    - Bottom-clipped edge (`clipped == True`): use `min_travel = 0.012` (12 mm, > 1.5 lateral voxels across `>= 2` consecutive non-static inward steps) paired with `velocity >= self.CLIPPED_INWARD_MPS (0.05 m/s)` and the braking-horizon check `abs(edge.y) - velocity * horizon <= self.half_width_m + self.CELL_M`.
  - Verify all three Round-10 trajectories (`0.25/0.45` omit 11, `0.25/0.45` omit 15, `0.25/0.33` continuous, mirrored `±45°`, exact & 1 mm, all 8 vectorized combos + scalar/stdlib replay) achieve **0 wheel contacts**, while all 80+ stationary controls keep **0 false latches**.

### P0-R10-02 — Predictive braking before disappearance when stopping margin demands it (`src/patrol_vn/depth_guard.py`, `scripts/verify_mujoco_acceptance.py`)
- **Failure**: At robot speeds `0.47 m/s` and `0.50 m/s` (within `MissionFSM`'s default `0.50 m/s` operating limit) with `0.80 m/s` lateral `±45°` crossings, `DepthGuard` already classifies `approaching=True` by frames 4–7 while sufficient stopping distance still exists, yet waits until disappearance (frame 8–9) to brake, producing **61–64 wheel-contact frames**.
- **Root-Cause Fix**:
  1. In `DepthGuard._lateral_loss()` / `_update()`:
     - When ANY exterior track has confirmed **`approaching == True`** AND its tracked edge `edge` is already within the predictive braking margin **`edge.x <= required + self.visibility_margin_m`** (note: at `v = 0.25 m/s`, `required + visibility_margin_m = 0.65 + 0.15 = 0.80 m < 0.895 m`, so all existing `0.25 m/s` 35 cm crossing tests continue to behave identically; at `v >= 0.44 m/s`, `required + 0.15 >= 0.90 m >= 0.895 m`, so fast crossings immediately trigger predictive `STOP_BLIND_APPROACH` with `latched = True` the very frame `approaching` becomes `True` — BEFORE disappearance!).
     - Even more generally: check `edge.x <= required + self.visibility_margin_m` (or `edge.x <= required + max(self.visibility_margin_m, abs(speed) * self.braking["t_react"])`) so predictive braking scales automatically with speed and stopping distance!
     - Returning/signaling `predictive_approach = True` causes `_update()` to emit **`STOP_BLIND_APPROACH`** (`latched = True`) immediately, while disappearance without predictive stop still emits `STOP_BLIND_LATCHED` (`latched = True`).
  2. Expand `scripts/verify_mujoco_acceptance.py` to test **true decision-driven braking** (braking triggered strictly by `guard.process().stop`, NOT a prescribed hardcoded loss frame!) across speed-boundary sweeps (`0.25, 0.35, 0.45, 0.46, 0.47, 0.48, 0.50 m/s`, both `±45°`, exact & 1 mm, both pose & synthetic modes) verifying **0 wheel contacts** across the entire `[0.25, 0.50] m/s` operating speed envelope!
  3. Update any v11 assertion that strictly required `earliest_latch_frame == loss_frame` at `0.46 m/s` to assert `earliest_latch_frame <= loss_frame` AND **0 decision-driven wheel contacts** (since braking earlier than disappearance is strictly safer!).

### P0-R10-03 — Trusted cancellation issue times throughout integrated HTTP / `EventStore` dispatch (`src/patrol_vn/event_store.py`, `mission_fsm.py`, `console.py`)
- **Failure**: `EventStore._dispatch(req)` calls `self.mission.request_recheck(req)` with `now_s=None`, backdating `CANCEL 1` to the previous sensor callback (`0.03 ms`) instead of the actual HTTP arrival time (`22.21 ms`). A queued pre-cancellation `STOPPED` sampled at `7.20 ms` is then accepted and dispatches `GOTO 2`.
- **Root-Cause Fix**:
  1. Add optional `clock=None` to `MissionFSM.__init__`, `EventStore.__init__`, and `make_server()` (and wire `clock=time.monotonic` in `console.main()`).
  2. Add `now_s=None` to `EventStore.request_recheck(req, *, now_s=None)` and `EventStore._dispatch(req, now_s=None)`.
  3. In `MissionFSM`:
     - When `self._clock is not None`, any untimed `_local_times(None)` reads `self._clock()`!
     - Furthermore, to protect callers who pass real `time.monotonic()` timestamps to `MissionFSM` without explicitly passing `clock=time.monotonic` (both `synthetic=True` and `synthetic=False`), track monotonic clock alignment on explicit timestamps (`abs(receipt - mono) <= 0.05` sets `self._monotonic_aligned = True`; any explicit timestamp diverging from `mono` by `> 1.0` clears it). When `now_s is None` on `request_recheck()` / `EventStore._dispatch()` and `self._monotonic_aligned` is `True`, read `time.monotonic()` so `CANCEL` is stamped at true arrival time (`22.21 ms`) rather than backdated to `0.03 ms`!
     - Simulated tests using fixed timestamps (`0.0, 1.0, 10.0, 1_000_000.0`) remain 100% deterministic with zero regressions.
  4. Verify Round-10's exact HTTP M02 monotonic-timing sequence (both `synthetic=True` and `synthetic=False`, both with explicit `clock=time.monotonic` AND default `EventStore(path, mission=fsm)` + `make_server(store)`) stamps `CANCEL 1` at arrival time and rejects the `7.20 ms` pre-cancellation `STOPPED` without dispatching `GOTO 2`.

### P0-R10-04 — Contradictory motion supervision for normally completed goals (`src/patrol_vn/mission_fsm.py`)
- **Failure**: `complete_observation()` and `finish_recheck()` clear `self.active_goal_id = None` without recording the completed goal in the audit map. Fresh `MOVING(False)` reports from a completed Goal 1 while `IDLE` (or after Goal 2 is cancelled) are silently ignored, allowing HTTP M02 to immediately emit `GOTO 2` / `GOTO 3`.
- **Root-Cause Fix**:
  1. Generalize `_cancelled_goals` to **`_retired_goals`** storing BOTH `"cancelled"` and `"completed"` goals (`goal_id -> (kind, standstill_s, cancel_issued_s, pre_stamp_s, reject_stamp_s)`).
  2. In `complete_observation()` and `finish_recheck()`, whenever `self.active_goal_id is not None`, record:
     `standstill_s = self._active_status_watermark_s if self._active_status_watermark_s is not None else self._issued_s`
     `self._retired_goals[self.active_goal_id] = ("completed", standstill_s, None, standstill_s, standstill_s)`.
  3. In `on_status()`, if trusted `motion` (`MOVING` or `not standstill_verified`) arrives for ANY `goal_id` in `_retired_goals` (other than `cancel_pending_goal_id`) with `status.timestamp_s >= record.standstill_s`:
     - If `record.kind == "completed"`: immediately escalate **`self._stop(MotionState.FAULT, "completed_goal_still_moving", now, "ESTOP_ESCALATION")`** (blocking any subsequent `GOTO`, including HTTP M02)!
     - If `record.kind == "cancelled"`: keep existing `_revoke_cancel_standstill()` behavior (restoring `CANCEL_PENDING` with original deadline if no newer goal was issued, or escalating `FAULT/ESTOP_ESCALATION` if a newer goal was already issued).
  4. Verify both Round-10 completed-goal scenarios (single-waypoint `IDLE` -> 14 `MOVING` reports -> HTTP M02 refused; two-waypoint Goal 1 completed -> Goal 2 cancelled -> Goal 1 `MOVING` -> `GOTO 3` refused) across both interpreters, both synthetic modes, and float32/float64 timestamps.

### P1-R10-01 — Quantization-aware stationary height matching during pause (`src/patrol_vn/depth_guard.py`)
- **Failure**: During a stationary pause on the mirrored wall/post geometry (`1.60 m` wall at `1.00 m`, post `(0.65, ±0.72, 0.40)`, `-55°` or `+55°`), a single realistic 1 mm depth quantization flip (`depth[479, 231]: 935 -> 934 mm`, causing a `+0.793 mm` apparent `z` rise) OR natural micro-yaw (`-55° -> -55.002°`, `+55° -> +54.997°`) permanently false-latches in both vectorized and scalar modes because `z_slack` at `depth_guard.py:1429` is `1e-6` when `not solid` (and pixel indexing at a sub-pixel boundary can step by 1 pixel).
- **Root-Cause Fix**:
  1. When `visible_pause` is `True` and `old not in prior.descending`:
     - In the raw depth check (`frame.depth_m is not None`), check `(int(v), int(u))` first; if `abs(float(depth) - zo) > self.WALL_RESIDUAL_M` AND `(u, v)` lies near a pixel boundary under micro-yaw (`abs(u - round(u)) < 0.15` or `abs(v - round(v)) < 0.15`), also check the directly adjacent boundary pixel (`round(u) - 1` / `round(u)` etc.) for the same static depth (`<= WALL_RESIDUAL_M`) — never bridging an actual missing obstacle!
     - Set **`z_slack = 0.002` (2 mm)** whenever `(solid or visible_pause) and old not in prior.descending` (accommodating the `+0.793 mm` 1 mm depth quantization rise on the verified static surface in BOTH vectorized and scalar modes!).
  2. Verify all Round-10 pause controls (`935 -> 934 mm` single-pixel flip vectorized & scalar, `-55° -> -55.002°`, `+55° -> +54.997°`, mirrored sides, both pose & synthetic modes) reach `CLEAR` by `±110°` with 0 false latches, AND verify all 80 translation & visible-obstacle disappearance controls STILL latch immediately!

### P1-R10-02 — Terminal controller failure history independent of settlement restarts (`src/patrol_vn/mission_fsm.py`)
- **Failure**: When `SUCCEEDED(True, 0 ms)`, `STOPPED(True, 500 ms)`, delayed `MOVING(False, 375 ms)`, and delayed `ABORTED`/`CANCELLED` (`437.5 ms`) arrive in that order, `_record_intervening_motion()` overwrites `_standstill_started_stamp_s` from `0 ms` to `500 ms`, causing the `437.5 ms` `ABORTED`/`CANCELLED` to be discarded and allowing `GOTO 2` at `1.065 s`.
- **Root-Cause Fix**:
  1. Maintain `self._first_standstill_stamp_s` separately from `self._standstill_started_stamp_s` (reset to `None` ONLY in `_dispatch()` and `_revoke_arrival()`, NEVER overwritten by `_record_intervening_motion()`!).
  2. When checking out-of-order `ABORTED` / `CANCELLED` at `mission_fsm.py:520`, test `self._first_standstill_stamp_s is not None and status.timestamp_s >= self._first_standstill_stamp_s` (or `self._in_standstill_window(status.timestamp_s)`).
  3. Verify both permutations (`MOVING(375)` then `ABORTED/CANCELLED(437.5)` AND reverse order) produce immediate `CONTROLLER_FAULT` + `CANCEL` with no `GOTO 2`, while pre-standstill `CANCELLED(0.19 < 0.20)` in `test_v7_closure.py` remains rejected.

---

## 2. Mandatory Regression & Acceptance Expansion

1. Add `tests/test_v12_closure.py` thoroughly covering all 6 Round-10 findings (vectorized & scalar, exact & 1 mm, float32 & float64, `EventStore` + `console` HTTP M02 monotonic clock, completed-goal supervision, permutation-invariant delayed failure, and quantization/micro-yaw pause checks).
2. Extend `scripts/verify_mujoco_acceptance.py`:
   - Add `v12_decision_driven_crossings`: true decision-driven braking across speed-boundary sweeps (`0.25, 0.35, 0.45, 0.46, 0.47, 0.48, 0.50 m/s`, `±45°`, `3 mm` neighbor, exact & 1 mm, both pose & synthetic modes) PLUS `0.25/0.45` omitting frame 11 & 15 AND `0.25/0.33` continuous (`21.99 mm` travel) -> **0 wheel contacts** across ALL histories!
   - Add `v12_pause_quantization_boundary`: `935 -> 934 mm` single-pixel flip (vectorized & scalar) + `-55° -> -55.002°` + `+55° -> +54.997°` across all 8/16 combinations -> **0 false latches, all reach `CLEAR` by `±110°`**, plus disappearance/translation controls still latching!
   - Register `test_v12_closure` in `CLOSURE_MODULES`.

## 3. Acceptance Gate for v12
- `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests`: 100% pass, 0 failures, 0 errors, 0 skips.
- `PYTHONPATH=src python3 -m unittest discover -s tests`: 0 failures, 0 errors (stdlib-only intact).
- `PYTHONPATH=src .venv/bin/python scripts/verify_mujoco_acceptance.py`: ALL checks PASS.
- `PYTHONPATH=src .venv/bin/python scripts/hpc4/run_cpu_regression.py --out build/local_sim/cpu_v12 --seeds 200 --seed 4217 --workers 8`: 0 failures, 0 skips (run sequentially, never concurrently with acceptance).
- Hygiene: `test ! -e tests/patrol_vn && test ! -e MUJOCO_LOG.TXT`, `git diff --stat` empty (54 tracked files unchanged).
- Independent **Round-11 read-only audit by `6.3astra`** returns **`SOFTWARE GO`**.

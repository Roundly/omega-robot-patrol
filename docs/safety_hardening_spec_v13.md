# Safety Hardening Specification v13 (Round-11 Zero-Cliff Structural Closure)

> **Source**: Independent Round-11 read-only audit of `v12` by `6.3astra` (`SOFTWARE NO-GO`: all 6 Round-10 exact reproductions passed, P0-R10-04 closed, 0 Vision/MapPlanner/EventStore-workflow/hygiene defects, **3 P0 blocker families + 2 P1 blockers** caused by remaining threshold cliffs and edge-order dependencies).
> **Goal**: Eliminate EVERY remaining threshold cliff (`12 mm`, `8 mm + shared`), clock/precision causality gap, foreground-silhouette pause gap, and arrival-order terminal-failure gap with clean general invariants so Round-12 independent read-only audit achieves **`SOFTWARE GO`** (0 P0, 0 P1).
> **Strict Boundaries**: Do NOT modify tracked files under `models/`, `examples/`, or `tools/`. Do NOT edit `docs/progress_report_for_senior.md`. Keep pure-stdlib fallback working under system `python3`. Never create `tests/patrol_vn` or `MUJOCO_LOG.TXT`.

---

## 1. Zero-Cliff Structural Fixes (v13)

### P0-R11-01 — Replace hard 12 mm travel cutoff for bottom-clipped inward crossings (`src/patrol_vn/depth_guard.py:1237-1291`)
- **Failure**: At `0.25 m/s` robot speed, `0.31 m/s` lateral crossing (`+45°`, `y0 = 0.605 m`, `3 mm` stationary neighbor, 30 Hz, 1 mm depth), the obstacle is visible for 7 frames with **6 consecutive non-static inward steps** totaling `11.98693 mm` at `0.059935 m/s` (passing both velocity and braking-horizon checks), yet misses the hard `12.000 mm` cutoff by `13 μm` -> **22 wheel-contact frames**.
- **Zero-Cliff Structural Fix**:
  - For a **bottom-clipped** edge (`clipped == True`), remove the arbitrary `12 mm` hard travel cutoff as a gating cliff!
  - Confirm `approaching = True` on a bottom-clipped non-static track whenever:
    - `steps >= 2` (at least 2 verified non-static inward steps, each `> 1 mm`, which stationary controls NEVER reach because `static(p)` filters stationary surfaces and yields `steps == 0`), AND
    - `velocity >= self.CLIPPED_INWARD_MPS` (`0.05 m/s`), AND
    - `abs(edge.y) - velocity * horizon <= self.half_width_m + self.CELL_M` (predicted to enter the wheel corridor within the braking horizon!).
  - Preserve the existing `VISIBLE_TRAVEL_M (0.025 m)` and `VISIBLE_INWARD_MPS (0.12 m/s)` requirements for fully visible (`not clipped`) edges so slow-drift controls at `0.910 m` remain 100% clear.
  - Verify `0.25 / 0.31 m/s` (and `0.25 / 0.29 m/s` & `0.25 / 0.33 m/s` across `±45°`, exact & 1 mm, all 8 vectorized combos + scalar/stdlib replay) achieve **0 wheel contacts**, while all 144+ stationary controls retain **0 false latches**.

### P0-R11-02 — Phase- and merge-independent urgent provisional braking (`src/patrol_vn/depth_guard.py:1197-1225`)
- **Failure**: At `0.50 m/s` robot speed (`+45°`, `y0 = 0.630 m`, `3 mm` neighbor):
  1. `0.80 m/s` with `+6.667 ms` sampling phase shift is already merged on frame 6 (`9.99 mm` inward step), bypassing the `shared`-gated provisional braking branch -> **63 wheel-contact frames** (13.67 mm penetration at 300 Hz).
  2. `0.79 m/s` baseline measures `7.99495 mm` (exact) / `7.99129 mm` (1 mm), missing the hard `8 mm (LATERAL_CELL_M)` provisional threshold by `5 μm` -> **62 wheel-contact frames** (10.34 mm penetration at 300 Hz).
- **Zero-Cliff Structural Fix**:
  - Evaluate urgent provisional braking (`provisional = True`, issuing non-latched `STOP_OBSTACLE` immediately on frame 6 and holding/latching if it continues or disappears!) **independently of `shared` (whether newly merged, already merged, or unmerged!)** AND **without an `8 mm` displacement cliff**:
    - Whenever `not tracks.turning` AND `support` (or newly stepping `tip` in an already-merged cluster at lines 1223–1225!) is a non-static inward step (`count >= 1`, `inward = abs(old.y) - abs(edge.y) > 0.001`) at the bottom ray (`edge.v >= intr.height - 1`) inside the reaction/stopping margin (`edge.x <= reaction_limit`):
      - Compute `rate = inward / max(dt, 1e-6)`.
      - If `rate >= self.VISIBLE_INWARD_MPS` (`0.12 m/s`, i.e., genuine crossing motion rather than noise; `7.99 mm` at 30 Hz is `0.24 m/s >> 0.12 m/s`!) AND `abs(edge.y) - rate * horizon <= self.half_width_m + self.CELL_M`:
        set `provisional = True`!
  - Check stationary controls: stationary surfaces never produce a non-static inward step (`count == 0`, `inward == 0`) -> **0 false stops, 0 false latches**.
  - Verify `0.50 m/s` across lateral speeds `0.70, 0.75, 0.79, 0.80, 0.85 m/s` AND sampling phases `0, +6.667, +13.333, +20.0, +26.667 ms` (`±45°`, exact & 1 mm, all 8 vectorized combos + scalar replay, verified at 300 Hz contact check) achieve **0 wheel contacts**!

### P0-R11-03 — Causally airtight cancellation timing across delayed callbacks, lock/fsync contention, and float32 rounding (`src/patrol_vn/mission_fsm.py`, `event_store.py`, `contracts.py`)
- **Three Verified Failures & Fixes**:
  1. **A — Preserve `_monotonic_aligned` across historical/delayed callbacks (`mission_fsm.py:211-231`)**:
     - Only update `self._monotonic_aligned` when `receipt >= self._clock_s` (a forward/live tick!). A delayed/queued historical callback (`receipt < self._clock_s`) MUST NEVER clear `self._monotonic_aligned`!
  2. **B — Sample trusted clock at committed dispatch time (`event_store.py:341-398`)**:
     - Inside `EventStore._dispatch(req, now_s=None)` (which executes under `self.mission_lock` AFTER `_io_lock` contention and durable disk `fsync`!), compute the current live clock reading (`live_now = self._clock()` if `self._clock is not None`, else `time.monotonic()` if `self.mission._monotonic_aligned` is True, else `None`), and dispatch `self.mission.request_recheck(req, now_s=max(now_s, live_now))` (when both are non-None; else whichever is non-None).
     - Thus even if a caller passes `now_s = time.monotonic()` before lock contention or a 25 ms persistence stall, `CANCEL` is stamped at **actual committed dispatch time**, NEVER backdated!
  3. **C — Float32 timestamp quantization uncertainty in cancellation causality (`contracts.py`, `mission_fsm.py:488-510`)**:
     - At `B = 1,000,000`, `float32` rounds a pre-cancellation `STOPPED` sampled at `+40 ms` UP to `+62.5 ms` (`half_ulp32 = 31.25 ms`), exceeding a `CANCEL` issued at `+55 ms`.
     - Implement pure-stdlib `_float32_half_ulp(ts: float)` using `struct.pack("!f", ts)` / `struct.unpack("!f", ...)` and `math.frexp`:
       - On `MotionStatus`: capture whether the input `timestamp_s` was explicitly a 32-bit float (`hasattr(raw, "dtype") and raw.dtype.itemsize <= 4`), storing its exact `0.5 * ulp32`.
       - In `MissionFSM.on_status` (`status.goal_id == self.cancel_pending_goal_id`): compute `half_ulp`:
         - If `status` carried an explicit float32 timestamp: use its `0.5 * ulp32`.
         - Else if `status.timestamp_s >= 1024.0` AND `status.timestamp_s` lies exactly on the IEEE-754 float32 quantization grid (`struct.unpack("!f", struct.pack("!f", ts))[0] == ts`, catching JSON-deserialized / Python-`float`-cast float32 timestamps like `1_000_000.0625` while leaving non-grid float64 timestamps like `1_000_000.02` and small synthetic timestamps `< 1024.0` with `half_ulp = 0.0`!): use `0.5 * ulp32(status.timestamp_s)`.
       - Require **`status.timestamp_s - half_ulp >= self._cancel_issued_s`** (i.e. even the earliest possible pre-rounding sample time of `status.timestamp_s` must be `>= self._cancel_issued_s`!)!
       - Check compatibility:
         - Round-11 C (`STOPPED` at `+40 ms` -> `1_000_000.0625`, `CANCEL` at `+55 ms`): `1_000_000.0625 - 0.03125 = 1_000_000.03125 < 1_000_000.055` -> **REJECTED!** Next post-cancel tick `1_000_000.125` (`- 0.03125 = 1_000_000.09375 >= 1_000_000.055`) -> **ACCEPTED!**
         - `test_v7_closure.py:282` (`base + 0.02 = 1_000_000.02`, float64 non-grid): `half_ulp = 0.0`, `1_000_000.02 >= 1_000_000.0` -> **PASSES!**
         - `test_v11_closure.py` (`+125 ms` cancel, `+187.5 ms` stop): `187.5 - 31.25 = 156.25 >= 125.0` -> **PASSES!**
         - Small synthetic timestamps `< 1024.0` (`0.0, 0.2, 1.0`): `half_ulp = 0.0` -> **PASSES!**
         - Note: check if any existing test uses `CANCEL` at exact `1_000_000.0` AND `STOPPED` at exact `1_000_000.0` (if so, note that `1_000_000.0` serialized as float32 genuinely could have been sampled at `999_999.97 < 1_000_000.0`, so requiring strictly post-cancel `1_000_000.0625` is strictly safer; confirm against the full 323-test suite!).

### P1-R11-01 — Foreground-boundary silhouette occlusion during stationary micro-yaw pause (`src/patrol_vn/depth_guard.py:1386-1423, 1508-1522`)
- **Failure**: During a stationary micro-yaw pause (`54° → 55° → 54.995°`, `54° → 54.974° → 54.971°`, 0 translation), pixel `[373, 342]` switches from background wall (`1.598490 m`) to foreground post (`0.890798 m` — **strictly closer**!), while both physical surfaces remain present at immediately adjacent unreduced pixels. `_pause_depth_matches` and the reduced `surface` check reject the silhouette shift -> **8/8 permanent false latches** (vectorized & scalar).
- **Structural Fix**:
  1. In `_pause_depth_matches()` (for raster `frame.depth_m is not None`):
     - Accept `(u, v)` if raw depth at `(row, col)` (or sub-pixel boundary neighbor) matches `zo` within `WALL_RESIDUAL_M`, **OR**
     - If raw depth at `(row, col)` is **strictly CLOSER** (`depth < zo - self.WALL_RESIDUAL_M`, i.e., foreground-boundary occlusion by a closer visible surface!) **AND** an immediately adjacent unreduced pixel in the 8-neighborhood `(row + dv, col + du)` (`dv, du ∈ {-1, 0, 1}`) still directly observes the original surface (`abs(neighbor_depth - zo) <= self.WALL_RESIDUAL_M`)!
  2. When `_pause_depth_matches()` confirms foreground-boundary occlusion (the unreduced original surface is still directly visible at an adjacent pixel right behind the closer foreground silhouette!), do NOT fail on the reduced-voxel `surface` check at line 1513–1522 (`continue` directly after verifying `old not in prior.descending` and adjacent unreduced surface depth match, or include the verified adjacent pixel's 3D point in the surface check!).
  3. Verify safety:
     - Genuine obstacle disappearance causes depth at `(row, col)` to jump **FARTHER** (`depth > zo + WALL_RESIDUAL_M`), NEVER closer (`depth < zo`), AND has no adjacent matching obstacle pixels -> **160/160 disappearance & translation controls STILL LATCH IMMEDIATELY**!
     - Verify `54° → 55° → 54.995°`, `54° → 54.974° → 54.971°`, and a sweep of micro-yaw pauses (`±0.001° .. ±0.005°` across `[54.95°..55.05°]`) all reach `CLEAR` by `±110°` with **0 false latches** (vectorized & scalar, exact & 1 mm, both pose & synthetic modes)!

### P1-R11-02 — Goal-lifetime `_first_standstill_stamp_s` for permutation-invariant delayed terminal failures (`src/patrol_vn/mission_fsm.py:245-248, 540-606`)
- **Failure**: When `SUCCEEDED(True, 0 ms)`, ordered `MOVING(False, 375 ms)`, `STOPPED(True, 500 ms)`, and delayed `ABORTED`/`CANCELLED` (`437.5 ms`) arrive in sequence, ordered `MOVING` calls `_revoke_arrival()`, which clears `_first_standstill_stamp_s = None`. Subsequent `STOPPED(500 ms)` resets it to `500 ms`, causing `ABORTED`/`CANCELLED(437.5 ms)` to be discarded and emitting `GOTO 2` at `1.065 s`.
- **1-Line Structural Fix**:
  - Do **NOT** clear `self._first_standstill_stamp_s` inside `_revoke_arrival()`!
  - Clear `self._first_standstill_stamp_s = None` **ONLY** in `_dispatch()` (new goal) and `_cancel()` (goal cancelled), and record it via `if self._first_standstill_stamp_s is None: self._first_standstill_stamp_s = status.timestamp_s`!
  - Verify ALL permutations of `{SUCCEEDED(0), MOVING(375), STOPPED(500), ABORTED/CANCELLED(437.5)}` halt with `CONTROLLER_FAULT` and emit NO `GOTO 2`, while pre-standstill `CANCELLED(0.19 < 0.20)` in `test_v7_closure.py` remains rejected!

---

## 2. Mandatory Regression & Acceptance Expansion

1. Add `tests/test_v13_closure.py` thoroughly covering all 5 Round-11 findings (including `0.25/0.31` & `0.25/0.29` crossings, `0.50/0.80 +6.667 ms` phase shift & `0.50/0.79` at 300 Hz contact check, delayed-callback `_monotonic_aligned` retention, lock/fsync-contended `request_recheck(req, now_s=...)`, float32 `+40 ms -> +62.5 ms` vs `+55 ms CANCEL`, `54 -> 54.974 -> 54.971` & `54 -> 55 -> 54.995` micro-yaw silhouette pauses vectorized & scalar, and ordered-motion + delayed-`ABORTED`/`CANCELLED` permutations).
2. Extend `scripts/verify_mujoco_acceptance.py`:
   - Add `v13_zero_cliff_crossings`: `0.25/0.31 m/s` (`+45°` & `-45°`), `0.50/0.79 m/s` (`±45°`), `0.50/0.80 m/s` across sampling phases (`0, +6.667, +13.333, +20.0, +26.667 ms`, `±45°`), exact & 1 mm, both pose & synthetic modes, checked with **300 Hz contact sampling** -> **0 wheel contacts**, plus stationary controls **0 false latches**.
   - Add `v13_silhouette_pause`: `54 -> 55 -> 54.995` and `54 -> 54.974 -> 54.971` (mirrored sides, exact & 1 mm, vectorized & scalar, both pose & synthetic modes) -> **0 false latches, all reach `CLEAR` by `±110°`**, plus disappearance/translation controls still latching immediately.
   - Register `test_v13_closure` in `CLOSURE_MODULES`.

## 3. Acceptance Gate for v13
- `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests`: 100% pass, 0 failures, 0 errors, 0 skips.
- `PYTHONPATH=src python3 -m unittest discover -s tests`: 0 failures, 0 errors (stdlib-only intact).
- `PYTHONPATH=src .venv/bin/python scripts/verify_mujoco_acceptance.py`: ALL checks PASS.
- `PYTHONPATH=src .venv/bin/python scripts/hpc4/run_cpu_regression.py --out build/local_sim/cpu_v13 --seeds 200 --seed 4217 --workers 8`: 0 failures, 0 skips (run sequentially, NOT concurrently with acceptance).
- Hygiene: `test ! -e tests/patrol_vn && test ! -e MUJOCO_LOG.TXT`, `git diff --stat` empty (54 tracked files unchanged).
- Independent **Round-12 read-only audit by `6.3astra`** returns **`SOFTWARE GO`**.

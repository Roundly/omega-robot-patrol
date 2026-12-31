#!/usr/bin/env python3
"""HPC4 CPU fault injection. Replay a failed seed with --seed N --replays 1."""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import sys
import traceback
import unittest
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
sys.path[:0] = [str(ROOT / "src"), str(TESTS)]

from patrol_vn.contracts import MotionStatus, ObservationPose, PoseSample, RecheckRequest, RecheckResult
from patrol_vn.depth_guard import DepthGuard
from patrol_vn.map_planner import MapPlanner, load_map
from patrol_vn.mission_fsm import MissionFSM, MissionMode, MotionState


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def verify_standstill(fsm, t):
    require(fsm.active_goal_id is None and fsm.cancel_pending_goal_id is not None,
            "missing cancel handshake")
    status = MotionStatus(fsm.cancel_pending_goal_id, "STOPPED", True, t)
    require(fsm.on_status(status, received_at_s=t), "cancel acknowledgement rejected")


def replay(seed):
    """Replay one interrupted mall leg, a map blockage and a lost depth track."""
    rng = random.Random(seed)
    mall = ROOT / "examples" / "mall"
    stops = json.loads((mall / "waypoints.json").read_text(encoding="utf-8"))["waypoints"]
    index = rng.randrange(1, len(stops))
    source, dest = stops[index - 1:index + 1]
    start, goal = (source["x"], source["y"]), (dest["x"], dest["y"])
    grid = load_map(mall / "map.yaml")
    planner = MapPlanner(grid)
    baseline = planner.plan(start, goal)
    require(baseline.ok, f"baseline {baseline.code}")
    obs = ObservationPose(dest["id"], "mall", *goal, rng.uniform(-math.pi, math.pi),
                          settle_time_s=0.)
    # Keep even untimed callbacks on the replay timeline, regardless of the
    # host's uptime or scheduling delays between workers.
    sim_now = 0.
    fsm = MissionFSM([obs], run_id=f"seed-{seed}", clock=lambda: sim_now)
    old = fsm.start()
    # At simulated t=1 s an obstacle enters the planned corridor.
    sim_now = 1.
    point = rng.choice(baseline.path_xy)
    cell = grid.world_to_grid(*point)
    live = replace(grid, occupied=grid.occupied | {cell},
                   snapshot=replace(grid.snapshot, timestamp_s=sim_now, revision=1, static_frozen=False))
    fsm.inhibit("map_obstacle", source="MAP_OBSTACLE")
    require(planner.update_snapshot(live).ok, "snapshot rejected")
    require(not planner.swept_clear(baseline.path_xy), "missed new obstacle")
    bypass = planner.plan(start, goal)
    if bypass.ok:
        require(planner.swept_clear(bypass.path_xy), "unsafe detour")
        fsm.replan(bypass.path_xy, mapped=True)
    else:
        fsm.replan(mapped=True, failure=bypass.code)
        require(fsm.state == MotionState.BLOCKED_HOLD, "unsafe resume")
    require(fsm.active_goal_id is None, "motion while inhibited")
    sim_now = 1.1
    verify_standstill(fsm, sim_now)

    # Corridor reopens. A cancelled goal reports success after redispatch.
    sim_now = 2.
    clear = replace(grid, snapshot=replace(live.snapshot, timestamp_s=sim_now, revision=2))
    require(planner.update_snapshot(clear).ok and planner.swept_clear(baseline.path_xy),
            "ghost blockage")
    require(fsm.clear_inhibit("MAP_OBSTACLE"), "missing map inhibit")
    if bypass.ok:
        fsm.resume()
    else:
        fsm.release_hold()
    require(fsm.active_goal_id is not None, "patrol did not restart")
    sim_now = 2.1
    require(not fsm.on_status(MotionStatus(old.goal_id, "SUCCEEDED", True, sim_now)), "late success")

    req = RecheckRequest("r", "M01", "mall", 1, replace(obs, waypoint_id=source["id"],
                         x_m=start[0], y_m=start[1]), point, "通道占用")
    sim_now = 2.2
    require(fsm.request_recheck(req) == "active", "interrupt failed")
    sim_now = 2.21
    verify_standstill(fsm, sim_now)
    for _ in range(rng.randrange(1, 5)):
        require(fsm.request_recheck(req) == "active" and not fsm.recheck_queue, "duplicate")
    guard = DepthGuard(elevator_h_m=rng.uniform(.60, .80))
    near = (guard.x_blind_m + rng.uniform(.10, .45), rng.uniform(-.5, .5), .1)
    ground = [(3., y, 0.) for y in (-.4, 0., .4)]
    sim_now = 2.25
    require(not guard.process_points(ground + [near], timestamp_s=sim_now, now_s=sim_now).stop,
            "expected a visible approach before the obstacle disappears")
    for i in range(rng.randrange(3, 10)):
        sim_now = 2.3 + i / 30
        decision = guard.process_points(ground, timestamp_s=sim_now, now_s=sim_now, speed_mps=.5)
        require(decision.status == "STOP_BLIND_LATCHED", "lost blind latch")
        fsm.inhibit(decision.status, source="DEPTH_BLIND")
    sim_now = 2.8
    verify_standstill(fsm, sim_now)
    guard.reset("radar_clear")
    sim_now = 3.
    require(not guard.process_points(ground, timestamp_s=sim_now, now_s=sim_now).stop,
            "fresh radar-confirmed corridor rejected")
    require(fsm.clear_inhibit("DEPTH_BLIND"), "missing depth inhibit")
    fsm.resume()
    require(fsm.mode == MissionMode.RECHECK, "incorrect resumed mode")
    for sim_now, xy in ((4., start), (5., goal)):
        require(fsm.on_status(MotionStatus(fsm.active_goal_id, "SUCCEEDED", True, sim_now)), "arrival")
        require(fsm.observe_pose(PoseSample(sim_now, *xy, obs.yaw_rad, 1)), "observation rejected")
        if fsm.mode == MissionMode.RECHECK:
            sim_now += .001  # Capture after the verified inspection tick.
            result = RecheckResult("r", "M01", 1, "c", "replay.jpg", "unobservable",
                                   "occlusion", sim_now)
            require(fsm.finish_recheck(result), "recheck completion")
        else:
            require(fsm.complete_observation(), "patrol completion")
    require(fsm.completed == ((fsm.run_id, 0, dest["id"]),), "skipped or repeated stop")
    return {"leg": [source["id"], dest["id"]], "obstacle_cell": cell,
            "detour": bypass.code, "blind_zone_m": guard.x_blind_m}


def test_names(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from test_names(test)
        else:
            yield test.id()


def run_case(task):
    kind, key = task
    report = {"kind": kind, "case": key, "synthetic": True}
    try:
        if kind == "unittest":
            log = io.StringIO()
            suite = unittest.TestLoader().loadTestsFromName(key)
            result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
            report.update(ok=result.wasSuccessful() and result.testsRun == 1, log=log.getvalue(),
                          skipped=len(result.skipped))
        else:
            report.update(ok=True, replay=replay(key))
    except Exception:
        report.update(ok=False, log=traceback.format_exc())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--workers", type=int, default=int(os.getenv("SLURM_CPUS_PER_TASK", 1)))
    parser.add_argument("--seed", type=int, default=4217)
    parser.add_argument("--replays", "--seeds", type=int, default=100)
    args = parser.parse_args()
    if args.workers < 1 or args.replays < 0:
        parser.error("workers must be positive and replays nonnegative")
    loader = unittest.TestLoader()
    names = list(test_names(loader.discover(str(TESTS))))
    if loader.errors or not names:
        raise RuntimeError("\n".join(loader.errors) or "empty test suite")
    tasks = [("unittest", name) for name in names]
    tasks.extend(("replay", args.seed + i) for i in range(args.replays))
    args.out.mkdir(parents=True, exist_ok=False)
    failures = []
    skipped = 0
    workers = min(args.workers, len(tasks))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, report in enumerate(pool.map(run_case, tasks)):
            if not report["ok"]:
                failures.append(report["case"])
            skipped += report.get("skipped", 0)
            (args.out / f"case-{i:05}.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = dict(synthetic=True, tests=len(names), replays=args.replays, seed=args.seed,
                   workers=workers, failures=failures, skipped=skipped)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    (args.out / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())

"""Single-owner goal navigation. Feed callbacks serially on the mission loop.

Supply a local clock or ticks via now_s or received_at_s. Measurement timestamps
use the same time base and never advance the clock. The controller consumes ordered
commands from drain_commands(). After an inhibit, a fresh goal replaces the
cancelled one. This software interlock does not implement an emergency stop.
"""
from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, NamedTuple, Optional

from .contracts import (MissionFeedback, MissionMode, MotionCommand, MotionState,
                        MotionStatus, ObservationPose, PoseSample, RecheckRequest,
                        RecheckResult, _coordinates, _earliest_result_time_s, _epoch,
                        _float32_half_ulp, _index, _names, _numbers, _pair, _real)


def load_route(path, *, yaw_by_index=None, checkpoints_after=None):
    """Read waypoint JSON, with explicit per-occurrence bearings and passage checks.

    Keys are zero-based source row indices, including S and F. Insertions do
    not change the keys. The mission ledger numbers the resulting route.
    """
    source = json.loads(Path(path).read_text(encoding="utf-8"))
    if source["frame"] != "map" or source["units"] != "m":
        raise ValueError("map frame in metres required")
    rows = source["waypoints"]
    yaw_by_index = yaw_by_index or {}
    checkpoints_after = checkpoints_after or {}
    if (set(yaw_by_index) | set(checkpoints_after)) - set(range(len(rows))):
        raise ValueError("unexpected waypoint index")
    route = []
    for i, row in enumerate(rows):
        yaw = yaw_by_index.get(i, row.get("yaw_rad"))
        if yaw is None:
            raise ValueError(f"missing observation yaw at route index {i}")
        route.append(ObservationPose(row["id"], source["scene"], row["x"], row["y"], yaw,
                                     synthetic=source["synthetic"],
                                     is_obstacle_checkpoint=row.get("is_obstacle_checkpoint", False)))
        for p in checkpoints_after.get(i, ()):
            if (not p.is_obstacle_checkpoint or p.scene != source["scene"]
                    or p.synthetic != source["synthetic"]):
                raise ValueError("invalid passage checkpoint")
            route.append(p)
    return tuple(route)


@dataclass(frozen=True)
class RiverFence:
    """Straight shoreline. Setback includes the footprint and tracking margin.

    Project onto the normal pointing inland. The permitted half-plane is
    convex, so checking both ends also checks the entire straight segment.
    """

    shore_xy: tuple[float, float]
    landward_yaw_rad: float
    setback_m: float

    def __post_init__(self):
        object.__setattr__(self, "shore_xy", _pair(self.shore_xy))
        object.__setattr__(self, "landward_yaw_rad", _coordinates(0, 0, self.landward_yaw_rad)[2])
        object.__setattr__(self, "setback_m", _real(self.setback_m))
        if self.setback_m <= 0:
            raise ValueError("invalid river fence")

    def allows(self, x_m: float, y_m: float) -> bool:
        x, y = self.shore_xy
        return ((x_m - x) * math.cos(self.landward_yaw_rad)
                + (y_m - y) * math.sin(self.landward_yaw_rad)) >= self.setback_m


def _status_bounds(status: MotionStatus) -> tuple[float, float]:
    """Bound a sample widened from binary32, including a JSON wire number."""
    stamp = status.timestamp_s
    half = 0. if status._timestamp_exact_f64 else (
        status._timestamp_half_ulp_s or _float32_half_ulp(stamp))
    return stamp - half, stamp + half


class _RetiredGoal(NamedTuple):
    kind: str
    standstill_s: float
    cancel_issued_s: Optional[float]
    pre_stamp_s: float
    reject_stamp_s: float


class MissionFSM:
    """Fixed route with one interruptible patrol cursor and a FIFO of rechecks.

    An empty route is for external dispatch (the HTTP console). It tracks
    request/result order without issuing motor commands or asserting arrival.
    """

    def __init__(self, route: Iterable[ObservationPose] = (), run_id: str = "patrol",
                 *, synthetic: bool = True, map_epoch=None, max_replan_retries: int = 2,
                 max_speed_mps: float = 0.5, max_camera_age_s: float = 0.25,
                 max_pose_age_s: float = 0.25, max_network_age_s: float = 1.0,
                 ack_timeout_s: float = 1.0, status_timeout_s: float = 2.0,
                 goal_timeout_s: float = 120.0, cancel_timeout_s: float = 1.0,
                 max_clock_skew_s: float = 0.05, river_approved: bool = False,
                 river_fence: Optional[RiverFence] = None,
                 clock: Optional[Callable[[], float]] = None):
        _names(run_id)
        limits = _numbers(max_speed_mps, max_camera_age_s, max_pose_age_s, max_network_age_s,
                          ack_timeout_s, status_timeout_s, goal_timeout_s, cancel_timeout_s)
        if (type(synthetic) is not bool or type(river_approved) is not bool or min(limits) <= 0
                or (river_fence is not None and not isinstance(river_fence, RiverFence))
                or (clock is not None and not callable(clock))):
            raise ValueError("invalid mission configuration")
        self.route = tuple(route)
        self.run_id = run_id
        self.synthetic = synthetic
        self.map_epoch = None if map_epoch is None else _epoch(map_epoch)
        self.river_approved = river_approved
        self.river_fence = river_fence
        if any(p.synthetic != synthetic or p.scene != self.route[0].scene for p in self.route):
            raise ValueError("mixed scenes or data sources")
        if self.route and self.route[0].scene == "river" and not synthetic:
            if river_approved is not True or not isinstance(river_fence, RiverFence):
                raise ValueError("real river patrol requires authorization and a fence")
        self.max_replan_retries = _index(max_replan_retries, 1)
        self.max_clock_skew_s = _real(max_clock_skew_s, low=0)
        (self.max_speed_mps, self.max_camera_age_s, self.max_pose_age_s, self.max_network_age_s,
         self.ack_timeout_s, self.status_timeout_s, self.goal_timeout_s, self.cancel_timeout_s) = limits

        self.occurrences = tuple((run_id, i, p.waypoint_id) for i, p in enumerate(self.route))
        self._cursor = 0
        self.active_recheck: Optional[RecheckRequest] = None
        self.recheck_queue = deque()
        self._requests = {}
        self._recheck_since_s: dict[str, float] = {}
        self._recheck_activated: set[str] = set()
        self._results = {}
        self._invalidated = set()
        self.state = MotionState.IDLE
        self._blocking_source = None
        self.active_inhibits: dict[str, str] = {}
        self.active_goal_id = None
        self.cancel_pending_goal_id = None
        self._cancel_issued_s = None
        self._cancel_reject_stamp_s = -math.inf
        self._pre_cancel_stamp_s = -math.inf
        self._retired_goals: dict[int, _RetiredGoal] = {}
        self._observed_status_stamp_s = -math.inf
        self._dispatch_when_stopped = False
        self._commands = []
        self._sequence = 0
        self._clock = clock
        self._monotonic_aligned = False
        self._explicit_clock_diverged = False
        self._issued_s = self._clock_s = 0.0
        self._status_s = self._settled_since = self._pose_s = None
        self._active_status_watermark_s = None
        self._active_motion_stamp_s = -math.inf
        self._first_standstill_stamp_s = self._first_stopped_s = self._first_settled_pose_s = None
        self._pending_pose_stamps: set[float] = set()
        self._deferred_failure: Optional[MotionStatus] = None
        self._standstill_started_stamp_s = self._last_standstill_stamp_s = None
        self._settle_after_s = None
        self._awaiting_standstill = False
        self._latest_pose = None
        self._inspection_s = None
        self._pose_epoch = self._stopped_s = None
        self._path = ()
        self._unmapped_count = 0

    @property
    def safety_latched(self):
        return bool(self.active_inhibits)

    @property
    def blockage_reason(self):
        return self.active_inhibits.get(self._blocking_source)

    @property
    def mode(self):
        return MissionMode.RECHECK if self.active_recheck else MissionMode.PATROL

    @property
    def pending(self):
        return self.occurrences[self._cursor:]

    @property
    def completed(self):
        return self.occurrences[:self._cursor]

    @property
    def passed_checkpoints(self):
        return tuple(k for k in self.completed if self.route[k[1]].is_obstacle_checkpoint)

    @property
    def target(self):
        if self.active_recheck:
            return self.active_recheck.recheck_pose
        if self._cursor < len(self.route):
            return self.route[self._cursor]
        return None

    def feedback(self) -> MissionFeedback:
        return MissionFeedback(
            run_id=self.run_id, mission_mode=self.mode, motion_state=self.state,
            active_goal_id=self.active_goal_id,
            current_occurrence=self.pending[0] if self.pending and not self.active_recheck else None,
            remaining_occurrences=self.pending, completed_occurrences=self.completed,
            active_recheck_id=self.active_recheck.request_id if self.active_recheck else None,
            queued_recheck_ids=tuple(r.request_id for r in self.recheck_queue),
            blockage_reason=self.blockage_reason, safety_latched=self.safety_latched,
            active_inhibits=tuple(sorted(self.active_inhibits)),
            synthetic=self.synthetic,
        )

    def _revalidate_commands(self, now_s=None):
        """Recheck delayed delivery without consuming the controller outbox."""
        if now_s is None and self._clock is None and not self._monotonic_aligned:
            return
        now = self._commit_time(now_s)
        if self._controller_deadline_expired(now):
            return
        for command in self._commands:
            if (command.command_type == "GOTO" and command.goal_id == self.active_goal_id
                    and command.target_pose.scene == "river"
                    and not self._river_path_ok(command.path_xy, now)):
                self._stop(MotionState.BLOCKED_HOLD, "river_geofence", now, "RIVER_GEOFENCE")
                return

    def drain_commands(self, now_s=None) -> tuple[MotionCommand, ...]:
        """Release only current goals with valid controller and river authority."""
        self._revalidate_commands(now_s)
        commands, self._commands = tuple(self._commands), []
        return tuple(c for c in commands if c.command_type != "GOTO"
                     or (c.goal_id == self.active_goal_id and self._can_authorize_motion()))

    def _live_now(self):
        """Read a trusted clock if available, leaving replay time caller-driven."""
        if self._clock is not None:
            return _real(self._clock(), low=0)
        return time.monotonic() if self._monotonic_aligned else None

    def _local_times(self, received_at_s):
        """Normalize once, keeping the receipt distinct from the latest local tick."""
        previous = self._clock_s
        live = self._live_now()
        if received_at_s is None:
            receipt = previous if live is None else live
            # Starting without a clock establishes a caller-driven timeline
            # at zero. Later simulation ticks can coincide with host uptime.
            if live is None:
                self._explicit_clock_diverged = True
        else:
            receipt = _real(received_at_s, low=0)
            # A replay can start close to host uptime and diverge later.
            # Historical receipts must never reclassify the live clock.
            if self._clock is None and not self._explicit_clock_diverged and receipt >= previous:
                host = time.monotonic() if live is None else live
                tolerance = .25 if self._monotonic_aligned else .05
                if abs(receipt - host) <= tolerance:
                    self._monotonic_aligned = True
                    live = host
                else:
                    self._monotonic_aligned = False
                    self._explicit_clock_diverged = True
        now = self._time(receipt if live is None else max(receipt, live))
        return receipt, now, receipt < previous

    def _check_cancel_timeout(self):
        if (self.cancel_pending_goal_id is not None
                and self._clock_s - self._cancel_issued_s > self.cancel_timeout_s):
            self.active_inhibits["ESTOP_ESCALATION"] = "cancel_timeout"
            self._dispatch_when_stopped = False
            self.state = MotionState.FAULT
            self._blocking_source = "ESTOP_ESCALATION"

    def _time(self, now_s):
        """Advance from a trusted tick without reclassifying the clock source."""
        self._clock_s = max(now_s, self._clock_s)
        self._check_cancel_timeout()
        return self._clock_s

    def _commit_time(self, now_s):
        """Bound a transition by the live clock, even when the caller supplied a tick."""
        return self._local_times(now_s)[1]

    def _revoke_arrival(self):
        # Motion invalidates the current settlement, but terminal failure
        # evidence spans the entire goal.
        self._standstill_started_stamp_s = self._last_standstill_stamp_s = None
        self._stopped_s = self._settled_since = self._inspection_s = None

    def _reset_goal_arrival(self):
        self._first_standstill_stamp_s = self._first_stopped_s = self._first_settled_pose_s = None
        self._pending_pose_stamps.clear()
        self._deferred_failure = None
        self._revoke_arrival()

    def _cancel(self, now_s):
        now_s = self._time(now_s)
        if self.active_goal_id is not None:
            self._reset_goal_arrival()
            self._cancel_issued_s = now_s
            self._pre_cancel_stamp_s = self._observed_status_stamp_s
            self._cancel_reject_stamp_s = -math.inf
            self.cancel_pending_goal_id = self.active_goal_id
            self.active_inhibits["CANCEL_PENDING"] = "awaiting_verified_standstill"
            self.state = MotionState.CANCEL_PENDING
            self._commands.append(MotionCommand(
                goal_id=self.active_goal_id, command_type="CANCEL", target_pose=None,
                path_xy=(), max_speed_mps=0.0, issued_at_s=self._cancel_issued_s,
                synthetic=self.synthetic))
            self.active_goal_id = None

    def _can_authorize_motion(self):
        return (not self.active_inhibits and self.cancel_pending_goal_id is None
                and self.state not in (MotionState.FAULT, MotionState.BLOCKED_HOLD,
                                       MotionState.CANCEL_PENDING))

    def _river_pose_fresh(self, now_s):
        return (self._latest_pose is not None
                and 0 <= now_s - self._latest_pose.timestamp_s <= self.max_pose_age_s)

    def _river_path_ok(self, path, now_s):
        """Include the actual start and target, even when a planner omitted them."""
        pose, fence = self._latest_pose, self.river_fence
        if (fence is None or (not self.synthetic and not self.river_approved)
                or not self._river_pose_fresh(now_s)):
            return False
        # Every segment lies in the convex half-plane iff both ends do.
        start, end = (pose.x_m, pose.y_m), (self.target.x_m, self.target.y_m)
        if not path:
            path = (tuple(a / 2 + b / 2 for a, b in zip(start, end)),)
        points = (start, *path, end)
        return all(fence.allows(*xy) for xy in points)

    def _dispatch(self, now_s):
        now_s = self._time(now_s)
        if self._controller_deadline_expired(now_s) or not self._can_authorize_motion():
            # A normal replan or recheck may continue once its old goal stops.
            # Any independent safety stop disarms that automatic handover.
            self._dispatch_when_stopped = (self.state == MotionState.CANCEL_PENDING
                                           and self.active_inhibits.keys() == {"CANCEL_PENDING"})
            return None
        target = self.target
        if target is None or not self.route:
            self.state = MotionState.IDLE
            return None
        path = self._path
        if target.scene == "river":
            if not self._river_path_ok(path, now_s):
                self._stop(MotionState.BLOCKED_HOLD, "river_geofence", now_s, "RIVER_GEOFENCE")
                return None
            if not path:
                path = ((self._latest_pose.x_m, self._latest_pose.y_m), (target.x_m, target.y_m))
        self._sequence += 1
        self.active_goal_id = self._sequence
        self._issued_s = now_s
        self._active_status_watermark_s = None
        self._active_motion_stamp_s = -math.inf
        self._reset_goal_arrival()
        self._settle_after_s = None
        self._observed_status_stamp_s = -math.inf
        self._awaiting_standstill = False
        self._status_s = None
        self._pose_s = self._pose_epoch = None
        self.state = MotionState.MOVING
        command = MotionCommand(
            goal_id=self.active_goal_id, command_type="GOTO", target_pose=target,
            path_xy=path, max_speed_mps=self.max_speed_mps,
            issued_at_s=self._issued_s, synthetic=self.synthetic)
        self._commands.append(command)
        return command

    def start(self, now_s=None):
        now_s = self._commit_time(now_s)
        if self.state == MotionState.IDLE:
            return self._dispatch(now_s)
        return None

    def _next_target(self, now_s, *, recovering=False):
        self._path = ()
        self._unmapped_count = 0
        self.active_recheck = self.recheck_queue.popleft() if self.recheck_queue else None
        if self.active_recheck:
            key = self.active_recheck.request_id
            self._recheck_since_s[key] = max(self._recheck_since_s[key], now_s)
            if not recovering:
                self._recheck_activated.add(key)
        self._dispatch(now_s)

    def validate_recheck(self, request: RecheckRequest) -> Optional[str]:
        """Preflight a ledger operation without changing the mission or outbox."""
        key = request.request_id
        if key in self._requests:
            if request != self._requests[key]:
                raise ValueError("request_id reused with different payload")
            if key in self._results:
                return "completed"
            if key in self._invalidated:
                return "invalidated"
            return "active" if self.active_recheck == request else "queued"
        if request.synthetic != self.synthetic or (self.route and request.scene != self.route[0].scene):
            raise ValueError("invalid recheck source or observation pose")
        if "落水" in (request.expected_category, request.original_category):
            raise ValueError("water emergency requires remote escalation")
        if self.map_epoch is not None and request.map_epoch != self.map_epoch:
            raise ValueError("map_epoch mismatch")
        return None

    def request_recheck(self, request: RecheckRequest, now_s=None, *, recovering=False) -> str:
        now_s = self._commit_time(now_s)
        # As with other inhibits, a fault permits queueing but vetoes handover.
        self._controller_deadline_expired(now_s)
        existing = self.validate_recheck(request)
        if existing is not None:
            return existing
        self._requests[request.request_id] = request
        self._recheck_since_s[request.request_id] = now_s
        self.recheck_queue.append(request)
        if self.active_recheck or self.safety_latched or len(self.recheck_queue) > 1:
            return "queued"
        self._cancel(now_s)
        self._next_target(now_s, recovering=recovering)
        return "active"

    def get_recheck_result(self, request_id: str) -> Optional[RecheckResult]:
        return self._results.get(request_id)

    def discard_rechecks(self, invalidated, now_s=None):
        """Remove obsolete external dispatches without releasing any inhibit.

        A navigation controller with its own route must use invalidate_map().
        """
        if self.route:
            raise ValueError("onboard map changes require route replacement")
        self._invalidated.update(invalidated)
        self.recheck_queue = deque(r for r in self.recheck_queue if r.request_id not in invalidated)
        if self.active_recheck and self.active_recheck.request_id in invalidated:
            self.active_recheck = None
            if not self.safety_latched:
                self._next_target(self._commit_time(now_s))

    def can_finish_recheck(self, result: RecheckResult, *, now_s=None) -> bool:
        now = self._commit_time(now_s)
        if self._controller_deadline_expired(now) or result.time_s > now + self.max_clock_skew_s:
            return False
        if result.request_id in self._results:
            return result == self._results[result.request_id]
        r = self.active_recheck
        earliest = _earliest_result_time_s(result)
        return (r is not None and r.request_id in self._recheck_activated
                and self._can_authorize_motion()
                and earliest >= self._recheck_since_s[r.request_id]
                and (not self.route or (self.state == MotionState.INSPECTING
                                        and earliest >= self._inspection_s))
                and (r.request_id, r.event_id, r.attempt_no, r.synthetic) ==
                (result.request_id, result.event_id, result.attempt_no, result.synthetic))

    def finish_recheck(self, result: RecheckResult, now_s=None) -> bool:
        if not self.can_finish_recheck(result, now_s=now_s):
            return False
        if result.request_id in self._results:
            return True
        self._results[result.request_id] = result
        self._complete_goal()
        self._next_target(self._clock_s)
        return True

    def _complete_goal(self):
        """Keep the final verified controller stamp auditable after handover."""
        if self.active_goal_id is not None:
            stamp = self._last_standstill_stamp_s
            if stamp is None:
                stamp = self._issued_s
            self._retired_goals[self.active_goal_id] = _RetiredGoal(
                "completed", stamp, None, self._observed_status_stamp_s, self._observed_status_stamp_s)
            self.active_goal_id = None

    def complete_observation(self, now_s=None) -> bool:
        """Commit exactly one settled patrol stop, including a passage checkpoint."""
        now_s = self._commit_time(now_s)
        if (self._controller_deadline_expired(now_s) or self.state != MotionState.INSPECTING
                or self.active_recheck or self.safety_latched):
            return False
        self._complete_goal()
        self._cursor += 1
        self._next_target(now_s)
        return True

    def capture_context(self, timestamp_s, poses):
        """Freeze mission and localization fields on the serialized sensor loop.

        For a recheck, route_index is the suspended patrol cursor. The request
        and parent event identify the designated observation independently.
        """
        sample = timestamp_s  # Preserve source precision for CaptureBundle.
        timestamp_s = _real(timestamp_s, low=0)
        if (self.state != MotionState.INSPECTING or self.safety_latched
                or self.map_epoch is None or timestamp_s < self._inspection_s
                or abs(timestamp_s - self._pose_s) > self.max_pose_age_s):
            raise ValueError("no settled observation for this frame")
        query = poses.query(timestamp_s, localization_epoch=self._pose_epoch)
        if not query.ok:
            raise ValueError(query.error)
        pose, goal, req = query.pose, self.target, self.active_recheck
        if (query.sample.synthetic != self.synthetic
                or math.hypot(goal.x_m - pose.x_m, goal.y_m - pose.y_m) > goal.settle_xy_m
                or abs(math.remainder(goal.yaw_rad - pose.yaw_rad, math.tau)) > goal.settle_yaw_rad):
            raise ValueError("capture pose outside settled observation")
        return dict(timestamp_s=sample, scene=goal.scene, waypoint_id=goal.waypoint_id,
                    route_index=self._cursor, base_pose=pose, map_epoch=self.map_epoch,
                    localization_epoch=self._pose_epoch, mission_mode=self.mode,
                    parent_event_id=req.event_id if req else None,
                    recheck_request_id=req.request_id if req else None, synthetic=self.synthetic)

    def _controller_deadline_expired(self, now):
        # _time() has already escalated an overdue cancellation.
        if "ESTOP_ESCALATION" in self.active_inhibits:
            return True
        if self.state not in (MotionState.MOVING, MotionState.SETTLING, MotionState.INSPECTING):
            return False
        if self._status_s is None and now - self._issued_s > self.ack_timeout_s:
            reason = "ack_timeout"
        elif self._status_s is not None and now - self._status_s > self.status_timeout_s:
            reason = "status_timeout"
        # The goal stays active through inspection until its result is accepted.
        elif now - self._issued_s > self.goal_timeout_s:
            reason = "goal_timeout"
        else:
            return False
        self._stop(MotionState.FAULT, reason, now, "CONTROLLER_FAULT")
        return True

    def _revoke_cancel_standstill(self, goal_id, latest, now, record):
        # A handover is irreversible even if the replacement has itself stopped.
        if (self.active_goal_id is not None or self.cancel_pending_goal_id is not None
                or goal_id < self._sequence):
            self._stop(MotionState.FAULT, "cancelled_goal_still_moving", now, "ESTOP_ESCALATION")
            return
        self.cancel_pending_goal_id = goal_id
        self._cancel_issued_s = record.cancel_issued_s
        self._pre_cancel_stamp_s = record.pre_stamp_s
        self._cancel_reject_stamp_s = max(record.reject_stamp_s, latest)
        self.active_inhibits["CANCEL_PENDING"] = "awaiting_verified_standstill"
        if self.state == MotionState.YIELDING:
            self.state = MotionState.CANCEL_PENDING
        self._check_cancel_timeout()

    def _in_standstill_window(self, stamp, *, terminal=False):
        # Intervening motion can restart pose settlement, but cannot erase
        # terminal controller evidence since the original standstill.
        # The first pose and controller stop may lead one another within clock skew.
        if terminal:
            pose, stop = self._first_settled_pose_s, self._first_standstill_stamp_s
        else:
            pose, stop = self._settled_since, self._standstill_started_stamp_s
        return ((pose is not None and stamp >= pose) or (stop is not None and stamp >= stop))

    def _check_deferred_failure(self, now):
        """Recheck terminal evidence when a stop or pose extends the arrival window."""
        prior = self._deferred_failure
        if prior is None or not self._in_standstill_window(_status_bounds(prior)[1], terminal=True):
            return False
        self._stop(MotionState.BLOCKED_HOLD, prior.reason or prior.state, now, "CONTROLLER_FAULT")
        return True

    def _record_goal_pose(self, stamp, now):
        """Use valid target poses for terminal failures independently of live settlement."""
        if self._first_stopped_s is None or stamp < self._first_stopped_s:
            # A queued stop may have an earlier receipt than any processed so far.
            self._pending_pose_stamps.add(stamp)
        elif self._first_settled_pose_s is None or stamp < self._first_settled_pose_s:
            self._first_settled_pose_s = stamp
            return self._check_deferred_failure(now)
        return False

    def _record_goal_standstill(self, stamp, receipt, now):
        """Extend the terminal failure window even for a historical stop."""
        if self._first_standstill_stamp_s is None or stamp < self._first_standstill_stamp_s:
            self._first_standstill_stamp_s = stamp
        if self._first_stopped_s is None or receipt < self._first_stopped_s:
            self._first_stopped_s = receipt
            eligible = {s for s in self._pending_pose_stamps if s >= receipt}
            self._pending_pose_stamps.difference_update(eligible)
            if self._first_settled_pose_s is not None:
                eligible.add(self._first_settled_pose_s)
            self._first_settled_pose_s = min(eligible, default=None)
        return self._check_deferred_failure(now)

    def _restart_settlement(self, after_s):
        self.state = MotionState.SETTLING
        self._settled_since = self._inspection_s = None
        self._settle_after_s = max(self._settle_after_s or -math.inf, after_s)

    def _record_intervening_motion(self, latest, watermark):
        self._active_motion_stamp_s = max(self._active_motion_stamp_s, latest)
        if self._last_standstill_stamp_s is not None and latest >= self._last_standstill_stamp_s:
            # A lower nominal stamp can still overlap the last stop. A fresh
            # verification is required before even starting another dwell.
            self.state = MotionState.MOVING
            self._revoke_arrival()
            self._awaiting_standstill = False
        elif (self.state in (MotionState.SETTLING, MotionState.INSPECTING)
              and self._in_standstill_window(latest)):
            # The newer standstill still holds, but poses before that report
            # can no longer prove an uninterrupted interval at the target.
            self._standstill_started_stamp_s = self._last_standstill_stamp_s
            self._restart_settlement(watermark)

    def on_status(self, status: MotionStatus, *, received_at_s=None) -> bool:
        """Use local receipt time for deadlines, falling back to the mission clock.

        Controller timestamps order callbacks but never advance the local clock.
        """
        was_aligned = self._monotonic_aligned
        receipt, now, historical = self._local_times(received_at_s)
        earliest, latest = _status_bounds(status)
        # Record what arrived before a possible timeout issues CANCEL. Even
        # a queued or premature stop could later be replayed within clock
        # skew. This history cannot advance the trusted watermark or heartbeat.
        if status.goal_id == self.active_goal_id and status.synthetic == self.synthetic:
            self._observed_status_stamp_s = max(self._observed_status_stamp_s, latest)
        trusted = (status.synthetic == self.synthetic
                   and status.timestamp_s <= receipt + self.max_clock_skew_s)
        motion = status.state == "MOVING" or not status.standstill_verified
        record = self._retired_goals.get(status.goal_id)
        if (trusted and motion and status.goal_id != self.cancel_pending_goal_id
                and record is not None and latest >= record.standstill_s):
            if record.kind == "completed":
                self._stop(MotionState.FAULT, "completed_goal_still_moving", now, "ESTOP_ESCALATION")
            else:
                self._revoke_cancel_standstill(status.goal_id, latest, now, record)
            return False
        if self._controller_deadline_expired(now) or not trusted:
            return False
        delayed = (historical or now - status.timestamp_s > self.status_timeout_s
                   or now - receipt > self.status_timeout_s)
        # A backlogged callback that lost synchronization with the previously
        # aligned host clock cannot establish a heartbeat or authorize motion.
        if was_aligned and not self._monotonic_aligned and receipt < now:
            delayed = True
        if status.goal_id == self.cancel_pending_goal_id:
            # A fresh stop may share the issue tick, but never a tick with
            # pre-cancel feedback, motion or a previously rejected report.
            if (delayed or status.state not in ("STOPPED", "CANCELLED", "ABORTED")
                    or not status.standstill_verified):
                self._cancel_reject_stamp_s = max(self._cancel_reject_stamp_s, latest)
                return False
            if (earliest < self._cancel_issued_s or earliest <= self._pre_cancel_stamp_s
                    or earliest <= self._cancel_reject_stamp_s):
                return False
            # If river authority expired while this handover waited for the
            # mission lock, keep the cancel pending until a fresh callback.
            if (self._dispatch_when_stopped and receipt < now and self.target is not None
                    and self.target.scene == "river" and self._river_pose_fresh(receipt)
                    and not self._river_pose_fresh(now)):
                self._cancel_reject_stamp_s = max(self._cancel_reject_stamp_s, latest)
                return False
            # Keep the accepted stop auditable through automatic handover.
            self._retired_goals[status.goal_id] = _RetiredGoal(
                "cancelled", earliest, self._cancel_issued_s,
                self._pre_cancel_stamp_s, max(self._cancel_reject_stamp_s, latest))
            self.cancel_pending_goal_id = self._cancel_issued_s = None
            self.active_inhibits.pop("CANCEL_PENDING", None)
            if self.state == MotionState.CANCEL_PENDING:
                self.state = MotionState.YIELDING
            if self._dispatch_when_stopped:
                self._dispatch_when_stopped = False
                self._dispatch(now)
            return True
        watermark = self._active_status_watermark_s
        if status.goal_id != self.active_goal_id or latest < self._issued_s:
            return False
        failure = status.state in ("ABORTED", "CANCELLED")
        standstill = status.state in ("SUCCEEDED", "STOPPED") and status.standstill_verified
        # A historical stop can establish when a terminal failure became
        # relevant, even though it cannot grant settlement or a heartbeat.
        if standstill and self._record_goal_standstill(earliest, receipt, now):
            return False
        # A stamp rounded down across issuance is evidence against settlement,
        # but cannot grant a heartbeat or authorize a stop.
        out_of_order = (status.timestamp_s < self._issued_s
                        or (watermark is not None and status.timestamp_s < watermark))
        if out_of_order:
            if motion and not failure:
                self._record_intervening_motion(latest, watermark)
            if not failure:
                return False
            if not self._in_standstill_window(latest, terminal=True):
                # A still earlier verified stop may arrive last. Only the
                # latest terminal report is needed to test that interval.
                if (self._deferred_failure is None
                        or latest > _status_bounds(self._deferred_failure)[1]):
                    self._deferred_failure = status
                return False
            # Revoke arrival just like an ordered failure, without granting a
            # heartbeat or rolling back the controller watermark.
            delayed = True
        # Controller time may be coarser than callback order. Even a previously
        # unseen standstill must be strictly newer than conflicting evidence.
        if motion or failure or delayed:
            self._active_motion_stamp_s = max(self._active_motion_stamp_s, latest)
        if standstill and earliest <= self._active_motion_stamp_s:
            return False
        if delayed and not (motion or failure):
            return False
        if not out_of_order:
            self._active_status_watermark_s = status.timestamp_s
        # Distinct transitions may share a tick. Retransmissions cannot
        # keep the heartbeat alive.
        if not delayed and watermark != status.timestamp_s:
            self._status_s = receipt
        if motion or failure:
            self.state = MotionState.MOVING
            self._revoke_arrival()
            # A live SUCCEEDED may precede a separate verified STOPPED.
            self._awaiting_standstill = not delayed and status.state == "SUCCEEDED"
        if failure:
            self._stop(MotionState.BLOCKED_HOLD, status.reason or status.state, now,
                       "CONTROLLER_FAULT")
            return not delayed
        if delayed:
            return False
        if standstill:
            self._last_standstill_stamp_s = earliest
            if (self.state == MotionState.MOVING
                    and (status.state == "SUCCEEDED" or self._awaiting_standstill)):
                self.state = MotionState.SETTLING
            self._awaiting_standstill = False
            if self._stopped_s is None:
                self._stopped_s = receipt
                self._standstill_started_stamp_s = earliest
        return True

    def observe_pose(self, pose: PoseSample, *, received_at_s=None) -> bool:
        """Require consecutive, in-tolerance poses after verified standstill."""
        receipt, now, _ = self._local_times(received_at_s)
        # A timeout vetoes settlement, while independent safety evidence below
        # must still be registered before the safety_latched check.
        self._controller_deadline_expired(now)
        t = pose.timestamp_s
        if pose.synthetic != self.synthetic:
            return False
        if t > receipt + self.max_clock_skew_s:
            self._stop(MotionState.FAULT, "pose_future_timestamp", now, "LOCALIZATION_STALE")
            return False
        target = self.target
        out_of_order = ((self._latest_pose is not None and t < self._latest_pose.timestamp_s)
                        or (self._pose_s is not None and t < self._pose_s))
        settling = (self.state in (MotionState.SETTLING, MotionState.INSPECTING)
                    and self._stopped_s is not None and t >= self._stopped_s
                    and (self._settle_after_s is None or t >= self._settle_after_s))
        # A valid older pose may affect terminal failure evidence even before
        # the current settlement interval. Other stale history stays inert.
        historical = out_of_order and not (
            settling and target is not None and not self.safety_latched
            and self._settled_since is not None and t >= self._settled_since)
        # Safety evidence spans goal changes. Only settlement uses the issue
        # time and goal-specific pose watermark.
        fault = None
        if not pose.quality_ok or pose.frame_id != "map":
            fault = "localization_degraded", "LOCALIZATION_STALE"
        elif (self._latest_pose is not None
              and pose.localization_epoch != self._latest_pose.localization_epoch):
            fault = "localization_epoch_changed", "LOCALIZATION_STALE"
        elif (target and target.scene == "river" and self.river_fence
              and not self.river_fence.allows(pose.x_m, pose.y_m)):
            fault = "river_geofence", "RIVER_GEOFENCE"
        if fault:
            if not historical:
                reason, source = fault
                self._stop(MotionState.FAULT, reason, now, source)
            return False
        if not out_of_order:
            self._latest_pose = pose
        if self.safety_latched or not target or t < self._issued_s:
            return False
        yaw_error = math.remainder(pose.yaw_rad - target.yaw_rad, math.tau)
        outside = (math.hypot(pose.x_m - target.x_m, pose.y_m - target.y_m) > target.settle_xy_m
                   or abs(yaw_error) > target.settle_yaw_rad)
        if self.active_goal_id is not None and not outside and self._record_goal_pose(t, now):
            return False
        if historical:
            return False
        tied = t == self._pose_s
        gap = self._pose_s is not None and t - self._pose_s > self.max_pose_age_s
        if not out_of_order:
            self._pose_s, self._pose_epoch = t, pose.localization_epoch
        if not settling:
            return False
        if out_of_order:
            if outside:
                self._restart_settlement(self._pose_s if self._pose_s is not None else t)
            return False
        if not outside and t <= self._active_motion_stamp_s:
            # Motion may have arrived before the pose that would start dwell.
            self._restart_settlement(max(self._active_status_watermark_s or t,
                                         self._active_motion_stamp_s))
            return False
        # A conflicting sample at the same tick can revoke settlement, but
        # an in-tolerance duplicate cannot establish or restore it.
        if tied and not outside:
            return False
        self.state = MotionState.SETTLING
        if gap or outside:
            self._settled_since = None
            self._inspection_s = None
        if outside:
            return False
        if self._settled_since is None:
            self._settled_since = t
        if t - self._settled_since >= target.settle_time_s:
            if self._inspection_s is None:
                self._inspection_s = t
            self.state = MotionState.INSPECTING
            return True
        return False

    def _stop(self, state, reason, now_s, source):
        _names(source)
        self._cancel(now_s)
        self._dispatch_when_stopped = False
        self.active_inhibits[source] = reason if isinstance(reason, str) and reason.strip() else source
        # A second independent stop cannot demote a fault or a planner hold.
        if self.state == MotionState.FAULT:
            return
        if state == MotionState.YIELDING:
            if self.state == MotionState.BLOCKED_HOLD:
                return
            if self.cancel_pending_goal_id is not None:
                state = MotionState.CANCEL_PENDING
        self.state, self._blocking_source = state, source

    def inhibit(self, reason: str, now_s=None, *, source="EXTERNAL"):
        """Latch a source until that source explicitly reports clearance."""
        now = self._commit_time(now_s)
        self._controller_deadline_expired(now)
        self._stop(MotionState.YIELDING, reason, now, source)

    def clear_inhibit(self, source: str) -> bool:
        """Acknowledge one cleared source. Only a controller can verify a stop.

        FAULT requires separate recovery. Replacing the map needs a new mission.
        Clearing a source never issues motion by itself.
        """
        if (source in ("CANCEL_PENDING", "ESTOP_ESCALATION", "MAP_INVALIDATED")
                or (self.state == MotionState.FAULT
                    and source in (self._blocking_source, "CONTROLLER_FAULT"))
                or source not in self.active_inhibits):
            return False
        del self.active_inhibits[source]
        if source == "MAP_BLOCKED":
            self._unmapped_count = 0
            self._path = ()
        if self.state == MotionState.BLOCKED_HOLD and self._blocking_source == source:
            self.state = (MotionState.CANCEL_PENDING if self.cancel_pending_goal_id is not None
                          else MotionState.YIELDING)
        if self._blocking_source == source:
            self._blocking_source = next((k for k in self.active_inhibits if k != "CANCEL_PENDING"), None)
        return True

    def resume(self, now_s=None):
        """Finish the interrupted stop first, only after all sources cleared."""
        now_s = self._commit_time(now_s)
        if self.state != MotionState.YIELDING or not self._can_authorize_motion():
            return None
        self._blocking_source = None
        if self.target is None and self.recheck_queue:
            self._next_target(now_s)
            return None
        return self._dispatch(now_s)

    def replan(self, path_xy=(), *, mapped: bool = False, failure=None, now_s=None):
        """Apply a planner result. While inhibited, only stage the validated path.

        Count consecutive unmapped blocks per target even if path sampling
        jitters slightly. A mapped detour or a new target resets the count.
        """
        caller_now_s = now_s
        now_s = self._commit_time(caller_now_s)
        expired = self._controller_deadline_expired(now_s)
        if failure:
            self._stop(MotionState.BLOCKED_HOLD, failure, now_s, "MAP_BLOCKED")
            return None
        if expired or self.state not in (MotionState.MOVING, MotionState.YIELDING,
                                          MotionState.CANCEL_PENDING) or not self.target:
            return None
        path = tuple(map(_pair, path_xy))
        # A lazy path may run the entire planner. A stop sampled during that
        # interval predates CANCEL and cannot authorize the replacement goal.
        commit_now = self._commit_time(caller_now_s)
        if self._controller_deadline_expired(commit_now):
            return None
        self._cancel(commit_now)
        self._unmapped_count = 0 if mapped else self._unmapped_count + 1
        if self._unmapped_count >= self.max_replan_retries:
            self._stop(MotionState.BLOCKED_HOLD, "unmapped_3d_obstacle", commit_now, "MAP_BLOCKED")
        elif self.target.scene == "river" and not self._river_path_ok(path, commit_now):
            self._stop(MotionState.BLOCKED_HOLD, "river_geofence", commit_now, "RIVER_GEOFENCE")
        else:
            self._path = path
            return self._dispatch(commit_now)
        return None

    def release_hold(self, now_s=None, *, source="MAP_BLOCKED"):
        """Release only the specified hold. Other sources retain their veto."""
        now_s = self._commit_time(now_s)
        if self.clear_inhibit(source):
            return self.resume(now_s)
        return None

    def invalidate_map(self, map_epoch, now_s=None):
        """A replacement map needs a newly registered route before dispatch."""
        now_s = self._commit_time(now_s)
        self._controller_deadline_expired(now_s)
        map_epoch = _epoch(map_epoch)
        if self.map_epoch == map_epoch:
            return
        self._stop(MotionState.FAULT, "map_epoch_changed", now_s, "MAP_INVALIDATED")
        self.map_epoch = map_epoch
        if self.active_recheck:
            self._invalidated.add(self.active_recheck.request_id)
        self._invalidated.update(r.request_id for r in self.recheck_queue)
        self.active_recheck = None
        self.recheck_queue.clear()

    def watchdog(self, now_s, *, camera_s=None, localization_s=None, network_s=None) -> bool:
        """Tick independently of sensor callbacks, including during stream loss."""
        now_s = self._commit_time(now_s)
        first_fault = self.state != MotionState.FAULT
        self._controller_deadline_expired(now_s)
        for source, stamp, limit in (("camera", camera_s, self.max_camera_age_s),
                                     ("localization", localization_s, self.max_pose_age_s),
                                     ("network", network_s, self.max_network_age_s)):
            try:
                fresh = 0 <= now_s - _real(stamp, low=0) <= limit
            except ValueError:
                fresh = False
            if not fresh:
                inhibit = source.upper() + "_STALE"
                self._stop(MotionState.FAULT, "stale_" + source, now_s, inhibit)
                # Preserve the watchdog's first stale feed in telemetry even
                # when this tick also latched a controller timeout.
                if first_fault:
                    self._blocking_source = inhibit
                    first_fault = False
        return self.state != MotionState.FAULT

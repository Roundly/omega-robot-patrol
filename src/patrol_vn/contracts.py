"""Immutable wire contracts. Distances in m, timestamps in s, headings in rad.

Use explicit synthetic=False for measurements. The conservative default labels
locally constructed fixtures synthetic. On the wire the flag is mandatory.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from enum import Enum
from numbers import Integral, Real
from typing import Optional, Tuple, Union

XY = Tuple[float, float]
Epoch = Union[int, str]
Occurrence = Tuple[str, int, str]
MALL_CATEGORIES = ("杂物堆放", "通道占用", "地面脏污或积水", "设施外观异常")
RIVER_CATEGORIES = ("包裹占道", "滞留人员", "落水", "走失儿童")
RIVER_STEPS = ("发现", "通知", "处置", "确认", "推送", "下一任务")
OUTCOMES = ("still_abnormal", "cleared", "unobservable")
_BOUNDARY_TOL = 1e-6  # Quantization of float32 telemetry at physical limits.


class MissionMode(str, Enum):
    PATROL = "PATROL"
    RECHECK = "RECHECK"


class MotionState(str, Enum):
    IDLE = "IDLE"
    MOVING = "MOVING"
    SETTLING = "SETTLING"
    INSPECTING = "INSPECTING"
    YIELDING = "YIELDING"
    REPLANNING = "REPLANNING"
    BLOCKED_HOLD = "BLOCKED_HOLD"
    CANCEL_PENDING = "CANCEL_PENDING"
    FAULT = "FAULT"


def _real(value, low=-math.inf):
    """Validate wire numbers once, including array scalar types, before storage."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("expected a real number")
    value = float(value)
    if not math.isfinite(value) or value < low:
        raise ValueError("expected finite metric value in range")
    return value


def _float32_half_ulp(ts: float) -> float:
    """Half a binary32 tick at ts, or zero off the binary32 grid."""
    if ts == 0.:
        # No valid timestamp can round up to zero from below.
        return 0.
    try:
        rounded, = struct.unpack("!f", struct.pack("!f", ts))
    except OverflowError:
        return 0.
    if rounded != ts:
        return 0.
    # Binary32 has 24 significant bits. Subnormals share a fixed spacing.
    if abs(ts) < 2.0**-126:
        return 2.0**-150
    return math.ldexp(1., math.frexp(ts)[1] - 25)


def _normalize_timestamp(record, field, prefix="_time"):
    """Retain sensor precision locally without adding fields to the wire format."""
    value = getattr(record, field)
    dtype = getattr(value, "dtype", None)
    binary32 = dtype is not None and dtype.itemsize <= 4 and not isinstance(value, Integral)
    stamp = _real(value, low=0)
    object.__setattr__(record, field, stamp)
    object.__setattr__(record, prefix + "_half_ulp_s", _float32_half_ulp(stamp) if binary32 else 0.)
    object.__setattr__(record, prefix + "_exact_f64", dtype is not None and dtype.itemsize >= 8)


def _earliest_result_time_s(result: RecheckResult) -> float:
    """A plain number (including JSON) may be a rounded binary32 capture."""
    if result._time_exact_f64:
        return result.time_s
    return result.time_s - (result._time_half_ulp_s or _float32_half_ulp(result.time_s))


def _numbers(*values, low=-math.inf):
    return tuple(_real(value, low) for value in values)


def _metrics(record, *fields, low=-math.inf):
    for name in fields:
        object.__setattr__(record, name, _real(getattr(record, name), low))


def _names(*values):
    if any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError("missing or invalid identifier")


def _epoch(value):
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    _names(value)
    return value


def _bool(*values):
    if any(type(v) is not bool for v in values):
        raise ValueError("expected boolean")


def _index(value, low=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < low:
        raise ValueError("invalid index")
    return int(value)


def _coordinates(x_m, y_m, yaw_rad):
    x_m, y_m, yaw_rad = _numbers(x_m, y_m, yaw_rad)
    if abs(yaw_rad) > math.pi + _BOUNDARY_TOL:
        raise ValueError("yaw_rad outside [-pi, pi]")
    return x_m, y_m, max(-math.pi, min(math.pi, yaw_rad))


def _snap_elevator(height_m):
    """Normalize joint stops without hiding out-of-range capture metadata."""
    for stop in (.60, .80):
        if stop - _BOUNDARY_TOL <= height_m <= stop + _BOUNDARY_TOL:
            return stop
    return height_m


def _pose(record):
    xyz = _coordinates(record.x_m, record.y_m, record.yaw_rad)
    for key, value in zip(("x_m", "y_m", "yaw_rad"), xyz):
        object.__setattr__(record, key, value)


def _pair(xy):
    x, y = xy
    return _numbers(x, y)


def _same_source(parent, *records):
    _bool(parent.synthetic)
    for record in records:
        if record is not None and record.synthetic is not parent.synthetic:
            raise ValueError("synthetic/real mismatch")


def _scene(scene):
    if scene not in ("mall", "river"):
        raise ValueError("invalid scene")


@dataclass(frozen=True)
class Pose2D:
    x_m: float
    y_m: float
    yaw_rad: float

    def __post_init__(self):
        _pose(self)


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def __post_init__(self):
        _metrics(self, "fx", "fy", "cx", "cy")
        object.__setattr__(self, "width", _index(self.width, 1))
        object.__setattr__(self, "height", _index(self.height, 1))
        if min(self.fx, self.fy) <= 0:
            raise ValueError("invalid focal length")


@dataclass(frozen=True)
class PoseSample:
    timestamp_s: float
    x_m: float
    y_m: float
    yaw_rad: float
    localization_epoch: Epoch
    frame_id: str = "map"
    odom_pose: Optional[Pose2D] = None
    quality_ok: bool = True
    synthetic: bool = True
    map_correction: Optional[Pose2D] = None
    unwrapped_yaw_rad: Optional[float] = None

    def __post_init__(self):
        _pose(self)
        _metrics(self, "timestamp_s", low=0)
        if self.unwrapped_yaw_rad is not None:
            _metrics(self, "unwrapped_yaw_rad")
        _bool(self.synthetic, self.quality_ok)
        object.__setattr__(self, "localization_epoch", _epoch(self.localization_epoch))
        if self.frame_id != "map":
            raise ValueError("expected map frame")
        if self.map_correction is not None and self.odom_pose is None:
            raise ValueError("map_correction requires odom_pose")
        for pose in (self.odom_pose, self.map_correction):
            if pose is not None and not isinstance(pose, Pose2D):
                raise ValueError("invalid pose")

    @property
    def pose(self):
        return Pose2D(self.x_m, self.y_m, self.yaw_rad)


@dataclass(frozen=True)
class MapSnapshot:
    map_epoch: Epoch
    timestamp_s: float
    resolution_m: float
    width: int
    height: int
    origin: Tuple[float, float, float]
    scene: str
    map_id: Optional[str] = None
    revision: int = 0
    coverage_mode: str = "full"
    data_encoding: str = "pgm"
    static_frozen: bool = True
    synthetic: bool = True

    def __post_init__(self):
        object.__setattr__(self, "map_epoch", _epoch(self.map_epoch))
        _metrics(self, "timestamp_s", "resolution_m", low=0)
        if self.resolution_m == 0:
            raise ValueError("zero resolution")
        object.__setattr__(self, "width", _index(self.width, 1))
        object.__setattr__(self, "height", _index(self.height, 1))
        object.__setattr__(self, "origin", _coordinates(*self.origin))
        _scene(self.scene)
        if self.map_id is not None:
            _names(self.map_id)
        object.__setattr__(self, "revision", _index(self.revision))
        if self.coverage_mode not in ("full", "partial"):
            raise ValueError("invalid map coverage mode")
        _names(self.data_encoding)
        _bool(self.synthetic, self.static_frozen)


@dataclass(frozen=True)
class ObservationPose:
    waypoint_id: str
    scene: str
    x_m: float
    y_m: float
    yaw_rad: float
    settle_xy_m: float = 0.15
    settle_yaw_rad: float = 0.15
    settle_time_s: float = 0.5
    is_obstacle_checkpoint: bool = False
    synthetic: bool = True

    def __post_init__(self):
        _scene(self.scene)
        _names(self.waypoint_id)
        _pose(self)
        _metrics(self, "settle_xy_m", "settle_yaw_rad", "settle_time_s", low=0)
        if self.settle_yaw_rad > math.pi + _BOUNDARY_TOL:
            raise ValueError("invalid yaw tolerance")
        object.__setattr__(self, "settle_yaw_rad", min(math.pi, self.settle_yaw_rad))
        _bool(self.synthetic, self.is_obstacle_checkpoint)


@dataclass(frozen=True)
class CaptureBundle:
    capture_id: str
    timestamp_s: float
    scene: str
    waypoint_id: str
    route_index: int
    image_ref: str
    depth_ref: Optional[str]
    base_pose: Pose2D
    map_epoch: Epoch
    localization_epoch: Epoch
    calibration_version: str
    calibrated: bool
    elevator_h_m: float
    mission_mode: MissionMode = MissionMode.PATROL
    parent_event_id: Optional[str] = None
    recheck_request_id: Optional[str] = None
    synthetic: bool = True
    intrinsics: Optional[Intrinsics] = None

    @classmethod
    def from_simulation(cls, metadata, *, route_index, map_epoch, localization_epoch,
                        calibration_version, calibrated=False):
        """Bind §2.2 metadata to the simulated run, keeping GT out of inference."""
        if metadata["synthetic"] is not True or metadata["camera_name"] != "chest_d435":
            raise ValueError("expected a synthetic chest frame")
        return cls(capture_id=metadata["capture_id"], timestamp_s=metadata["timestamp_s"],
                   scene=metadata["scene"], waypoint_id=metadata["waypoint_id"],
                   route_index=route_index, image_ref=metadata["rgb_path"],
                   depth_ref=metadata.get("depth_path"), base_pose=Pose2D(**metadata["base_pose"]),
                   map_epoch=map_epoch, localization_epoch=localization_epoch,
                   calibration_version=calibration_version, calibrated=calibrated,
                   elevator_h_m=metadata["elevator_h_m"], synthetic=True,
                   intrinsics=Intrinsics(**metadata["intrinsics"]))

    def __post_init__(self):
        _names(self.capture_id, self.waypoint_id, self.image_ref, self.calibration_version)
        _scene(self.scene)
        object.__setattr__(self, "route_index", _index(self.route_index))
        object.__setattr__(self, "map_epoch", _epoch(self.map_epoch))
        object.__setattr__(self, "localization_epoch", _epoch(self.localization_epoch))
        _bool(self.synthetic, self.calibrated)
        _normalize_timestamp(self, "timestamp_s")
        _metrics(self, "elevator_h_m", low=0)
        object.__setattr__(self, "elevator_h_m", _snap_elevator(self.elevator_h_m))
        if self.depth_ref is not None:
            _names(self.depth_ref)
        if not isinstance(self.base_pose, Pose2D) or (
                self.intrinsics is not None and not isinstance(self.intrinsics, Intrinsics)):
            raise ValueError("invalid capture geometry")
        object.__setattr__(self, "mission_mode", MissionMode(self.mission_mode))
        if self.mission_mode == MissionMode.RECHECK:
            _names(self.parent_event_id, self.recheck_request_id)
        elif self.parent_event_id is not None or self.recheck_request_id is not None:
            raise ValueError("patrol capture cannot name a recheck")


@dataclass(frozen=True)
class ReviewRecord:
    decision: str
    original_category: str
    category: Optional[str]
    time_s: float
    synthetic: bool = True

    def __post_init__(self):
        _names(self.original_category)
        _bool(self.synthetic)
        _metrics(self, "time_s", low=0)
        if self.decision not in ("确认", "改判", "误报"):
            raise ValueError("invalid decision")
        if self.decision == "误报":
            if self.category is not None:
                raise ValueError("false positive has no final category")
        else:
            _names(self.category)
            if (self.decision == "确认") != (self.category == self.original_category):
                raise ValueError("category contradicts review")


@dataclass(frozen=True)
class RecheckRequest:
    request_id: str
    event_id: str
    scene: str
    attempt_no: int
    recheck_pose: ObservationPose
    target_xy_m: Optional[XY]
    expected_category: str
    synthetic: bool = True
    map_epoch: Optional[Epoch] = None
    original_category: Optional[str] = None

    def __post_init__(self):
        _names(self.request_id, self.event_id, self.expected_category)
        if self.original_category is not None:
            _names(self.original_category)
        _scene(self.scene)
        object.__setattr__(self, "attempt_no", _index(self.attempt_no, 1))
        if self.map_epoch is not None:
            object.__setattr__(self, "map_epoch", _epoch(self.map_epoch))
        if not isinstance(self.recheck_pose, ObservationPose) or self.recheck_pose.scene != self.scene:
            raise ValueError("recheck scene mismatch")
        _same_source(self, self.recheck_pose)
        if self.target_xy_m is not None:
            object.__setattr__(self, "target_xy_m", _pair(self.target_xy_m))


@dataclass(frozen=True)
class RecheckResult:
    request_id: str
    event_id: str
    attempt_no: int
    capture_id: str
    image_ref: str
    outcome: str
    reason: str
    time_s: float
    synthetic: bool = True

    @classmethod
    def from_capture(cls, request: RecheckRequest, capture: CaptureBundle, outcome: str, reason: str):
        result = cls(request.request_id, request.event_id, request.attempt_no, capture.capture_id,
                     capture.image_ref, outcome, reason, capture.timestamp_s, synthetic=capture.synthetic)
        # CaptureBundle already converted the sensor scalar to a Python float.
        object.__setattr__(result, "_time_exact_f64", capture._time_exact_f64)
        object.__setattr__(result, "_time_half_ulp_s", capture._time_half_ulp_s)
        return result

    def __post_init__(self):
        _names(self.request_id, self.event_id, self.capture_id, self.image_ref)
        object.__setattr__(self, "attempt_no", _index(self.attempt_no, 1))
        _normalize_timestamp(self, "time_s")
        _bool(self.synthetic)
        if self.outcome not in OUTCOMES or not isinstance(self.reason, str):
            raise ValueError("invalid recheck result")


@dataclass(frozen=True)
class WorkOrder:
    id: str
    event_id: str
    scene: str
    category: str
    assigned_to: str
    assigned_s: float
    status: str = "待整改"
    attempts: Tuple[RecheckResult, ...] = ()
    synthetic: bool = True

    def __post_init__(self):
        _names(self.id, self.event_id, self.category, self.assigned_to)
        _metrics(self, "assigned_s", low=0)
        _scene(self.scene)
        object.__setattr__(self, "attempts", tuple(self.attempts))
        if self.status not in ("待整改", "复查中", "退回整改", "待复查", "销项"):
            raise ValueError("unknown work order status")
        if any(not isinstance(r, RecheckResult) for r in self.attempts):
            raise ValueError("invalid work order result")
        _same_source(self, *self.attempts)
        previous_s = self.assigned_s
        for i, result in enumerate(self.attempts, 1):
            if (result.attempt_no != i or result.event_id != self.event_id
                    or result.time_s < previous_s
                    or (result.outcome == "cleared" and i < len(self.attempts))):
                raise ValueError("invalid work order history")
            previous_s = result.time_s
        if (self.status == "销项") != bool(self.attempts and self.attempts[-1].outcome == "cleared"):
            raise ValueError("closure requires a cleared observation")


@dataclass(frozen=True)
class RiverStep:
    action: str
    time_s: float
    synthetic: bool = True

    def __post_init__(self):
        _metrics(self, "time_s", low=0)
        _bool(self.synthetic)
        if self.action not in RIVER_STEPS:
            raise ValueError("invalid river action")


@dataclass(frozen=True)
class PatrolEvent:
    event_id: str
    original_capture: CaptureBundle
    category: str
    sub_category: Optional[str] = None
    target_xy_m: Optional[XY] = None
    loc_status: str = "pending_review"
    loc_method: str = "none"
    uncertainty_m: Optional[float] = None
    recheck_pose: Optional[ObservationPose] = None
    review: Optional[ReviewRecord] = None
    work_order: Optional[WorkOrder] = None
    steps: Tuple[RiverStep, ...] = ()
    review_reason: Optional[str] = None
    confidence: float = 1.
    urgent: bool = False
    bearing_rad: Optional[float] = None
    river_segment: Optional[str] = None
    evidence_refs: Tuple[str, ...] = ()
    synthetic: bool = True
    offset_xy_m: Optional[XY] = None

    @property
    def scene(self):
        return self.original_capture.scene

    @property
    def map_epoch(self):
        return self.original_capture.map_epoch

    def __post_init__(self):
        _names(self.event_id, self.category, self.loc_method)
        _metrics(self, "confidence", low=0)
        _bool(self.urgent)
        if self.confidence > 1 or self.loc_status not in ("verified", "pending_review"):
            raise ValueError("invalid event confidence or localization status")
        if not isinstance(self.original_capture, CaptureBundle):
            raise ValueError("missing capture")
        for label in (self.sub_category, self.review_reason, self.river_segment):
            if label is not None and not isinstance(label, str):
                raise ValueError("invalid event metadata")
        for record, expected in ((self.recheck_pose, ObservationPose), (self.review, ReviewRecord),
                                 (self.work_order, WorkOrder)):
            if record is not None and not isinstance(record, expected):
                raise ValueError("invalid event record")
        if self.uncertainty_m is not None:
            _metrics(self, "uncertainty_m", low=0)
        if self.bearing_rad is not None:
            object.__setattr__(self, "bearing_rad", _coordinates(0, 0, self.bearing_rad)[2])
        if self.target_xy_m is not None:
            object.__setattr__(self, "target_xy_m", _pair(self.target_xy_m))
        if self.offset_xy_m is not None:
            object.__setattr__(self, "offset_xy_m", _pair(self.offset_xy_m))
        if not self.original_capture.calibrated:
            object.__setattr__(self, "loc_status", "pending_review")
            if not (self.urgent and self.review_reason == "urgent_visual_alert_geometry_invalid"):
                object.__setattr__(self, "review_reason", "uncalibrated_extrinsics")
        if self.loc_status == "verified" and self.target_xy_m is None:
            raise ValueError("verified location requires coordinates")
        object.__setattr__(self, "steps", tuple(self.steps))
        if any(not isinstance(s, RiverStep) for s in self.steps):
            raise ValueError("invalid river step")
        if not isinstance(self.evidence_refs, (tuple, list)):
            raise ValueError("expected a list of evidence references")
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        _names(*self.evidence_refs)
        _same_source(self, self.original_capture, self.recheck_pose, self.review,
                     self.work_order, *self.steps)
        if self.recheck_pose and self.recheck_pose.scene != self.scene:
            raise ValueError("recheck scene mismatch")
        if self.work_order and (self.work_order.event_id, self.work_order.scene) != (self.event_id, self.scene):
            raise ValueError("work order mismatch")
        if self.steps and (self.scene != "river" or
                           tuple(s.action for s in self.steps) != RIVER_STEPS[:len(self.steps)]):
            raise ValueError("invalid river step sequence")


@dataclass(frozen=True)
class MissionFeedback:
    run_id: str
    mission_mode: MissionMode
    motion_state: MotionState
    active_goal_id: Optional[int]
    current_occurrence: Optional[Occurrence]
    remaining_occurrences: Tuple[Occurrence, ...]
    active_recheck_id: Optional[str]
    queued_recheck_ids: Tuple[str, ...]
    blockage_reason: Optional[str]
    safety_latched: bool
    synthetic: bool = True
    completed_occurrences: Tuple[Occurrence, ...] = ()
    active_inhibits: Tuple[str, ...] = ()

    def __post_init__(self):
        _bool(self.synthetic, self.safety_latched)
        if not isinstance(self.active_inhibits, (tuple, list)):
            raise ValueError("expected active inhibit sources")
        object.__setattr__(self, "active_inhibits", tuple(self.active_inhibits))
        _names(self.run_id, *self.queued_recheck_ids, *self.active_inhibits)
        if self.active_goal_id is not None:
            object.__setattr__(self, "active_goal_id", _index(self.active_goal_id))
        for field in (self.active_recheck_id, self.blockage_reason):
            if field is not None and not isinstance(field, str):
                raise ValueError("invalid mission feedback")
        object.__setattr__(self, "mission_mode", MissionMode(self.mission_mode))
        object.__setattr__(self, "motion_state", MotionState(self.motion_state))

        def occurrence(key):
            run, index, waypoint = key
            _names(run, waypoint)
            if run != self.run_id:
                raise ValueError("wrong mission run")
            return run, _index(index), waypoint

        for key in ("remaining_occurrences", "completed_occurrences"):
            object.__setattr__(self, key, tuple(map(occurrence, getattr(self, key))))
        if self.current_occurrence is not None:
            object.__setattr__(self, "current_occurrence", occurrence(self.current_occurrence))
        object.__setattr__(self, "queued_recheck_ids", tuple(self.queued_recheck_ids))


@dataclass(frozen=True)
class MotionCommand:
    goal_id: int
    command_type: str
    target_pose: Optional[ObservationPose] = None
    path_xy: Tuple[XY, ...] = ()
    max_speed_mps: float = 0.
    issued_at_s: float = 0.
    synthetic: bool = True

    def __post_init__(self):
        object.__setattr__(self, "goal_id", _index(self.goal_id))
        _metrics(self, "max_speed_mps", "issued_at_s", low=0)
        if self.target_pose is not None and not isinstance(self.target_pose, ObservationPose):
            raise ValueError("invalid target pose")
        _same_source(self, self.target_pose)
        if self.command_type not in ("GOTO", "PAUSE", "CANCEL", "RESUME"):
            raise ValueError("invalid command")
        object.__setattr__(self, "path_xy", tuple(map(_pair, self.path_xy if self.path_xy is not None else ())))


@dataclass(frozen=True)
class MotionStatus:
    goal_id: int
    state: str
    standstill_verified: bool
    timestamp_s: float
    reason: Optional[str] = None
    synthetic: bool = True

    def __post_init__(self):
        object.__setattr__(self, "goal_id", _index(self.goal_id))
        _normalize_timestamp(self, "timestamp_s", "_timestamp")
        _bool(self.synthetic, self.standstill_verified)
        if self.reason is not None and not isinstance(self.reason, str):
            raise ValueError("invalid status reason")
        if self.state not in ("ACK", "MOVING", "SUCCEEDED", "CANCELLED", "ABORTED", "STOPPED"):
            raise ValueError("invalid motion status")

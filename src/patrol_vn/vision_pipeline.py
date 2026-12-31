"""Stopped RGB-D observations. Depth here is metric optical Z aligned to RGB.

The caller archives immutable image files and supplies capture-time intrinsics.
For slow detectors use submit() and resolve results on a perception worker, never
in the motion watchdog. Track IDs come from a trusted tracker or the optional
short-lived spatial associator. They are never requested from a language model.
"""
from __future__ import annotations

import base64
from bisect import bisect_left
from concurrent.futures import Executor, Future, TimeoutError as FutureTimeout
from dataclasses import dataclass
import json
import logging
import math
from numbers import Real
from pathlib import Path
from statistics import median, quantiles
import time
from typing import Callable, Iterable, Mapping, Optional, Protocol, Tuple
from urllib.request import Request, urlopen

try:
    import numpy as np
except ImportError:
    np = None

from .contracts import (
    CaptureBundle, Intrinsics, MALL_CATEGORIES, MissionMode, ObservationPose,
    PatrolEvent, RecheckRequest, RecheckResult, RIVER_CATEGORIES, _BOUNDARY_TOL,
    _epoch, _index, _names, _pair, _real,
)
from .geo import SE2, chest_d435, fit_local_ground_plane, pitch_uncertainty_m, wrap_angle

GROUND = "地面脏污或积水"
GROUND_TYPES = ("地面脏污", "地面积水")
_PROJECTION_EPS = 1e-5  # Allow float32 rounding at inclusive image and angular boundaries.
# An empty image fails both depth checks. None would allow nominal floor projection.
_MALFORMED_DEPTH = ()
XY = Tuple[float, float]


def capture(*, standstill_verified: bool, **fields) -> CaptureBundle:
    """Bind after the motion controller confirms settlement and standstill."""
    if standstill_verified is not True:
        raise ValueError("capture requires verified standstill")
    return CaptureBundle(**fields)


def normalize_category(category, sub_category=None):
    if category in GROUND_TYPES:
        return GROUND, category
    if category not in MALL_CATEGORIES and category not in RIVER_CATEGORIES:
        raise ValueError("unknown category")
    return category, sub_category


@dataclass(frozen=True)
class Detection:
    category: str
    bbox_xyxy_norm: Tuple[float, float, float, float] = (0.4, 0.4, 0.6, 0.6)
    confidence: float = 1.0
    sub_category: Optional[str] = None
    evidence_text: str = ""
    needs_closeup: bool = False
    track_id: Optional[str] = None
    appearance_id: Optional[str] = None
    unaccompanied: Optional[bool] = None

    def __post_init__(self):
        normalize_category(self.category)
        x1, y1, x2, y2 = map(_real, self.bbox_xyxy_norm)
        confidence = _real(self.confidence, low=0)
        if not 0 <= x1 < x2 <= 1 or not 0 <= y1 < y2 <= 1 or confidence > 1:
            raise ValueError("invalid normalized detection")
        object.__setattr__(self, "bbox_xyxy_norm", (x1, y1, x2, y2))
        object.__setattr__(self, "confidence", confidence)
        if not isinstance(self.evidence_text, str) or type(self.needs_closeup) is not bool:
            raise ValueError("invalid detection evidence")
        if self.unaccompanied is not None and type(self.unaccompanied) is not bool:
            raise ValueError("invalid accompaniment flag")
        for label in (self.sub_category, self.track_id, self.appearance_id):
            if label is not None and not isinstance(label, str):
                raise ValueError("invalid detection label")


class Detector(Protocol):
    def detect(self, bundle: CaptureBundle) -> Iterable[Detection]:
        ...


class _DetectionBatch(tuple):
    """Freeze detector output without losing evidence of dropped rows."""

    def __new__(cls, rows, *, incomplete=False, dropped_count=0, decode_mappings=False):
        # A lazy decoder may discover a dropped sibling only at end of input.
        # Keep the original iterable for its final metadata, including on replay.
        items = tuple(rows)
        if decode_mappings:
            items = (row if isinstance(row, Detection) else Detection(**row) for row in items)
        batch = super().__new__(cls, items)
        batch.dropped_count = getattr(rows, "dropped_count", dropped_count)
        batch.incomplete = getattr(rows, "incomplete", incomplete) or batch.dropped_count > 0
        return batch


class ReplayDetector:
    """An explicitly empty frame and a missing recording are different."""

    def __init__(self, frames: Mapping[str, Iterable], *, synthetic=True):
        self.frames = {key: _DetectionBatch(rows, decode_mappings=True)
                       for key, rows in frames.items()}
        self.synthetic = synthetic

    def detect(self, bundle):
        if bundle.synthetic is not self.synthetic:
            raise ValueError("replay source mismatch")
        return self.frames[bundle.capture_id]


class OpenAICompatibleVLMDetector:
    """Single-request chat completions adapter. No network activity on import."""

    def __init__(self, base_url: str, model: str, *, api_key=None, timeout_s=6.0,
                 image_root: Optional[Path] = None):
        timeout_s = _real(timeout_s)
        if timeout_s <= 0:
            raise ValueError("invalid detector timeout")
        self.image_root = Path(image_root).resolve() if image_root is not None else None
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = "Bearer " + api_key
        self.model, self.timeout_s = model, timeout_s

    def detect(self, bundle):
        categories = (tuple(MALL_CATEGORIES) + GROUND_TYPES if bundle.scene == "mall"
                      else RIVER_CATEGORIES)
        prompt = (
            'Return only {"detections":[{"category":"...", "sub_category":"...", '
            '"bbox_xyxy_norm":[left,top,right,bottom], "confidence":0.9, '
            '"evidence_text":"...", "needs_closeup":false, "unaccompanied":null}]}. '
            'For 走失儿童 set unaccompanied to true or false from visible evidence, '
            'or null if unknown. Return {"detections":[]} when clear. '
            'Coordinates and confidence in [0,1]. Only visible evidence. Categories: '
            + ", ".join(categories)
        )
        path = Path(bundle.image_ref)
        if self.image_root is not None:
            path = (self.image_root / path).resolve()
            path.relative_to(self.image_root)  # Refuse traversal and symlink escapes.
        mime = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp"}[path.suffix.lower()]
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        content = [{"type": "text", "text": prompt},
                   {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{data}"}}]
        body = {"model": self.model, "messages": [{"role": "user", "content": content}],
                "temperature": 0, "response_format": {"type": "json_object"}}
        req = Request(self.url, json.dumps(body).encode(), self.headers)
        with urlopen(req, timeout=self.timeout_s) as response:
            message = json.load(response)["choices"][0]["message"]["content"]
        payload = json.loads(message)
        rows = payload.get("detections") if isinstance(payload, dict) else None
        required = {"category", "sub_category", "bbox_xyxy_norm", "confidence",
                    "evidence_text", "needs_closeup"}
        if not isinstance(rows, list):
            raise ValueError("invalid detector response")
        valid = []
        for row in rows:
            if (not isinstance(row, dict) or set(row) not in (required, required | {"unaccompanied"})
                    or row["category"] not in categories):
                continue
            try:
                valid.append(Detection(**row))
            except (TypeError, ValueError, OverflowError):
                continue
        # A partial response is usable only to preserve a valid emergency alert.
        dropped_count = len(rows) - len(valid)
        if dropped_count and not any(det.category == "落水" for det in valid):
            raise ValueError("invalid detector response")
        return _DetectionBatch(valid, dropped_count=dropped_count)


@dataclass(frozen=True)
class VisionResult:
    events: Tuple[PatrolEvent, ...]
    recheck_result: Optional[RecheckResult]
    merged_event_ids: Tuple[str, ...]
    synthetic: bool


@dataclass(frozen=True)
class PendingInference:
    pipeline: VisionPipeline
    bundle: CaptureBundle
    future: Future
    deadline: float
    depth_m: Optional[object]
    recheck: Optional[RecheckRequest]
    target_visible: bool

    def _rows(self):
        # Resolve lazily so process() can break invalid tracking streaks in
        # capture order even when the detector future raises or times out.
        try:
            detections = self.future.result(timeout=max(0, self.deadline - time.monotonic()))
        except FutureTimeout as exc:
            self.future.cancel()
            raise TimeoutError("detector deadline exceeded") from exc
        if time.monotonic() > self.deadline:
            raise TimeoutError("detector deadline exceeded")
        return detections

    def result(self, *, current_map_epoch=None, current_localization_epoch=None, existing_events=()):
        """Resolve with live epochs but the original image, pose, depth and task."""
        return self.pipeline._process(
            self.bundle, self._rows, depth_m=self.depth_m, recheck=self.recheck,
            target_visible=self.target_visible, current_map_epoch=current_map_epoch,
            current_localization_epoch=current_localization_epoch, existing_events=existing_events,
        )


def _iou(a, b):
    w = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - w*h
    return w*h / union if union > 0 else 0.


def _nms(rows, threshold):
    """Keep the best box per class, preserving evidence against a child alert."""
    def priority(item):
        det = item[1]
        accompanied = det.category == "走失儿童" and det.unaccompanied is False
        return not accompanied, -det.confidence

    kept = {}
    for index, det in sorted(enumerate(rows, 1), key=priority):
        category, _ = normalize_category(det.category)
        same = kept.setdefault(category, [])
        if not any((category == "走失儿童" and det.track_id and det.track_id == old.track_id)
                   or _iou(det.bbox_xyxy_norm, old.bbox_xyxy_norm) >= threshold for _, old in same):
            same.append((index, det))
    return sorted((item for group in kept.values() for item in group),
                  key=lambda item: (item[1].category != "落水", item[0]))


@dataclass(frozen=True)
class _SpatialObservation:
    scope: tuple
    timestamp_s: float
    xy: Optional[XY]
    box: tuple


class SpatialTracker:
    """Associate anonymous detections over short gaps, once per frame.

    Use map distance when available. Image overlap breaks distance ties and
    permits a lost ground intersection to reset its corresponding temporal rule.
    These temporary IDs are local to this tracker and are not person identities.
    """

    def __init__(self, max_gap_s=1., radius_m=.75, min_iou=.3):
        self.max_gap_s = _real(max_gap_s)
        self.radius_m = _real(radius_m)
        self.min_iou = _real(min_iou)
        if min(self.max_gap_s, self.radius_m) <= 0 or not 0 < self.min_iou <= 1:
            raise ValueError("invalid spatial tracking window")
        self._tracks = {}
        self._serial = 0

    def reset(self):
        self._tracks.clear()

    def associate(self, scope, timestamp_s, xy_m, box):
        timestamp_s = _real(timestamp_s, low=0)
        xy_m = None if xy_m is None else _pair(xy_m)
        self._tracks = {key: tr for key, tr in self._tracks.items()
                        if timestamp_s - tr.timestamp_s <= self.max_gap_s}
        candidates = []
        for key, tr in self._tracks.items():
            if tr.scope != scope or timestamp_s <= tr.timestamp_s:
                continue
            overlap = _iou(tr.box, box)
            if xy_m is not None and tr.xy is not None:
                distance = math.dist(tr.xy, xy_m)
                if distance > self.radius_m:
                    continue
            elif overlap >= self.min_iou:
                distance = math.inf
            else:
                continue
            candidates.append((distance, -overlap, key))
        if candidates:
            _, _, track_id = min(candidates)
        else:
            self._serial += 1
            track_id = f"spatial-{self._serial}"
        self._tracks[track_id] = _SpatialObservation(scope, timestamp_s, xy_m, box)
        return track_id


@dataclass(frozen=True)
class _Track:
    start: float
    last: float
    anchor: XY
    appearance: Optional[str]
    frames: int


class LoiterTracker:
    """Track each identity relative to its first position, not a moving centroid."""

    def __init__(self, duration_s=15.0, max_gap_s=1.0, radius_m=1.5):
        duration_s, max_gap_s, radius_m = map(_real, (duration_s, max_gap_s, radius_m))
        if min(duration_s, max_gap_s, radius_m) <= 0:
            raise ValueError("invalid tracking window")
        self.duration_s, self.max_gap_s, self.radius_m = duration_s, max_gap_s, radius_m
        self.tracks = {}

    def observe(self, track_id, timestamp_s, xy_m, *, appearance_id=None, scope=None,
                required_frames=None):
        if not track_id:
            return False
        timestamp_s = _real(timestamp_s, low=0)
        xy_m = _pair(xy_m)
        if required_frames is not None:
            required_frames = _index(required_frames, 1)
        self.tracks = {k: tr for k, tr in self.tracks.items()
                       if timestamp_s - tr.last <= self.max_gap_s}
        key = (scope, track_id)
        prev = self.tracks.get(key)
        if prev and timestamp_s <= prev.last:
            return False
        if not prev or prev.appearance != appearance_id or math.dist(prev.anchor, xy_m) > self.radius_m:
            tr = _Track(timestamp_s, timestamp_s, xy_m, appearance_id, 1)
        else:
            tr = _Track(prev.start, timestamp_s, prev.anchor, appearance_id, prev.frames + 1)
        self.tracks[key] = tr
        if required_frames is not None:
            return tr.frames >= required_frames
        return tr.last - tr.start >= self.duration_s


def _association_categories(event: PatrolEvent):
    # The detector can keep reporting the original label after human review.
    labels = {event.category}
    if event.review and event.review.decision == "改判":
        labels.add(event.review.original_category)
    return labels


def associated(a: PatrolEvent, b: PatrolEvent, *, k=2.0, base_m=0.5, window_s=120.0):
    """An unlocalized report has no defensible metric association."""
    k, base_m, window_s = (_real(v, low=0) for v in (k, base_m, window_s))
    return (
        (a.scene, a.synthetic, a.map_epoch) == (b.scene, b.synthetic, b.map_epoch)
        and a.loc_status == b.loc_status == "verified"
        and abs(a.original_capture.timestamp_s - b.original_capture.timestamp_s) <= window_s
        and not _association_categories(a).isdisjoint(_association_categories(b))
        and math.dist(a.target_xy_m, b.target_xy_m)
        <= k * math.hypot(a.uncertainty_m or 0, b.uncertainty_m or 0, base_m)
    )


@dataclass(frozen=True)
class _Surface:
    z: Optional[float] = None
    sigma: Optional[float] = None
    reason: Optional[str] = None


def _filled_depth(depth):
    # Filling an integer MaskedArray with NaN requires promotion first.
    if np is not None and np.ma.isMaskedArray(depth):
        if depth.dtype.kind not in "fiu":
            return np.full(depth.shape, np.nan)
        return depth.astype(float, copy=False).filled(np.nan)
    return depth


def _foreground(depth, intr, bbox):
    """Estimate optical Z without silently skipping evidence of a nearer surface."""
    no_data = _Surface(reason="insufficient_valid_depth")
    if depth is None:
        return no_data
    depth = _filled_depth(depth)
    x1, y1, x2, y2 = bbox
    left, right = int(x1 * intr.width), math.ceil(x2 * intr.width)
    top, bottom = int(y1 * intr.height), math.ceil(y2 * intr.height)
    n = (bottom - top) * (right - left)
    if not n:
        return no_data
    vectorized = np is not None and isinstance(depth, np.ndarray)
    if vectorized:
        if depth.shape != (intr.height, intr.width) or depth.dtype.kind not in "fiu":
            return no_data
        crop = depth[top:bottom, left:right]
        zs = crop[(crop >= .3) & (crop <= 5)].astype(float, copy=False)
        zs.sort()
        ends = np.flatnonzero(np.diff(zs) > np.maximum(.08, .03 * zs[1:])) + 1
    else:
        zs = []
        try:
            if len(depth) != intr.height:
                return no_data
            for row in range(top, bottom):
                if len(depth[row]) != intr.width:
                    return no_data
                for z in depth[row][left:right]:
                    if isinstance(z, Real) and not isinstance(z, bool) and .3 <= z <= 5:
                        zs.append(float(z))
        except (IndexError, TypeError):
            return no_data
        zs.sort()
        ends = [i for i in range(1, len(zs)) if zs[i] - zs[i-1] > max(.08, .03 * zs[i])]

    # Test every supported mode before choosing a surface. A depth jump
    # between two supported clusters is ambiguous even if both are central.
    required = max(min(n, 3), math.ceil(.15 * n))
    evidence = min(10, math.ceil(.03 * n))
    groups = tuple(zip((0, *ends), (*ends, len(zs))))
    modes = [zs[(start + stop) // 2] for start, stop in groups if stop - start >= evidence]
    if modes and modes[-1] - modes[0] > .45:
        return _Surface(reason="foreground_background_ambiguity")

    for start, stop in groups:
        size = stop - start
        if size >= required:
            group = zs[start:stop]
            if size == 1:
                return _Surface(float(group[0]), .05)
            if vectorized:
                q1, q3 = np.quantile(group, (.25, .75))
            else:
                q1, _, q3 = quantiles(group, n=4, method="inclusive")
            iqr = float(q3 - q1)
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            if vectorized:
                z = float(np.median(group[(group >= lo) & (group <= hi)]))
            else:
                z = median(x for x in group if lo <= x <= hi)
            # Test *all* nearer samples, even those removed by IQR trimming.
            # A few intermediate depths can bridge the gap between two modes.
            cutoff = bisect_left(zs, z - .45)
            if any(min(hi, cutoff) - lo >= evidence for lo, hi in groups):
                return _Surface(reason="foreground_background_ambiguity")
            return _Surface(z, max(.05, .02 * z, iqr))
    return no_data


def _ground(origin, ray, plane, max_slope_rad, max_range_m):
    """Intersect a base-frame dry-floor plane ax + by + cz + d = 0."""
    a, b, c, d = plane
    if (not all(map(math.isfinite, plane)) or not c or abs(d / c) > 0.2
            or math.atan2(math.hypot(a, b), abs(c)) > max_slope_rad):
        return None
    dot = sum(k * x for k, x in zip(plane, ray))
    if abs(dot) < 1e-8:
        return None
    z = -(sum(k * x for k, x in zip(plane, origin)) + d) / dot
    if 0.3 <= z and z * math.hypot(*ray) <= max_range_m:
        return z
    return None


def _intersects(segment, polygon):
    """Test the projected parcel width against a closed lane, including tangency."""
    def cross(a, b, c):
        return (b[0]-a[0]) * (c[1]-a[1]) - (b[1]-a[1]) * (c[0]-a[0])

    p, q = segment
    inside = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        if ((a[1] > p[1]) != (b[1] > p[1])
                and p[0] < a[0] + (b[0]-a[0]) * (p[1]-a[1]) / (b[1]-a[1])):
            inside = not inside
        if (cross(a, b, p) * cross(a, b, q) <= 0 and cross(p, q, a) * cross(p, q, b) <= 0
                and all(max(min(p[i], q[i]), min(a[i], b[i])) <= min(max(p[i], q[i]), max(a[i], b[i]))
                        for i in range(2))):
            return True
    return inside


@dataclass(frozen=True)
class _Fix:
    method: str
    xy: Optional[XY] = None
    sigma: Optional[float] = None
    reason: Optional[str] = None


class _View:
    """All projection parameters for exactly one capture."""

    def __init__(self, bundle, pipeline, stale):
        self.pose = SE2.from_pose(bundle.base_pose)
        self.intr = bundle.intrinsics or pipeline.intrinsics
        self.reason = None
        self.cam = None
        if pipeline._invalid_calibration:
            self.reason = "invalid_capture_geometry"
            return
        try:
            self.cam = chest_d435(bundle.elevator_h_m, calibration=pipeline.calibration)
        except (TypeError, ValueError, ArithmeticError):
            # Bad lift metadata must not abort the RGB-only emergency channel.
            self.reason = "invalid_capture_geometry"
            return
        if not bundle.calibrated or not (self.cam.calibrated or (
                bundle.synthetic and pipeline.calibration is None)):
            self.reason = "uncalibrated_extrinsics"
        elif stale:
            self.reason = "epoch_mismatch"
        elif pipeline.calibration_version and pipeline.calibration_version != bundle.calibration_version:
            self.reason = "calibration_mismatch"
        elif not isinstance(self.intr, Intrinsics):
            self.reason = "missing_intrinsics"

    def ray(self, u, v):
        i = self.intr
        return self.cam.rotate(((u * i.width - i.cx) / i.fx, (v * i.height - i.cy) / i.fy, 1))

    def point(self, ray, z):
        x, y, h = (o + z * d for o, d in zip(self.cam.translation, ray))
        return self.pose.apply((x, y)), h

    def covers_bearing(self, box, target_xy, radius_m):
        """A possible occluder on the target ray precludes visual clearance."""
        x, y = self.pose.inverse().apply(target_xy)
        ox, oy, _ = self.cam.translation
        bearing = math.atan2(y - oy, x - ox)
        distance = math.hypot(x - ox, y - oy)
        if distance <= radius_m:
            return True
        # Project the uncertainty disk about the target into an angular
        # interval. Expand each detector edge by a pixel for rounding/jitter.
        margin = math.asin(radius_m / distance)
        x1, y1, x2, y2 = box
        du = 1. / self.intr.width + _PROJECTION_EPS
        dv = 1. / self.intr.height + _PROJECTION_EPS
        offsets = []
        try:
            for u in (x1 - du, x2 + du):
                for v in (y1 - dv, y2 + dv):
                    dx, dy, _ = self.ray(u, v)
                    offsets.append(wrap_angle(math.atan2(dy, dx) - bearing))
        except (ValueError, ArithmeticError):
            return True  # Invalid projection cannot establish clearance.
        return min(offsets) <= margin + _PROJECTION_EPS and max(offsets) >= -margin - _PROJECTION_EPS

    def localize(self, category, box, depth, pipeline):
        x1, y1, x2, y2 = box
        contact = category in ("滞留人员", "走失儿童")
        v = y2 if contact else (y1 + y2) / 2
        ray = self.ray((x1 + x2) / 2, v)
        if category == GROUND or contact:
            plane = pipeline.ground_plane
            if category == GROUND and depth is not None:
                # Reflections inside the puddle must never contribute to its fix.
                plane = fit_local_ground_plane(_filled_depth(depth), self.intr, box, self.cam,
                                               max_slope_rad=pipeline.max_slope_rad)
                if plane is None:
                    return _Fix("ground_plane", reason="unreliable_local_ground_plane")
            origin = self.cam.translation
            z = _ground(origin, ray, plane, pipeline.max_slope_rad, pipeline.max_range_m)
            if z is None or abs(pipeline.pitch_error_rad) > pipeline.max_pitch_error_rad:
                return _Fix("ground_plane", reason="unreliable_ground_intersection")
            xy, _ = self.point(ray, z)
            pitch_sigma = pitch_uncertainty_m(origin, ray, plane, pipeline.pitch_error_rad)
            return _Fix("ground_plane", xy, math.hypot(max(.08, .02 * z ** 2), pitch_sigma))

        match = _foreground(depth, self.intr, box)
        if match.reason:
            return _Fix("foreground_iqr", reason=match.reason)
        z, sigma = match.z, match.sigma
        xy, h = self.point(ray, z)
        a, b, c, d = pipeline.ground_plane
        if not c:
            return _Fix("foreground_iqr", reason="invalid_ground_plane")
        ox, oy, _ = self.cam.translation
        floor = -(d + a * (ox + z * ray[0]) + b * (oy + z * ray[1])) / c
        if not -.1 <= h - floor <= 3 or z * math.hypot(*ray) > pipeline.max_range_m:
            return _Fix("foreground_iqr", reason="implausible_surface")
        if category == "包裹占道":
            if not pipeline.corridor_polygon:
                return _Fix("foreground_iqr", reason="unknown_corridor")
            width = tuple(self.point(self.ray(u, v), z)[0] for u in (x1, x2))
            if not _intersects(width, pipeline.corridor_polygon):
                return _Fix("foreground_iqr", reason="outside_corridor")
        return _Fix("foreground_iqr", xy, sigma)


class VisionPipeline:
    """Resolve frames serially in capture order for temporal rules.

    Supply open events from the durable store via existing_events for association.
    A recheck requires an independent, affirmative visibility check of the target
    ROI (unoccluded, valid coverage). An empty detector output alone is insufficient.
    """

    def __init__(
        self, detector: Optional[Detector] = None, *, intrinsics: Optional[Intrinsics] = None,
        calibration=None, calibration_version=None, ground_plane=(0., 0., 1., 0.),
        max_range_m=5., max_slope_rad=math.radians(10), pitch_error_rad=0.,
        max_pitch_error_rad=math.radians(1), corridor_polygon=(), river_segments=None,
        on_urgent: Optional[Callable[[PatrolEvent], None]] = None,
        loiter_s=15., max_gap_s=1., loiter_radius_m=1.5, child_frames=3,
        merge_k=2., merge_base_m=.5, merge_window_s=120.,
        min_confidence=.35, nms_iou_threshold=.5, spatial_tracker: Optional[SpatialTracker] = None,
    ):
        self.detector = detector
        self.intrinsics = intrinsics
        self.calibration = None
        self._invalid_calibration = False
        if calibration is not None:
            try:
                self.calibration = chest_d435(calibration=calibration)
            except (OSError, TypeError, ValueError, LookupError, ArithmeticError):
                # Preserve RGB alerts but never fall back to nominal coordinates.
                self._invalid_calibration = True
        self.calibration_version = calibration_version
        self.ground_plane = tuple(map(_real, ground_plane))
        self.max_range_m = _real(max_range_m, low=0)
        self.max_slope_rad = _real(max_slope_rad, low=0)
        self.pitch_error_rad = _real(pitch_error_rad)
        self.max_pitch_error_rad = _real(max_pitch_error_rad, low=0)
        self.corridor_polygon = tuple(map(_pair, corridor_polygon))
        if river_segments is not None and not isinstance(river_segments, Mapping):
            raise ValueError("expected a mapping of waypoints to river segments")
        self.river_segments = dict(river_segments or {})
        for waypoint, segment in self.river_segments.items():
            _names(waypoint, segment)
        self.on_urgent = on_urgent
        self.urgent_callback_failures = 0
        self.recent = []
        self.tracker = LoiterTracker(loiter_s, max_gap_s, loiter_radius_m)
        self.spatial_tracker = spatial_tracker
        self.child_frames = _index(child_frames, 1)
        self.merge_k = _real(merge_k, low=0)
        self.merge_base_m = _real(merge_base_m, low=0)
        self.merge_window_s = _real(merge_window_s, low=0)
        self.min_confidence = _real(min_confidence, low=0)
        self.nms_iou_threshold = _real(nms_iou_threshold)
        if (len(self.ground_plane) != 4 or self.max_slope_rad >= math.pi/2
                or self.min_confidence > 1 or not 0 < self.nms_iou_threshold <= 1
                or (self.corridor_polygon and len(self.corridor_polygon) < 3)):
            raise ValueError("invalid vision configuration")

    def _detect(self, bundle):
        if self.detector is None:
            raise ValueError("supply detections or configure a detector")
        return _DetectionBatch(self.detector.detect(bundle))

    def submit(self, executor: Executor, bundle, *, timeout_s=6., depth_m=None,
               recheck=None, target_visible=False) -> PendingInference:
        """Freeze mutable RGB-aligned depth before handing off inference."""
        timeout_s = _real(timeout_s)
        if timeout_s <= 0:
            raise ValueError("invalid inference deadline")
        try:
            if np is not None and isinstance(depth_m, np.ndarray):
                depth = _filled_depth(depth_m).copy()
                depth.flags.writeable = False
            else:
                depth = tuple(map(tuple, depth_m)) if depth_m is not None else None
        except Exception:
            # An optional depth provider must never prevent RGB emergency inference.
            depth = _MALFORMED_DEPTH
        deadline = time.monotonic() + timeout_s
        return PendingInference(self, bundle, executor.submit(self._detect, bundle),
                                deadline, depth, recheck, target_visible)

    def _reset_temporal(self):
        self.tracker.tracks.clear()
        if self.spatial_tracker is not None:
            self.spatial_tracker.reset()

    @staticmethod
    def _track_scope(bundle, category, track_id):
        return (bundle.scene, bundle.synthetic, bundle.map_epoch, bundle.localization_epoch,
                category, bool(track_id))

    def _reset_accompanied(self, bundle, view, rows):
        """Apply all contrary evidence once, even for boxes later hidden by NMS."""
        trusted = set()
        for det in rows:
            if det.category != "走失儿童" or det.unaccompanied is not False:
                continue
            scope = self._track_scope(bundle, det.category, det.track_id)
            if det.track_id:
                trusted.add(det.track_id)
                self.tracker.tracks.pop((scope, det.track_id), None)
            elif self.spatial_tracker is not None and not view.reason:
                try:
                    # Child association uses the ground ray only. Do not touch
                    # depth or let a tracker error prevent an urgent RGB alert.
                    fix = view.localize(det.category, det.bbox_xyxy_norm, None, self)
                    self._temporal(bundle, det.category, det, fix)
                except Exception:
                    # If identity is ambiguous, break only anonymous child
                    # streaks from this capture's scene, source and epochs.
                    for key in tuple(self.tracker.tracks):
                        if key[0] == scope:
                            del self.tracker.tracks[key]
        return trusted

    def _temporal(self, bundle, category, detection, fix):
        track_id = detection.track_id
        key = self._track_scope(bundle, category, track_id)
        if not track_id and self.spatial_tracker is not None:
            track_id = self.spatial_tracker.associate(
                key, bundle.timestamp_s, fix.xy, detection.bbox_xyxy_norm)
        if fix.xy is None or (category == "走失儿童" and detection.unaccompanied is not True):
            self.tracker.tracks.pop((key, track_id), None)
            return False
        return self.tracker.observe(
            track_id, bundle.timestamp_s, fix.xy, scope=key,
            appearance_id=detection.appearance_id,
            required_frames=self.child_frames if category == "走失儿童" else None,
        )

    def _urgent(self, bundle, view, box, fields):
        # Emit the RGB alert first. Do not request a closer viewpoint at the water.
        bearing = None
        if not view.reason:
            x1, y1, x2, y2 = box
            try:
                dx, dy, _ = view.ray((x1 + x2) / 2, (y1 + y2) / 2)
                if 0 < math.hypot(dx, dy) < math.inf:
                    bearing = wrap_angle(bundle.base_pose.yaw_rad + math.atan2(dy, dx))
            except (AttributeError, TypeError, ValueError, ArithmeticError):
                pass  # A direction estimate is optional for a visual alert.
        event = PatrolEvent(
            **fields, urgent=True, bearing_rad=bearing, loc_method="bearing_only",
            river_segment=self.river_segments.get(bundle.waypoint_id, bundle.waypoint_id),
            evidence_refs=tuple(frame.image_ref for frame in self.recent),
            review_reason=("urgent_visual_alert_geometry_invalid" if bearing is None
                           else "urgent_visual_alert"),
        )
        if self.on_urgent is not None:
            try:
                self.on_urgent(event)
            except Exception:
                self.urgent_callback_failures += 1
                logging.getLogger(__name__).exception("on_urgent failed for event %s", event.event_id)
        return event

    def _event(self, bundle, view, index, detection, category, sub, depth_m):
        source = "sim" if bundle.synthetic else "real"
        confidence = detection.confidence
        if self.min_confidence - _BOUNDARY_TOL <= confidence < self.min_confidence:
            confidence = float(self.min_confidence)
        fields = dict(event_id=f"{source}-{bundle.capture_id}-{index}", original_capture=bundle,
                      synthetic=bundle.synthetic, category=category, sub_category=sub,
                      confidence=confidence)
        if category == "落水":
            return self._urgent(bundle, view, detection.bbox_xyxy_norm, fields)
        try:
            return self._local_event(bundle, view, detection, category, depth_m, fields)
        except Exception:
            # A failed array access, projection or optional tracker must not
            # discard any other detection, especially an issued RGB alert.
            if category in ("滞留人员", "走失儿童"):
                self._reset_temporal()
            return PatrolEvent(**fields, review_reason="invalid_localization")

    def _local_event(self, bundle, view, detection, category, depth_m, fields):
        box = detection.bbox_xyxy_norm
        temporal = category in ("滞留人员", "走失儿童")
        if temporal and view.reason is not None:
            return None
        if detection.needs_closeup:
            return PatrolEvent(**fields, review_reason="needs_closeup")
        if detection.confidence < self.min_confidence - _BOUNDARY_TOL:
            return PatrolEvent(**fields, review_reason="low_confidence")
        if view.reason:
            return PatrolEvent(**fields, review_reason=view.reason)
        fix = view.localize(category, box, depth_m, self)
        if temporal:
            if not self._temporal(bundle, category, detection, fix):
                return None
            if category == "走失儿童":
                return PatrolEvent(**fields, loc_method=fix.method,
                                   review_reason="suspected_unattended_child")
        if fix.reason == "outside_corridor":
            return None
        if fix.reason:
            return PatrolEvent(**fields, loc_method=fix.method, review_reason=fix.reason)

        p = bundle.base_pose
        pose = ObservationPose(bundle.waypoint_id, bundle.scene, p.x_m, p.y_m, p.yaw_rad,
                               synthetic=bundle.synthetic)
        return PatrolEvent(
            **fields, loc_status="verified", loc_method=fix.method, target_xy_m=fix.xy,
            offset_xy_m=(fix.xy[0] - p.x_m, fix.xy[1] - p.y_m),
            uncertainty_m=fix.sigma, recheck_pose=pose,
        )

    def process(
        self, bundle: CaptureBundle, detections: Optional[Iterable[Detection]] = None, *,
        depth_m=None, current_map_epoch=None, current_localization_epoch=None,
        recheck: Optional[RecheckRequest] = None, target_visible=False, existing_events=(),
    ) -> VisionResult:
        def load_rows():
            return self._detect(bundle) if detections is None else _DetectionBatch(detections)

        return self._process(
            bundle, load_rows, depth_m=depth_m, recheck=recheck, target_visible=target_visible,
            current_map_epoch=current_map_epoch, current_localization_epoch=current_localization_epoch,
            existing_events=existing_events,
        )

    def _process(self, bundle, load_rows, *, depth_m, current_map_epoch, current_localization_epoch,
                 recheck, target_visible, existing_events):
        if (bundle.mission_mode == MissionMode.RECHECK) != (recheck is not None):
            raise ValueError("capture and recheck context disagree")
        allowed = MALL_CATEGORIES if bundle.scene == "mall" else RIVER_CATEGORIES
        expected_categories = set()
        wrong_map = False
        wrong_view = False
        if recheck:
            if (recheck.scene, recheck.synthetic, recheck.event_id, recheck.request_id) != (
                    bundle.scene, bundle.synthetic, bundle.parent_event_id, bundle.recheck_request_id):
                raise ValueError("recheck identity mismatch")
            expected_categories.add(normalize_category(recheck.expected_category)[0])
            if recheck.original_category is not None:
                expected_categories.add(normalize_category(recheck.original_category)[0])
            if not expected_categories.issubset(allowed):
                raise ValueError("invalid recheck category")
            wrong_map = recheck.map_epoch is not None and recheck.map_epoch != bundle.map_epoch
            goal, pose = recheck.recheck_pose, bundle.base_pose
            wrong_view = (goal.waypoint_id != bundle.waypoint_id or
                          math.hypot(goal.x_m - pose.x_m, goal.y_m - pose.y_m) > goal.settle_xy_m or
                          abs(wrap_angle(goal.yaw_rad - pose.yaw_rad)) > goal.settle_yaw_rad)

        stale = ((current_map_epoch is not None and _epoch(current_map_epoch) != bundle.map_epoch) or
                 (current_localization_epoch is not None and
                  _epoch(current_localization_epoch) != bundle.localization_epoch))
        view = _View(bundle, self, stale)
        if view.reason is not None:
            # A detector failure on this frame must also break continuity.
            self._reset_temporal()
        rows = load_rows()
        incomplete = getattr(rows, "incomplete", False)
        accompanied = self._reset_accompanied(bundle, view, rows)
        self.recent = [frame for frame in self.recent
                       if (frame.scene, frame.synthetic, frame.waypoint_id, frame.map_epoch,
                           frame.localization_epoch) == (bundle.scene, bundle.synthetic,
                           bundle.waypoint_id, bundle.map_epoch, bundle.localization_epoch)
                       and 0 < bundle.timestamp_s - frame.timestamp_s <= 2][-4:] + [bundle]
        # NMS puts all RGB alerts first. Dispatch them before accessing depth
        # or optional event history. Association is a separate pass.
        reports = []
        for index, det in _nms(rows, self.nms_iou_threshold):
            category, sub = normalize_category(det.category, det.sub_category)
            if category not in allowed:
                if reports and reports[0][0] == "落水":
                    # A malformed sibling cannot retract a valid river alert.
                    incomplete = True
                    continue
                raise ValueError("category does not belong to scene")
            if category == "走失儿童" and (det.unaccompanied is False or det.track_id in accompanied):
                # A second box for this ID cannot restart the streak in this frame.
                event = None
            else:
                event = self._event(bundle, view, index, det, category, sub, depth_m)
            reports.append((category, event))

        history_failed = False
        try:
            prior = [e for e in existing_events if not (e.review and e.review.decision == "误报")
                     and not (e.work_order and e.work_order.status == "销项")]
        except Exception:
            # A failed history stream cannot retract alerts. Discard its partial prefix.
            prior = []
            history_failed = True
        # A known parent's uncertainty must be used for both association and
        # clearance. Otherwise the same detection could merge yet clear a case.
        parent_sigma = 0.
        if recheck:
            for old in prior:
                if (old.event_id, old.scene, old.synthetic, old.map_epoch) == (
                        recheck.event_id, bundle.scene, bundle.synthetic, bundle.map_epoch):
                    parent_sigma = old.uncertainty_m or 0.
                    # An older client may have sent only the reviewed label.
                    if old.review and old.review.decision == "改判":
                        expected_categories.add(normalize_category(old.review.original_category)[0])
                    break
        events, merged = [], []
        matched = uncertain = False
        for category, event in reports:
            if category in expected_categories and not (wrong_map or wrong_view):
                if not event or event.target_xy_m is None or recheck.target_xy_m is None:
                    uncertain = True
                    if not event or not event.urgent:
                        continue
                elif math.dist(event.target_xy_m, recheck.target_xy_m) <= (
                        self.merge_k * math.hypot(self.merge_base_m, parent_sigma, event.uncertainty_m)):
                    matched = True
                    continue
            if event is None:
                continue
            candidates = [old for old in prior if associated(
                old, event, k=self.merge_k, base_m=self.merge_base_m, window_s=self.merge_window_s)]
            if candidates:
                nearest = min(candidates, key=lambda old: math.dist(old.target_xy_m, event.target_xy_m))
                merged.append(nearest.event_id)
            else:
                events.append(event)

        result = None
        if recheck:
            if target_visible is not True:
                outcome, reason = "unobservable", "target_not_visible"
            elif wrong_map:
                outcome, reason = "unobservable", "epoch_mismatch"
            elif wrong_view:
                outcome, reason = "unobservable", "wrong_observation_pose"
            elif view.reason or not recheck.target_xy_m or (uncertain and not matched):
                outcome, reason = "unobservable", view.reason or "target_unresolved"
            elif matched:
                outcome, reason = "still_abnormal", "target_detected"
            elif history_failed:
                # The unread parent may have a wider uncertainty radius.
                outcome, reason = "unobservable", "event_history_unavailable"
            elif any(normalize_category(row.category)[0] in expected_categories
                     and view.covers_bearing(row.bbox_xyxy_norm, recheck.target_xy_m,
                                             goal.settle_xy_m + self.merge_k * parent_sigma)
                     for row in rows):
                # Even a box suppressed by NMS can cover the original target.
                outcome, reason = "unobservable", "target_bearing_occupied"
            else:
                outcome, reason = "cleared", "visible_target_area_clear"
            if incomplete and outcome != "still_abnormal":
                outcome, reason = "unobservable", "incomplete_detector_response"
            result = RecheckResult.from_capture(recheck, bundle, outcome, reason)
        return VisionResult(tuple(events), result, tuple(merged), bundle.synthetic)

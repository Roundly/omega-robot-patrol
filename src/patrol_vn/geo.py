"""Rigid transforms. T_ab.apply(point_b) returns a point in frame a."""
from __future__ import annotations

import bisect
import json
import math
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

from .contracts import Pose2D, PoseSample, _epoch, _index, _numbers, _pair, _real, _snap_elevator


def wrap_angle(rad):
    rad = _real(rad)
    return math.atan2(math.sin(rad), math.cos(rad))


def wrap_pose_sample(timestamp_s, x_m, y_m, yaw_rad, localization_epoch, **fields):
    """Adapt continuous headings at ingest, retaining the raw angle for rate estimates."""
    return PoseSample(timestamp_s, x_m, y_m, wrap_angle(yaw_rad), localization_epoch,
                      unwrapped_yaw_rad=yaw_rad, **fields)


@dataclass(frozen=True)
class SE2(Pose2D):
    @classmethod
    def from_pose(cls, pose):
        return cls(pose.x_m, pose.y_m, pose.yaw_rad)

    def apply(self, xy):
        x, y = _pair(xy)
        c, s = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        return self.x_m + c*x - s*y, self.y_m + s*x + c*y

    def inverse(self):
        r = SE2(0, 0, -self.yaw_rad)
        return SE2(*r.apply((-self.x_m, -self.y_m)), r.yaw_rad)

    def __matmul__(self, other):
        return SE2(*self.apply((other.x_m, other.y_m)),
                   wrap_angle(self.yaw_rad + other.yaw_rad))


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


_I = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))


@dataclass(frozen=True)
class SE3:
    rotation: tuple = _I
    translation: tuple = (0., 0., 0.)
    calibrated: bool = False

    def __post_init__(self):
        r = tuple(_numbers(*row) for row in self.rotation)
        t = _numbers(*self.translation)
        if (len(t) != 3 or len(r) != 3 or any(len(row) != 3 for row in r)
                or type(self.calibrated) is not bool):
            raise ValueError("invalid transform")
        a, b, c = r
        cross = (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])
        if (abs(_dot(cross, c)-1) > 1e-5 or
                any(abs(_dot(x, y)-(i == j)) > 1e-5 for i, x in enumerate(r)
                    for j, y in enumerate(r))):
            raise ValueError("expected proper orthonormal rotation")
        object.__setattr__(self, "rotation", r)
        object.__setattr__(self, "translation", t)

    @classmethod
    def from_matrix(cls, matrix, *, calibrated=False):
        if hasattr(matrix, "tolist"):
            # np.matrix retains a singleton row axis when iterated.
            matrix = matrix.tolist()
        if (len(matrix) != 4 or any(len(row) != 4 for row in matrix)
                or _numbers(*matrix[3]) != (0, 0, 0, 1)):
            raise ValueError("expected homogeneous 4x4 matrix")
        return cls(tuple(row[:3] for row in matrix[:3]),
                   tuple(row[3] for row in matrix[:3]), calibrated)

    @property
    def matrix(self):
        return tuple(row + (t,) for row, t in zip(self.rotation, self.translation)) + ((0., 0., 0., 1.),)

    def rotate(self, xyz):
        if len(xyz) != 3:
            raise ValueError("expected xyz")
        xyz = _numbers(*xyz)
        return tuple(_dot(row, xyz) for row in self.rotation)

    def apply(self, xyz):
        return tuple(v+t for v, t in zip(self.rotate(xyz), self.translation))

    def inverse(self):
        r = tuple(zip(*self.rotation))
        return SE3(r, tuple(-_dot(row, self.translation) for row in r), self.calibrated)

    def __matmul__(self, other):
        rotation = tuple(tuple(_dot(row, col) for col in zip(*other.rotation))
                         for row in self.rotation)
        return SE3(rotation, self.apply(other.translation), self.calibrated and other.calibrated)


def chest_d435(elevator_h_m=0.60, calibration=None):
    """Optical (+right, +down, +forward) to planar base (+forward, +left, +up).

    Ground datum includes the XML base_link z=.002. Measured overrides are
    T_base_optical at the .60 m joint reference, as a 4x4 array or JSON file.
    An SE3 override retains its calibration flag.
    """
    elevator_h_m = _snap_elevator(_real(elevator_h_m))
    if not .60 <= elevator_h_m <= .80:
        raise ValueError("elevator outside omega.xml joint range")
    lift = elevator_h_m - .60
    if calibration is not None:
        if isinstance(calibration, (str, Path)):
            calibration = json.loads(Path(calibration).read_text(encoding="utf8"))
        t = (calibration if isinstance(calibration, SE3)
             else SE3.from_matrix(calibration, calibrated=True))
        x, y, z = t.translation
        return replace(t, translation=(x, y, z + lift))

    # base_link -> carriage -> pitch mount -> camera. MuJoCo camera
    # xyaxes="0 -1 0 0 0 1" looks down local -Z, with +Y up.
    pitch = 0.26179938779915
    c, s = math.cos(pitch), math.sin(pitch)
    carriage = SE3(translation=(.064596, 0, .002 + .95125 + lift))
    mount = SE3(((c, 0, s), (0, 1, 0), (-s, 0, c)), (.104, 0, .087))
    optical = SE3(((0, 0, 1), (-1, 0, 0), (0, -1, 0)), (.015, -.017, 0))
    return carriage @ mount @ optical


@dataclass(frozen=True)
class PoseQuery:
    sample: Optional[PoseSample] = None
    error: Optional[str] = None

    @property
    def ok(self):
        return self.sample is not None

    @property
    def pose(self):
        return self.sample.pose if self.ok else None


def _interpolate(a, b, f):
    return SE2(a.x_m + f*(b.x_m - a.x_m), a.y_m + f*(b.y_m - a.y_m),
               wrap_angle(a.yaw_rad + f*wrap_angle(b.yaw_rad - a.yaw_rad)))


def _correction(sample):
    if sample.map_correction is not None:
        return SE2.from_pose(sample.map_correction)
    return SE2.from_pose(sample) @ SE2.from_pose(sample.odom_pose).inverse()


class PoseBuffer:
    """Bounded, single-source, monotonic observation history.

    query(t, now_s=...) checks the consumer clock as well as sample support.
    Omit now_s to look up an historical capture. Corrections are step functions
    effective from their own timestamp, never blended into odometry.
    """
    def __init__(self, max_age_s=.25, max_gap_s=.25, max_speed_mps=1.5,
                 max_yaw_rate_rps=3., capacity=512):
        capacity = _index(capacity, 2)
        max_age_s, max_gap_s, max_speed_mps, max_yaw_rate_rps = _numbers(
            max_age_s, max_gap_s, max_speed_mps, max_yaw_rate_rps)
        if min(max_age_s, max_gap_s, max_speed_mps, max_yaw_rate_rps) <= 0:
            raise ValueError("invalid pose buffer bounds")
        self.max_age_s = max_age_s
        self.max_gap_s = max_gap_s
        self.max_speed_mps = max_speed_mps
        self.max_yaw_rate_rps = max_yaw_rate_rps
        self.capacity = capacity
        self._times = []
        self._samples = []

    def add(self, sample: PoseSample):
        if self._samples:
            if sample.timestamp_s <= self._times[-1]:
                raise ValueError("nonmonotonic pose time")
            if self._samples[-1].synthetic != sample.synthetic:
                raise ValueError("mixed pose sources")
        if sample.map_correction is not None:
            pose = _correction(sample) @ sample.odom_pose
            sample = replace(sample, x_m=pose.x_m, y_m=pose.y_m, yaw_rad=pose.yaw_rad)
        self._samples.append(sample)
        self._times.append(sample.timestamp_s)
        if len(self._times) > self.capacity:
            self._times.pop(0)
            self._samples.pop(0)

    def _velocity_jump(self, a, b):
        dt = b.timestamp_s - a.timestamp_s
        left, right = a.odom_pose or a.pose, b.odom_pose or b.pose
        angle = abs(wrap_angle(right.yaw_rad - left.yaw_rad))
        if (a.odom_pose is None and b.odom_pose is None and
                a.unwrapped_yaw_rad is not None and b.unwrapped_yaw_rad is not None):
            angle = max(angle, abs(b.unwrapped_yaw_rad - a.unwrapped_yaw_rad))
        return (math.hypot(right.x_m - left.x_m, right.y_m - left.y_m) > self.max_speed_mps * dt
                or angle > self.max_yaw_rate_rps * dt)

    def query(self, t_query, *, now_s=None, localization_epoch=None):
        try:
            t_query = _real(t_query)
            if now_s is not None:
                now_s = _real(now_s)
        except ValueError:
            return PoseQuery(error="stale")
        if localization_epoch is not None:
            localization_epoch = _epoch(localization_epoch)
        if (not self._times or t_query < self._times[0]
                or (now_s is not None and not 0 <= now_s - t_query <= self.max_age_s)):
            return PoseQuery(error="stale")
        i = bisect.bisect_right(self._times, t_query) - 1
        a = self._samples[i]
        elapsed = t_query - a.timestamp_s
        if localization_epoch is not None and localization_epoch != a.localization_epoch:
            return PoseQuery(error="epoch_mismatch")
        if not a.quality_ok:
            return PoseQuery(error="low_quality")
        if elapsed > self.max_age_s:
            return PoseQuery(error="stale")
        if elapsed == 0 or i == len(self._times)-1:
            # A held sample keeps its measurement time, not the query time.
            if now_s is not None and now_s - a.timestamp_s > self.max_age_s:
                return PoseQuery(error="stale")
            if i:
                previous = self._samples[i-1]
                if (previous.quality_ok and previous.localization_epoch == a.localization_epoch
                        and (previous.odom_pose is None) == (a.odom_pose is None)
                        and self._velocity_jump(previous, a)):
                    return PoseQuery(error="velocity_jump")
            return PoseQuery(a)

        b = self._samples[i+1]
        dt = b.timestamp_s - a.timestamp_s
        if a.localization_epoch != b.localization_epoch:
            return PoseQuery(error="epoch_mismatch")
        if not b.quality_ok:
            return PoseQuery(error="low_quality")
        if dt > self.max_gap_s or (a.odom_pose is None) != (b.odom_pose is None):
            return PoseQuery(error="gap")
        if self._velocity_jump(a, b):
            return PoseQuery(error="velocity_jump")
        pose = _interpolate(a.odom_pose or a.pose, b.odom_pose or b.pose, elapsed/dt)
        odom = correction = None
        if a.odom_pose is not None:
            odom, correction = pose, _correction(a)
            pose = correction @ odom
        raw = None
        if a.unwrapped_yaw_rad is not None and b.unwrapped_yaw_rad is not None:
            raw = a.unwrapped_yaw_rad + (b.unwrapped_yaw_rad - a.unwrapped_yaw_rad) * elapsed/dt
        return PoseQuery(replace(a, timestamp_s=t_query, x_m=pose.x_m, y_m=pose.y_m,
                                 yaw_rad=pose.yaw_rad, odom_pose=odom, map_correction=correction,
                                 unwrapped_yaw_rad=raw))


def _fit_height(points):
    """Solve z = ax + by + c on centred samples. Reject collinear support."""
    mx, my, mz = (sum(axis) / len(points) for axis in zip(*points))
    xx = xy = yy = xz = yz = 0.
    for x, y, z in points:
        x, y, z = x - mx, y - my, z - mz
        xx += x*x
        xy += x*y
        yy += y*y
        xz += x*z
        yz += y*z
    det = xx*yy - xy*xy
    if det <= 1e-10 * (xx+yy)**2:
        return None
    a, b = (yy*xz - xy*yz) / det, (xx*yz - xy*xz) / det
    return -a, -b, 1., a*mx + b*my - mz


def fit_local_ground_plane(depth, intr, bbox, camera, *, max_slope_rad=math.radians(10),
                           max_residual_m=.025, min_inliers=20):
    """Estimate a base-frame dry floor ax+by+z+d=0, or return None.

    Only a ring *outside* the possibly specular target contributes. Subsample
    large rings, find a repeatable consensus, then refit on inliers. Depth is
    optical Z, with pixel centres at half-integer image coordinates.
    """
    min_inliers = _index(min_inliers, 3)
    max_slope_rad, max_residual_m = _numbers(max_slope_rad, max_residual_m, low=0)
    if max_slope_rad >= math.pi/2 or not max_residual_m:
        raise ValueError("invalid ground plane limits")
    w, h = intr.width, intr.height
    x1, y1, x2, y2 = _numbers(*bbox)
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        return None
    left, right = int(x1*w), math.ceil(x2*w)
    top, bottom = int(y1*h), math.ceil(y2*h)
    pad = max(3, math.ceil(.25 * min(right-left, bottom-top)))
    stride = max(1, math.ceil(math.sqrt(2*pad*(right-left+bottom-top+2*pad) / 1500)))
    points = []
    try:
        if len(depth) != h or any(len(row) != w for row in depth):
            return None
        for v in range(max(0, top-pad), min(h, bottom+pad), stride):
            for u in range(max(0, left-pad), min(w, right+pad), stride):
                if left <= u < right and top <= v < bottom:
                    continue
                try:
                    z = _real(depth[v][u])
                except ValueError:
                    continue
                if .3 <= z <= 5.:
                    points.append(camera.apply(((u+.5-intr.cx)*z/intr.fx,
                                                (v+.5-intr.cy)*z/intr.fy, z)))
    except (TypeError, IndexError, OverflowError):
        return None
    if len(points) < min_inliers:
        return None

    def plausible(plane):
        return (plane is not None and abs(plane[3]) <= .2
                and math.atan(math.hypot(*plane[:2])) <= max_slope_rad + 1e-10)

    def residual(plane, p):
        return plane[0]*p[0] + plane[1]*p[1] + p[2] + plane[3]

    rng = random.Random(0)
    best = []
    for _ in range(40):
        plane = _fit_height(rng.sample(points, 3))
        if plausible(plane):
            support = [p for p in points if abs(residual(plane, p)) <= 2 * max_residual_m]
            if len(support) > len(best):
                best = support
                if len(best) == len(points):
                    break
    if len(best) < max(min_inliers, .65 * len(points)):
        return None
    plane = _fit_height(best)
    if not plausible(plane) or sum(residual(plane, p)**2 for p in best) > len(best)*max_residual_m**2:
        return None
    return plane


def pitch_uncertainty_m(origin, ray, plane, pitch_error_rad):
    """First-order horizontal range error for a ray at depression angle theta.

    For terrain slope s along the ray, range = h / (tan(theta) + s).
    Its absolute pitch derivative on flat ground is h / sin(theta)**2.
    """
    a, b, c, d = _numbers(*plane)
    x, y, z = _numbers(*ray)
    error = abs(_real(pitch_error_rad))
    if not error:
        return 0.
    height = abs((_dot((a, b, c), origin) + d) / c)
    denom = (a*x + b*y + c*z) / c
    return height * (x*x + y*y + z*z) * error / denom**2

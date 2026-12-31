"""Supplementary native-depth monitor, independent of RGB/VLM processing.

This software inhibit cannot see an already hidden object on startup and does
not replace independent safety sensors, measured braking limits or an E-stop.
All distances are measured from the planar base origin, speeds in m/s.
"""
from __future__ import annotations

import heapq
import math
import threading
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from numbers import Integral, Real
from typing import Optional

from .contracts import Intrinsics, Pose2D, _snap_elevator
from .geo import SE2, chest_d435


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _clock(value):
    """Avoid arithmetic in the narrower dtype of an adapter's scalar."""
    return float(value) if _finite(value) else math.nan


def native_intrinsics(width, height, vfov_rad=math.radians(58)):
    """Nominal square-pixel pinhole for the full depth frame, with edge coordinates."""
    if not 0 < vfov_rad < math.pi:
        raise ValueError("invalid vertical field of view")
    f = .5 * height / math.tan(.5 * vfov_rad)
    return Intrinsics(f, f, width/2, height/2, width, height)


def blind_zone_m(elevator_h_m=.60, *, camera=None, intrinsics=None, height_m=0.):
    """Intersect the lower edge of the central depth column with z=height_m."""
    cam = camera or chest_d435(elevator_h_m)
    intr = intrinsics or native_intrinsics(640, 480)
    dx, _, dz = cam.rotate((0, (intr.height - intr.cy)/intr.fy, 1))
    x, _, z = cam.translation
    if dz >= 0 or dx <= 0 or not 0 <= height_m < z:
        raise ValueError("no forward intersection")
    return x + (height_m - z) * dx / dz


def stopping_distance(speed_mps, *, x_front_m=.32, d_min=.65, t_react=.25, a_eff=.8,
                      d_margin=.20):
    """Protect the front envelope. d_margin sums geometry, tracking and reserve."""
    if (not all(map(_finite, (speed_mps, x_front_m, d_min, t_react, a_eff, d_margin)))
            or min(x_front_m, d_min, t_react, d_margin) < 0 or a_eff <= 0):
        raise ValueError("invalid braking parameters")
    v = abs(float(speed_mps))
    return float(max(d_min, x_front_m + v*t_react + v*v/(2*a_eff) + d_margin))


@dataclass(frozen=True)
class GuardDecision:
    status: str
    d_req_m: float
    nearest_m: Optional[float]
    latched: bool
    synthetic: bool

    @property
    def stop(self):
        return self.status != "CLEAR"


@dataclass(frozen=True)
class _Hit:
    x: float
    y: float
    z: float
    u: float
    v: float


@dataclass(frozen=True)
class _Cluster:
    center: tuple[float, float, float]
    edge: _Hit
    points: tuple[_Hit, ...]


@dataclass
class _Measurement:
    valid: bool
    hits: dict[tuple[int, int, int], _Hit]
    approach: bool = False
    clipped: bool = False
    nearest: Optional[float] = None
    lower_edges: tuple[_Hit, ...] = ()
    lateral: tuple[_Cluster, ...] = ()
    wall_points: tuple[_Hit, ...] = ()
    solid: Optional[bool] = None  # Unordered XYZ clouds have no pixel adjacency.
    faces: frozenset[_Hit] = frozenset()
    # Borrowed only during association. Never retain the image in _Tracks.
    depth_m: object = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class _Approach:
    # Keep both extremes in the current base frame, including intervening yaw.
    anchor: _Hit  # Outermost edge of the inward run.
    started_s: float
    cluster: _Cluster
    inner: _Hit  # Historical minimum |y| across all predecessors.
    inward_steps: int = 0
    approaching: bool = False
    inward_mps: float = 0.
    moving_edge: Optional[_Hit] = None  # Last measurement of a constituent inside a merge.
    missing_since_s: Optional[float] = None
    missing_ego_dx: float = 0.  # Longitudinal travel while carrying an unobserved edge.
    provisional: bool = False  # Braking before a second inward step is visible.
    free_space: bool = False  # A clipped step crossed previously observed free space.

    @property
    def guard_loss(self):
        # A rate-only provisional stop also protects loss, but cannot
        # substitute for prior-ray evidence when confirming slow motion.
        return self.free_space or self.provisional


@dataclass(frozen=True)
class _Wall:
    normal: Optional[float]
    distance: Optional[float]
    low: float
    top: float
    v: float
    left: float
    right: float
    min_radius: float
    max_radius: float
    residual: float

    @property
    def span(self):
        return self.right - self.left


@dataclass
class _Tracks:
    """A complete candidate history, published only while its frame is fresh."""
    near: list[_Hit] = field(default_factory=list)
    side: list[tuple[_Hit, float]] = field(default_factory=list)
    approaches: list[_Approach] = field(default_factory=list)
    lateral_hold: bool = False
    predictive_approach: bool = False
    z_anchor: dict[_Hit, float] = field(default_factory=dict)
    z_top: dict[_Hit, float] = field(default_factory=dict)
    z_detach_top: dict[_Hit, float] = field(default_factory=dict)
    descending: set[_Hit] = field(default_factory=set)
    occluded: dict[tuple[int, int, int], _Hit] = field(default_factory=dict)
    silhouettes: dict[_Hit, list[tuple[int, int, float, int, int, float]]] = field(default_factory=dict)
    lower_depth: tuple = ()
    wall_strips: Optional[dict[int, list[_Hit]]] = None
    timestamp_s: Optional[float] = None
    z_frames: dict[_Hit, int] = field(default_factory=dict)
    wall: Optional[_Wall] = None
    wall_hold: Optional[_Wall] = None
    turning: bool = False
    turn_memory: bool = False
    solid: Optional[bool] = None
    faces: frozenset[_Hit] = frozenset()
    pose: Optional[Pose2D] = None


class _MalformedDepth(ValueError):
    """A completed read whose shape or sample type violates the adapter contract."""


class DepthGuard:
    """Feed native optical-Z frames and tick watchdog between frames.

    Keep a surface sample per voxel. Match in metric space across voxel
    boundaries without collapsing different heights in the same column.
    """

    STRIP_M = .20
    CELL_M = .04
    MATCH_M = .08
    LAYER_M = .15
    Z_MATCH_M = .16
    LATERAL_BUFFER_M = .35
    LATERAL_CELL_M = .008  # Even a full voxel diagonal is below the link radius.
    LATERAL_LINK_M = .015
    VISIBLE_TRAVEL_M = .025
    CLIPPED_INWARD_MPS = .05
    VISIBLE_INWARD_MPS = .12
    WALL_GAP_M = .025
    WALL_RESIDUAL_M = .004

    def __init__(self, *, camera=None, elevator_h_m=None, intrinsics=None,
                 half_width_m=.56, min_height_m=.04, max_height_m=1.8,
                 warning_m=.5, max_depth_age_s=.25, d_min=.65, t_react=.25,
                 a_eff=.8, d_margin=.20, x_front_m=.32, visibility_margin_m=.15,
                 bottom_edge_rows=8, min_range_m=.25, max_range_m=5.,
                 max_unit_sanity_m=50., far_clip_m=None, min_corridor_coverage=.25,
                 min_sector_coverage=.10, locked_elevator_h_m=None, elevator_tol_m=.005,
                 require_elevator_feedback=False, require_calibrated=None,
                 use_numpy="auto", require_vectorized=None, synthetic=True):
        # elevator_h_m is the original constructor spelling for the fixed height.
        if locked_elevator_h_m is None:
            locked_elevator_h_m = .60 if elevator_h_m is None else elevator_h_m
        if _finite(locked_elevator_h_m):
            locked_elevator_h_m = _snap_elevator(float(locked_elevator_h_m))
        if _finite(elevator_h_m):
            elevator_h_m = _snap_elevator(float(elevator_h_m))
        if (not all(_finite(v) and v > 0 for v in
                    (half_width_m, min_height_m, max_height_m, warning_m, max_depth_age_s,
                     min_range_m, max_range_m, max_unit_sanity_m, min_corridor_coverage,
                     min_sector_coverage, locked_elevator_h_m))
                or not all(_finite(v) and v >= 0 for v in (visibility_margin_m, elevator_tol_m))
                or not isinstance(bottom_edge_rows, Integral) or isinstance(bottom_edge_rows, bool)
                or bottom_edge_rows < 0 or min_height_m > max_height_m
                or not min_range_m < max_range_m
                or max(min_corridor_coverage, min_sector_coverage) > 1
                or (far_clip_m is not None and (not _finite(far_clip_m) or far_clip_m <= 0))
                or (elevator_h_m is not None and elevator_h_m != locked_elevator_h_m)
                or not .60 <= locked_elevator_h_m <= .80
                or type(synthetic) is not bool or type(require_elevator_feedback) is not bool
                or any(v is not None and type(v) is not bool
                       for v in (require_calibrated, require_vectorized))
                or (type(use_numpy) is not bool and use_numpy != "auto")):
            raise ValueError("invalid guard configuration")
        self.synthetic = synthetic
        self.locked_elevator_h_m = float(locked_elevator_h_m)
        self.elevator_tol_m = float(elevator_tol_m)
        self.require_elevator_feedback = require_elevator_feedback
        self.require_calibrated = not synthetic if require_calibrated is None else require_calibrated
        self.require_vectorized = not synthetic if require_vectorized is None else require_vectorized
        self.camera = camera or chest_d435(self.locked_elevator_h_m)
        self._optical = self.camera.inverse()
        self.intrinsics = intrinsics
        self.x_blind_m = blind_zone_m(camera=self.camera, intrinsics=intrinsics)
        self._lower_slope = (self.x_blind_m - self.camera.translation[0]) / self.camera.translation[2]
        self.half_width_m = float(half_width_m)
        self._tracking_width = max(self.half_width_m+self.LATERAL_BUFFER_M, self.x_blind_m + warning_m)
        self.min_height_m, self.max_height_m = float(min_height_m), float(max_height_m)
        self.warning_m, self.max_depth_age_s = float(warning_m), float(max_depth_age_s)
        self.visibility_margin_m = float(visibility_margin_m)
        # Keep two forward steps of lead-in for multi-step confirmation.
        self._lateral_limit = self.x_blind_m + self.visibility_margin_m + 2*self.MATCH_M
        self.bottom_edge_rows = int(bottom_edge_rows)
        self.min_range_m, self.max_range_m = float(min_range_m), float(max_range_m)
        self.max_unit_sanity_m = float(max_unit_sanity_m)
        self.far_clip_m = far_clip_m
        self.min_corridor_coverage = float(min_corridor_coverage)
        self.min_sector_coverage = float(min_sector_coverage)
        self.x_front_m = float(x_front_m)
        self.braking = dict(d_min=d_min, t_react=t_react, a_eff=a_eff, d_margin=d_margin,
                            x_front_m=x_front_m)
        self._watermark_s = self._receipt_watermark_s = self._reset_after_s = -math.inf
        self._np = None
        if use_numpy is not False:
            try:
                import numpy
            except ImportError:
                pass
            else:
                self._np = numpy
        if self.require_vectorized and self._np is None:
            raise RuntimeError("DepthGuard requires NumPy vectorization, install NumPy and enable use_numpy")
        self.use_numpy = self._np is not None
        self._ray_cache = None
        self._lock = threading.RLock()
        self._generation = 0  # Live-to-stale watchdog transitions.
        self._reset_generation = 0
        self._clear_history()

    @property
    def _near(self):
        return self._tracks.near

    def _clear_history(self):
        self._tracks = _Tracks()
        self._history = deque(maxlen=8)
        self._watchdog_s = -math.inf
        self._had_depth = False
        self.latched = False
        self._last_s = None
        self._decision("FAULT_STALE_DEPTH", stopping_distance(0, **self.braking))

    def reset(self, confirmation, now_s=None):
        """Require external clearance and, in real mode, the trusted time of reset."""
        now_s = _clock(now_s) if now_s is not None else None
        if confirmation not in ("manual", "radar_clear", "reverse_verified"):
            raise ValueError("explicit clearance required")
        if not self.synthetic and now_s is None:
            raise ValueError("trusted reset timestamp required in real mode")
        if now_s is not None and (not _finite(now_s) or now_s < 0):
            raise ValueError("invalid reset time")
        with self._lock:
            retired = self._tracks, self._history
            self._reset_generation += 1
            self._reset_after_s = max(self._reset_after_s, self._watermark_s, self._watchdog_s,
                                      self._receipt_watermark_s,
                                      now_s if now_s is not None else -math.inf)
            self._clear_history()
        # Retire potentially large snapshots outside the watchdog lock.
        del retired

    def _decision(self, status, d_req, nearest=None):
        self._last = GuardDecision(status, d_req, nearest, self.latched, self.synthetic)
        return self._last

    def _stale(self, d_req):
        self.latched |= bool(self._near)
        return self._decision("FAULT_STALE_DEPTH", d_req)

    def watchdog(self, now_s):
        now_s = _clock(now_s)
        with self._lock:
            if math.isfinite(now_s) and now_s >= 0:
                self._watchdog_s = max(now_s, self._watchdog_s)
                self._receipt_watermark_s = max(now_s, self._receipt_watermark_s)
            if (self._last_s is None or not math.isfinite(now_s)
                    or not 0 <= now_s - self._last_s <= self.max_depth_age_s):
                # Invalidate a read spanning the expiry of a live lease once.
                # Polling an already expired lease must allow recovery.
                if self._last.status == "FAULT_STALE_DEPTH":
                    return self._last
                self._generation += 1
                return self._stale(self._last.d_req_m)
            return self._last

    def _covered(self, valid, expected):
        return (all(n and k >= n * self.min_sector_coverage for k, n in zip(valid, expected))
                and sum(valid) >= sum(expected) * self.min_corridor_coverage)

    def _sector(self, x, y):
        if (self.x_blind_m + .05 <= x <= min(self.max_range_m, 3.5)
                and abs(y) <= self.half_width_m):
            return 1 if abs(y) <= self.half_width_m/3 else (0 if y < 0 else 2)
        return None

    def _rays(self, intr):
        """Yield ray directions and expected ground sectors, irrespective of returns."""
        tx, ty, tz = self.camera.translation
        rx, ry, rz = self.camera.rotation
        cols = [(u+.5-intr.cx)/intr.fx for u in range(intr.width)]
        for v in range(intr.height):
            b = (v+.5-intr.cy)/intr.fy
            bx, by, bz = (r[1]*b+r[2] for r in (rx, ry, rz))
            for u, a in enumerate(cols):
                dx, dy, dz = rx[0]*a+bx, ry[0]*a+by, rz[0]*a+bz
                sector = self._sector(tx-tz*dx/dz, ty-tz*dy/dz) if dz < 0 else None
                yield v, u, dx, dy, dz, sector

    def _vector_rays(self, intr):
        # Concurrent reads may have different resolutions. Publish the
        # whole cache entry together and use the local snapshot.
        cache = self._ray_cache
        if cache is None or cache[0] != intr:
            np = self._np
            a = (np.arange(intr.width)+.5-intr.cx)/intr.fx
            b = (np.arange(intr.height)[:, None]+.5-intr.cy)/intr.fy
            rays = tuple(r[0]*a + r[1]*b + r[2] for r in self.camera.rotation)
            tx, ty, tz = self.camera.translation
            dx, dy, dz = rays
            with np.errstate(divide="ignore", invalid="ignore"):
                x, y = tx-tz*dx/dz, ty-tz*dy/dz
            band = ((dz < 0) & (x >= self.x_blind_m + .05) & (x <= min(self.max_range_m, 3.5))
                    & (np.abs(y) <= self.half_width_m))
            w = self.half_width_m/3
            sectors = [np.flatnonzero(band & s) for s in (y < -w, np.abs(y) <= w, y > w)]
            cache = self._ray_cache = intr, rays, sectors
        return cache[1], cache[2]

    @staticmethod
    def _unmask(data):
        # Even the scalar backend may be passed an integer MaskedArray.
        if hasattr(data, "dtype") and hasattr(data, "mask"):
            import numpy as np
            if np.ma.isMaskedArray(data):
                return data.astype(float, copy=False).filled(np.nan)
        return data

    def _scalar_hits(self, points, required, intr=None):
        """Count coverage only from optically possible measurements."""
        valid, expected = [0]*3, [0]*3
        total = good = n_low = n_high = 0
        low, high = 0., math.inf
        hits, clips, edges = {}, set(), {}
        lateral = {}
        wall_points = []
        # Unordered point clouds cannot prove that a surface extends to
        # the image border. For rasters, check adjacent pixels as they arrive.
        solid = True if intr else None
        columns = [None]*intr.width if intr else None
        occupied = set()
        nearest = None
        camera = intr or self.intrinsics or native_intrinsics(640, 480)
        tx, ty, tz = self.camera.translation
        for sample in self._rays(intr) if intr else points:
            total += 1
            if intr:
                row, col, dx, dy, dz, sector = sample
                if sector is not None:
                    expected[sector] += 1
                d = points[row][col]
                if d is None:
                    continue
                u, v = col + .5, row + .5
            else:
                x, y, z = sample
                if not all(map(_finite, (x, y, z))):
                    continue
                x, y, z = float(x), float(y), float(z)
                xo, yo, d = self._optical.apply((x, y, z))
            if type(d) is not float and (not isinstance(d, Real) or isinstance(d, bool)):
                raise _MalformedDepth("non-numeric depth")
            if not math.isfinite(d) or d <= 0:
                continue
            d = float(d)
            if self.far_clip_m is not None and math.isclose(d, self.far_clip_m, rel_tol=.001):
                continue
            if d > self.max_unit_sanity_m:
                n_high += 1
                high = min(high, d)
            else:
                n_low += 1
                low = max(low, d)
            if (not self.min_range_m <= d <= self.max_range_m or
                    (self.far_clip_m is not None and d >= self.far_clip_m)):
                continue
            if intr:
                x, y, z = tx+d*dx, ty+d*dy, tz+d*dz
            else:
                u = camera.cx + camera.fx*xo/d
                v = camera.cy + camera.fy*yo/d
                if not (-.25 <= z <= 3. and math.hypot(xo, yo, d) <= self.max_range_m*1.25):
                    continue
                sector = self._sector(x, y)
            # A close, off-image cloud return can still inhibit motion, but
            # cannot make an otherwise unsupported corridor look observed.
            if 0 <= u < camera.width and 0 <= v < camera.height:
                good += 1
                if sector is not None:
                    valid[sector] += 1
            if (x <= 0 or abs(y) > self._tracking_width
                    or not self.min_height_m <= z <= self.max_height_m):
                continue
            if intr and solid:
                above = columns[col]
                left = columns[col-1] if col else None
                if above and above[2] and (above[0] != row-1 or abs(d-above[1]) > .05):
                    solid = False
                if left and left[0] == row and left[2] and abs(d-left[1]) > .05:
                    solid = False
                in_band = (abs(y) <= self.half_width_m + self.LATERAL_BUFFER_M
                           and x <= self.x_blind_m and z > self.min_height_m + .01)
                if in_band:
                    occupied.add(col)
                columns[col] = row, d, in_band
            if not intr or (row % 6 == 0 and (col % 6 == 0 or
                    (col % 3 == 0 and row >= intr.height - 2*self.bottom_edge_rows))):
                wall_points.append(_Hit(x, y, z, u, v))
            cell = self._cell(x, y, z)
            if cell not in hits or z > hits[cell].z:
                hits[cell] = _Hit(x, y, z, u, v)
            if (v >= camera.height-self.bottom_edge_rows and
                    (cell not in edges or z < edges[cell].z)):
                edges[cell] = _Hit(x, y, z, u, v)
            if abs(y) > self.half_width_m:
                if (abs(y) <= self.half_width_m + self.LATERAL_BUFFER_M
                        and x <= self.x_blind_m + self.warning_m
                        and (x + z*self._lower_slope <= self._lateral_limit
                             or v >= camera.height-self.bottom_edge_rows)):
                    key = tuple(math.floor(a/self.LATERAL_CELL_M) for a in (x, y, z))
                    if key not in lateral or abs(y) < abs(lateral[key].y):
                        lateral[key] = _Hit(x, y, z, u, v)
                continue
            if nearest is None or x < nearest:
                nearest = x
            if (x <= required or x <= self.x_blind_m - z*self._lower_slope + self.visibility_margin_m
                    or v >= camera.height-self.bottom_edge_rows):
                clips.add(cell)
        sane = n_high < n_low or (n_high == n_low and (high+low)/2 <= self.max_unit_sanity_m)
        coverage = (self._covered(valid, expected) if intr else
                    min(valid) > 0 and good >= total*self.min_corridor_coverage)
        lower = tuple(h for key, h in edges.items() if h.z < hits[key].z - 1e-6)
        if intr and solid:
            solid = (bool(occupied) and max(occupied)-min(occupied)+1 == len(occupied)
                     and all(not h or not h[2] or h[0] == intr.height-1 for h in columns))
        return self._summarize(sane and coverage, hits, clips, nearest, lower, lateral,
                               tuple(wall_points), solid,
                               self._continuous_faces(points, intr, hits, lower, solid),
                               points if intr else None)

    def _vector_hits(self, data, required, intr=None):
        np = self._np
        if not isinstance(data, np.ndarray):
            if not intr:
                data = tuple(data)
                if not data:
                    return _Measurement(False, {})
            if any(v is not None and (not isinstance(v, Real) or isinstance(v, bool))
                   for row in data for v in row):
                raise _MalformedDepth("non-numeric depth")
            data = np.asarray(data, dtype=float)
        if data.ndim != 2 or data.dtype.kind not in "iuf" or (not intr and data.shape[1] != 3):
            raise _MalformedDepth("non-numeric depth")
        camera = intr or self.intrinsics or native_intrinsics(640, 480)
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            if intr:
                d = data
            else:
                xyz = np.asarray(data, dtype=float)
                x, y, z = xyz.T
                xo, yo, d = (xyz @ np.asarray(self._optical.rotation).T + self._optical.translation).T
                u, v = camera.cx + camera.fx*xo/d, camera.cy + camera.fy*yo/d
            valid = (d >= self.min_range_m) & (d <= self.max_range_m)
            positive = np.isfinite(d) & (d > 0)
            if self.far_clip_m is not None:
                background = np.isclose(d, self.far_clip_m, rtol=.001, atol=0.)
                positive &= ~background
                valid &= ~background & (d < self.far_clip_m)
            n = np.count_nonzero(positive)
            above = np.count_nonzero(positive & (d > self.max_unit_sanity_m))
            if not n or 2*above > n or (2*above == n and np.median(d[positive]) > self.max_unit_sanity_m):
                return _Measurement(False, {})
            if intr:
                rays, sectors = self._vector_rays(intr)
                coverage = self._covered([np.count_nonzero(valid.ravel()[s]) for s in sectors],
                                         [s.size for s in sectors])
                x, y, z = (t + d*r for t, r in zip(self.camera.translation, rays))
            else:
                valid &= ((z >= -.25) & (z <= 3.) &
                          (xo*xo + yo*yo + d*d <= (self.max_range_m*1.25)**2))
                visible = valid & (u >= 0) & (u < camera.width) & (v >= 0) & (v < camera.height)
                band = (visible & (x >= self.x_blind_m + .05) & (x <= min(self.max_range_m, 3.5))
                        & (np.abs(y) <= self.half_width_m))
                w = self.half_width_m/3
                coverage = (np.count_nonzero(visible) >= len(d) * self.min_corridor_coverage
                            and all((band & s).any() for s in (y < -w, np.abs(y) <= w, y > w)))
            mask = (valid & (x > 0) & (np.abs(y) <= self._tracking_width) &
                    (z >= self.min_height_m) & (z <= self.max_height_m))
        # In the lower frustum, a solid wall terminates at the floor or
        # image border. Check for breaks before voxel reduction and only
        # out to the bottom ray's ground intersection. Farther returns
        # can end at an unrelated edge elsewhere in the image.
        solid = None
        if intr and mask.any():
            band = (mask & (np.abs(y) <= self.half_width_m + self.LATERAL_BUFFER_M)
                    & (x <= self.x_blind_m))
            ends = band[:-1] & ~mask[1:] & (z[:-1] > self.min_height_m + .01)
            occupied = np.flatnonzero(band.any(axis=0))
            contiguous = bool(occupied.size and occupied[-1]-occupied[0]+1 == occupied.size)
            depth = d if d.dtype.kind == "f" else d.astype(float)
            with np.errstate(invalid="ignore"):
                solid = (contiguous and not ends.any() and
                         not (band[:-1] & mask[1:] & (np.abs(np.diff(depth, axis=0)) > .05)).any() and
                         not (band[:, :-1] & mask[:, 1:] & (np.abs(np.diff(depth, axis=1)) > .05)).any())
        indices = np.nonzero(mask)
        x, y, z = x[indices], y[indices], z[indices]
        if not x.size:
            return _Measurement(coverage, {})
        if intr:
            u, v = indices[1] + .5, indices[0] + .5
        else:
            u, v = u[indices], v[indices]
        ix = np.floor(x/self.CELL_M).astype(int)
        iy = np.floor(y/self.CELL_M).astype(int)
        iz = np.floor(z/self.LAYER_M).astype(int)
        # Pack only for the vector reduction. Use the actual spans so rows
        # cannot overlap even with a non-default range or calibrated camera.
        cells = ((ix * (np.ptp(iy)+1) + iy) * (np.ptp(iz)+1) + iz)
        corridor = np.abs(y) <= self.half_width_m
        nearest = float(x[corridor].min()) if corridor.any() else None
        clip = ((x <= required) | (x <= self.x_blind_m - z*self._lower_slope + self.visibility_margin_m)
                | (v >= camera.height-self.bottom_edge_rows))
        keys, bins = np.unique(cells, return_inverse=True)
        top = np.full(keys.size, -np.inf)
        np.maximum.at(top, bins, z)
        choose = np.flatnonzero(z == top[bins])
        unique = choose[np.unique(bins[choose], return_index=True)[1]]
        clipped = np.zeros(keys.size, dtype=bool)
        clipped[bins[corridor & clip]] = True
        hits, clips = {}, set()
        for k in unique:
            key = int(ix[k]), int(iy[k]), int(iz[k])
            hits[key] = _Hit(float(x[k]), float(y[k]), float(z[k]), float(u[k]), float(v[k]))
            if clipped[bins[k]]:
                clips.add(key)
        # Preserve the lowest bottom-row return as well. Even a separation
        # smaller than one vertical layer can span the blind-zone boundary.
        edge = np.flatnonzero(v >= camera.height-self.bottom_edge_rows)
        low = np.full(keys.size, np.inf)
        np.minimum.at(low, bins[edge], z[edge])
        choose = edge[(z[edge] == low[bins[edge]]) & (z[edge] < top[bins[edge]] - 1e-6)]
        lower = tuple(_Hit(float(x[k]), float(y[k]), float(z[k]), float(u[k]), float(v[k]))
                      for k in choose[np.unique(bins[choose], return_index=True)[1]])
        # Retain true minimum |y| before the top-of-voxel reduction can
        # shift the apparent inner edge of a stationary oblique face.
        outside = np.flatnonzero(~corridor & (np.abs(y) <= self.half_width_m + self.LATERAL_BUFFER_M)
                                 & (x <= self.x_blind_m + self.warning_m)
                                 & ((x + z*self._lower_slope <= self._lateral_limit)
                                    | (v >= camera.height-self.bottom_edge_rows)))
        lateral = {}
        if outside.size:
            lx, ly, lz = (np.floor(a[outside]/self.LATERAL_CELL_M).astype(int) for a in (x, y, z))
            cells = (lx * (np.ptp(ly)+1) + ly) * (np.ptp(lz)+1) + lz
            keys, bins = np.unique(cells, return_inverse=True)
            inner = np.full(keys.size, np.inf)
            np.minimum.at(inner, bins, np.abs(y[outside]))
            choose = np.flatnonzero(np.abs(y[outside]) == inner[bins])
            for i in choose[np.unique(bins[choose], return_index=True)[1]]:
                k = outside[i]
                key = int(lx[i]), int(ly[i]), int(lz[i])
                lateral[key] = _Hit(float(x[k]), float(y[k]), float(z[k]), float(u[k]), float(v[k]))
        # Grazing rays can span several centimetres horizontally. Keep
        # enough columns to follow a vertical face at 25 mm spacing.
        if intr:
            dense = (indices[0] >= intr.height - 2*self.bottom_edge_rows) & (indices[1] % 3 == 0)
            sample = np.flatnonzero((indices[0] % 6 == 0) & ((indices[1] % 6 == 0) | dense))
        else:
            sample = range(x.size)
        wall_points = tuple(_Hit(float(x[k]), float(y[k]), float(z[k]), float(u[k]), float(v[k]))
                            for k in sample)
        return self._summarize(coverage, hits, clips, nearest, lower, lateral, wall_points, solid,
                               self._continuous_faces(data, intr, hits, lower, solid),
                               data if intr else None)

    def _cell(self, x, y, z):
        return math.floor(x/self.CELL_M), math.floor(y/self.CELL_M), math.floor(z/self.LAYER_M)

    @staticmethod
    def _trace_up(data, intr, h, limit):
        """Follow one connected surface up to a gap, side exit or row limit."""
        row, col = int(h.v), int(h.u)
        depth = float(data[row][col])
        while row > limit:
            for u in (col, col-1, col+1):
                if 0 <= u < intr.width:
                    d = data[row-1][u]
                    if d is not None and abs(float(d)-depth) < .01:
                        depth, col = float(d), u
                        break
            else:
                break
            row -= 1
            if col == 0 or col == intr.width-1:
                break
        return row, col, depth

    def _continuous_faces(self, data, intr, hits, lower, solid):
        """Find clipped face samples even when another object breaks the raster.

        Include interior samples too, since yaw can put them below the
        last row in the next frame. At silhouettes the face can move one
        column between consecutive rows. A detached plate has no such path.
        """
        if not intr or solid:
            return frozenset()
        first = intr.height - self.bottom_edge_rows
        faces = set()
        for h in (*hits.values(), *lower):
            row = int(h.v)
            limit = max(0, min(row, first)-11)
            top, col, _ = self._trace_up(data, intr, h, limit)
            # A post can exit through the side before the full trace.
            # Require a connected step even at the image boundary.
            if (top == limit and row >= 11) or (top < row and col in (0, intr.width-1)):
                faces.add(h)
        return frozenset(faces)

    def _summarize(self, valid, hits, clips, nearest, lower, lateral, wall_points, solid, faces,
                   depth_m):
        # Preserve early braking for low leading edges. A visible vertical
        # face also stops immediately. Both undergo the same loss test.
        # A high return counts only through contiguous vertical layers.
        # An overhang across empty space gives no support to a low object.
        supported = {key for key, h in hits.items() if h.z >= .40}
        for key in sorted(hits.keys() - supported, key=lambda k: -hits[k].z):
            ix, iy, iz = key
            if any(above in supported and hits[above].z - hits[key].z <= self.Z_MATCH_M
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                   for above in ((ix+dx, iy+dy, iz), (ix+dx, iy+dy, iz+1))):
                supported.add(key)
        return _Measurement(valid, hits, bool(clips - supported), bool(clips), nearest, lower,
                            tuple(self._clusters(lateral)), wall_points, solid, faces, depth_m)

    def _clusters(self, cells):
        """Use buckets for lookup only. Every link needs a measured 3-D neighbour."""
        radius = self.LATERAL_LINK_M
        buckets = {}
        for h in cells.values():
            key = math.floor(h.x/radius), math.floor(h.y/radius), math.floor(h.z/radius)
            buckets.setdefault(key, []).append(h)
        while buckets:
            key, group = buckets.popitem()
            edge = group.pop()
            if group:
                buckets[key] = group
            pending = [(key, edge)]
            points = [edge]
            sx, sy, sz = edge.x, edge.y, edge.z
            while pending:
                (x, y, z), h = pending.pop()
                for i in (x-1, x, x+1):
                    for j in (y-1, y, y+1):
                        for k in (z-1, z, z+1):
                            neighbor = (i, j, k)
                            group = buckets.get(neighbor)
                            if not group:
                                continue
                            for n in range(len(group)-1, -1, -1):
                                point = group[n]
                                if math.hypot(h.x-point.x, h.y-point.y, h.z-point.z) > radius + 1e-12:
                                    continue
                                group.pop(n)
                                pending.append((neighbor, point))
                                points.append(point)
                                sx += point.x
                                sy += point.y
                                sz += point.z
                                if abs(point.y) < abs(edge.y):
                                    edge = point
                            if not group:
                                del buckets[neighbor]
            count = len(points)
            yield _Cluster((sx/count, sy/count, sz/count), edge, tuple(points))

    def _side_exit(self, old, delta, x, y, intr, remembered):
        """Project T_camera_base @ T_current_previous @ point_previous."""
        xo, yo, zo = self._optical.apply((x, y, old.z))
        if zo <= self.min_range_m:
            return None
        u, v = intr.cx + intr.fx*xo/zo, intr.cy + intr.fy*yo/zo
        if v >= intr.height - self.bottom_edge_rows or 0 <= u < intr.width:
            return None
        if not remembered:
            if abs(delta.yaw_rad) <= 1e-4 or not 0 <= old.u < intr.width:
                return None
            # Translation plus a tiny yaw must not impersonate a turn.
            # Require rotation alone to carry the point over the same edge.
            rx, _, rz = self._optical.apply((x-delta.x_m, y-delta.y_m, old.z))
            if rz <= self.min_range_m:
                return None
            rotated_u = intr.cx + intr.fx*rx/rz
            if (u < 0 and rotated_u >= 0) or (u >= intr.width and rotated_u < intr.width):
                return None
        return _Hit(x, y, old.z, u, v)

    def _corner_exit(self, old, u, yaw, intr):
        """Prove a border pixel leaves through its side before the bottom."""
        left = old.u == .5 and u < 0
        right = old.u == intr.width-.5 and u >= intr.width
        if not (left or right) or not math.isfinite(u):
            return False
        # The signed lower-frustum plane is (height-cy)*Z - fy*Y.
        # At fixed base height, its horizontal distance bounds a safe
        # yaw arc: the chord is always shorter than the arc. This also
        # works for the last pixel with no neighbouring post samples.
        _, ry, rz = self._optical.rotation
        _, vertical, depth = self._optical.apply((old.x, old.y, old.z))
        bottom = intr.height-intr.cy
        margin = bottom*depth - intr.fy*vertical
        rate = math.hypot(old.x, old.y) * math.hypot(
            bottom*rz[0] - intr.fy*ry[0], bottom*rz[1] - intr.fy*ry[1])
        if margin <= 0 or not rate:
            return False
        angle = math.copysign(min(abs(yaw), margin/rate), yaw)
        c, s = math.cos(angle), math.sin(angle)
        xo, _, zo = self._optical.apply((c*old.x-s*old.y, s*old.x+c*old.y, old.z))
        if zo <= self.min_range_m:
            return False
        probe = intr.cx + intr.fx*xo/zo
        return probe < 0 if left else probe >= intr.width

    def _wall_patch(self, points, intr):
        """Fit a connected vertical face and its optional horizontal top.

        A slice through a box below its top is a straight line in XY. Its
        perpendicular distance to the base is invariant under pure yaw.
        Reject mixed surfaces, holes in a face and detached overhangs.
        """
        if not points:
            return None
        # _wall_view supplies a Z-sorted, vertically connected group.
        low, top = points[0].z, points[-1].z
        face = [h for h in points if h.z < top - .001]
        normal = distance = None
        residual = 0.
        if len(face) >= 2:
            # Orthogonal least squares: the major axis of the centred
            # XY covariance is the tangent. Using all samples avoids
            # amplifying millimetre depth rounding at the endpoints.
            cx = sum(h.x for h in face)/len(face)
            cy = sum(h.y for h in face)/len(face)
            xx = xy = yy = 0.
            for h in face:
                dx, dy = h.x-cx, h.y-cy
                xx += dx*dx
                xy += dx*dy
                yy += dy*dy
            tangent = .5 * math.atan2(2*xy, xx-yy)
            nx, ny = math.sin(tangent), -math.cos(tangent)
            along = [h.y*nx-h.x*ny for h in face]
            if max(along)-min(along) > self.MATCH_M:
                if cx*nx+cy*ny < 0:
                    nx, ny = -nx, -ny
                distance = cx*nx+cy*ny
                normal = math.atan2(ny, nx)
                residual = max(abs(h.x*nx+h.y*ny-distance) for h in face)
                if (distance <= self.x_front_m or residual > self.WALL_RESIDUAL_M or
                        any(h.x*nx+h.y*ny-distance < -self.WALL_RESIDUAL_M for h in points)):
                    return None
        # A very close low wall can show only a sliver of the top. Check
        # continuity in both the image and the observed height interval.
        ordered = sorted(points, key=lambda h: h.u)
        if any(b.u-a.u > intr.width*.11 for a, b in zip(ordered, ordered[1:])):
            return None
        roof = [h for h in ordered if h.z >= top - .001]
        if normal is None:
            # An unresolved vertical edge must adjoin the observed top.
            if (top-low > self.Z_MATCH_M or
                    any(not any(math.hypot(n.x-h.x, n.y-h.y) <= self.MATCH_M for n in roof)
                        for h in face)):
                return None
        radii = [math.hypot(h.x, h.y) for h in roof]
        return _Wall(normal, distance, low, top, min(h.v for h in points),
                     roof[0].u, roof[-1].u, min(radii), max(radii), residual)

    def _wall_view(self, strips, intr):
        """Index the visible surface for bounded, lazily fitted local patches."""
        cache = {}

        def patch(x, y, z, radius=.21):
            # Allow overlap for yaw estimation at grazing incidence.
            # Actual vertical support is tested within 5 cm of the query.
            key = round(x/.05), round(y/.05), radius
            if key not in cache:
                cx, cy = key[0]*.05, key[1]*.05
                i = math.floor(cy/self.STRIP_M)
                points = [h for j in range(i-2, i+3) for h in strips.get(j, ())
                          if math.hypot(h.x-cx, h.y-cy) <= radius]
                # A detached overhang in the same XY footprint must not
                # contaminate the plane of the lower, connected surface.
                groups = []
                for point in sorted(points, key=lambda h: h.z):
                    if not groups or point.z - groups[-1][-1].z > self.Z_MATCH_M + 1e-9:
                        groups.append([])
                    groups[-1].append(point)
                cache[key] = [(g[0].z, g[-1].z, self._wall_patch(g, intr)) for g in groups]
            groups = cache[key]
            if not groups:
                return None
            low, top, wall = min(groups, key=lambda row: max(row[0]-z, z-row[1]))
            return wall if low-self.Z_MATCH_M <= z <= top+self.Z_MATCH_M else None
        return patch

    def _wall_turn(self, hits, strips, intr, delta, speed, tracks, prior):
        """Estimate yaw from a local face. Only local support can excuse a loss."""
        before = prior.wall
        was_turning = prior.turning or prior.turn_memory
        solid = prior.solid and tracks.solid
        same_sliver = False
        sliver_turn = False
        stationary = False
        if hits and speed == 0.:
            # Each reader owns its fit caches. Published strip indexes are read-only.
            tracks.wall_strips = strips
            patch = self._wall_view(strips, intr)
            previous = (self._wall_view(prior.wall_strips, intr)
                        if prior.wall_strips else None)
            # Try both flanks and the nearest point as well as the centre.
            # Near a grazing angle an entire wall can have the same Y,
            # and only its near end overlaps the previous field of view.
            ordered = sorted(hits, key=lambda h: h.y)
            n = len(ordered)
            for h in (ordered[n//2], ordered[n//5], ordered[-1-n//5], ordered[0],
                      ordered[-1], min(ordered, key=lambda p: p.x*p.x+p.y*p.y)):
                after = patch(h.x, h.y, h.z)
                if after is None:
                    continue
                if tracks.wall is None or tracks.wall.normal is None:
                    tracks.wall = after
                if previous is None:
                    if after.normal is not None:
                        break
                    continue
                x, y = delta.inverse().apply((h.x, h.y)) if delta is not None else (h.x, h.y)
                local = previous(x, y, h.z)
                ok, motion = self._patch_turn(local, after, intr, delta, was_turning, solid=solid)
                if ok:
                    if local.normal is not None and after.normal is not None:
                        tracks.wall = after
                        return True, motion, patch, False
                    # A sliver may move by a pixel even on a stationary
                    # wall. Defer it until all resolved patches have voted.
                    sliver_turn = True
                    continue
                if delta is not None or local is None or abs(after.top-local.top) > .002:
                    continue
                # A turn and a pause can select different parts of the wall.
                # Compare the same patch in both frames, including its top.
                if (local.normal is not None and after.normal is not None
                        and abs(math.remainder(after.normal-local.normal, math.tau)) <= .003
                        and abs(after.distance-local.distance) <= .002):
                    tracks.wall = after
                    stationary = True
                # Remember a sweep across an unchanged horizontal top. The
                # pause itself grants none of the loss exceptions for yaw.
                if (solid and was_turning and local.normal is None and after.normal is None
                        and local.left == after.left and local.right == after.right
                        and abs(local.low-after.low) <= .002
                        and abs(local.min_radius-after.min_radius) <= .001
                        and abs(local.max_radius-after.max_radius) <= .001):
                    same_sliver = True
            if sliver_turn and not stationary:
                return True, delta, patch, False
        tracks.turn_memory = same_sliver
        if (not hits and speed == 0. and prior.solid and prior.turning and before
                and before.normal is None and before.v >= intr.height*.78
                and before.top-before.low < .002
                and (before.right < intr.width*.5 or before.left > intr.width*.5)):
            tracks.wall_hold = before
        return False, delta, None, stationary or same_sliver

    def _patch_turn(self, before, after, intr, delta, was_turning, *, solid=False):
        if (before is None or after is None or
                (delta is not None and (math.hypot(delta.x_m, delta.y_m) > 1e-9 or
                                        abs(delta.yaw_rad) <= 1e-4))):
            return False, delta
        if (abs(after.top-before.top) > .002 and
                min(after.v, before.v) > self.bottom_edge_rows):
            return False, delta
        if before.normal is not None and after.normal is not None:
            turn = math.remainder(after.normal-before.normal, math.tau)
            # With no pose, a change in range is evidence of translation.
            # Allow millimetre rounding only when the fit shows scatter.
            scatter = before.residual + after.residual
            tolerance = min(.005, 1e-5 + 6*scatter)
            # At shallow yaw, a quantized face can fit a line very tightly
            # yet shift its fitted range by up to one depth increment.
            if solid and scatter > 1e-6:
                tolerance = max(tolerance, .001)
            if abs(after.distance-before.distance) > tolerance:
                return False, delta
            if delta is not None:
                return abs(turn-delta.yaw_rad) <= .012, delta
            if 1e-4 < abs(turn) <= math.radians(10) + .012:
                return True, SE2(0., 0., turn)
            return False, delta
        # No resolvable vertical face in one view. A horizontal top must
        # overlap in bearing and radius, at a compatible height. A lone
        # sample can continue an established sweep but cannot establish one.
        overlap = (max(before.left, after.left) <= min(before.right, after.right)
                   and max(before.min_radius, after.min_radius) <=
                   min(before.max_radius, after.max_radius) + self.CELL_M)
        wide = max(before.span, after.span) >= intr.width*.16
        # Losing the low edge alone is never evidence that a turn began.
        changing = (before.left != after.left or before.right != after.right or
                    after.low < before.low - 1e-6 or
                    (was_turning and after.low > before.low + 1e-6) or
                    abs(before.max_radius-after.max_radius) > .001 or
                    abs(before.min_radius-after.min_radius) > .001)
        return overlap and (wide or was_turning) and (delta is not None or changing), delta

    def _on_sloping_face(self, p, flank):
        """Interpolate only between linked samples of one prior component."""
        for x0, y0, z0, parent in flank:
            if x0 >= p.x:
                continue
            for x1, y1, z1, other in flank:
                if x1 <= p.x or other != parent:
                    continue
                if math.hypot(x1-x0, y1-y0, z1-z0) > self.LATERAL_LINK_M:
                    continue
                expected_y = y0 + (p.x-x0)*(y1-y0)/(x1-x0)
                if abs(expected_y-p.y) <= .002:
                    return True
        return False

    def _static_surface(self, previous, delta, dx, *, raster=False):
        """Index the prior exterior in the current base frame, across all parents."""
        cell = self.LATERAL_CELL_M
        index = {}
        for parent, tr in enumerate(previous):
            for q in tr.cluster.points:
                x, y = delta.apply((q.x, q.y)) if delta is not None else (q.x-dx, q.y)
                key = math.floor(x/cell), math.floor(y/cell), math.floor(q.z/cell)
                index.setdefault(key, []).append((x, y, q.z, parent))

        def present(p):
            a, b, c = math.floor(p.x/cell), math.floor(p.y/cell), math.floor(p.z/cell)
            front_face = inner_face = False
            flank = []
            for i in (a, a-1, a+1):
                for j in (b, b-1, b+1):
                    for k in (c, c-1, c+1):
                        for x, y, z, parent in index.get((i, j, k), ()):
                            if abs(p.x-x) > cell or abs(p.y-y) > cell or abs(p.z-z) > cell:
                                continue
                            if p.x >= x-.002 and abs(p.y) >= abs(y)-.002:
                                return True
                            if raster:
                                # Perspective can reveal a pixel between the
                                # samples on two known faces of a box corner.
                                front_face |= abs(p.x-x) <= .002
                                inner_face |= abs(p.y-y) <= .002
                                # Resampling an angled end face advances on
                                # one axis while receding on the other.
                                if (x-p.x)*(abs(y)-abs(p.y)) < 0:
                                    flank.append((x, y, z, parent))
            return (front_face and inner_face) or (len(flank) >= 2 and self._on_sloping_face(p, flank))
        return present

    @staticmethod
    def _front_edge(points):
        """Innermost sample on the exposed front, allowing for depth rounding."""
        x = min(p.x for p in points)
        return min((p for p in points if p.x <= x+.002), key=lambda p: abs(p.y))

    def _lateral_loss(self, clusters, hits, delta, intr, t, speed, required, tracks, prior):
        """Associate exterior components and propagate motion through merges and splits."""
        horizon = self.braking["t_react"] + abs(speed)/self.braking["a_eff"]
        braking_limit = required + self.visibility_margin_m
        reaction_limit = required + min(self.visibility_margin_m, abs(speed)*self.braking["t_react"])
        previous = prior.approaches
        approaches = tracks.approaches
        if not previous and not prior.lower_depth:
            approaches.extend(_Approach(c.edge, t, c, c.edge) for c in clusters)
            return False

        # Search locally even in a frame full of isolated returns. Use
        # separate indexes for centre matches and edge support at splits.
        def bucket(x, y):
            return math.floor(x/self.MATCH_M), math.floor(y/self.MATCH_M)

        def neighbors(index, x, y):
            a, b = bucket(x, y)
            for i in (a-1, a, a+1):
                for j in (b-1, b, b+1):
                    yield from index.get((i, j), ())

        def project(point):
            if delta is None:
                return point
            return _Hit(*delta.apply((point.x, point.y)), point.z, point.u, point.v)

        # Prefer independent centre tracks. A centre can jump by more than
        # MATCH_M during a merge, so use the component's actual occupied
        # voxels to recover any unmatched parents or children below.
        predicted = [project(tr.moving_edge or tr.cluster.edge) for tr in previous]
        parents = [[] for _ in clusters]
        children = [[] for _ in previous]

        def link(i, j):
            parents[j].append(i)
            children[i].append(j)

        # An unchanged centre wins every distance tie with a nonzero
        # displacement. Remove these pairs before searching neighbours.
        exact = {c.center: j for j, c in enumerate(clusters)}
        unmatched = []
        for i, track in enumerate(previous):
            x, y, z = track.cluster.center
            if delta is not None:
                x, y = delta.apply((x, y))
            j = exact.get((x, y, z))
            if j is not None and not parents[j]:
                link(i, j)
            else:
                unmatched.append((i, x, y, z))

        centers = {}
        for j, cluster in enumerate(clusters):
            if not parents[j]:
                centers.setdefault(bucket(*cluster.center[:2]), []).append(j)
        # Preserve greedy nearest-first ordering without a single large
        # sort holding the GIL. Only one proposal per track is in the heap.
        proposals = []
        for i, x, y, z in unmatched:
            choices = []
            for j in neighbors(centers, x, y):
                cx, cy, cz = clusters[j].center
                if (y*cy > 0 and abs(cx-x) <= self.MATCH_M and abs(cy-y) <= self.MATCH_M
                        and abs(cz-z) <= self.Z_MATCH_M):
                    choices.append((math.hypot(cx-x, cy-y, cz-z), j))
            if choices:
                choices.sort(reverse=True)
                distance, j = choices.pop()
                heapq.heappush(proposals, (distance, i, j, choices))
        while proposals:
            _, i, j, choices = heapq.heappop(proposals)
            if not parents[j]:
                link(i, j)
            elif choices:
                distance, j = choices.pop()
                heapq.heappush(proposals, (distance, i, j, choices))

        # At 30 Hz neighbouring exterior objects can be closer than the
        # centre match radius. Require direct support at the old edge for a
        # merge, or at the new edge for a split, after ego compensation.
        dx = speed*(t-prior.timestamp_s) if delta is None else 0.
        ego_dx = abs(delta.x_m) if delta is not None else abs(dx)
        static_surface = None

        def prior_clearance(p):
            """Zero for a known surface, positive for proven space, None if unresolved."""
            # A voxel link may span two objects or miss a stationary face.
            # Reproject onto the original rays near the bottom edge. Only
            # count free space if all rays bracketing the point were clear.
            if not prior.lower_depth or tracks.turning:
                return None
            x, y = delta.inverse().apply((p.x, p.y)) if delta is not None else (p.x+dx, p.y)
            xo, yo, zo = self._optical.apply((x, y, p.z))
            if zo <= self.min_range_m:
                return None
            u, v = intr.cx + intr.fx*xo/zo, intr.cy + intr.fy*yo/zo
            col, row = math.floor(u-.5), math.floor(v-.5)-intr.height
            if not (0 <= col < intr.width-1 and -len(prior.lower_depth) <= row < -1):
                return None
            clearance = math.inf
            for line in (prior.lower_depth[row], prior.lower_depth[row+1]):
                if len(line) != intr.width:
                    return None
                for d in line[col:col+2]:
                    if (not _finite(d) or not self.min_range_m <= d <= self.max_range_m
                            or (self.far_clip_m is not None and d >= self.far_clip_m)):
                        clearance = None
                    elif abs(float(d)-zo) <= self.WALL_RESIDUAL_M:
                        return 0.
                    elif d < zo:
                        clearance = None
                    elif clearance is not None:
                        clearance = min(clearance, float(d)-zo)
            return clearance

        def static(p):
            nonlocal static_surface
            observed = prior_clearance(p)
            if observed is not None:
                return observed == 0.
            if static_surface is None:
                static_surface = self._static_surface(previous, delta, dx,
                                                      raster=prior.solid is not None)
            return static_surface(p)

        # At the bottom row the intersection advances along the surface
        # even after projecting the old point into the current base frame.
        # Use elapsed displacement for both recovery and direct support.
        def gate(tr):
            seen_s = prior.timestamp_s if tr.missing_since_s is None else tr.missing_since_s
            advance = tr.inward_mps*(t-seen_s)
            x_tol = min(self.MATCH_M, max(self.LATERAL_LINK_M,
                                          ego_dx + tr.missing_ego_dx + self.LATERAL_CELL_M))
            y_tol = min(self.MATCH_M, max(abs(advance) + self.CELL_M, x_tol))
            return x_tol, y_tol, advance, seen_s

        gates = [gate(tr) for tr in previous]

        def overlaps(p, q, i):
            x_tol, y_tol, _, _ = gates[i]
            return (abs(p.x-dx-q.x) <= x_tol and
                    abs(p.y-q.y) <= y_tol and abs(p.z-q.z) <= self.CELL_M)

        def inward_step(old, edge, cluster):
            # Compare in the current frame, never between raw image minima.
            # A rotating face can expose a new minimum while the old one
            # is still on that same face. That is not object translation.
            step = abs(old.y) - abs(edge.y)
            if step <= .001:
                return False
            if not speed and delta is None:
                # Unresolved pure yaw preserves range. Require independent
                # radial closure before inferring an inward crossing.
                return (not tracks.turning and
                        math.hypot(old.x, old.y) - math.hypot(edge.x, edge.y) > .001)
            if delta is not None and abs(delta.yaw_rad) > 1e-4:
                if tracks.turning and prior.solid and tracks.solid:
                    return False
                # Yaw exposes a fresh strip of wall at the corridor cutoff.
                # That strip was inside the corridor in the preceding view.
                if tracks.turning and abs(delta.inverse().apply((edge.x, edge.y))[1]) <= self.half_width_m:
                    return False
                if any(math.hypot(p.x-old.x, p.y-old.y, p.z-old.z) <= self.LATERAL_CELL_M
                       for p in cluster.points):
                    return False
            return True

        def check_step(old, edge, cluster, seen_s, *, require_clearance=False):
            nonlocal provisional, free_space, closing_rate
            # On an oblique face the bottom intersection can slide outward
            # as the base advances. Four clear rays independently prove motion.
            clipped = not tracks.turning and edge.v >= intr.height-1
            clearance = prior_clearance(edge) if clipped else None
            if not clearance and (require_clearance or not inward_step(old, edge, cluster)):
                return False
            # A single verified step may be the last chance to brake. Use
            # the actual observation interval, even after a missed frame.
            if clipped:
                dt = max(t-seen_s, 1e-6)
                apparent_rate = max(0., abs(old.y)-abs(edge.y)) / dt
                rate = max(apparent_rate, (clearance or 0.) / dt)
                if abs(edge.y)-rate*horizon <= self.half_width_m + self.CELL_M:
                    if clearance:
                        free_space = True
                        # Clearance bounds reachability, not lateral displacement
                        # for the next frame's constituent association gate.
                        closing_rate = max(closing_rate, rate)
                    if edge.x <= reaction_limit and (clearance or rate >= self.VISIBLE_INWARD_MPS):
                        provisional = True
            return True

        def outward_slide(old, p, tr):
            # Allow for the motion of the clipping intersection along the
            # face, including the travel during a missed observation.
            return (p.v >= intr.height-1 and
                    abs(p.y)-abs(old.y) <= ego_dx + tr.missing_ego_dx + .002 and
                    prior_clearance(p))

        uncertain_splits = set()

        def recover(unmatched, components, merging):
            if not unmatched:
                return
            index = {}
            for j, component in enumerate(components):
                for point in component.points:
                    p = point if merging else project(point)
                    index.setdefault(bucket(p.x, p.y), []).append((j, p))
            for i, edge in unmatched:
                x = edge.x-dx if merging else edge.x+dx
                matches = {j for j, p in neighbors(index, x, edge.y)
                           if (overlaps(edge, p, i) if merging else overlaps(p, edge, j))}
                if (not merging and not matches and edge.v >= intr.height-1
                        and any(p.u in (.5, intr.width-.5) for p in clusters[i].points)
                        and any(0. <= p.x-x <= self.visibility_margin_m
                                and math.hypot(p.y-edge.y, p.z-edge.z) <= self.MATCH_M
                                for _, p in neighbors(index, x+self.visibility_margin_m/2, edge.y))):
                    # A corner clipped on two sides can be the exposed
                    # front of a surface just behind it, at the same
                    # height and lateral position in the visibility margin.
                    uncertain_splits.add(i)
                for j in sorted(matches):
                    if merging:
                        link(i, j)
                    else:
                        link(j, i)

        recover([(i, p) for i, p in enumerate(predicted) if not children[i]], clusters, True)
        recover([(j, c.edge) for j, c in enumerate(clusters) if not parents[j]],
                (tr.cluster for tr in previous), False)

        continued = set()
        for j, cluster in enumerate(clusters):
            edge = cluster.edge
            sources = parents[j]
            provisional = free_space = False
            closing_rate = 0.
            if not sources:
                # A newly visible edge has no displacement estimate, but
                # the previous image can still prove entry into free space.
                if prior.lower_depth:
                    check_step(edge, edge, cluster, prior.timestamp_s, require_clearance=True)
                # Protect loss even at an unresolved split. An isolated
                # entry triggers the brake immediately, including at a side.
                step = free_space and j not in uncertain_splits
                tracks.lateral_hold |= provisional and step
                approaches.append(_Approach(edge, prior.timestamp_s if step else t,
                                            cluster, edge, int(step),
                                            moving_edge=edge if free_space else None,
                                            provisional=provisional, free_space=free_space))
                continue

            # The merged minimum can belong to a stationary neighbour. An
            # outward jump on re-splitting is not proof of a reversal.
            shared = len(sources) > 1 or any(len(children[i]) > 1 for i in sources)
            lineage = [previous[i] for i in sources]
            # A merge can occur on the very first step. Never substitute
            # the merged minimum for an unconfirmed constituent's anchor.
            candidates = [(project(tr.anchor), tr.started_s) for tr in lineage]
            anchor, started_s = max(candidates, key=lambda pair: abs(pair[0].y))
            inner = min([edge] + [project(tr.inner) for tr in lineage], key=lambda h: abs(h.y))
            steps = max(tr.inward_steps for tr in lineage)
            # Continue the moving constituent inside a fused component.
            # A stationary neighbour may outlive it without ever splitting
            # back out. Its centre alone cannot prove continued visibility.
            moving_edge = None
            best_steps = 0
            for i in sources:
                tr = previous[i]
                if len(sources) == 1 and tr.moving_edge is None and not tr.approaching:
                    continue
                old = predicted[i]
                unchanged = not tr.inward_steps and tr.moving_edge is None and any(
                        abs(old.x-dx-p.x) <= .002 and abs(old.y-p.y) <= .002
                        and abs(old.z-p.z) <= self.LATERAL_CELL_M for p in cluster.points)
                if unchanged and not prior.lower_depth:
                    # A new bridge between unchanged edges is not translation.
                    continue
                # Gate implausible jumps to a neighbour, allowing for noisy
                # one-frame velocities. Measure travel at the innermost
                # supported edge, even when another pixel fits the prediction.
                _, _, advance, seen_s = gates[i]
                expected = abs(old.y) - advance
                slack = max(self.LATERAL_LINK_M, .5*abs(advance) + self.LATERAL_CELL_M)
                # Compare the clipping intersection in the two camera
                # views, separately from the ego-compensated prediction.
                observed = tr.moving_edge or tr.cluster.edge

                def supports(p):
                    if not overlaps(old, p, i):
                        return False
                    if (prior.lower_depth and observed.v >= intr.height-1 and p.v < intr.height-1
                            and p.x > observed.x + self.WALL_RESIDUAL_M):
                        # A pixel behind the last-row intersection may
                        # belong to the stationary object left in a merge.
                        return bool(prior_clearance(p))
                    if abs(p.y) > abs(old.y)+.01 or (
                            tr.inward_mps > 0 and abs(abs(p.y)-expected) > slack):
                        return outward_slide(old, p, tr)
                    return not static(p)

                support = min((p for p in cluster.points if supports(p)),
                              key=lambda p: (abs(p.y), p.x, -p.v), default=None)
                stepped = support is not None and check_step(
                    old, support, cluster, seen_s, require_clearance=unchanged)
                if support is None and tr.guard_loss:
                    # A quantized edge may repeat exactly. Require direct
                    # support at the constituent without counting a new step.
                    # A stationary neighbour may occupy the same bottom
                    # pixel after loss. Check compensated proximity first.
                    support = min((p for p in cluster.points if abs(old.x-dx-p.x) <= .002
                                   and abs(old.y-p.y) <= .005 and abs(old.z-p.z) <= .002
                                   and (prior_clearance(p) != 0. or
                                        (p.v >= intr.height-1 and abs(observed.x-p.x) <= .002
                                         and abs(observed.y-p.y) <= .002))),
                                  key=lambda p: abs(p.y-old.y), default=None)
                if support is not None:
                    continued.add(i)
                    free_space |= tr.free_space
                    provisional |= tr.provisional
                    count = tr.inward_steps + stepped
                    if not count and tr.moving_edge is None:
                        continue
                    if moving_edge is None or (count, support.v) > (best_steps, moving_edge.v):
                        best_steps, moving_edge = count, support
            # A crossing may first appear already joined to the stationary
            # neighbour. Compare the exposed front edge independently of the
            # minimum |y|, which can remain on the neighbour for the whole run.
            if (not shared and moving_edge is None and not steps and not tracks.turning
                    and len(cluster.points) > 1):
                tip = self._front_edge(cluster.points)
                if abs(tip.y) > abs(edge.y)+.002 and not static(tip):
                    before = lineage[0].cluster
                    old = project(self._front_edge(before.points))
                    emerged = tip.x < old.x-dx-.002
                    distinct = abs(old.y) > abs(project(before.edge).y)+.002
                    if (overlaps(old, tip, sources[0]) and check_step(
                            old, tip, cluster, prior.timestamp_s, require_clearance=emerged and not distinct)):
                        anchor, started_s, moving_edge = old, prior.timestamp_s, tip
                        best_steps = 1
                    elif emerged:
                        anchor, started_s, moving_edge = tip, t, tip
            if moving_edge is not None:
                steps = max(steps, best_steps)
                edge = moving_edge
            elif (shared and prior.lower_depth and len(sources) == 1
                  and lineage[0].moving_edge is not None and static(edge)):
                # At a split only the child supporting the moving edge
                # may carry its motion. A second, stationary child can
                # otherwise look like an independent loss on re-merging.
                # The original parent still undergoes the loss test below.
                approaches.append(_Approach(edge, t, cluster, edge))
                continue
            elif not shared:
                tr = lineage[0]
                old = predicted[sources[0]]
                step = abs(old.y) - abs(edge.y)
                tracked = tr.moving_edge is not None or tr.approaching
                if step < -.01 and not outward_slide(old, edge, tr) and (not tracked or (
                        overlaps(old, edge, sources[0]) and not static(edge))):
                    # A clear outward reversal resolves this run. A different
                    # object beyond the edge gate cannot release protection.
                    continued.add(sources[0])
                    approaches.append(_Approach(edge, t, cluster, edge))
                    continue
                if tracked:
                    # A few clipped views can interrupt an unconfirmed inward
                    # run. Carry its last measurement in the current frame for
                    # reacquisition, without counting visibility or a new step.
                    _, _, advance, seen_s = gates[sources[0]]
                    if (not tr.approaching and steps and tr.inward_mps > 0
                            and t-seen_s < self.max_depth_age_s
                            and advance < self.CELL_M):
                        held = _Hit(old.x-dx, old.y, old.z, old.u, old.v)
                        tracks.lateral_hold |= tr.provisional
                        approaches.append(replace(tr, anchor=anchor, cluster=cluster, inner=inner,
                                                  moving_edge=held, missing_since_s=seen_s,
                                                  missing_ego_dx=tr.missing_ego_dx + ego_dx))
                        continue
                    # Check the missing parent below. The surviving stationary
                    # component must not inherit its motion on the next frame.
                    approaches.append(_Approach(edge, t, cluster, edge))
                    continue
                # Yaw can shift the old point outward on a face that
                # straddles the boundary while its minimum stays fixed.
                outer = max(abs(lineage[0].cluster.edge.y), abs(edge.y))
                at_boundary = outer <= self.half_width_m + .002
                if not steps:
                    # Start the speed clock at the end of a stationary dwell.
                    started_s = prior.timestamp_s
                    if abs(old.y) > abs(anchor.y):
                        anchor = old
                if not static(edge) and check_step(old, edge, cluster, prior.timestamp_s,
                                                   require_clearance=at_boundary):
                    steps += 1
                    if provisional or free_space:
                        # A linked neighbour alone cannot clear braking.
                        moving_edge = edge
            travel = abs(anchor.y) - abs(edge.y)
            # Only a measured moving edge can update speed through a merge.
            velocity = 0.
            if steps and (not shared or moving_edge is not None):
                velocity = travel / (t - started_s)
            if shared:
                velocity = max(velocity, max(tr.inward_mps for tr in lineage))
            # On the bottom ray the clipping intersection can slide along
            # an angled face, understating inward speed. Elsewhere preserve
            # the slow-drift rejection for a fully visible edge.
            clipped = (edge.v >= intr.height-1 or
                       edge.x + edge.z*self._lower_slope <= self.x_blind_m + self.LATERAL_CELL_M)
            if clipped:
                motion = free_space or velocity >= self.CLIPPED_INWARD_MPS
            else:
                motion = travel >= self.VISIBLE_TRAVEL_M and velocity >= self.VISIBLE_INWARD_MPS
            approaching = any(tr.approaching for tr in lineage) or (
                steps >= 2 and motion and
                abs(edge.y)-max(velocity, closing_rate)*horizon <= self.half_width_m + self.CELL_M)
            # Test the moving constituent, even when the cluster minimum
            # belongs to a stationary neighbour. Recheck on every frame.
            if approaching and edge.x <= braking_limit:
                tracks.predictive_approach = True
            tracks.lateral_hold |= provisional
            approaches.append(_Approach(anchor, started_s, cluster, inner, steps,
                                        approaching, velocity, moving_edge, provisional=provisional,
                                        free_space=free_space))

        for i, track in enumerate(previous):
            visible = (i in continued if track.approaching or track.moving_edge is not None
                       else bool(children[i]))
            # A dropped frame can hide the second step of an urgent merge.
            # Disappearance must never release a stop already in progress.
            if visible or not (track.approaching or track.guard_loss):
                continue
            h, old = track.moving_edge or track.cluster.edge, predicted[i]
            if (h.v < intr.height-self.bottom_edge_rows and
                    h.x > self.x_blind_m - h.z*self._lower_slope + self.visibility_margin_m):
                continue
            # On entry the ordinary in-corridor track takes over.
            if not any(abs(n.y) <= self.half_width_m and abs(n.y-old.y) <= self.MATCH_M
                       and abs(n.x-old.x) <= self.MATCH_M and abs(n.z-old.z) <= self.Z_MATCH_M
                       for n in hits):
                return True
        return False

    def _wall_support(self, x, y, z, points, wall):
        """Check one vertical column of the measured plane, including every gap."""
        if wall is None or wall.normal is None:
            return False
        nx, ny = math.cos(wall.normal), math.sin(wall.normal)
        if abs(x*nx + y*ny - wall.distance) > self.WALL_RESIDUAL_M:
            return False
        i = math.floor(y/self.STRIP_M)
        column = [h for j in (i-1, i, i+1) for h in points.get(j, ())
                  if h.z > z and math.hypot(h.x-x, h.y-y) <= .05
                  and abs(h.x*nx + h.y*ny - wall.distance) <= self.WALL_RESIDUAL_M]
        # Retain the lowest connected start for each reachable sample. Two
        # disjoint strips can have interleaved heights in the same search disk.
        reachable = []
        for h in sorted(column, key=lambda point: point.z):
            base = h.z if h.z-z <= self.WALL_GAP_M + 1e-9 else math.inf
            for lower, start in reversed(reachable):
                if h.z-lower.z > self.WALL_GAP_M + 1e-9:
                    break
                if start < base and math.hypot(h.x-lower.x, h.y-lower.y) <= .05:
                    base = start
                    if base == reachable[0][1]:
                        break
            if h.z-base >= .20 - 1e-9:
                return True
            if math.isfinite(base):
                reachable.append((h, base))
        return False

    def _falling_points(self, delta, intr, frame, tracks, prior):
        """Track exposed tops across height layers, separately from clipped minima."""
        # A continuous raster exposes one connected surface per column.
        # Internal voxel boundaries on that face are not physical tops.
        if frame.solid:
            tops = {}
            for (ix, iy, _), h in frame.hits.items():
                key = ix, iy
                if key not in tops or h.z > tops[key].z:
                    tops[key] = h
            candidates = [h for (ix, iy), h in tops.items()
                          if h.v >= self.bottom_edge_rows and
                          all(tops.get((i, j), h).z <= h.z + .001
                              for i in (ix-1, ix, ix+1) for j in (iy-1, iy, iy+1))]
        else:
            candidates = tracks.near
        if not candidates:
            return
        index = {}
        for old in prior.near:
            if frame.solid and old not in prior.z_anchor and old not in prior.faces:
                continue
            x, y = delta.apply((old.x, old.y)) if delta is not None else (old.x, old.y)
            index.setdefault(math.floor(y/.05), []).append((x, y, old))
        tolerance = .002 if frame.solid is not None else 1e-6
        jitter = .0005 if frame.depth_m is not None else 1e-7
        for h in candidates:
            if h in frame.faces:
                continue
            i = math.floor(h.y/.05)
            nearby = [(old, distance) for j in (i, i-1, i+1) for x, y, old in index.get(j, ())
                      if abs(old.z-h.z) <= self.Z_MATCH_M and
                      (distance := math.hypot(x-h.x, y-h.y)) <= .05]
            # A voxel maximum can be on a separate panel across an air gap.
            # Only follow pixels connected to this hit. Long vertical runs
            # were already classified as faces, so this trace is short.
            top_z = h.z
            if frame.depth_m is not None and not frame.solid:
                row, col, depth = self._trace_up(frame.depth_m, intr, h, 0)
                a, b, c = self.camera.rotation[2]
                top_z = self.camera.translation[2] + depth * (
                    a*(col+.5-intr.cx)/intr.fx + b*(row+.5-intr.cy)/intr.fy + c)
            parents = (old for old, _ in nearby if old not in prior.faces and old in prior.z_top
                       and abs(prior.z_top[old]-top_z) <= .01)
            parent = min(parents, key=lambda p: abs(prior.z_top[p]-top_z), default=None)
            # Optical-Z rounding may produce a small rise. Bound it against
            # both the last top and the start of the run to prevent creep.
            monotone = (parent is not None and
                        top_z <= min(prior.z_top[parent], prior.z_anchor[parent]) + jitter)
            anchor = prior.z_anchor[parent] if monotone else top_z
            count = prior.z_frames[parent] + 1 if monotone else 1
            detach_top = prior.z_detach_top.get(parent) if monotone else None
            if parent is None and prior.faces:
                # A sub-pixel gap can leave the original top connected to
                # a panel for one frame. Keep the closest compatible height,
                # but require independent descent after the split.
                split = min((old for old, distance in nearby if distance <= .025
                             and old in prior.faces and top_z-jitter <= old.z <= top_z+.005),
                            key=lambda p: abs(p.z-top_z), default=None)
                if split is not None:
                    anchor, count, detach_top = max(split.z, top_z), 2, top_z
            if detach_top is not None:
                tracks.z_detach_top[h] = detach_top
            tracks.z_top[h] = top_z
            tracks.z_anchor[h] = anchor
            tracks.z_frames[h] = count
            # Retain the fast single-frame test for the lower envelope.
            # A cumulative drop also counts when no one step clears it.
            bottom = h.v >= intr.height - self.bottom_edge_rows
            cumulative = count >= 3 and anchor - top_z >= .0025 - 1e-7
            if detach_top is not None:
                if cumulative and detach_top - top_z >= .0015 - 1e-7:
                    tracks.descending.add(h)
            elif (cumulative or parent in prior.descending or
                  (bottom and not frame.solid and nearby and
                   (min(old.z for old, _ in nearby) > h.z + tolerance or
                    any(old in prior.descending and h.z <= old.z + .001 for old, _ in nearby)))):
                tracks.descending.add(h)

    def _pause_depth_matches(self, depth, u, v, zo, intr, old, prior):
        """Require the same optical depth on the projected ray during a pause."""
        if not (0 <= u < intr.width and 0 <= v < intr.height):
            return False
        row, col = int(v), int(u)
        sample = depth[row][col]
        if (not _finite(sample) or not self.min_range_m <= sample <= self.max_range_m or
                (self.far_clip_m is not None and sample >= self.far_clip_m)):
            return False
        measured = float(sample)
        if abs(measured-zo) <= self.WALL_RESIDUAL_M:
            return True
        if old in prior.descending:
            return False

        def matches(r, c, expected=zo):
            if not (0 <= r < intr.height and 0 <= c < intr.width):
                return False
            value = depth[r][c]
            return (_finite(value) and self.min_range_m <= value <= self.max_range_m
                    and (self.far_clip_m is None or value < self.far_clip_m)
                    and abs(float(value)-expected) <= self.WALL_RESIDUAL_M)

        # Near a pixel boundary the ray can round into either adjacent
        # pixel. This rounding tolerance is strictly axial.
        if abs(u-round(u)) < .15 and matches(row, 2*round(u)-1-col):
            return True
        if abs(v-round(v)) < .15 and matches(2*round(v)-1-row, col):
            return True
        # A nearer silhouette can cover even a pixel centre during
        # micro-yaw. Require direct evidence of the old surface next to it.
        if measured < zo-self.WALL_RESIDUAL_M and any(
                matches(row+dr, col+dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc):
            return True
        # Mirroring the yaw can uncover the wall. At grazing incidence
        # even one pixel along that wall can change Z by more than 4 mm.
        # Require both flanks of a known boundary to be unchanged on
        # their own rays, with the centre now joined to the other face.
        def ray_z(dr, dc):
            a, b, c = self.camera.rotation[2]
            return a*(col+dc+.5-intr.cx)/intr.fx + b*(row+dr+.5-intr.cy)/intr.fy + c

        def same_surface(dr, dc):
            if matches(row+dr, col+dc):
                return True
            if not dr:
                return False
            # Across rows the optical depth of a horizontal top changes
            # with the ray angle. Verify that top at the old base height
            # using the same optical residual as for a front-facing wall.
            dz = ray_z(dr, dc)
            return dz != 0 and matches(row+dr, col+dc, (old.z-self.camera.translation[2])/dz)

        for dr1, dc1, d1, dr2, dc2, d2 in prior.silhouettes.get(old, ()):
            dr, dc, other = (dr1, dc1, d1) if abs(d1-zo) > abs(d2-zo) else (dr2, dc2, d2)
            # For a horizontal background compare heights instead of
            # optical depths. The camera translation cancels in the difference.
            joined = abs(measured-other) < .01 or (
                dr and abs(measured*ray_z(0, 0) - other*ray_z(dr, dc)) <= self.WALL_RESIDUAL_M)
            if (joined and matches(row+dr1, col+dc1, d1)
                    and matches(row+dr2, col+dc2, d2) and
                    (measured < zo or same_surface(dr1, dc1) or same_surface(dr2, dc2))):
                return True
        return False

    def _remember_silhouettes(self, depth, intr, tracks):
        # Use the same face continuity and discontinuity tolerances as
        # raster extraction. An isolated return cannot establish a boundary.
        for h in tracks.near:
            col, row = int(h.u), int(h.v)
            if h in tracks.descending:
                continue
            center = float(depth[row][col])
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if ((dr and not 0 < row < intr.height-1) or
                        (dc and not 0 < col < intr.width-1)):
                    continue
                d1, d2 = depth[row-dr][col-dc], depth[row+dr][col+dc]
                if d1 is None or d2 is None:
                    continue
                d1, d2 = float(d1), float(d2)
                a, b = abs(center-d1), abs(center-d2)
                if (min(a, b) < .01 and max(a, b) > .05 and
                        math.isfinite(d1) and math.isfinite(d2)):
                    tracks.silhouettes.setdefault(h, []).append((-dr, -dc, d1, dr, dc, d2))

    def _lost(self, hits, pose, intr, t, required, speed, frame, tracks, prior):
        delta = None
        if pose is not None and prior.pose is not None:
            delta = SE2.from_pose(pose).inverse() @ SE2.from_pose(prior.pose)
        strips = {}
        for h in hits:
            strips.setdefault(math.floor(h.y/self.STRIP_M), []).append(h)
        turning, delta, patch, stationary = self._wall_turn(
            hits, strips, intr, delta, speed, tracks, prior)
        tracks.turning = turning
        solid = prior.solid and frame.solid
        self._falling_points(delta, intr, frame, tracks, prior)
        translating = speed or (delta is not None and math.hypot(delta.x_m, delta.y_m) > 1e-9)
        # A silhouette cut by the lower border has an unobserved side
        # even before the first point rotates fully out of the image.
        if translating and (prior.occluded or (prior.turning and any(
                h.v >= intr.height-1 for h in prior.silhouettes))):
            return True
        still = (not translating and not turning and
                 (stationary if delta is None else abs(delta.yaw_rad) <= 1e-4))
        paused = bool(prior.occluded) and still
        if tracks.wall_hold is not None:
            # A previously observed sliver has just rotated out of sight.
            return bool(translating or prior.descending)
        if prior.wall_hold is not None:
            if translating:
                return True
            if not hits:
                tracks.wall_hold = prior.wall_hold
                return False
            if tracks.wall is None or abs(tracks.wall.top-prior.wall_hold.top) > .002:
                return True
            if tracks.turn_memory:
                tracks.wall_hold = prior.wall_hold
        if self._lateral_loss(frame.lateral, hits, delta, intr, t, speed, required, tracks, prior):
            return True
        previous = [(h, t) for h in prior.near] + prior.side
        hidden = prior.occluded
        previous.extend((h, t) for h in hidden.values())
        columns = {}
        if turning or (still and frame.depth_m is None):
            for point in frame.wall_points:
                columns.setdefault(math.floor(point.y/self.STRIP_M), []).append(point)
        if delta is not None:
            c, s = math.cos(delta.yaw_rad), math.sin(delta.yaw_rad)
        rx, ry, rz = self._optical.rotation
        tx, ty, tz = self._optical.translation
        for old, seen_s in previous:
            if t - seen_s > self.max_depth_age_s:
                continue
            x, y = old.x, old.y
            if delta is not None:
                x, y = delta.x_m + c*x - s*y, delta.y_m + s*x + c*y
            i = math.floor(y/self.STRIP_M)
            # Strips are only a search index. Test the actual metric distance
            # on both sides of each boundary, even when odometry is absent.
            tolerance = self.MATCH_M
            if delta is None:
                # Without odometry, allow a 5-degree sweep plus half a cell
                # of sampling error. Never bridge a full 20 cm strip.
                tolerance = max(tolerance, min(.18, .09*math.hypot(x, y) + .02))
            zo = tz + rz[0]*x + rz[1]*y + rz[2]*old.z
            yo = ty + ry[0]*x + ry[1]*y + ry[2]*old.z
            v = intr.cy + intr.fy*yo/zo if zo > self.min_range_m else math.inf
            # Yaw can move a formerly clipped return a few rows up. It
            # still needs a lower match unless the same continuous raster
            # is now directly visible at the reprojected position.
            was_hidden = bool(hidden) and hidden.get(self._cell(old.x, old.y, old.z)) is old
            continuous = solid or (turning and delta is not None and frame.solid is not None
                                   and (prior.solid or old in prior.faces or was_hidden))
            bottom = v >= intr.height-self.bottom_edge_rows or (
                not continuous and old.v >= intr.height-self.bottom_edge_rows)
            if bottom and not continuous:
                tolerance = .05
            visible_pause = still and not was_hidden and seen_s == t
            surface = strips
            z_tolerance = self.Z_MATCH_M
            if visible_pause:
                # A voxel can merge into its neighbor at rest. Verify the
                # underlying return before accepting that neighbor as a match.
                tolerance = self.CELL_M
                if frame.depth_m is None:
                    # XYZ wall_points contain every sample, before reduction.
                    surface = columns
                    tolerance = z_tolerance = self.WALL_RESIDUAL_M
                else:
                    xo = tx + rx[0]*x + rx[1]*y + rx[2]*old.z
                    u = intr.cx + intr.fx*xo/zo if zo > self.min_range_m else math.inf
                    if not self._pause_depth_matches(frame.depth_m, u, v, zo, intr, old, prior):
                        return True
                    if old not in prior.descending:
                        # A verified raw return can disappear in voxel
                        # reduction or round below the floor cutoff.
                        continue
            # A millimetre-quantized flat top can straddle a voxel boundary.
            # During a pause the unreduced surface was just verified above.
            z_slack = .002 if (solid or visible_pause) and old not in prior.descending else 1e-6
            if not (was_hidden and paused) and any(
                    abs(h.z-old.z) <= z_tolerance and
                    (not bottom or h.z <= old.z + z_slack or
                     (h.z <= old.z + .0001 and math.hypot(h.x-x, h.y-y) <= .005)) and
                    math.hypot(h.x-x, h.y-y) <= tolerance
                    for j in (i, i-1, i+1) for h in surface.get(j, ())):
                continue
            if visible_pause:
                # An unchanged view cannot justify a new exit at any border.
                return True
            xo = tx + rx[0]*x + rx[1]*y + rx[2]*old.z
            u = intr.cx + intr.fx*xo/zo if zo > self.min_range_m else math.inf
            if was_hidden and paused:
                # An unchanged view cannot resolve a return already below
                # the frustum. Only these hidden samples keep their hold.
                tracks.occluded[self._cell(x, y, old.z)] = _Hit(x, y, old.z, u, v)
                continue
            # Top clipping is safe only with the same column visible below.
            if v < 0 and any(h.z < old.z and math.hypot(h.x-x, h.y-y) <= self.MATCH_M
                             for h in hits):
                continue
            if (turning and bottom and delta is not None and frame.solid is not None
                    and abs(v - (intr.height-.5)) <= 1
                    and any(abs(h.v-v) <= 1 and abs(h.z-old.z) <= .001 and
                            ((abs(h.u-u) <= 1 and math.hypot(h.x-x, h.y-y) <= .005) or
                             (old in prior.descending and h in tracks.descending and
                              math.hypot(h.x-x, h.y-y) <= self.LATERAL_LINK_M))
                            for h in hits)):
                # At the last row the sampled minimum can rise by a fraction
                # of a pixel even while the exposed top continues to descend.
                # A neighbouring minimum must carry the same descent evidence.
                continue
            if (turning and delta is not None and (u < 0 or u >= intr.width)
                    and old.v < intr.height-self.bottom_edge_rows and not bottom):
                # A vertical face can expose a different sampled top as it
                # leaves the side. This is not a drop through the bottom.
                continue
            if old in prior.descending:
                return True
            if turning and (x > self.x_front_m or was_hidden):
                if delta is not None and frame.solid is not None:
                    if was_hidden and abs(y) > self.half_width_m:
                        continue
                    if (u < 0 or u >= intr.width) and (continuous or (
                            min(old.x, x) > required and self._corner_exit(old, u, delta.yaw_rad, intr))):
                        continue
                if delta is None and not bottom and any(
                        abs(h.z-old.z) <= self.Z_MATCH_M and
                        math.hypot(h.x-x, h.y-y) <= .18*math.hypot(x, y) + self.CELL_M
                        for h in hits):
                    continue
                if bottom:
                    # A detached strip can remain on the last row while
                    # yaw lifts its sampled minimum by a pixel. Require a
                    # detached return at that same location, never a match
                    # on the adjoining upper panel.
                    if (not continuous and delta is not None and frame.solid is False
                            and old.v >= intr.height-1 and any(
                                h.v >= intr.height-1 and h not in frame.faces
                                and abs(h.z-old.z) <= self.WALL_RESIDUAL_M
                                and math.hypot(h.x-x, h.y-y) <= self.LATERAL_CELL_M for h in hits)):
                        continue
                    if delta is not None and (continuous or frame.solid is None) and self._wall_support(
                            x, y, old.z, columns, patch(x, y, old.z, .14)):
                        continue
                    # At the last pixel of a sharp corner, millimetre
                    # rounding also affects yaw inferred from the wall.
                    # Require a connected face in both rasters.
                    if continuous and any(abs(h.u-u) <= 1.5 and abs(h.v-v) <= 1 and
                                          abs(h.z-old.z) <= self.WALL_RESIDUAL_M and
                                          math.hypot(h.x-x, h.y-y) <= .005
                                          for h in (hits if frame.solid else frame.faces)):
                        continue
                    # An intact raster can rotate below the last pixel, even
                    # showing only a horizontal top. Keep unsupported points
                    # under STOP_OBSTACLE until reobserved or rotated clear.
                    # Translation with any still hidden escalates to a latch.
                    if continuous and (v >= intr.height-.5 or delta is None):
                        if delta is None:
                            # With just a sliver of the top, yaw cannot be
                            # recovered. Hold the wall until reacquisition.
                            tracks.wall_hold = tracks.wall
                        elif abs(y) <= self.half_width_m:
                            tracks.occluded[self._cell(x, y, old.z)] = _Hit(x, y, old.z, u, v)
                        continue
                    return True
                elif (v < 0 or u < 0 or u >= intr.width or
                      delta is None and (old.v >= intr.height*.85 or old.v <= intr.height*.15 or
                                         min(old.u, intr.width-old.u) < intr.width*.15)):
                    continue
            if was_hidden and solid and tracks.wall is not None and delta is None:
                tracks.wall_hold = tracks.wall
                continue
            if delta is None:
                edge = max(1., intr.width * .01)
                if (old.x > required and 0 <= old.v < intr.height - self.bottom_edge_rows
                        and (0 <= old.u <= edge or intr.width - edge <= old.u < intr.width)):
                    continue
                return True
            side = self._side_exit(old, delta, x, y, intr, remembered=seen_s < t)
            if side is None:
                return True
            tracks.side.append((side, seen_s))
        return False

    def _associate(self, frame, intr, prior, pose, t, required, speed_mps):
        """Stage a complete replacement without modifying the published history."""
        tracks = _Tracks(timestamp_s=t, pose=pose, solid=frame.solid, faces=frame.faces)
        lost = False
        if frame.valid:
            hits = tuple(frame.hits.values()) + frame.lower_edges
            limit = max(required, self.x_blind_m + self.warning_m)
            tracks.near = [h for h in hits if abs(h.y) <= self.half_width_m and h.x <= limit]
            lost = self._lost(hits, pose, intr, t, required, float(speed_mps), frame, tracks, prior)
            if frame.depth_m is not None:
                if tracks.near and (tracks.occluded or tracks.turning or speed_mps == 0.):
                    self._remember_silhouettes(frame.depth_m, intr, tracks)
                if frame.lateral:
                    # Copy only the lower strip. Never keep the caller's image.
                    rows = min(intr.height, max(24, 3*self.bottom_edge_rows))
                    strip = frame.depth_m[-rows:]
                    if hasattr(strip, "tolist"):
                        strip = strip.tolist()
                    tracks.lower_depth = tuple(map(tuple, strip))
        return tracks, lost

    def _publish(self, frame, tracks, lost, t, required):
        """Commit one fresh, in-order observation under the guard lock."""
        self._watermark_s = t
        if self._last_s is not None and t - self._last_s > self.max_depth_age_s:
            self.latched |= bool(self._near)
        if not frame.valid:
            self.latched |= self._had_depth or frame.approach
            return self._decision("FAULT_INVALID_DEPTH", required)
        self._tracks = tracks
        self._history.append((t, tracks))
        self._had_depth = True
        self._last_s = t
        if self.latched or lost:
            self.latched = True
            status = "STOP_BLIND_LATCHED"
        elif frame.approach or tracks.predictive_approach:
            self.latched = True
            status = "STOP_BLIND_APPROACH"
        elif frame.clipped or tracks.lateral_hold or tracks.wall_hold is not None or tracks.occluded:
            status = "STOP_OBSTACLE"
        else:
            status = "CLEAR"
        return self._decision(status, required, frame.nearest)

    def _missing_clipped_lateral(self, clusters, intr, tracks, latest, speed):
        """Look for bottom-clipped components skipped by a newer publication."""
        delta = None
        if tracks.pose is not None and latest.pose is not None:
            delta = SE2.from_pose(tracks.pose).inverse() @ SE2.from_pose(latest.pose)
        # Map the newer samples back into the delayed frame. Component
        # centres alone can jump when a stationary neighbour fuses or splits.
        dx = speed * (tracks.timestamp_s - latest.timestamp_s)
        present = self._static_surface(latest.approaches, delta, dx, raster=latest.solid is not None)
        return any(any(p.v >= intr.height-1 for p in cluster.points)
                   and not any(map(present, cluster.points)) for cluster in clusters)

    def _update(self, timestamp_s, now_s, speed_mps, elevator_h_m, elevator_moving, pose,
                measure):
        start_reset_gen = self._reset_generation
        start_mono = time.monotonic()
        with self._lock:
            # Receipt is trusted independently of the capture or read outcome.
            # Record it before releasing the lock for a potentially slow read.
            if _finite(now_s) and now_s >= 0:
                self._receipt_watermark_s = max(self._receipt_watermark_s, now_s)
            if start_reset_gen != self._reset_generation:
                return GuardDecision("FAULT_STALE_DEPTH", self._last.d_req_m, None,
                                     self.latched, self.synthetic)
            try:
                required = stopping_distance(speed_mps, **self.braking)
                if not math.isfinite(required):
                    raise ValueError("non-finite stopping distance")
            except (ValueError, TypeError, OverflowError) as exc:
                self.latched = True
                self._decision("FAULT_INVALID_SPEED", self._last.d_req_m)
                raise ValueError("invalid speed_mps") from exc
            if (not _finite(timestamp_s) or not _finite(now_s) or timestamp_s < 0
                    or not 0 <= now_s - timestamp_s <= self.max_depth_age_s
                    or timestamp_s <= max(self._watermark_s, self._reset_after_s)):
                return self._stale(required)
            t = timestamp_s
            if _finite(elevator_h_m):
                elevator_h_m = _snap_elevator(float(elevator_h_m))
            if (elevator_moving is not False or
                    (elevator_h_m is None and self.require_elevator_feedback) or
                    (elevator_h_m is not None and
                     (not _finite(elevator_h_m) or
                      abs(elevator_h_m-self.locked_elevator_h_m) > self.elevator_tol_m + 1e-12))):
                self._watermark_s = t
                return self._decision("FAULT_ELEVATOR_MISMATCH", required)
            if self.require_calibrated and not self.camera.calibrated:
                self._watermark_s = t
                return self._decision("FAULT_UNCALIBRATED", required)
            start_gen = self._generation
            prior = self._tracks

        def invalidated():
            return (self._reset_generation != start_reset_gen or self._generation != start_gen
                    or t <= self._reset_after_s)

        frame = None
        successor = None
        while True:
            try:
                if frame is None:
                    if pose is not None and not isinstance(pose, Pose2D):
                        raise _MalformedDepth("invalid pose")
                    frame, intr = measure(required)
                tracks, lost = self._associate(frame, intr, prior, pose, t, required, speed_mps)
                # Some crossings become safety-relevant only in association.
                # Scan their histories outside the watchdog's critical section.
                hazard = (not frame.valid or frame.approach or frame.clipped or lost
                          or tracks.near or tracks.occluded or tracks.wall_hold is not None
                          or tracks.predictive_approach or tracks.lateral_hold
                          or any(tr.guard_loss or tr.approaching for tr in tracks.approaches))
                if successor is not None and not hazard and frame.lateral:
                    hazard = self._missing_clipped_lateral(frame.lateral, intr, tracks, successor,
                                                           float(speed_mps))
            except BaseException as exc:
                # A failed read never renews the lease or overwrites a reset.
                malformed = isinstance(exc, _MalformedDepth)
                status = "FAULT_MALFORMED_DEPTH" if malformed else "FAULT_ACQUISITION_FAILED"
                with self._lock:
                    if invalidated():
                        fault = GuardDecision(status, required, None, self.latched, self.synthetic)
                    elif t <= self._watermark_s:
                        self.latched = True
                        fault = self._decision("STOP_BLIND_LATCHED", max(required, self._last.d_req_m))
                    else:
                        self._watermark_s = t
                        self.latched |= malformed or self._had_depth or bool(self._near)
                        fault = self._decision(status, required)
                if not isinstance(exc, Exception):
                    raise
                return fault

            with self._lock:
                if invalidated():
                    return GuardDecision("FAULT_STALE_DEPTH", required, None, self.latched, self.synthetic)
                # Charge every retry to the original lease.
                total_age_s = (now_s - t) + (time.monotonic() - start_mono)
                expired = max(total_age_s, self._watchdog_s - t) > self.max_depth_age_s
                if t <= self._watermark_s:
                    # A third reader may have published between this read's
                    # original predecessor and the newer observation. Replay
                    # against the chronological neighbour without rewinding.
                    predecessor = next((old for stamp, old in reversed(self._history)
                                        if stamp < t), None)
                    if predecessor is None:
                        hazard = hazard or frame.hits or frame.lateral
                    if not expired and predecessor is not None and (
                            predecessor is not prior or
                            (frame.lateral and not hazard and successor is not self._tracks)):
                        retry = predecessor, self._tracks
                    else:
                        if not expired and hazard:
                            self.latched = True
                            return self._decision("STOP_BLIND_LATCHED", max(required, self._last.d_req_m))
                        return GuardDecision("FAULT_STALE_DEPTH", required, None, self.latched, self.synthetic)
                elif expired:
                    return self._stale(required)
                elif self._tracks is prior:
                    # Pin the evicted snapshot until after releasing the
                    # lock. Freeing a full exterior index can be expensive.
                    if len(self._history) == self._history.maxlen:
                        _retired = self._history[0]
                    return self._publish(frame, tracks, lost, t, required)
                else:
                    retry = self._tracks, None
            # Retire the old snapshot and re-associate the decoded frame
            # outside the lock, including when another reader wins again.
            prior, successor = retry

    def process_points(self, points_xyz_m, *, timestamp_s, now_s, speed_mps=0.,
                       elevator_h_m=None, elevator_moving=False, pose: Optional[Pose2D] = None):
        """Base-frame XYZ adapter. Supply returns across all three corridor sectors."""
        timestamp_s, now_s = _clock(timestamp_s), _clock(now_s)

        def measure(required):
            if isinstance(points_xyz_m, Mapping):
                raise _MalformedDepth("expected XYZ point sequence")
            if hasattr(points_xyz_m, "dtype") and (points_xyz_m.ndim != 2
                    or points_xyz_m.shape[1] != 3 or points_xyz_m.dtype.kind not in "iuf"):
                raise _MalformedDepth("expected numeric XYZ points")
            hits = self._scalar_hits if self._np is None else self._vector_hits
            return hits(self._unmask(points_xyz_m), required), self.intrinsics or native_intrinsics(640, 480)
        return self._update(timestamp_s, now_s, speed_mps, elevator_h_m, elevator_moving,
                            pose, measure)

    def process(self, depth_m, *, timestamp_s, now_s, speed_mps=0.,
                elevator_h_m=None, elevator_moving=False, pose: Optional[Pose2D] = None):
        """Uncropped depth frame in metres. Zero, negative and NaN are holes."""
        timestamp_s, now_s = _clock(timestamp_s), _clock(now_s)

        def measure(required):
            intr = self.intrinsics
            if depth_m is None:
                return _Measurement(False, {}), intr
            if isinstance(depth_m, Mapping):
                raise _MalformedDepth("expected frame")
            if hasattr(depth_m, "dtype") and (depth_m.ndim != 2 or depth_m.dtype.kind not in "iuf"):
                raise _MalformedDepth("expected numeric 2-D frame")
            data = self._unmask(depth_m)
            intr = intr or native_intrinsics(len(data[0]), len(data))
            if len(data) != intr.height or any(isinstance(row, Mapping) or len(row) != intr.width
                                               for row in data):
                raise _MalformedDepth("frame dimensions mismatch")
            if self._np is not None:
                return self._vector_hits(data, required, intr), intr
            return self._scalar_hits(data, required, intr), intr
        return self._update(timestamp_s, now_s, speed_mps, elevator_h_m, elevator_moving,
                            pose, measure)

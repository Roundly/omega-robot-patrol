"""Metric occupancy maps and disk-footprint A*.

A grid index identifies a *square*, measured from the bottom-left corner
of the map in its rotated frame. Search nodes lie on the finer subdivision
lattice. A planner owns one frozen prior. Serialize updates with planning.
"""

from __future__ import annotations

import ast
import heapq
import math
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from .contracts import MapSnapshot, _index, _pair, _real
from .geo import wrap_pose_sample as wrap_pose_sample  # Public trace adapter for map consumers.

Cell = tuple[int, int]
Point = tuple[float, float]
_EPS = 1e-10
_SQRT2 = math.sqrt(2)
_MAX_GRID_DRIFT_M = 1e-3


def _read_pgm(path):
    data = path.read_bytes()
    # Skip comments in the header, but never strip a pixel equal to whitespace
    # or '#' from a binary raster.
    tokens = (m for m in re.finditer(rb"#[^\r\n]*|[^#\s]+", data)
              if not m.group().startswith(b"#"))
    try:
        magic = next(tokens).group()
        w, h = int(next(tokens).group()), int(next(tokens).group())
        last = next(tokens)
        maximum = int(last.group())
    except StopIteration as exc:
        raise ValueError("truncated PGM header") from exc
    if min(w, h, maximum) <= 0 or maximum > 65535:
        raise ValueError("invalid PGM size or gray range")
    if magic == b"P2":
        pixels = [int(m.group()) for m in tokens]
    elif magic == b"P5":
        pos = last.end()
        if not data[pos:pos + 1].isspace():
            raise ValueError("missing PGM raster separator")
        raw = data[pos + (2 if data.startswith(b"\r\n", pos) else 1):]
        if len(raw) != w * h * (1 if maximum < 256 else 2):
            raise ValueError("wrong PGM raster size")
        pixels = raw if maximum < 256 else [
            (hi << 8) | lo for hi, lo in zip(raw[::2], raw[1::2])]
    else:
        raise ValueError("expected a P2 or P5 graymap")
    if len(pixels) != w * h or min(pixels) < 0 or max(pixels) > maximum:
        raise ValueError("invalid PGM pixels")
    return w, h, maximum, pixels


def load_map(path, *, scene=None, map_id=None, map_epoch=0, revision=0, coverage_mode="full",
             timestamp_s=0.0, synthetic=True, static_frozen=True):
    """Load a ROS trinary map YAML (scalar keys and a three-element origin).

    A directory selects map.yaml. A .pgm path uses its sibling .yaml metadata.
    Use an explicit scene for maps outside a named mall/river directory.
    Unobserved cells are always blocked.
    """
    path = Path(path)
    if path.is_dir():
        path /= "map.yaml"
    if path.suffix.lower() == ".pgm":
        path = path.with_suffix(".yaml")
    cfg = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.partition("#")[0].strip()
        if not line or line in ("---", "..."):
            continue
        if line.startswith("- ") and isinstance(cfg.get("origin"), list):
            cfg["origin"].append(float(line[2:]))
            continue
        key, sep, value = line.partition(":")
        if not sep:
            raise ValueError(f"unsupported map YAML line {line!r}")
        cfg[key.strip()] = value.strip().strip("\"'") if value.strip() else []
    if cfg.get("mode", "trinary") != "trinary":
        raise ValueError("only trinary maps are supported")
    origin = cfg["origin"]
    if isinstance(origin, str):
        origin = ast.literal_eval(origin)
    negate = int(cfg.get("negate", 0))
    free = float(cfg.get("free_thresh", 0.196))
    occupied = float(cfg.get("occupied_thresh", 0.65))
    if negate not in (0, 1) or not 0 <= free < occupied <= 1:
        raise ValueError("invalid trinary map thresholds")
    w, h, maximum, pixels = _read_pgm(path.parent / cfg["image"])
    declared = cfg.get("scene")
    if declared is None and path.parent.name in ("mall", "river"):
        declared = path.parent.name
    if scene is not None and declared is not None and scene != declared:
        raise ValueError("inconsistent map scene")
    if map_id is not None and "map_id" in cfg and map_id != cfg["map_id"]:
        raise ValueError("inconsistent map ID")
    snapshot = MapSnapshot(map_epoch, timestamp_s, float(cfg["resolution"]), w, h,
                           tuple(origin), scene=declared if scene is None else scene,
                           map_id=cfg.get("map_id", map_id), revision=revision,
                           coverage_mode=coverage_mode, static_frozen=static_frozen,
                           synthetic=synthetic)
    walls, unknown = set(), set()
    for index, pixel in enumerate(pixels):
        probability = (pixel if negate else maximum - pixel) / maximum
        if probability >= free:
            cells = walls if probability > occupied else unknown
            cells.add((index % w, h - 1 - index // w))
    return GridMap(snapshot, walls, unknown)


@dataclass(frozen=True)
class GridMap:
    snapshot: MapSnapshot
    occupied: frozenset[Cell]
    unknown: frozenset[Cell] = frozenset()

    def __post_init__(self):
        meta = self.snapshot
        for field in ("occupied", "unknown"):
            cells = frozenset((_index(i), _index(j)) for i, j in getattr(self, field))
            if any(i >= meta.width or j >= meta.height for i, j in cells):
                raise ValueError("cell outside grid")
            object.__setattr__(self, field, cells)

    @property
    def blocked(self):
        return self.occupied | self.unknown

    def _local(self, x, y):
        """World metres to continuous cell coordinates."""
        ox, oy, yaw = self.snapshot.origin
        c, s = math.cos(yaw), math.sin(yaw)
        # Array scalars can round a large map origin before subtraction.
        dx, dy = float(x) - ox, float(y) - oy
        r = self.snapshot.resolution_m
        return (c * dx + s * dy) / r, (-s * dx + c * dy) / r

    def _world(self, x, y):
        ox, oy, yaw = self.snapshot.origin
        c, s = math.cos(yaw), math.sin(yaw)
        r = self.snapshot.resolution_m
        return ox + (c * x - s * y) * r, oy + (s * x + c * y) * r

    def world_to_grid(self, x_m, y_m):
        x, y = self._local(x_m, y_m)
        return math.floor(x + _EPS), math.floor(y + _EPS)

    def grid_to_world(self, ix, iy):
        """Return the world coordinates of the cell centre."""
        return self._world(float(ix) + 0.5, float(iy) + 0.5)

    def with_keepout(self, polygon_xy_m, setback_m=0.0):
        """Conservatively fence a forbidden polygon, e.g. a riverbank.

        Add the requested shore setback to the normal robot radius by
        blocking all cells within half a cell diagonal plus the setback.
        """
        points = [self._local(*p) for p in polygon_xy_m]
        if (len(points) < 3 or not math.isfinite(setback_m) or setback_m < 0
                or any(not math.isfinite(v) for p in points for v in p)):
            raise ValueError("expected a finite polygon and nonnegative setback")
        edges = list(zip(points, points[1:] + points[:1]))
        radius = _SQRT2 / 2 + setback_m / self.snapshot.resolution_m
        forbidden = set(self.occupied)
        for j in range(self.snapshot.height):
            for i in range(self.snapshot.width):
                x, y = i + 0.5, j + 0.5
                inside = False
                for (a, b), (c, d) in edges:
                    if _point_segment_sq(x, y, a, b, c, d) <= radius ** 2:
                        inside = True
                        break
                    if (b > y) != (d > y) and x < a + (c - a) * (y - b) / (d - b):
                        inside = not inside
                if inside:
                    forbidden.add((i, j))
        return replace(self, occupied=forbidden)


def _spans(cells, width, height, divisions, radius):
    """Closed disk vs occupied squares, in search steps. Emit row slices."""
    if not cells:
        return
    reach = min(height, math.floor(radius + _EPS))
    spans = []
    for y in range(-reach, divisions + reach + 1):
        dy = max(0, -y, y - divisions)
        dx = math.floor(math.sqrt(max(0, radius ** 2 - dy ** 2)) + _EPS)
        spans.append((y, dx))
    for i, j in cells:
        x, y = i * divisions, j * divisions
        for offset, dx in spans:
            if 0 <= y + offset < height:
                row = (y + offset) * width
                yield row + max(0, x - dx), row + min(width, x + divisions + dx + 1)


@lru_cache(maxsize=4)
def _inflate(map_epoch, width, height, walls, resolution_m, radius_m, divisions):
    # Include actual dimensions and content to avoid aliasing maps that reuse
    # an epoch number (e.g. mall and river). Translation does not affect a mask.
    radius = radius_m * divisions / resolution_m
    mask = bytearray(b"\1") * (width * height)
    edge = math.floor(radius + _EPS) + 1
    if 2 * edge > min(width, height):
        return bytes(mask)
    interior = bytes(width - 2 * edge + 1)
    for y in range(edge, height - edge + 1):
        first = y * width + edge
        mask[first:first + len(interior)] = interior
    for a, b in _spans(walls, width, height, divisions, radius):
        mask[a:b] = b"\1" * (b - a)
    return bytes(mask)


def _point_segment_sq(x, y, a, b, c, d):
    dx, dy = c - a, d - b
    length_sq = dx * dx + dy * dy
    t = 0 if not length_sq else ((x - a) * dx + (y - b) * dy) / length_sq
    t = max(0, min(1, t))
    return (x - a - t * dx) ** 2 + (y - b - t * dy) ** 2


def _touches(a, b, c, d, x, y, radius_sq):
    """Exact segment to unit cell test, including tangencies.

    Test segment/box intersection first. For disjoint shapes the closest pair
    includes an endpoint of the segment or a corner of the box.
    """
    dx = max(0, x - max(a, c), min(a, c) - x - 1)
    dy = max(0, y - max(b, d), min(b, d) - y - 1)
    if dx * dx + dy * dy > radius_sq:
        return False
    if a == c or b == d:
        return True  # axis-aligned segment equals its own bounding box
    if dx == dy == 0:
        # Overlap along x and y is already established. Test the remaining
        # separating axis, the normal of the segment.
        cross = (x + .5 - a) * (d - b) - (y + .5 - b) * (c - a)
        if 2 * abs(cross) <= abs(c - a) + abs(d - b):
            return True
    for u, v in ((a, b), (c, d)):
        if max(0, x - u, u - x - 1) ** 2 + max(0, y - v, v - y - 1) ** 2 <= radius_sq:
            return True
    return any(_point_segment_sq(i, j, a, b, c, d) <= radius_sq
               for i in (x, x + 1) for j in (y, y + 1))


def octile(dx, dy):
    x, y = abs(dx), abs(dy)
    return max(x, y) + (_SQRT2 - 1) * min(x, y)


@dataclass(frozen=True)
class PlanResult:
    code: str
    synthetic: bool
    reason: str = ""
    path_xy: tuple[Point, ...] = ()

    @property
    def ok(self):
        return self.code == "OK"

    @property
    def length_m(self):
        return sum(math.dist(a, b) for a, b in zip(self.path_xy, self.path_xy[1:]))


class MapPlanner:
    def __init__(self, grid: GridMap, radius_m=0.56, divisions=8):
        radius_m, divisions = _real(radius_m), _index(divisions, 1)
        if radius_m <= 0:
            raise ValueError("positive radius and integer subdivisions required")
        self.grid, self.radius_m, self.divisions = grid, radius_m, divisions
        meta = grid.snapshot
        self.step_m = meta.resolution_m / divisions
        self._width, self._height = meta.width * divisions, meta.height * divisions
        self._walls = grid.blocked
        self._static = _inflate(meta.map_epoch, self._width, self._height,
                                self._walls, meta.resolution_m, radius_m, divisions)
        self._mask = bytearray(self._static)
        self.dynamic_cells = frozenset()
        self._incompatible = ""
        self._timestamp = meta.timestamp_s
        self._revision = meta.revision

    def _overlay(self, cells):
        def spans(delta):
            return _spans(delta, self._width, self._height, self.divisions,
                          self.radius_m / self.step_m)
        removed = self.dynamic_cells - cells
        for a, b in spans(removed):
            self._mask[a:b] = self._static[a:b]
        # Repaint overlapping dynamic footprints when clearing an old obstacle.
        for a, b in spans(cells if removed else cells - self.dynamic_cells):
            self._mask[a:b] = b"\1" * (b - a)
        self.dynamic_cells = cells

    def update_snapshot(self, live: GridMap) -> PlanResult:
        """Align the overlap of congruent grids in metres, never by array index.

        An incompatible update disables planning until a compatible snapshot
        arrives. A changed map epoch needs a new planner with a new prior.
        """
        base, new = self.grid.snapshot, live.snapshot
        x, y = self.grid._local(*new.origin[:2])
        i, j = round(x), round(y)
        # Origin quantization is local. Scale and heading errors accumulate
        # across the entire live grid, including patches larger than the prior.
        tol_cells = min(5e-3, max(1e-4, 5e-7 * (abs(x) + abs(y) + base.width + base.height)))
        extent = max(new.width, new.height)
        yaw_error = abs(math.remainder(new.origin[2] - base.origin[2], math.tau))
        reason = ""
        if (base.scene, base.map_id, base.map_epoch, base.synthetic) != (
                new.scene, new.map_id, new.map_epoch, new.synthetic):
            reason = "map identity, epoch or source changed"
        elif new.timestamp_s <= self._timestamp or new.revision <= self._revision:
            reason = "out-of-order map"
        elif (not math.isclose(base.resolution_m, new.resolution_m, rel_tol=1e-5, abs_tol=1e-6) or
              yaw_error > 1e-5 or
              abs(new.resolution_m - base.resolution_m) * extent > _MAX_GRID_DRIFT_M or
              yaw_error * extent * base.resolution_m > _MAX_GRID_DRIFT_M or
              abs(x - i) > tol_cells or abs(y - j) > tol_cells):
            reason = "incompatible grid geometry"
        elif i >= base.width or j >= base.height or i + new.width <= 0 or j + new.height <= 0:
            reason = "no physical overlap"
        self._incompatible = reason
        if reason:
            # Rejection cannot authorize clearing any part of the previous map.
            return PlanResult("MAP_INCOMPATIBLE", base.synthetic, reason)
        self._timestamp, self._revision = new.timestamp_s, new.revision
        aligned = frozenset((u + i, v + j) for u, v in live.blocked
                            if 0 <= u + i < base.width and 0 <= v + j < base.height)
        if (new.coverage_mode == "partial" or i > 0 or j > 0 or
                i + new.width < base.width or j + new.height < base.height):
            aligned |= frozenset((u, v) for u, v in self.dynamic_cells
                                 if not (i <= u < i + new.width and j <= v < j + new.height))
        self._overlay(aligned - self._walls)
        return PlanResult("OK", base.synthetic)

    def _clear(self, start, end):
        a, b = start
        c, d = end
        meta = self.grid.snapshot
        r = self.radius_m / meta.resolution_m + _EPS
        if min(a, b, c, d, meta.width - a, meta.width - c,
               meta.height - b, meta.height - d) <= r:
            return False
        for i in range(math.floor(min(a, c) - r), math.floor(max(a, c) + r) + 1):
            for j in range(math.floor(min(b, d) - r), math.floor(max(b, d) + r) + 1):
                if ((i, j) in self._walls or (i, j) in self.dynamic_cells) and (
                        _touches(a, b, c, d, i, j, r * r)):
                    return False
        return True

    def swept_clear(self, path_xy):
        """Sweep the entire disk over each segment, in pieces <= 2.5 cm."""
        if self._incompatible or path_xy is None:
            return False
        prev = None
        for point in path_xy:
            try:
                cur = self.grid._local(*_pair(point))
            except (TypeError, ValueError, OverflowError):
                return False
            if not all(map(math.isfinite, cur)):
                return False
            if prev is None:
                if not self._clear(cur, cur):
                    return False
                prev = cur
                continue
            distance = math.dist(prev, cur) * self.grid.snapshot.resolution_m
            pieces = max(1, math.ceil(distance / .025))
            a, b = prev
            for i in range(1, pieces + 1):
                p = (a + (cur[0] - a) * i / pieces, b + (cur[1] - b) * i / pieces)
                if not self._clear(prev, p):
                    return False
                prev = p
        return prev is not None

    def _anchor(self, point):
        """Join an off-lattice observation pose to a collision-free node."""
        n = self.divisions
        x, y = (v * n for v in point)
        neighbors = [(i, j) for i in {math.floor(x), math.ceil(x)}
                     for j in {math.floor(y), math.ceil(y)}]
        for i, j in sorted(neighbors, key=lambda p: math.dist((x, y), p)):
            if i < self._width and j < self._height and not self._mask[j * self._width + i]:
                if self._clear(point, (i / n, j / n)):
                    return i, j
        return None

    def _astar(self, start, goal, margin_m):
        w, h = self._width, self._height
        x0, y0, x1, y1 = 0, 0, w - 1, h - 1
        if margin_m is not None:
            if not math.isfinite(margin_m) or margin_m < 0:
                raise ValueError("nonnegative local search margin required")
            m = math.ceil(margin_m / self.step_m)
            x0, x1 = max(0, min(start[0], goal[0]) - m), min(x1, max(start[0], goal[0]) + m)
            y0, y1 = max(0, min(start[1], goal[1]) - m), min(y1, max(start[1], goal[1]) + m)
        blocked = self._mask
        sx, sy = start
        gx, gy = goal
        src, dst = sy * w + sx, gy * w + gx
        costs = {src: 0.0}
        parent = {}
        queue = [(octile(gx - sx, gy - sy), 0.0, src)]
        steps = ((1, 0), (-1, 0), (0, 1), (0, -1),
                 (1, 1), (-1, 1), (1, -1), (-1, -1))
        while queue:
            _, neg_cost, node = heapq.heappop(queue)
            if -neg_cost != costs[node]:
                continue
            if node == dst:
                path = []
                while True:
                    y, x = divmod(node, w)
                    path.append(self.grid._world(x / self.divisions, y / self.divisions))
                    if node == src:
                        return path[::-1]
                    node = parent[node]
            y, x = divmod(node, w)
            for dx, dy in steps:
                nx, ny = x + dx, y + dy
                adj = node + dx + dy * w
                if not (x0 <= nx <= x1 and y0 <= ny <= y1) or blocked[adj]:
                    continue
                diagonal = dx != 0 and dy != 0
                if diagonal and (blocked[node + dx] or blocked[node + dy * w]):
                    continue
                cost = (_SQRT2 if diagonal else 1) - neg_cost
                if cost + 1e-12 >= costs.get(adj, math.inf):
                    continue
                parent[adj] = node
                costs[adj] = cost
                heapq.heappush(queue, (cost + octile(gx - nx, gy - ny), -cost, adj))
        return []

    def plan(self, start_xy, goal_xy, *, margin_m=None) -> PlanResult:
        """Plan in world metres, optionally inside a local start/goal box plus margin."""
        synthetic = self.grid.snapshot.synthetic
        if self._incompatible:
            return PlanResult("MAP_INCOMPATIBLE", synthetic, self._incompatible)
        endpoints = []
        for point, code in ((start_xy, "START_BLOCKED"), (goal_xy, "GOAL_BLOCKED")):
            try:
                xy = _pair(point)
            except (TypeError, ValueError, OverflowError):
                return PlanResult(code, synthetic, "expected two finite metric coordinates")
            p = self.grid._local(*xy)
            if not all(map(math.isfinite, p)) or not self._clear(p, p):
                return PlanResult(code, synthetic, "invalid point or footprint intersects obstacle/boundary")
            endpoints.append((xy, p))
        (start, a), (goal, b) = endpoints
        if start == goal:
            return PlanResult("OK", synthetic, path_xy=(start,))
        src, dst = self._anchor(a), self._anchor(b)
        if src is None or dst is None:
            return PlanResult("NO_PATH", synthetic, "no safe connector to search lattice")
        path = self._astar(src, dst, margin_m)
        if not path:
            return PlanResult("NO_PATH", synthetic, "search area exhausted")
        if math.dist(start, path[0]) <= _EPS:
            path[0] = start
        else:
            path.insert(0, start)
        if math.dist(goal, path[-1]) <= _EPS and len(path) > 1:
            path[-1] = goal
        else:
            path.append(goal)
        if not self.swept_clear(path):
            return PlanResult("NO_PATH", synthetic, "swept disk intersects obstacle")
        return PlanResult("OK", synthetic, path_xy=tuple(path))

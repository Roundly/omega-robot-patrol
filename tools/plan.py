"""Offline grid planning for the two public Omega-Robot teaching maps."""

import argparse
import csv
import heapq
import json
import math
from pathlib import Path


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
# Subdivide a 20 cm cell into eight intervals to resolve the diagonal mall gap.
DIVISIONS = 8


def load_scene(folder):
    # Only the bundled, axis-aligned maps with simple P5 headers are supported.
    lines = (folder / "map.yaml").read_text(encoding="utf-8").splitlines()
    cfg = dict(line.split(": ", 1) for line in lines if line.strip())
    if (cfg["image"] != "map.pgm" or json.loads(cfg["origin"]) != [0, 0, 0]
            or cfg["negate"] != "0" or cfg["mode"] != "trinary"):
        raise ValueError("Expected an unrotated, zero-origin teaching map")
    step = float(cfg["resolution"])
    magic, size, value, data = (folder / "map.pgm").read_bytes().split(b"\n", 3)
    width, height = map(int, size.split())
    if (magic != b"P5" or value != b"255" or len(data) != width * height
            or not math.isfinite(step) or step <= 0):
        raise ValueError("Unsupported PGM or map resolution")
    # PGM rows start at the top. Treat unknown cells as occupied.
    walls = {(i % width, height - 1 - i // width)
             for i, gray in enumerate(data) if gray != 254}
    points = json.loads((folder / "waypoints.json").read_text(encoding="utf-8"))
    if points["frame"] != "map" or points["units"] != "m":
        raise ValueError("Expected metric waypoints in the map frame")
    return width, height, step, walls, points["waypoints"]


def inflate(walls, width, height, radius):
    """Test centre-to-square distances, with all lengths in search steps."""
    half = DIVISIONS // 2
    width, height = DIVISIONS * width, DIVISIONS * height
    if radius >= min(width, height) / 2:
        raise ValueError("Envelope is too large for this map")
    reach = math.ceil(radius + half)
    span = range(-reach, reach + 1)
    offsets = [(dx + half, dy + half) for dx in span for dy in span
               if math.hypot(max(0, abs(dx) - half), max(0, abs(dy) - half)) <= radius]
    blocked = {(DIVISIONS * x + dx, DIVISIONS * y + dy)
               for x, y in walls for dx, dy in offsets}
    return {(x, y) for x in range(width) for y in range(height)
            if min(x, y, width - x, height - y) > radius
            and (x, y) not in blocked}


def astar(free, start, goal):
    queue = [(0, 0, start)]
    cost = {start: 0}
    parent = {}
    while queue:
        _, distance, cell = heapq.heappop(queue)
        if distance != cost[cell]:
            continue
        if cell == goal:
            path = [goal]
            while path[-1] != start:
                path.append(parent[path[-1]])
            return path[::-1]
        x, y = cell
        for adj in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if adj not in free or distance + 1 >= cost.get(adj, math.inf):
                continue
            cost[adj] = distance + 1
            parent[adj] = cell
            estimate = abs(adj[0] - goal[0]) + abs(adj[1] - goal[1])
            heapq.heappush(queue, (cost[adj] + estimate, cost[adj], adj))
    return []


def plan(scene, radius, blocks):
    width, height, step, walls, points = load_scene(EXAMPLES / scene)

    def cell(x, y):
        if not (0 <= x < width * step and 0 <= y < height * step):
            raise ValueError(f"Outside map: {x}, {y}")
        return math.floor(round(x / step, 10)), math.floor(round(y / step, 10))

    for spec in blocks:
        x, y = map(float, spec.split(","))
        walls.add(cell(x, y))
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Radius must be finite and positive")
    stride = step / DIVISIONS
    free = inflate(walls, width, height, radius / stride)
    rows = []
    last = None
    for point in points:
        name = point["id"]
        dest = (round(point["x"] / stride), round(point["y"] / stride))
        if dest not in free:
            raise ValueError(f"{name} is blocked after inflation")
        segment = astar(free, last, dest) if last is not None else [dest]
        if not segment:
            raise ValueError(f"No path to {name}")
        for x, y in segment[1:] if len(segment) > 1 else segment:
            rows.append((len(rows), round(x * stride, 6), round(y * stride, 6), name))
        last = dest
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("mall", "river"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--radius", type=float, default=0.56, help="Envelope radius in metres")
    parser.add_argument("--block", action="append", default=[], metavar="X,Y",
                        help="Occupy one extra cell in map coordinates. Repeat as needed.")
    args = parser.parse_args()
    try:
        rows = plan(args.scene, args.radius, args.block)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("sample", "x_m", "y_m", "target"))
        writer.writerows(rows)
    length = sum(math.dist(a[1:3], b[1:3]) for a, b in zip(rows, rows[1:]))
    print(f"{args.scene}: {len(rows)} samples, {length:.2f} m -> {args.out}")


if __name__ == "__main__":
    main()

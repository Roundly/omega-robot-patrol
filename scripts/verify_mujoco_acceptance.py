#!/usr/bin/env python3
"""Run the v4 through v16 synthetic acceptance cases on CPU with MuJoCo 3.3.7.

From the repository root, run
    PYTHONPATH=src .venv/bin/python scripts/verify_mujoco_acceptance.py
Add --glfw to also compare offscreen rendered depth with the CPU rays.
Kinematic motion uses a prescribed reaction/braking profile, not a motor model.
"""
from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from xml.etree import ElementTree as ET

# Avoid importing a platform GL backend even on Linux without libglfw.
# The optional check creates its own GLFW context explicitly.
if __name__ == "__main__":
    os.environ["MUJOCO_GL"] = "disable"

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.omega import interpolate, verify
from patrol_vn.contracts import CaptureBundle, Intrinsics, ObservationPose, Pose2D, RecheckRequest
from patrol_vn.depth_guard import DepthGuard, native_intrinsics, stopping_distance
from patrol_vn.event_store import EventStore
from patrol_vn.geo import PoseBuffer, chest_d435, wrap_pose_sample
from patrol_vn.map_planner import MapPlanner, load_map
from patrol_vn.mission_fsm import MissionFSM
from patrol_vn.vision_pipeline import Detection, VisionPipeline

REPORT = ROOT / "build/local_sim/mujoco_acceptance_report.json"
W, H = 640, 480
CAMERA = "chest_d435"
FPS = 30
FRONT = 2.0
SPEED, REACTION, BRAKE, ENVELOPE = .5, .25, .8, .32
CLOSURE_MODULES = ("test_v6_closure", "test_v7_closure", "test_v8_closure", "test_v9_closure",
                   "test_v10_closure", "test_v11_closure", "test_v12_closure", "test_v13_closure",
                   "test_v14_closure", "test_v15_closure", "test_v16_closure")
V8_EXTERIOR_X = (1.083, 1.085, 1.088, 1.090, 1.105)
V8_POSTS = ((.65, .72), (.65, .71), (.65, .70), (.72, .72))
V8_STEPS = (1, 3, 5)
# Thickness, top height and first invisible frame. Test both matched top
# height and matched centre height, plus the v7 top with the thicker plate.
V8_PLATES = ((.0005, .445, 5), (.010, .445, 5), (.010, .447, 6), (.010, .44975, 8))
DEPTH_ENCODINGS = ("exact", "1mm")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def depth_mm(depth):
    """Round optical Z to the sensor's uint16 millimetres, then adapt to metres."""
    return np.rint(depth * 1000).astype(np.uint16).astype(np.float32) / 1000


def _depth_guards(world, *, vectorized=True):
    # The camera transform is known exactly in the simulator. Exercise both
    # real-mode calibration enforcement and the ordinary synthetic path.
    camera = replace(chest_d435(), calibrated=True)
    return {(encoding, synthetic, pose):
            DepthGuard(intrinsics=world.intr, camera=None if synthetic else camera,
                       synthetic=synthetic, use_numpy=vectorized, require_vectorized=vectorized)
            for encoding, synthetic, pose in itertools.product(DEPTH_ENCODINGS, (False, True),
                                                               (False, True))}


class World:
    """Original robot with a scene or a test box, assembled entirely in memory."""

    def __init__(self, scene=None, length=None, *, wall=None, post=None, oblique_deg=None,
                 oblique_height_m=.50, upper_box=None, slider_size=None,
                 upper_size=(.04, .04, .04), moving_upper=False):
        source = ROOT / "models/omega.xml"
        model = ET.parse(source)
        for mesh in model.findall("asset/mesh[@file]"):
            mesh.set("file", str(source.parent / mesh.get("file")))
        world = model.find("worldbody")
        if scene:
            world.remove(world.find("geom[@name='floor']"))
            for geom in ET.parse(ROOT / "examples" / scene / "scene.xml").findall("worldbody/geom"):
                world.append(geom)
        else:
            # The stock plane has a 2 m visual extent. Give the CPU rays
            # floor support throughout the full 5 m calibrated range.
            world.find("geom[@name='floor']").set("size", "12 12 .03")
            if wall is not None:
                height, distance = wall
                ET.SubElement(world, "geom", name="block_wall", type="box",
                              pos=f"{distance+.05} 0 {height/2}", size=f".05 2 {height/2}")
                if post is not None:
                    ET.SubElement(world, "geom", name="block_post", type="box",
                                  pos=" ".join(map(str, post)), size=".04 .04 .40")
            elif oblique_deg is not None:
                body = ET.SubElement(world, "body", name="slider", mocap="true",
                                     euler=f"0 0 {math.radians(oblique_deg)}")
                size = slider_size or (.25, .02, oblique_height_m/2)
                ET.SubElement(body, "geom", name="block_oblique", type="box",
                              size=" ".join(map(str, size)), group="5",
                              contype="1", conaffinity="2")
                if upper_box is not None:
                    parent, pos = world, " ".join(map(str, upper_box))
                    if moving_upper:
                        parent = ET.SubElement(world, "body", name="panel", mocap="true", pos=pos)
                        pos = "0 0 0"
                    ET.SubElement(parent, "geom", name="block_upper", type="box",
                                  pos=pos, size=" ".join(map(str, upper_size)), group="5",
                                  contype="1", conaffinity="2")
            else:
                ET.SubElement(world, "geom", name="low_box", type="box",
                              pos=f"{FRONT + length/2} 0 .05", size=f"{length/2} .4 .05")
        # Mask the robot from virtual depth only. All robot collision geoms
        # remain in mj_forward, with the same contact bits as tools/omega.py.
        for geom in world.findall("geom"):
            geom.attrib.update(group="5", contype="1", conaffinity="2")
        self.model = mj.MjModel.from_xml_string(ET.tostring(model.getroot(), encoding="unicode"))
        self.data = mj.MjData(self.model)
        self.obstacles = {i for i in range(self.model.ngeom)
                          if self.model.geom(i).name.startswith(("block_", "low_box"))}
        self.wheels = {i for i in range(self.model.ngeom)
                       if self.model.body(self.model.geom_bodyid[i]).name.endswith("_wheel")}
        require(bool(self.wheels) and bool(self.obstacles), "missing collision geometry")
        self.intr = native_intrinsics(W, H, math.radians(float(self.model.camera(CAMERA).fovy[0])))
        self.surfaces = np.flatnonzero(self.model.geom_group == 5)
        self.ray_x = (np.arange(W) + .5 - self.intr.cx) / self.intr.fx
        self.ray_y = (self.intr.cy - np.arange(H)[:, None] - .5) / self.intr.fy

    def place(self, x, y=0., yaw=0., elevator=.60):
        self.data.qpos[:7] = [x, y, .002, math.cos(yaw/2), 0, 0, math.sin(yaw/2)]
        self.data.joint("elevator_joint").qpos[0] = elevator
        mj.mj_forward(self.model, self.data)
        hits = [set(pair) for pair in self.data.contact.geom if not self.obstacles.isdisjoint(pair)]
        return len(hits), sum(not self.wheels.isdisjoint(pair) for pair in hits)

    def depth(self):
        """Exact intersections for the group-5 planes and oriented boxes.

        MuJoCo 3.3.7's mj_multiRay can miss the front face near a silhouette.
        Solve each slab interval in geom coordinates instead. The local camera
        direction (x, y, -1) is unnormalized so its parameter is optical Z.
        """
        camera = self.data.camera(CAMERA)
        depth = np.full((H, W), np.inf)
        for geom_id in self.surfaces:
            geom = self.data.geom(geom_id)
            rotation = geom.xmat.reshape(3, 3).T
            origin = rotation @ (camera.xpos - geom.xpos)
            basis = rotation @ camera.xmat.reshape(3, 3)
            directions = [a*self.ray_x + b*self.ray_y - c for a, b, c in basis]
            size = self.model.geom_size[geom_id]
            kind = self.model.geom_type[geom_id]
            with np.errstate(divide="ignore", invalid="ignore"):
                if kind == mj.mjtGeom.mjGEOM_PLANE:
                    d = -origin[2] / directions[2]
                    hit = (directions[2] < 0) & (d > 0)
                    for axis in (0, 1):
                        if size[axis] > 0:
                            hit &= np.abs(origin[axis] + d*directions[axis]) <= size[axis]
                else:
                    require(kind == mj.mjtGeom.mjGEOM_BOX, "unsupported depth geometry")
                    entry, exit_ = -np.inf, np.inf
                    for o, r, half in zip(origin, directions, size):
                        lo, hi = (-half-o)/r, (half-o)/r
                        entry = np.maximum(entry, np.minimum(lo, hi))
                        exit_ = np.minimum(exit_, np.maximum(lo, hi))
                    d = np.where(entry >= 0, entry, exit_)
                    hit = (exit_ >= entry) & (d > 0)
                np.minimum(depth, d, out=depth, where=hit)
        depth[~np.isfinite(depth)] = 0.
        return depth.astype(np.float32)

    def ray_error(self, depth):
        """Independent scalar MuJoCo oracle, including the old 32 mm miss."""
        camera = self.data.camera(CAMERA)
        groups = np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8)
        geom = np.empty(1, np.int32)
        maximum = 0.
        for v in (*range(0, H, 13), 350, H-1):
            for u in (*range(0, W, 17), 300, W-1):
                direction = camera.xmat.reshape(3, 3) @ [self.ray_x[u], self.ray_y[v, 0], -1.]
                length = np.linalg.norm(direction)
                distance = mj.mj_ray(self.model, self.data, camera.xpos, direction/length,
                                     groups, 1, -1, geom)
                expected = max(0., distance/length)
                maximum = max(maximum, abs(float(depth[v, u])-expected))
        require(maximum < .001, f"scalar ray mismatch {maximum} m")
        return float(maximum)


def ray_geometry():
    world = World(length=.6)
    errors = []
    for x, yaw in ((0., 0.), (.5, .3)):
        world.place(x, yaw=yaw)
        errors.append(world.ray_error(world.depth()))
    world = World(oblique_deg=-52)
    world.data.mocap_pos[0] = [.9, .12, .25]
    world.place(0.)
    errors.append(world.ray_error(world.depth()))
    return dict(max_error_m=max(errors), views=len(errors))


def approach(length, elevator=.60):
    world = World(length=length)
    guard = DepthGuard(intrinsics=world.intr, require_vectorized=True, require_elevator_feedback=True,
                       x_front_m=ENVELOPE, t_react=REACTION, a_eff=BRAKE)
    first = None
    contacts = wheels = 0
    for frame in range(5 * FPS):
        t = frame / FPS
        # Continue at 0.5 m/s during reaction, then integrate constant deceleration.
        elapsed = 0 if first is None else max(0., t - first["time_s"] - REACTION)
        braking = min(SPEED/BRAKE, elapsed)
        speed = max(0., SPEED - BRAKE * braking)
        x = SPEED * (t - elapsed + braking) - .5 * BRAKE * braking**2
        count, touching = world.place(x, elevator=elevator)
        contacts += count
        wheels += touching
        measured = world.data.joint("elevator_joint").qpos[0]
        decision = guard.process(world.depth(), timestamp_s=t, now_s=t, speed_mps=speed,
                                 pose=Pose2D(x, 0, 0), elevator_h_m=measured)
        if decision.stop and first is None:
            first = dict(time_s=t, status=decision.status, obstacle_x_m=FRONT-x,
                         clearance_m=FRONT-x-ENVELOPE, nearest_m=decision.nearest_m,
                         latched=decision.latched)
        if first is not None:
            require(decision.stop, "inhibit released during braking")
        if speed == 0:
            break
    require(first is not None and speed == 0 and not contacts, f"unsafe approach {first}, {contacts}")
    if elevator == .60:
        require(first["status"] == "STOP_BLIND_APPROACH" and first["latched"] and decision.latched
                and first["time_s"] > 0 and first["clearance_m"] > .8
                and abs(first["nearest_m"] - first["obstacle_x_m"]) < .005,
                f"leading edge not protected {first}")
    else:
        require(first["time_s"] == 0 and first["status"] == "FAULT_ELEVATOR_MISMATCH",
                f"missed interlock {first}")
    # Positive control, outside the guarded run. An unbraked traversal must
    # actually put the wheels into this box with this model and contact mask.
    _, control_hits = world.place(FRONT-.24, elevator=elevator)
    require(control_hits > 0, "wheel contact control did not collide")
    return dict(length_m=length, height_m=.1, elevator_h_m=elevator, first_stop=first,
                standstill_s=t, final_clearance_m=FRONT-x-ENVELOPE, final_speed_mps=speed,
                contacts=contacts, wheel_contacts=wheels, unbraked_control_wheel_contacts=control_hits)


def wall_turn(world, x=5.7, y=6.1):
    guards = {name: DepthGuard(intrinsics=world.intr, require_vectorized=True)
              for name in ("with_pose", "without_pose")}
    counts = {name: {} for name in guards}
    for degree in range(91):
        pose = Pose2D(x, y, math.radians(degree))
        count, _ = world.place(pose.x_m, pose.y_m, pose.yaw_rad)
        require(not count, "turn pose collides")
        stamp = degree / FPS
        depth = world.depth()
        for name, guard in guards.items():
            decision = guard.process(depth, timestamp_s=stamp, now_s=stamp,
                                     pose=pose if name == "with_pose" else None)
            statuses = counts[name]
            statuses[decision.status] = statuses.get(decision.status, 0) + 1
            require(not decision.latched and decision.status in ("CLEAR", "STOP_OBSTACLE"),
                    f"unexpected {name} decision at {degree} deg: {decision}")
    for name, statuses in counts.items():
        require("CLEAR" in statuses and "STOP_OBSTACLE" in statuses,
                f"wall was not tracked through its lateral exit {name} {statuses}")
    latches = sum(statuses.get("STOP_BLIND_LATCHED", 0) for statuses in counts.values())
    return dict(frames=91, fps=FPS, statuses=counts, false_blind_latches=latches)


def v7_wall_post():
    """A separate 80 cm post enters the rotating wall view at 11 degrees."""
    post = (.65, .72, .40)
    world = World(wall=(1.60, 1.), post=post)
    return dict(post_center_m=post, height_m=1.60, distance_m=1., **wall_turn(world, 0., 0.))


def v8_wall_post(x, y):
    """Measure each view once, keeping independent histories for each sweep."""
    post = (x, y, .40)
    world = World(wall=(1.60, 1.), post=post)
    sensor = DepthGuard(intrinsics=world.intr, require_vectorized=True)
    guards = {(step, mode): DepthGuard(intrinsics=world.intr, require_vectorized=True)
              for step in V8_STEPS for mode in ("with_pose", "without_pose")}
    counts = {f"{step}deg_{mode}": {"CLEAR": 0, "STOP_OBSTACLE": 0} for step, mode in guards}
    for degree in range(91):
        yaw = math.radians(degree)
        require(not world.place(0., yaw=yaw)[0], "post or wall overlaps robot")
        reading = sensor._vector_hits(world.depth(), sensor.braking["d_min"], world.intr)
        for (step, mode), guard in guards.items():
            if degree % step:
                continue
            t = (degree // step)/FPS
            pose = Pose2D(0., 0., yaw) if mode == "with_pose" else None
            d = guard._update(t, t, 0., None, False, pose, lambda _: (reading, world.intr))
            history = counts[f"{step}deg_{mode}"]
            require(not d.latched and d.status in history,
                    f"post={post}, step={step}, {mode}, angle={degree}: {d}")
            history[d.status] += 1
    require(all(c["STOP_OBSTACLE"] for c in counts.values()), "wall not observed")
    return dict(post_center_m=post, statuses=counts, false_blind_latches=0, wheel_contacts=0)


def _wall_post_case(geometry):
    """Replay both directions independently, continuing each negative outward turn."""
    x, y, sign = geometry
    post = (x, sign*y, .40)
    world = World(wall=(1.60, 1.), post=post)
    sensor = DepthGuard(intrinsics=world.intr, require_vectorized=True)
    frames = {encoding: [] for encoding in DEPTH_ENCODINGS}
    for degree in range(111 if sign < 0 else 91):
        yaw = math.radians(sign*degree)
        require(not world.place(0., yaw=yaw)[0], f"overlap at post={post}, angle={sign*degree}")
        depth = world.depth()
        for encoding, data in zip(DEPTH_ENCODINGS, (depth, depth_mm(depth))):
            frames[encoding].append(sensor._vector_hits(data, sensor.braking["d_min"], world.intr))

    results = {}
    for encoding, readings in frames.items():
        statuses = {"CLEAR": 0, "STOP_OBSTACLE": 0}
        sweeps = follow_through = 0
        for step, returning, with_pose in itertools.product(V8_STEPS, (False, True), (False, True)):
            guard = DepthGuard(intrinsics=world.intr, require_vectorized=True)
            angles = list(range(0, 91, step))
            if returning:
                angles.reverse()
            elif sign < 0:
                # Continue from the same history, including the endpoint for 3° steps.
                angles.extend(range(90 + step, 110, step))
                angles.append(110)
            observed = False
            for frame, degree in enumerate(angles):
                t = frame/FPS
                pose = Pose2D(0., 0., math.radians(sign*degree)) if with_pose else None
                d = guard._update(t, t, 0., None, False, pose, lambda _: (readings[degree], world.intr))
                require(not d.latched and d.status in statuses,
                        f"post={post}, {encoding}, step={step}, returning={returning}, "
                        f"pose={with_pose}, angle={sign*degree}: {d}")
                if degree <= 90:
                    statuses[d.status] += 1
                    observed |= d.status == "STOP_OBSTACLE"
                elif degree == 110:
                    require(d.status == "CLEAR", f"post={post}, {encoding}, step={step}, -110°: {d}")
                    follow_through += 1
            require(observed, f"wall at post={post} never observed")
            sweeps += 1
        results[encoding] = dict(statuses=statuses, sweeps=sweeps, follow_through=follow_through)
    return results


def v9_wall_post_matrix_96():
    geometries = [(x, y, sign) for x, y in V8_POSTS for sign in (-1, 1)]
    # Each worker retains a pair of full-resolution measurement histories.
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 4)) as pool:
        results = list(pool.map(_wall_post_case, geometries))
    report = {}
    for encoding in DEPTH_ENCODINGS:
        runs = [r[encoding] for r in results]
        sweeps = sum(r["sweeps"] for r in runs)
        clears = sum(r["follow_through"] for r in runs)
        statuses = {status: sum(r["statuses"][status] for r in runs)
                    for status in ("CLEAR", "STOP_OBSTACLE")}
        require(sweeps == 96 and clears == 24 and sum(statuses.values()) == 4512,
                f"incomplete wall/post matrix: {encoding}, {sweeps}, {clears}, {statuses}")
        report[encoding] = dict(sweeps=sweeps, frames=sum(statuses.values()), statuses=statuses,
                                false_blind_latches=0, clear_at_minus_110=clears, wheel_contacts=0)
    return report


PAUSE_RATES = (10, 30)
PAUSE_LENGTHS = (1, 5)


def _pause_reading(sensor, data):
    required, intr = sensor.braking["d_min"], sensor.intrinsics
    if sensor.use_numpy:
        return sensor._vector_hits(data, required, intr)
    # Exercise the stdlib list adapter without retaining Python float objects
    # for an entire sweep. The original array holds the same raw depths.
    reading = sensor._scalar_hits(data.tolist(), required, intr)
    return replace(reading, depth_m=data)


def _paused_wall_post_case(case):
    """Measure each view once, including a separate full scalar raster replay."""
    side, vectorized = case
    world = World(wall=(1.60, 1.), post=(.65, side*.72, .40))
    sensor = DepthGuard(intrinsics=world.intr, use_numpy=vectorized, require_vectorized=vectorized)
    readings = {}
    for degree in range(54, 111):
        yaw = math.radians(side*degree)
        require(not world.place(0., yaw=yaw)[0], f"post overlaps robot at {side*degree}°")
        depth = world.depth()
        for encoding, data in zip(DEPTH_ENCODINGS, (depth, depth_mm(depth))):
            readings[encoding, degree] = _pause_reading(sensor, data)

    sweeps = frames = held = clears = 0
    for fps, pause in itertools.product(PAUSE_RATES, PAUSE_LENGTHS):
        angles = [54, 55] + [55]*pause + list(range(56, 111))
        for key, guard in _depth_guards(world, vectorized=vectorized).items():
            encoding, synthetic, with_pose = key
            context = f"side={side}, numpy={vectorized}, fps={fps}, pause={pause}, mode={key}"
            for frame, degree in enumerate(angles):
                t = frame/fps
                pose = Pose2D(0., 0., math.radians(side*degree)) if with_pose else None
                d = guard._update(t, t, 0., None, False, pose,
                                  lambda _: (readings[encoding, degree], world.intr))
                require(d.synthetic == synthetic and not d.latched and
                        d.status in ("CLEAR", "STOP_OBSTACLE"),
                        f"{context}, frame={frame}, angle={degree}: {d}")
                if degree == 55:
                    require(d.status == "STOP_OBSTACLE" and guard._tracks.occluded,
                            f"lost hidden corner at {context}, frame={frame}: {d}")
                    if frame > 1:
                        held += 1
                if degree == 110:
                    require(d.status == "CLEAR" and not guard._tracks.occluded,
                            f"failed to clear at {context}: {d}")
                    clears += 1
                frames += 1
            sweeps += 1
    return dict(sweeps=sweeps, frames=frames, held_pause_frames=held, clear_at_110=clears)


def v10_paused_wall_post_turn():
    """Pause with a hidden corner, then follow it through the lateral exit."""
    cases = itertools.product((-1, 1), (False, True))
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 4)) as pool:
        results = list(pool.map(_paused_wall_post_case, cases))
    totals = {key: sum(run[key] for run in results) for key in results[0]}
    require(totals == dict(sweeps=128, frames=7680, held_pause_frames=384, clear_at_110=128),
            f"incomplete paused wall/post matrix: {totals}")
    return dict(encodings=DEPTH_ENCODINGS, fps=PAUSE_RATES, duplicate_frames=PAUSE_LENGTHS,
                backends=["scalar", "vectorized"], synthetic_modes=[False, True],
                pose_modes=[False, True], false_blind_latches=0, wheel_contacts=0, **totals)


def _pause_pixel(depth, side):
    # At 55°, this ray crosses z=.45 m between adjacent millimetre readings.
    # The optical centre is offset, so mirroring the scene changes the column.
    pixel = (412, 343 if side > 0 else 53)
    require(round(1000*float(depth[pixel])) == 910, f"unexpected pause ray at {pixel}")
    return pixel


def _boundary_pixel(depth, side):
    # The last bottom-row ray on the post rounds to 935 mm at -55° and
    # 934 mm at +55°. Seed both to 935 before applying the one-pixel change.
    pixel = (479, 231 if side < 0 else 392)
    expected = 935 if side < 0 else 934
    require(round(1000*float(depth[pixel])) == expected, f"unexpected boundary ray at {pixel}")
    return pixel


def _jitter_post_case(side, *, boundary=False, vectorized=True, pause_pairs=(),
                      resume_step=1, run_controls=True, entry_angle=54, control_angle=55,
                      wall_height=1.60):
    """Follow the same hidden corner through benign pauses and five unsafe changes."""
    wall = (wall_height, 1.)
    world = World(wall=wall, post=(.65, side*.72, .40))
    sensor = DepthGuard(intrinsics=world.intr, use_numpy=vectorized, require_vectorized=vectorized)
    pixel = _boundary_pixel if boundary else _pause_pixel
    before, after = (935, 934) if boundary else (910, 911)
    yaw_step = (55.002 if side < 0 else 54.997) if boundary else 55.001
    readings = {}

    def measure(label, scene, degree, shift=0., pixel_mm=None):
        yaw = math.radians(side*degree)
        pose = Pose2D(shift*math.cos(yaw), shift*math.sin(yaw), yaw)
        require(not scene.place(pose.x_m, pose.y_m, yaw)[0], f"collision at {label}, side={side}")
        depth = scene.depth()
        if pixel_mm is not None:
            depth[pixel(depth, side)] = pixel_mm/1000
        for encoding, data in zip(DEPTH_ENCODINGS, (depth, depth_mm(depth))):
            readings[label, encoding] = pose, _pause_reading(sensor, data)

    resume = [*range(int(control_angle)+1, 110, resume_step), 110]
    angles = {entry_angle, control_angle, *resume}
    if pause_pairs:
        angles.update(itertools.chain.from_iterable(pause_pairs))
    else:
        angles.add(yaw_step)
    for degree in sorted(angles):
        measure(degree, world, degree)
    if not pause_pairs:
        # Only this one pixel is quantized in the otherwise exact input.
        for mm in (before, after):
            measure(mm, world, 55, pixel_mm=mm)
        pause_pairs = ((55, yaw_step), (before, after))
    shifts = (-.005, -.001, .001, .005)
    control_pairs = []
    if run_controls:
        measure("missing_post", World(wall=wall), control_angle)
        for shift in shifts:
            measure(shift, world, control_angle, shift)
        control_pairs = [(control_angle, label) for label in ("missing_post", *shifts)]

    sweeps = controls = 0
    for start, perturbation in itertools.chain(pause_pairs, control_pairs):
        benign = (start, perturbation) in pause_pairs
        labels = [entry_angle, start, perturbation]
        if benign:
            labels.extend(resume)
        for key, guard in _depth_guards(world, vectorized=vectorized).items():
            encoding, synthetic, posed = key
            for frame, label in enumerate(labels):
                pose, reading = readings[label, encoding]
                t = frame/FPS
                # Posed translations with zero speed exercise the odometry
                # interlock independently of the reported speed.
                speed = label*FPS if not posed and label in shifts else 0.
                d = guard._update(t, t, speed, None, False, pose if posed else None,
                                  lambda _: (reading, world.intr))
                context = (f"side={side}, numpy={vectorized}, pause={start}->{perturbation}, "
                           f"mode={key}, label={label}: {d}")
                require(d.synthetic == synthetic, context)
                if frame == 2 and not benign:
                    require(d.latched and d.status == "STOP_BLIND_LATCHED", context)
                    controls += 1
                    continue
                require(not d.latched and d.status in ("CLEAR", "STOP_OBSTACLE"), context)
                if frame in (1, 2):
                    require(d.status == "STOP_OBSTACLE", context)
                    # The exact onset of occlusion depends on the sampled yaw.
                    if start in (55, before):
                        require(guard._tracks.occluded, context)
                if label == 110:
                    require(d.status == "CLEAR" and not guard._tracks.occluded, context)
                    sweeps += 1
    return sweeps, controls


def _paused_low_wall_case(geometry):
    height, distance, encoding = geometry
    world = World(wall=(height, distance))
    sensor = DepthGuard(intrinsics=world.intr, require_vectorized=True)
    readings = {}
    for angle in range(-5, 6):
        require(not world.place(0., yaw=math.radians(angle))[0], f"collision at {geometry}, {angle}")
        depth = world.depth()
        if encoding == "1mm":
            depth = depth_mm(depth)
        readings[angle] = sensor._vector_hits(depth, sensor.braking["d_min"], world.intr)
    sweeps = 0
    for side, pause in itertools.product((-1, 1), PAUSE_LENGTHS):
        angles = [5, 4, 3, 2] + [2]*pause + [1, 0, -1]
        for key, guard in _depth_guards(world).items():
            if key[0] != encoding or key[2]:  # No pose to re-establish the turn after the pause.
                continue
            for frame, degree in enumerate(angles):
                angle = side*degree
                t = frame/FPS
                d = guard._update(t, t, 0., None, False, None,
                                  lambda _: (readings[angle], world.intr))
                require(not d.latched and d.status == "STOP_OBSTACLE" and d.synthetic == key[1],
                        f"low wall {geometry}, pause={pause}, mode={key}, angle={angle}: {d}")
            sweeps += 1
    return sweeps


def v11_pause_jitter_and_low_wall():
    walls = ((.56, .666, "1mm"), (.60, .625, "exact"))
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 4)) as pool:
        post = [pool.submit(_jitter_post_case, side) for side in (-1, 1)]
        low = [pool.submit(_paused_low_wall_case, wall) for wall in walls]
        clears, controls = map(sum, zip(*(job.result() for job in post)))
        sweeps = sum(job.result() for job in low)
    require((clears, controls, sweeps) == (32, 80, 16),
            f"incomplete pause matrix: {clears}, {controls}, {sweeps}")
    return dict(encodings=DEPTH_ENCODINGS, synthetic_modes=[False, True], pose_modes=[False, True],
                micro_yaw_deg=.001, pixel_flip_mm=[910, 911], clear_at_110=clears,
                immediate_control_latches=controls, low_walls=walls, low_wall_sweeps=sweeps,
                duplicate_frames=PAUSE_LENGTHS, false_blind_latches=0, wheel_contacts=0)


def v12_pause_quantization_boundary():
    """Exercise the mirrored post at the bottom row and at a ray boundary."""
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 4)) as pool:
        jobs = [pool.submit(_jitter_post_case, side, boundary=True, vectorized=backend)
                for side, backend in itertools.product((-1, 1), (False, True))]
        results = [job.result() for job in jobs]
    require(all(result == (16, 40) for result in results), f"incomplete pause matrix: {results}")
    clears, controls = map(sum, zip(*results))
    return dict(encodings=DEPTH_ENCODINGS, backends=["scalar", "vectorized"],
                synthetic_modes=[False, True], pose_modes=[False, True],
                pause_angles_deg=[-55.002, 54.997], pixel_flip_mm=[935, 934],
                clear_at_110=clears, immediate_control_latches=controls,
                false_blind_latches=0, wheel_contacts=0)


def v13_silhouette_pause():
    """Sweep sub-pixel yaw across the foreground post and its background wall."""
    pairs = [(55., 54.995), (54.974, 54.971)]
    for step, angle in enumerate((54.950, 54.975, 55., 55.025, 55.050), 1):
        pairs.extend((angle, angle+sign*step/1000) for sign in (-1, 1))
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 4)) as pool:
        jobs = [pool.submit(_jitter_post_case, side, vectorized=backend, pause_pairs=pairs)
                for side, backend in itertools.product((-1, 1), (False, True))]
        results = [job.result() for job in jobs]
    require(all(run == (8*len(pairs), 40) for run in results),
            f"incomplete silhouette pause matrix: {results}")
    clears, controls = map(sum, zip(*results))
    return dict(encodings=DEPTH_ENCODINGS, backends=["scalar", "vectorized"],
                synthetic_modes=[False, True], pose_modes=[False, True],
                mirrored=True, start_angle_deg=54, pause_pairs_deg=pairs,
                clear_at_110=clears, immediate_control_latches=controls,
                false_blind_latches=0, wheel_contacts=0)


def v14_dense_micro_yaw_pause():
    """Check every millidegree start and both directions of sub-pixel yaw."""
    repros = ((54.995, 55.), (55.006, 55.011), (54.952, 54.953))
    # Integer millidegrees give identical cached views for common endpoints.
    # Replay every prefix independently. Resume first at 56°, then use the
    # wall/post matrix's 5° spacing through the lateral exit on each sweep.
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 6)) as pool:
        dense = []
        for direction in (1, -1):
            pairs = [(start/1000, (start+direction*step)/1000)
                     for start in range(54950, 55051) for step in range(1, 6)]
            dense.extend(pool.submit(_jitter_post_case, side, pause_pairs=pairs,
                                     resume_step=5, run_controls=direction == 1)
                         for side in (-1, 1))
        scalar = [pool.submit(_jitter_post_case, side, vectorized=False, pause_pairs=repros)
                  for side in (-1, 1)]
        runs = [job.result() for job in dense + scalar]
    require(runs == [(4040, 40)]*2 + [(4040, 0)]*2 + [(24, 40)]*2,
            f"incomplete dense pause or control matrix: {runs}")
    clears, controls = map(sum, zip(*runs))
    return dict(encodings=DEPTH_ENCODINGS, synthetic_modes=[False, True], pose_modes=[False, True],
                start_range_deg=[54.950, 55.050], increment_deg=.001, mirrored=True,
                outward_histories=sum(n for n, _ in runs[:2]),
                reverse_histories=sum(n for n, _ in runs[2:4]),
                scalar_pairs_deg=repros, scalar_histories=sum(n for n, _ in runs[4:]),
                clear_at_110=clears, immediate_control_latches=controls,
                false_blind_latches=0, wheel_contacts=0)


def v15_top_corner_silhouette_pause():
    """The top corner changes ownership by a single pixel during this pause."""
    pair = (52.698, 52.697)
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 4)) as pool:
        jobs = [pool.submit(_jitter_post_case, side, vectorized=backend, pause_pairs=(pair,),
                            entry_angle=52, control_angle=pair[0])
                for side, backend in itertools.product((-1, 1), (False, True))]
        runs = [job.result() for job in jobs]
    require(runs == [(8, 40)]*4, f"incomplete corner pause matrix: {runs}")
    clears, controls = map(sum, zip(*runs))
    return dict(encodings=DEPTH_ENCODINGS, backends=["scalar", "vectorized"],
                synthetic_modes=[False, True], pose_modes=[False, True], mirrored=True,
                start_angle_deg=52, pause_pair_deg=pair, clear_at_110=clears,
                immediate_control_latches=controls, false_blind_latches=0, wheel_contacts=0)


def v16_floor_flank_and_unposed_sliver_pause():
    """Resume a turn after a floor silhouette change or a one-pixel wall sliver."""
    cases = ((.60, 52, (52.698, 52.697)), (1.60, 77, (78, 77.995)))
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 4)) as pool:
        jobs = [pool.submit(_jitter_post_case, side, vectorized=backend, pause_pairs=(pair,),
                            entry_angle=entry, control_angle=pair[0], wall_height=height)
                for (height, entry, pair), side, backend in
                itertools.product(cases, (-1, 1), (False, True))]
        runs = [job.result() for job in jobs]
    require(runs == [(8, 40)]*8, f"incomplete floor/sliver pause matrix: {runs}")
    clears, controls = map(sum, zip(*runs))
    return dict(encodings=DEPTH_ENCODINGS, backends=["scalar", "vectorized"],
                synthetic_modes=[False, True], pose_modes=[False, True], mirrored=True,
                wall_height_entry_and_pause_angles=cases, clear_at_110=clears,
                immediate_control_latches=controls, false_blind_latches=0, wheel_contacts=0)


WALL_TURNS = (
    (1.60, .70, 0, 90, 1, True),
    (1.60, .60, 0, 90, 1, True),
    (1.60, .60, 10, 1, -1, True),
    (.60, .70, 50, 75, 5, False),
)


def static_wall(height, distance, start, end, step, with_pose):
    world = World(wall=(height, distance))
    guard = DepthGuard(intrinsics=world.intr, require_vectorized=True)
    statuses = {}
    for frame, degree in enumerate(range(start, end + (1 if step > 0 else -1), step)):
        yaw = math.radians(degree)
        require(not world.place(0, yaw=yaw)[0], "wall overlaps robot")
        result = guard.process(world.depth(), timestamp_s=frame/FPS, now_s=frame/FPS,
                               pose=Pose2D(0, 0, yaw) if with_pose else None)
        require(not result.latched and result.status in ("CLEAR", "STOP_OBSTACLE"),
                f"wall {height} at {distance}, {degree} deg: {result}")
        statuses[result.status] = statuses.get(result.status, 0) + 1
    require("STOP_OBSTACLE" in statuses, "wall not observed")
    return dict(height_m=height, distance_m=distance, degrees=[start, end, step],
                with_pose=with_pose, statuses=statuses, false_blind_latches=0)


def oblique_entry(degrees):
    """Move a narrow box laterally into the path during reaction and braking."""
    world = World(oblique_deg=degrees)
    # Hold the last visible corner near the lower right of the sensor.
    # These offsets reproduce the v3 release with AND without odometry.
    crossing_x = {-52: .835, -45: .805}[degrees]
    guards = {name: DepthGuard(intrinsics=world.intr, require_vectorized=True)
              for name in ("with_pose", "without_pose")}
    first, lost = None, None
    contacts = wheels = 0
    for frame in range(2 * FPS):
        t = frame / FPS
        elapsed = 0. if first is None else max(0., t-first-REACTION)
        braking = min(.25/BRAKE, elapsed)
        speed = .25 - BRAKE*braking
        x = .25*(t-elapsed+braking) - .5*BRAKE*braking**2
        # Approach from the right, then remain across the wheel path.
        world.data.mocap_pos[0] = [crossing_x, min(0., -1.05+.70*t), .25]
        count, touching = world.place(x)
        contacts += count
        wheels += touching
        depth = world.depth()
        decisions = {name: guard.process(depth, timestamp_s=t, now_s=t, speed_mps=speed,
                                         pose=Pose2D(x, 0, 0) if name == "with_pose" else None)
                     for name, guard in guards.items()}
        # Both controllers must independently demand exactly the same braking
        # trajectory. Neither mode can benefit from the other stopping early.
        require(len({d.stop for d in decisions.values()}) == 1, f"stop disagreement: {decisions}")
        if first is None and all(d.stop for d in decisions.values()):
            first = t
            require(t > 0 and all(d.nearest_m is not None for d in decisions.values()),
                    f"spurious first stop: {decisions}")
        if first is not None:
            require(all(d.stop for d in decisions.values()), f"inhibit released: {decisions}")
            if lost is None and all(d.nearest_m is None for d in decisions.values()):
                lost = t
            if lost is not None:
                require(all(d.status == "STOP_BLIND_LATCHED" and d.latched for d in decisions.values()),
                        f"missing lower-edge latch: {decisions}")
    require(lost is not None and lost > first and not contacts and speed == 0,
            f"unsafe crossing at {degrees} degrees: {contacts} contacts, lost={lost}")
    # Positive control with the same actor and a robot that never brakes.
    unbraked = 0
    for frame in range(3*FPS):
        t = frame / FPS
        world.data.mocap_pos[0] = [crossing_x, min(0., -1.05+.70*t), .25]
        unbraked += world.place(.25*t)[1]
    require(unbraked > 0, "crossing missed wheels even without protection")
    return dict(degrees=degrees, size_m=[.50, .04, .50], crossing_x_m=crossing_x,
                robot_mps=.25, lateral_mps=.70,
                first_stop_s=first, disappeared_s=lost, contacts=contacts, wheel_contacts=wheels,
                unbraked_control_wheel_contacts=unbraked,
                statuses={name: d.status for name, d in decisions.items()})


V5_CROSSINGS = tuple((angle, height, 0) for height in (.50, .35)
                     for angle in (-52, -45, 45)) + ((-45, .50, -1),)


def _crossing(degrees, height_m, yaw_step_deg=0, *, exterior=None, exterior_x=1.105):
    """Verify lower-edge loss from the rendered geometry, independently of guard tracking."""
    side = 1 if degrees > 0 else -1
    upper = (1.075, side*.45, .75) if height_m == .50 else None
    static_size = (.04, .04, .04)
    if exterior:
        require(height_m == .35 and not yaw_step_deg and exterior in ("cube", "floor"),
                "exterior control requires a straight 35 cm crossing")
        exterior_z = .310 if exterior == "cube" else .175
        upper = (exterior_x, side*.610, exterior_z)
        if exterior == "floor":
            static_size = (.04, .04, .175)
    world = World(oblique_deg=degrees, oblique_height_m=height_m, upper_box=upper,
                  upper_size=static_size)
    guards = {name: DepthGuard(intrinsics=world.intr, require_vectorized=True)
              for name in ("with_pose", "without_pose")}
    ego_speed, lateral_speed = .25, .70
    cam = chest_d435()
    if height_m == .50:
        crossing_x = .835 if degrees == -52 else .805
        # Reflect the v4 path about the optical centre, offset from base_link.
        initial_y = 1.05 if side < 0 else 1.05 + 2*cam.translation[1]
    else:
        # At t=.5 the far corner is 0.3 mm beyond the last row's intersection
        # with z=.35. Exactly one pixel remains, just outside the corridor.
        angle = math.radians(abs(degrees))
        dx = .25*math.cos(angle) + .02*math.sin(angle)
        dy = .25*math.sin(angle) - .02*math.cos(angle)
        crossing_x = .89540 + ego_speed*.5 - dx
        initial_y = .56164 + lateral_speed*.5 - dy

    # A sub-frame sampling offset places the yaw step on the first frame
    # with no low returns, without changing either actor's speed or path.
    phase = .0243 if yaw_step_deg else 0.
    turn_s = 31/FPS + phase

    def place(t, distance):
        yaw = math.radians(yaw_step_deg) if t >= turn_s else 0.
        after_turn = max(0., distance - ego_speed*turn_s)
        pose = Pose2D(distance + (math.cos(yaw)-1)*after_turn, math.sin(yaw)*after_turn, yaw)
        world.data.mocap_pos[0] = [crossing_x, side*max(0., initial_y-lateral_speed*t), height_m/2]
        return pose, world.place(pose.x_m, pose.y_m, pose.yaw_rad)

    # The v5 upper box is distinct in Z. The v6 exterior box has the
    # same height as the slider but lies entirely behind it in world X.
    ray_x = cam.rotation[0][2] - cam.rotation[0][1]*world.ray_y
    dz = cam.rotation[2][2] - cam.rotation[2][1]*world.ray_y
    visible = []
    first = lost = None
    contacts = wheels = 0
    for frame in range(22 if height_m == .50 else 5, 2*FPS):
        t = frame/FPS + phase
        elapsed = 0. if first is None else max(0., t-first-REACTION)
        braking = min(ego_speed/BRAKE, elapsed)
        speed = ego_speed - BRAKE*braking
        distance = ego_speed*(t-elapsed+braking) - .5*BRAKE*braking**2
        pose, (count, touching) = place(t, distance)
        contacts += count
        wheels += touching
        depth = world.depth()
        z = cam.translation[2] + depth*dz
        mask = (z > .04) & (z <= height_m + .001)
        if exterior:
            # The moving corner reaches x=1.0204. Separate the actors in world X.
            behind = pose.x_m + cam.translation[0] + depth*ray_x > 1.04
            exterior_visible = np.any(mask & behind)
            mask &= ~behind
        v, u = np.nonzero(mask)
        if u.size:
            require(lost is None, "slider reappeared after lower-edge loss")
            ys = cam.translation[1] - depth[v, u]*world.ray_x[u]
            i = np.argmin(np.abs(ys))
            visible.append(dict(frame=frame, u=float(u[i]+.5), v=float(v[i]+.5),
                                y_m=float(ys[i]), z_m=float(z[v[i], u[i]]), pixels=int(u.size)))
        elif visible and lost is None:
            lost = t
            if exterior:
                require(exterior_visible, "exterior box missing at lower-edge loss")
            elif upper:
                require(np.any((z > .70) & (z < .80)), "upper box missing at lower-edge loss")
            if yaw_step_deg:
                require(t == turn_s, "yaw step did not coincide with lower-edge loss")
        decisions = {name: guard.process(depth, timestamp_s=t, now_s=t, speed_mps=speed,
                                         pose=pose if name == "with_pose" else None)
                     for name, guard in guards.items()}
        require(len({d.stop for d in decisions.values()}) == 1, f"stop disagreement: {decisions}")
        if first is None and all(d.stop for d in decisions.values()):
            require(visible, f"stop before slider entry: {decisions}")
            first = t
        if first is not None:
            require(all(d.stop for d in decisions.values()), f"inhibit released: {decisions}")
        if lost is not None:
            require(all(d.status == "STOP_BLIND_LATCHED" and d.latched for d in decisions.values()),
                    f"missing latch at {degrees} deg, {height_m} m, frame {frame}: {decisions}")
        if speed == 0 and t >= initial_y/lateral_speed:
            break
    require(lost is not None and first is not None and speed == 0 and not contacts,
            f"unsafe crossing: contacts={contacts}, first={first}, lost={lost}")
    last = visible[-1]
    require(last["v"] == H-.5, f"slider missed lower edge: {last}")
    if height_m == .50:
        require(first < lost, "missed visible stop before upper-box interference")
    else:
        require(len(visible) >= 5 and all(b["frame"] == a["frame"]+1 and
                abs(b["y_m"]) < abs(a["y_m"]) - .001 for a, b in zip(visible, visible[1:])),
                f"expected four or more inward steps: {visible}")
        require(last["pixels"] == 1 and last["u"] == (30.5 if side > 0 else 592.5)
                and abs(abs(last["y_m"]) - .56163) < .00005 and abs(last["z_m"] - .35) < 1e-6,
                f"last return missed the lateral boundary: {last}")

    unbraked = 0
    for frame in range(3*FPS):
        t = frame/FPS + phase
        _, (_, touching) = place(t, ego_speed*t)
        unbraked += touching
    require(unbraked > 0, "unbraked control missed the wheels")
    return dict(degrees=degrees, size_m=[.50, .04, height_m], yaw_step_deg=yaw_step_deg,
                upper_box_m=upper, crossing_x_m=crossing_x, robot_mps=ego_speed,
                lateral_mps=lateral_speed, visible_frames=len(visible), last_return=last,
                first_stop_s=first, disappeared_s=lost, contacts=contacts, wheel_contacts=wheels,
                unbraked_control_wheel_contacts=unbraked,
                statuses={name: d.status for name, d in decisions.items()})


def v5_crossing(degrees, height_m, yaw_step_deg=0):
    return _crossing(degrees, height_m, yaw_step_deg)


def v6_masked_crossing(degrees, exterior):
    """Use the same one-pixel crossing and braking profile with a second obstacle."""
    result = _crossing(degrees, .35, exterior=exterior)
    result["exterior"] = exterior
    result["exterior_center_m"] = result.pop("upper_box_m")
    require(result["first_stop_s"] == result["disappeared_s"],
            "static neighbor induced an early stop")
    return result


def v7_merged_crossing(degrees=-45, exterior_x=1.090):
    """A 29.6 mm physical gap can still put the returns in adjacent 20 mm cells."""
    result = _crossing(degrees, .35, exterior="floor", exterior_x=exterior_x)
    result["exterior_center_m"] = result.pop("upper_box_m")
    return result


def v8_crossing(exterior_x):
    runs = [v7_merged_crossing(deg, exterior_x) for deg in (-45, -52, 45)]
    require(all(r["first_stop_s"] == r["disappeared_s"] for r in runs),
            f"unexpected early stop at x={exterior_x}")
    return dict(exterior_x_m=exterior_x, runs=runs)


NEIGHBOR_SIZE = (.21, .04, .175)


class _CrossingTrace:
    """Keep physical visibility, brake commands and latch timing independent."""

    def __init__(self):
        self.last_on_bottom = None
        self.stop = self.latch = self.loss = None
        self.reason = None

    def observe(self, frame, visible, bottom, expected_loss, context):
        if visible:
            self.last_on_bottom = bottom
        elif self.last_on_bottom is not None and self.loss is None:
            require(self.last_on_bottom, f"slider missed the bottom row: {context}")
            require(expected_loss is None or frame == expected_loss,
                    f"unexpected loss at {frame}, expected {expected_loss}: {context}")
            self.loss = frame

    def record(self, frame, d, context):
        if self.latch is not None:
            require(d.latched and d.status == "STOP_BLIND_LATCHED", f"released inhibit: {context}")
            return
        if not d.stop:
            require(not d.latched and self.stop is None and self.loss is None,
                    f"missed or released inhibit: {context}")
            return
        if self.stop is None:
            require(self.last_on_bottom is not None, f"stop before slider appeared: {context}")
            self.stop = frame
            if d.status == "STOP_OBSTACLE":
                require(not d.latched and d.nearest_m is None and self.loss is None,
                        f"unexpected provisional stop: {context}")
                return
        else:
            # The next measurement must confirm the crossing or latch its
            # disappearance, even if only one step was visible.
            expected = "STOP_BLIND_LATCHED" if self.loss is not None else "STOP_BLIND_APPROACH"
            require(frame == self.stop+1 and d.status == expected
                    and d.nearest_m is None, f"unconfirmed provisional stop: {context}")
        require(d.latched, f"failed to latch: {context}")
        self.latch = frame
        if d.status == "STOP_BLIND_APPROACH":
            require(self.loss is None, f"late approach: {context}")
            self.reason = "predictive" if d.nearest_m is None else "direct"
        else:
            require(d.status == "STOP_BLIND_LATCHED", f"invalid stop: {context}")
            self.reason = "loss"


def _overlapped_crossing(guard, key, frames):
    """Finish the middle read only after both adjacent frames have published."""
    encoding, synthetic, posed = key
    entered = threading.Event()
    release = [threading.Event(), threading.Event()]

    def read(index):
        t, x, speed, readings = frames[index]
        pose = Pose2D(x, 0., 0.) if posed else None

        def measure(_):
            if index < 2:
                entered.set()
                require(release[index].wait(2), "crossing read was never released")
            return readings[encoding], guard.intrinsics

        return guard._update(t, t, speed, None, False, pose, measure)

    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            first = pool.submit(read, 0)
            require(entered.wait(2), "first crossing acquisition blocked")
            entered.clear()
            middle = pool.submit(read, 1)
            require(entered.wait(2), "second crossing acquisition blocked")
            release[0].set()
            early = first.result(timeout=2)
            latest = read(2)
        finally:
            for event in release:
                event.set()
        late = middle.result(timeout=2)
    require(early.status == latest.status == "CLEAR" and late.status == "STOP_BLIND_LATCHED"
            and late.latched and late.synthetic == synthetic and guard.watchdog(frames[-1][0]) == late,
            f"overlap {key}: {early}, {latest}, {late}")
    return late


def _neighbor_decisions(guards, depth, t, x, speed, *, expect_merged=False, share_reading=False,
                        overlap=None):
    images = dict(zip(DEPTH_ENCODINGS, (depth, depth_mm(depth))))
    sensor = next(iter(guards.values()))
    if share_reading or expect_merged or overlap is not None:
        # Full scalar raster decoding can outlast a live lease. Decode
        # offline once per encoding, keeping all guard histories independent.
        required = stopping_distance(speed, **sensor.braking)
        readings = {encoding: (sensor._vector_hits(data, required, sensor.intrinsics)
                               if sensor.use_numpy else
                               sensor._scalar_hits(data.tolist(), required, sensor.intrinsics))
                    for encoding, data in images.items()}
        if expect_merged:
            require(all(len(r.lateral) == 1 for r in readings.values()),
                    "expected one initially merged component")
        if overlap is not None:
            overlap.append((t, x, speed, readings))
            if len(overlap) == 3:
                for key, guard in guards.items():
                    yield key, _overlapped_crossing(guard, key, overlap)
                overlap.clear()
            return
    for key, guard in guards.items():
        encoding, synthetic, with_pose = key
        pose = Pose2D(x, 0., 0.) if with_pose else None
        if share_reading:
            d = guard._update(t, t, speed, None, False, pose,
                              lambda _: (readings[encoding], guard.intrinsics))
        else:
            d = guard.process(images[encoding], timestamp_s=t, now_s=t, speed_mps=speed, pose=pose)
        require(d.synthetic == synthetic, f"incorrect guard mode: {key}")
        yield key, d


def _neighbor_run(gap_mm=None, side=-1, lateral_mps=.70, start_frame=0, offset_y=0., *,
                  angled_y=None, ego_speed=.25, dropped_frame=None, loss_frame=16,
                  phase_s=0., contact_hz=FPS, vectorized=True, share_reading=False,
                  overlap_start=None):
    """Brake each history on its first stop. A known loss frame is only an oracle."""
    ticks_per_frame, remainder = divmod(contact_hz, FPS)
    require(ticks_per_frame > 0 and not remainder and 0 <= phase_s < 1/FPS,
            "invalid contact sampling frequency or camera phase")
    crossing_x = .833
    if angled_y is not None or lateral_mps == .70:
        degrees, initial_y = side*45, .775 if angled_y is None else angled_y
        far_x = crossing_x + .27/math.sqrt(2)
    else:
        # With a -45° top, clipping alone moves the apparent edge outward
        # by .25 m/s. A parallel box exposes true slow inward translation.
        degrees, initial_y, loss_frame = 0, .605 + .75*lateral_mps + offset_y, 23
        far_x = crossing_x + .25
    neighbor_x = 1.245 if gap_mm is None else far_x + gap_mm/1000 + NEIGHBOR_SIZE[0]
    near_x = neighbor_x - NEIGHBOR_SIZE[0]
    neighbor = (neighbor_x, side*.610, .175)
    world = World(oblique_deg=degrees, oblique_height_m=.35, upper_box=neighbor,
                  upper_size=NEIGHBOR_SIZE)
    guards = _depth_guards(world, vectorized=vectorized)
    cam = chest_d435()
    dx = cam.rotation[0][2] - cam.rotation[0][1]*world.ray_y
    dz = cam.rotation[2][2] - cam.rotation[2][1]*world.ray_y
    context = (f"neighbor={neighbor}, degrees={degrees}, speed={lateral_mps}, "
               f"initial_y={initial_y}, start={start_frame}, ego={ego_speed}, drop={dropped_frame}, "
               f"phase={phase_s}, numpy={vectorized}")
    traces = {key: _CrossingTrace() for key in guards}
    overlap = []
    contacts = wheels = unbraked = unbraked_frames = 0
    # Continue checking contacts after standstill until the slider reaches
    # the centreline, including frames missing from the camera stream.
    last_frame = max(3*FPS, math.ceil(initial_y/lateral_mps*FPS))
    for tick in range(start_frame*ticks_per_frame, last_frame*ticks_per_frame+1):
        frame, subframe = divmod(tick, ticks_per_frame)
        t = tick/contact_hz + phase_s
        world.data.mocap_pos[0] = (crossing_x, side*max(0., initial_y-lateral_mps*t), .175)
        hits = world.place(ego_speed*t)[1]
        unbraked += hits
        unbraked_frames += int(hits > 0)
        # Share rays only while the histories prescribe identical motion.
        # A late stop cannot benefit from another mode's earlier braking.
        paths = {}
        for key, guard in guards.items():
            paths.setdefault(traces[key].stop, {})[key] = guard
        for stop, group in paths.items():
            elapsed = 0. if stop is None else max(0., t-(stop/FPS+phase_s)-REACTION)
            braking = min(ego_speed/BRAKE, elapsed)
            speed = 0. if elapsed >= ego_speed/BRAKE else ego_speed - BRAKE*braking
            x = ego_speed*(t-elapsed+braking) - .5*BRAKE*braking**2
            count, touching = world.place(x)
            contacts += count
            wheels += touching
            require(frame < last_frame or speed == 0, f"did not stop: {context}")
            if subframe or elapsed > ego_speed/BRAKE + 1/FPS:
                continue
            # The scalar replay checks the latch through one frame after
            # loss. Keep sampling its physical path through standstill.
            if not vectorized and all(traces[k].loss is not None and
                                      frame > traces[k].loss+1 for k in group):
                continue
            depth = world.depth()
            merged = start_frame > 0 and frame == start_frame
            if any(traces[key].loss is None for key in group):
                # Locate disappearance from raw geometry, even on an omitted frame.
                z = cam.translation[2] + depth*dz
                low = (z > .04) & (z < .351)
                behind = x + cam.translation[0] + depth*dx > (far_x + near_x)/2
                require(np.any(low & behind), f"stationary surface missing: {context}")
                slider = low & ~behind
                visible, bottom = bool(np.any(slider)), bool(np.any(slider[-1]))
                require(not merged or visible, f"slider missing at start: {context}")
                for key in group:
                    traces[key].observe(frame, visible, bottom, loss_frame, context)
            if frame == dropped_frame:
                continue
            overlapping = overlap_start is not None and overlap_start <= frame <= overlap_start+2
            for key, d in _neighbor_decisions(group, depth, t, x, speed, expect_merged=merged,
                                              share_reading=share_reading or not vectorized,
                                              overlap=overlap if overlapping else None):
                traces[key].record(frame, d, f"{context}, {key}, frame={frame}: {d}")
    for key, trace in traces.items():
        require(trace.latch is not None and trace.loss is not None and trace.latch <= trace.loss,
                f"late stop: {context}, {key}, latch={trace.latch}, loss={trace.loss}")
    require(not contacts and unbraked > 0,
            f"unsafe or ineffective control, {context}: {contacts} contacts, {unbraked} unbraked")
    runs = traces.values()
    stop_counts = {kind: sum(r.reason == kind for r in runs) for kind in ("predictive", "direct", "loss")}
    stop_counts["provisional"] = sum(r.stop < r.latch for r in runs)
    return dict(degrees=degrees, neighbor_m=neighbor, separation_mm=1000*(near_x-far_x),
                robot_mps=ego_speed, lateral_mps=lateral_mps, dropped_frame=dropped_frame,
                phase_s=phase_s, contact_hz=contact_hz, vectorized=vectorized,
                initial_y_m=initial_y, start_frame=start_frame, loss_frame=min(r.loss for r in runs),
                latest_loss_frame=max(r.loss for r in runs), stop_counts=stop_counts,
                earliest_stop_frame=min(r.stop for r in runs), latest_stop_frame=max(r.stop for r in runs),
                earliest_latch_frame=min(r.latch for r in runs), latest_latch_frame=max(r.latch for r in runs),
                histories=len(runs), wheel_contacts=wheels, unbraked_control_wheel_contacts=unbraked,
                unbraked_control_contact_frames=unbraked_frames)


def _neighbor_control(exterior_x, with_neighbor, *, ego_speed=.25, dropped_frame=None, side=1,
                      gap_mm=None, phase_s=0., vectorized=True, contact_hz=FPS, initial_y=.760919):
    """Stationary neighbour alone, angled box alone, or both together."""
    neighbor_x = 1.245
    if gap_mm is not None:
        far_x = exterior_x + .27/math.sqrt(2)
        neighbor_x = far_x + gap_mm/1000 + NEIGHBOR_SIZE[0]
    if exterior_x is None:
        world = World(oblique_deg=0, slider_size=NEIGHBOR_SIZE)
        world.data.mocap_pos[0] = (neighbor_x, -.610, .175)
    else:
        world = World(oblique_deg=side*45, oblique_height_m=.35,
                      upper_box=(neighbor_x, side*.610, .175) if with_neighbor else None,
                      upper_size=NEIGHBOR_SIZE)
        world.data.mocap_pos[0] = (exterior_x, side*initial_y, .175)
    guards = _depth_guards(world, vectorized=vectorized)
    cam = chest_d435()
    dx = cam.rotation[0][2] - cam.rotation[0][1]*world.ray_y
    dz = cam.rotation[2][2] - cam.rotation[2][1]*world.ray_y
    visible_pair = False
    visible = 0
    last_visible = None
    ticks_per_frame, remainder = divmod(contact_hz, FPS)
    require(ticks_per_frame > 0 and not remainder, "invalid control sampling frequency")
    for tick in range(math.ceil((neighbor_x+NEIGHBOR_SIZE[0])/ego_speed*contact_hz)):
        frame, subframe = divmod(tick, ticks_per_frame)
        t = tick/contact_hz + phase_s
        x = ego_speed*t
        require(not world.place(x)[0], "stationary control overlaps robot")
        if subframe or frame == dropped_frame:
            continue
        depth = world.depth()
        z = cam.translation[2] + depth*dz
        low = (z > .04) & (z < .351)
        if np.any(low):
            visible += 1
            last_visible = frame
            if gap_mm is not None and not visible_pair:
                behind = x + cam.translation[0] + depth*dx > far_x + gap_mm/2000
                visible_pair = bool(np.any(low & behind) and np.any(low & ~behind))
        for key, d in _neighbor_decisions(guards, depth, t, x, ego_speed, share_reading=True):
            require(not d.stop and not d.latched,
                    f"static x={exterior_x}, neighbor={with_neighbor}, ego={ego_speed}, "
                    f"drop={dropped_frame}, side={side}, phase={phase_s}, {key}, frame={frame}: {d}")
        if last_visible is not None and frame >= last_visible + 3:
            break
    require(last_visible is not None and last_visible < frame,
            "stationary control never appeared or disappeared")
    require(gap_mm is None or visible_pair, "both stationary objects must be observed together")
    return dict(exterior_x_m=exterior_x, initial_y_m=initial_y if exterior_x is not None else .610,
                with_neighbor=with_neighbor, visible_frames=visible,
                robot_mps=ego_speed, dropped_frame=dropped_frame, phase_s=phase_s,
                vectorized=vectorized, contact_hz=contact_hz,
                degrees=side*45 if exterior_x is not None else 0,
                histories=len(guards), false_blind_latches=0, wheel_contacts=0)


def v9_neighbor_crossing():
    cases = [(gap, side) for gap in (None, 3, 6, 11, 14, 25) for side in (-1, 1)]
    # Frame 12 starts the history with the two actors already merged.
    cases.append((3, -1, .70, 12))
    cases.extend((3, -1, speed) for speed in (.15, .20, .25))
    # One offset exposes a misleading corner. The other briefly hides
    # the moving constituent before enough travel has been observed.
    cases.extend(((3, -1, .15, 0, .010), (3, 1, .25, 0, .030)))
    controls = [(None, True), *((x, False) for x in V8_EXTERIOR_X), (1.090, True)]
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 6)) as pool:
        runs = [pool.submit(_neighbor_run, *params) for params in cases]
        static = [pool.submit(_neighbor_control, *params) for params in controls]
        crossings = [job.result() for job in runs]
        stationary = [job.result() for job in static]
    return dict(encodings=DEPTH_ENCODINGS, synthetic_modes=[False, True], pose_modes=[False, True],
                crossings=crossings, stationary=stationary, false_blind_latches=0,
                wheel_contacts=sum(r["wheel_contacts"] for r in crossings + stationary))


def v10_neighbor_crossing():
    """Check both shallow inward trajectories and all five stationary pairs."""
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 6)) as pool:
        runs = [pool.submit(_neighbor_run, 3, side, speed, angled_y=y)
                for speed, y in ((.45, .657), (.65, .755)) for side in (-1, 1)]
        controls = [pool.submit(_neighbor_control, x, True) for x in V8_EXTERIOR_X]
        crossings = [job.result() for job in runs]
        stationary = [job.result() for job in controls]
    for run in crossings:
        require(run["earliest_latch_frame"] == run["latest_latch_frame"] == run["loss_frame"] == 16
                and run["histories"] == 8, f"unexpected latch timing: {run}")
    return dict(encodings=DEPTH_ENCODINGS, synthetic_modes=[False, True], pose_modes=[False, True],
                crossings=crossings, stationary=stationary, false_blind_latches=0,
                wheel_contacts=sum(r["wheel_contacts"] for r in crossings + stationary))


def _angled_crossings(cases, *, contact_hz=FPS, scalar_replay=False, scalar_controls=False,
                      matched_controls=False, control_start_x=.833 + 1/FPS):
    # By default start matched controls two or four frames earlier along
    # the same approach, so the positive-side stationary slider is in view.
    if matched_controls:
        controls = [(control_start_x, y, neighbor, ego, drop, phase)
                    for ego, _, y, drop, _, phase in cases for neighbor in (False, True)]
    else:
        controls = dict.fromkeys((1.165, .760919, True, ego, drop, phase)
                                 for ego, _, _, drop, _, phase in cases)
    backends = (True, False) if scalar_replay else (True,)
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 6)) as pool:
        moving = [pool.submit(_neighbor_run, 3, side, lateral, angled_y=y, ego_speed=ego,
                              dropped_frame=drop, loss_frame=loss, phase_s=phase,
                              contact_hz=contact_hz, vectorized=backend, share_reading=scalar_replay)
                  for (ego, lateral, y, drop, loss, phase), side, backend
                  in itertools.product(cases, (-1, 1), backends)]
        # Move the stationary pair forward together so both tops are in
        # view before the angled box clips at the bottom of the image.
        static = [pool.submit(_neighbor_control, x, neighbor, initial_y=y, ego_speed=ego,
                              dropped_frame=drop, side=side, gap_mm=3 if neighbor else None, phase_s=phase,
                              contact_hz=contact_hz, vectorized=backend)
                  for x, y, neighbor, ego, drop, phase in controls for side in (-1, 1)
                  for backend in ((True, False) if scalar_controls else (True,))]
        crossings = [job.result() for job in moving]
        stationary = [job.result() for job in static]
    for run in crossings:
        require(run["histories"] == 8 and run["wheel_contacts"] == 0 and
                run["latest_latch_frame"] <= run["loss_frame"], f"late or unsafe braking: {run}")
        if run["robot_mps"] == .25 and run["lateral_mps"] < .80:
            require(run["earliest_latch_frame"] == run["loss_frame"] and
                    run["stop_counts"]["loss"] == 8, f"unexpected early stop: {run}")
    counts = {kind: sum(r["stop_counts"][kind] for r in crossings)
              for kind in ("provisional", "predictive", "direct", "loss")}
    return dict(encodings=DEPTH_ENCODINGS, synthetic_modes=[False, True], pose_modes=[False, True],
                crossings=crossings, stationary=stationary, decision_driven=True, contact_hz=contact_hz,
                crossing_histories=sum(r["histories"] for r in crossings),
                earliest_stop_frame=min(r["earliest_stop_frame"] for r in crossings),
                latest_stop_frame=max(r["latest_stop_frame"] for r in crossings),
                provisional_stops=counts["provisional"],
                predictive_stops=counts["predictive"], direct_stops=counts["direct"],
                loss_frame_latches=counts["loss"],
                unbraked_control_contact_frames=sum(r["unbraked_control_contact_frames"]
                                                   for r in crossings),
                stationary_histories=sum(r["histories"] for r in stationary),
                false_stops=0, false_blind_latches=0,
                wheel_contacts=sum(r["wheel_contacts"] for r in crossings + stationary))


def v11_dropped_and_speed_crossings():
    """Brake by physical loss, including earlier predictive stops at 0.46 m/s."""
    cases = [(.25, .45, .657, drop, 16, 0.) for drop in (12, 13, 14)]
    cases.extend(((.46, .80, .630, None, 9, 0.), (.25, .35, .605, None, 16, 0.)))
    return _angled_crossings(cases)


def v12_decision_driven_crossings():
    """Sweep the same moving box through the robot's operating speed range."""
    # At slower speeds the box can enter the corridor while still visible.
    # At faster speeds it disappears outside the corridor, so require an
    # exterior approach stop strictly before the independently measured loss.
    speeds = (.25, .35, .45, .46, .47, .48, .50)
    cases = [(speed, .80, .630, None, None, 0.) for speed in speeds]
    cases.extend((.25, .45, .657, drop, 16, 0.) for drop in (11, 15))
    cases.append((.25, .33, .605, None, 16, 0.))
    result = _angled_crossings(cases)
    for run in result["crossings"]:
        if run["robot_mps"] >= .45:
            require(run["stop_counts"]["predictive"] == 8 and
                    run["latest_latch_frame"] < run["loss_frame"], f"missed prediction: {run}")
    require(result["crossing_histories"] == 160 and result["stationary_histories"] == 144,
            "incomplete decision-driven matrix")
    return dict(robot_speeds_mps=speeds, **result)


def v13_zero_cliff_crossings():
    """Check wheel contacts ten times per camera frame on each actual braking path."""
    phases = tuple(tick/300 for tick in range(0, 10, 2))
    cases = [(.25, lateral, .605, None, 16, 0.) for lateral in (.29, .33)]
    cases.extend((.25, .31, .605, None, None, phase) for phase in phases)
    for lateral in (.70, .75, .79, .80, .85):
        # At .70 and .75 the original .630 m start would put the first
        # positive-side return at or beyond the braking deadline. Align
        # these two paths with the .80 m/s path at t=.14 s (camera entry).
        y0 = .630 + (lateral-.80)*.14 if lateral < .79 else .630
        cases.extend((.50, lateral, y0, None, None, phase) for phase in phases)
    result = _angled_crossings(cases, contact_hz=300, scalar_replay=True)
    scalar = sum(r["histories"] for r in result["crossings"] if not r["vectorized"])
    vectorized = result["crossing_histories"] - scalar
    require(scalar == vectorized == 512 and result["stationary_histories"] == 160,
            "incomplete phased crossing matrix")
    for run in result["crossings"]:
        if run["robot_mps"] == .50:
            require(run["latest_stop_frame"] < run["loss_frame"],
                    f"no brake command before loss: {run}")
    return dict(sampling_phases_s=phases, scalar_crossings=scalar,
                vectorized_crossings=vectorized, **result)


def v14_plateau_and_urgent_crossings():
    """Hold a clipped edge through plateaus and brake on sub-0.12 m/s steps."""
    cases = [(.25, .29, .600, None, 16, 0.), (.25, .28, .585, None, 16, 0.)]
    # A single pixel at the native bottom row measures about 2 mm. The last
    # two trajectories leave just that much apparent movement at frame 6.
    cases.extend((.50, speed, y, None, 8, 0.)
                 for speed, y in ((.67, .6118), (.60, .602), (.55, .595)))
    result = _angled_crossings(cases, contact_hz=300, scalar_replay=True, scalar_controls=True)
    require(result["crossing_histories"] == 160 and result["stationary_histories"] == 64,
            "incomplete plateau and urgent crossing matrix")
    for run in result["crossings"]:
        if run["robot_mps"] == .25:
            require(run["earliest_stop_frame"] == run["latest_stop_frame"] == 16,
                    f"premature or missed loss guard: {run}")
        else:
            # The offset camera sees the negative-side approach earlier.
            require(run["latest_stop_frame"] <= 6 and run["stop_counts"]["provisional"] == 8
                    and run["stop_counts"]["predictive"] == 8, f"late urgent brake: {run}")
            if run["degrees"] == 45:
                require(run["earliest_stop_frame"] == 6 and run["latest_latch_frame"] == 7,
                        f"incorrect brake or confirmation frame: {run}")
    return dict(backends=["scalar", "vectorized"], **result)


def v15_zero_step_free_space_crossings():
    """The moving face can advance even when its sampled edge is stationary."""
    cases = [(.50, .55, .5959, None, 8, 0.), (.50, .50, .575, None, 8, 0.),
             (.25, .25, .575, None, 16, 0.)]
    result = _angled_crossings(cases, contact_hz=300, scalar_replay=True, scalar_controls=True,
                               matched_controls=True)
    require(result["crossing_histories"] == 96 and result["stationary_histories"] == 192,
            "incomplete zero-step crossing matrix")
    for run in result["crossings"]:
        if run["robot_mps"] == .50:
            require(run["latest_stop_frame"] <= 6 and run["stop_counts"]["provisional"] == 8
                    and run["stop_counts"]["predictive"] == 8, f"late zero-step brake: {run}")
            if run["degrees"] == 45 and run["lateral_mps"] == .55:
                require(run["earliest_stop_frame"] == run["latest_stop_frame"] == 6
                        and run["earliest_latch_frame"] == run["latest_latch_frame"] == 7,
                        f"unexpected zero-step brake or confirmation: {run}")
    return dict(backends=["scalar", "vectorized"], **result)


def v16_outward_and_neighbor_crossings():
    """Test rays that become occupied despite an outward edge and a static neighbour."""
    cases = [(.50, .35, .550, None, None, 0.), (.405, .45, .575, None, 10, 0.)]
    # Both stationary boxes are visible at the actual starting position.
    # Moving them farther away exposes a different edge inside the corridor.
    result = _angled_crossings(cases, contact_hz=300, scalar_replay=True, scalar_controls=True,
                               matched_controls=True, control_start_x=.833)
    require(result["crossing_histories"] == 64 and result["stationary_histories"] == 128,
            "incomplete outward and neighbour crossing matrix")
    for run in result["crossings"]:
        if run["robot_mps"] == .50:
            require(run["latest_stop_frame"] <= 6, f"late outward-edge brake: {run}")
        else:
            require(run["earliest_latch_frame"] == run["latest_latch_frame"] == 10 and
                    run["stop_counts"]["loss"] == 8, f"incorrect neighbour handover: {run}")
    # Continuous observation already proves free-space entry at frame 1.
    # Start a fresh guard on the last usable pair too, so an earlier latch
    # cannot mask missed outward motion at the frame-6 braking deadline.
    deadline = [_neighbor_run(3, side, .35, start_frame=5, angled_y=.55, ego_speed=.50,
                              loss_frame=8, contact_hz=300, vectorized=backend, share_reading=True)
                for side, backend in itertools.product((-1, 1), (False, True))]
    for run in deadline:
        require(run["histories"] == run["stop_counts"]["provisional"] == 8 and
                run["earliest_stop_frame"] == run["latest_stop_frame"] == 6 and
                run["earliest_latch_frame"] == run["latest_latch_frame"] == 7,
                f"missed outward motion at the braking deadline: {run}")
    return dict(backends=["scalar", "vectorized"], deadline_crossings=deadline, **result)


def v16_three_frame_overlap_crossing():
    """Thread the overlapping reads through the same decision-driven brake simulation."""
    runs = [_neighbor_run(3, 1, .30, angled_y=.610, contact_hz=300, vectorized=backend,
                          share_reading=True, overlap_start=14) for backend in (False, True)]
    for run in runs:
        require(run["histories"] == 8 and run["earliest_stop_frame"] == run["latest_latch_frame"]
                == run["loss_frame"] == 16, f"incorrect overlap braking: {run}")
    return dict(encodings=DEPTH_ENCODINGS, synthetic_modes=[False, True], pose_modes=[False, True],
                completion_order=[14, 16, 15], contact_hz=300, histories=16, crossings=runs,
                wheel_contacts=sum(r["wheel_contacts"] for r in runs))


def v6_turning_loss(downward, *, quantized=False):
    """Verify the lower surface vanishes at the bottom while the upper stays visible."""
    if downward:
        # A thin descending plate under a coplanar wall. The vertical gap
        # stays under 1 cm, so only the falling track distinguishes it.
        start, size = (.802, 0., .445), (.001, .02, .002)
        upper, upper_size = (.802, 0., .67), (.001, .30, .22)
        vx, vz, split_z, loss_frame = 0., -.09, .449, 3
    else:
        # The strip is separated from the 35 cm box by an 8.75 cm air gap.
        # Its front face aligns with the box's last clipped row to within 2 mm.
        start, size = (.880, .210, .175), (.02, .02, .175)
        upper, upper_size = (.903, .330, .4775), (.0065, .13225, .04)
        vx, vz, split_z, loss_frame = -.60, 0., .40, 1
    return _turning_loss(start, size, upper, upper_size, vx, vz, split_z, loss_frame,
                         quantized=quantized)


def v7_slow_descent():
    """Six visible plate tops, 1 mm apart, followed by a retreating panel."""
    return _turning_loss((.802, 0., .44675), (.001, .02, .00025),
                         (.802, 0., .72), (.001, .30, .22),
                         0., -.030, .49, 6, panel_speed=1.20)


def v8_descent(thickness_m, top_m=.445, loss_frame=5, *, quantized=False):
    """Vary thickness independently of the initial height of the exposed top."""
    half = thickness_m/2
    report = _turning_loss((.802, 0., top_m-half), (.001, .02, half),
                           (.802, 0., .72), (.001, .30, .22),
                           0., -.030, .49, loss_frame, panel_speed=1.20, quantized=quantized)
    tops = report["visible_tops_m"]
    drop = tops[0] - tops[-1]
    expected_drop = .003919 if top_m == .445 else (loss_frame-1)*.001
    require(abs(drop-expected_drop) < 1e-6 and all(a > b for a, b in zip(tops, tops[1:])),
            f"unexpected sampled descent: {tops}")
    return dict(thickness_m=thickness_m, sampled_drop_m=drop, **report)


def v9_descending_1mm():
    plates = [v8_descent(*plate, quantized=True) for plate in V8_PLATES]
    detached = v6_turning_loss(False, quantized=True)
    downward = v6_turning_loss(True, quantized=True)
    return dict(plates=plates, detached_strip=detached, downward_obstacle=downward,
                wheel_contacts=sum(r["wheel_contacts"] for r in [*plates, detached, downward]))


def _plate_yaw_case(gradual, vectorized, plate_x=.802, upper_z=.670):
    """Verify loss below a coplanar translating panel using raw visibility as the oracle."""
    world = World(oblique_deg=0, slider_size=(.001, .02, .005), upper_box=(plate_x, 0., upper_z),
                  upper_size=(.001, .30, .22), moving_upper=True)
    # Use the physical panel bottom to separate the two coplanar surfaces.
    split_z = min(.449, upper_z - .22 - 1e-6)
    guards = _depth_guards(world, vectorized=vectorized)
    sensor = next(iter(guards.values()))
    cam = chest_d435()
    dz = cam.rotation[2][2] - cam.rotation[2][1]*world.ray_y
    loss, last = 4, 36
    x = y = yaw = speed = 0.
    contacts = wheels = unbraked = 0
    tops = []
    for frame in range(last+1):
        t = frame/FPS
        after = max(0, frame-loss)
        if frame:
            if frame <= loss:
                step = 2.
            elif gradual:
                # Exercise the inhibit even as the camera coasts forward.
                # Reduce the yaw rate to zero and ramp translation to 5 cm/s.
                step = 2*max(0., 1-after/7)
                speed = min(.05, .10*after/FPS)
            else:
                step = .25 if frame <= 29 else 0.
            yaw += math.radians(step)
            x += speed*math.cos(yaw)/FPS
            y += speed*math.sin(yaw)/FPS
        world.data.mocap_pos[0] = (plate_x, 0., .442-.030*t)
        world.data.mocap_pos[1] = (plate_x, 1.20*after/FPS, upper_z)
        count, touching = world.place(x, y, yaw)
        contacts += count
        wheels += touching
        depth = world.depth()
        z = cam.translation[2] + depth*dz
        plate = (z > .04) & (z < split_z)
        # At the farthest offset one corner ray survives the loss of the
        # other descending samples. It must not defer the frame-4 latch.
        visible = int(np.count_nonzero(plate))
        if frame == loss:
            residual_pixels = visible
            require(visible == (1 if plate_x == .8028 else 0),
                    f"x={plate_x}, unexpected residual plate pixels: {visible}")
        else:
            require(bool(visible) == (frame < loss), f"x={plate_x}, plate visibility at {frame}")
        if frame < loss:
            tops.append(float(np.max(z[plate])))
            # The panel hides the top face at the initial flush joint.
            tolerance = .001 if not frame and upper_z-.22 <= .4481 else 1e-6
            require(abs(tops[-1]-(.447-.030*t)) < tolerance, f"unexpected plate tops: {tops}")
            if frame == loss-1:
                require(np.any(plate[-1]), "plate never clipped the bottom row")
        if frame == loss:
            require(np.any((z > .449) & (z < .90)), "upper panel missing at plate loss")
        required = stopping_distance(speed, **sensor.braking)
        readings = {encoding: (sensor._vector_hits(data, required, world.intr) if vectorized else
                               sensor._scalar_hits(data.tolist(), required, world.intr))
                    for encoding, data in zip(DEPTH_ENCODINGS, (depth, depth_mm(depth)))}
        expected = "STOP_OBSTACLE" if frame < loss else "STOP_BLIND_LATCHED"
        for key, guard in guards.items():
            encoding, synthetic, posed = key
            pose = Pose2D(x, y, yaw) if posed else None
            d = guard._update(t, t, speed, None, False, pose,
                              lambda _: (readings[encoding], world.intr))
            context = (f"x={plate_x}, upper_z={upper_z}, frame={frame}, gradual={gradual}, "
                       f"numpy={vectorized}, mode={key}: {d}")
            require(d.status == expected and d.latched == (frame >= loss)
                    and d.synthetic == synthetic, context)
            if frame == loss-1 and upper_z == .670:
                require(any(h.z < .449 for h in guard._tracks.descending), context)
            elif frame == loss-1:
                tracks = guard._tracks
                require(not tracks.solid and any(h.z < split_z and h not in tracks.faces
                                                 for h in tracks.near), context)
            if frame == last:
                require(d.nearest_m is None, f"panel has not left the corridor: {context}")

    # Once the panel has cleared, compare braking to a 5 cm/s unprotected
    # approach while the plate descends to floor level. Sample both at 300 Hz.
    for tick in range(last*10+1, 16*300+1):
        t = tick/300
        world.data.mocap_pos[0] = (plate_x, 0., max(.005, .442-.030*t))
        world.data.mocap_pos[1] = (plate_x, 1.20*(t-loss/FPS), upper_z)
        elapsed = t-last/FPS
        brake = min(speed/BRAKE, elapsed)
        held = speed*brake - .5*BRAKE*brake**2
        count, touching = world.place(x+held*math.cos(yaw), y+held*math.sin(yaw), yaw)
        contacts += count
        wheels += touching
        travel = .05*elapsed
        unbraked += world.place(x+travel*math.cos(yaw), y+travel*math.sin(yaw), yaw)[1]
    require(not contacts and unbraked, f"invalid plate control: {contacts} held, {unbraked} released")
    return dict(plate_x_m=plate_x, upper_z_m=upper_z, gradual=gradual, vectorized=vectorized,
                histories=len(guards),
                residual_pixels_at_loss=residual_pixels,
                visible_tops_m=tops, loss_frame=loss, latch_frame=loss, last_frame=last,
                final_yaw_deg=math.degrees(yaw), contacts=contacts, wheel_contacts=wheels,
                unbraked_control_wheel_contacts=unbraked)


def _plate_yaw_matrix(offsets, heights=(.670,)):
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 6)) as pool:
        jobs = [pool.submit(_plate_yaw_case, gradual, backend, x, height)
                for x, height, gradual, backend in
                itertools.product(offsets, heights, (False, True), (False, True))]
        runs = [job.result() for job in jobs]
    histories = sum(r["histories"] for r in runs)
    require(histories == 32*len(offsets)*len(heights), "incomplete descending plate matrix")
    return dict(encodings=DEPTH_ENCODINGS, synthetic_modes=[False, True], pose_modes=[False, True],
                thickness_m=.010, descent_mps=.030, panel_speed_mps=1.20, histories=histories,
                wheel_contacts=sum(r["wheel_contacts"] for r in runs), cases=runs)


def v14_descending_plate_1mm_yaw():
    """Run the step and decaying yaw profiles with both raster decoders."""
    return _plate_yaw_matrix((.802,))


def v15_flush_detached_plate_1mm():
    """Shift the gap between the panel and plate across a ray-row boundary."""
    return _plate_yaw_matrix((.802, .8024, .8028))


def v16_physically_flush_descending_plate():
    """The plate only separates from the face for one frame before loss."""
    return _plate_yaw_matrix((.8024,), (.667, .668))


def _turning_loss(start, size, upper, upper_size, vx, vz, split_z, loss_frame, *,
                  panel_speed=0., quantized=False):
    world = World(oblique_deg=0, slider_size=size, upper_box=upper, upper_size=upper_size,
                  moving_upper=bool(panel_speed))
    modes = ("with_pose", "without_pose")
    guards = {name: DepthGuard(intrinsics=world.intr, require_vectorized=True) for name in modes}
    scalar = {name: DepthGuard(intrinsics=world.intr, use_numpy=False)
              for name in modes if panel_speed or quantized}
    cam = chest_d435()
    dz = cam.rotation[2][2] - cam.rotation[2][1]*world.ray_y
    contacts = wheels = 0
    visible_tops = []

    def place_actors(t):
        world.data.mocap_pos[0] = (start[0]+vx*t, start[1], max(size[2], start[2]+vz*t))
        if panel_speed:
            world.data.mocap_pos[1, 0] = upper[0] + panel_speed*max(0., t-loss_frame/FPS)

    # Keep turning until the receding panel has cleared the protected area.
    last_frame = max(12, loss_frame + 7) if panel_speed else loss_frame + 2
    for frame in range(last_frame + 1):
        t, yaw = frame/FPS, math.radians(frame)
        place_actors(t)
        count, touching = world.place(0., yaw=yaw)
        contacts += count
        wheels += touching
        depth = world.depth()
        z = cam.translation[2] + depth*dz
        low = (z > .04) & (z < split_z)
        require(bool(np.any(low)) == (frame < loss_frame), f"unexpected visibility at {frame}")
        require(np.any((z > split_z) & (z < .90)), "upper strip missing")
        if frame < loss_frame:
            visible_tops.append(float(np.max(z[low])))
            if frame == loss_frame - 1:
                require(np.any(low[-1]), "lower obstacle missed the last row")
        # The oracle above measures the true last return. Quantize only the
        # input to both backends so it cannot change the expected loss frame.
        if quantized:
            depth = depth_mm(depth)
        decisions = {name: guard.process(depth, timestamp_s=t, now_s=t,
                                         pose=Pose2D(0., 0., yaw) if name == "with_pose" else None)
                     for name, guard in guards.items()}
        if scalar:
            # As in the wall matrix, share the costly raster measurement
            # between two independent histories. Scalar timing varies by CPU.
            sensor = scalar["with_pose"]
            reading = sensor._scalar_hits(depth.tolist(), sensor.braking["d_min"], world.intr)
            for name, guard in scalar.items():
                pose = Pose2D(0., 0., yaw) if name == "with_pose" else None
                decisions["scalar_" + name] = guard._update(
                    t, t, 0., None, False, pose, lambda _: (reading, world.intr))
        expected = "STOP_OBSTACLE" if frame < loss_frame else "STOP_BLIND_LATCHED"
        require(all(d.status == expected and d.latched == (frame >= loss_frame)
                    and d.nearest_m is not None for d in decisions.values()),
                f"turning loss at frame {frame}, expected {expected}: {decisions}")
    extra = {}
    if panel_speed:
        # The first sample may be on the vertical face just below the top.
        require(abs(visible_tops[0] - (start[2]+size[2])) < .0001 and
                all(abs(start[2]+size[2] - i*.001 - z) < 1e-6
                    for i, z in enumerate(visible_tops[1:], 1)),
                f"expected 1 mm/frame descent from the initial top: {visible_tops}")
        require(all(d.nearest_m > .95 for d in decisions.values()), "panel did not recede")
        # Continue the descent until floor level. Compare holding the stop
        # against releasing it at the last simulated yaw and advancing at 5 cm/s.
        unbraked = 0
        for step in range(last_frame+1, 16*FPS):
            place_actors(step/FPS)
            count, touching = world.place(0., yaw=yaw)
            contacts += count
            wheels += touching
            travel = .05*(step-last_frame)/FPS
            unbraked += world.place(travel*math.cos(yaw), travel*math.sin(yaw), yaw)[1]
        require(unbraked > 0, "unprotected approach missed the descending plate")
        extra = dict(panel_speed_mps=panel_speed, unbraked_control_wheel_contacts=unbraked)
    elif vz:
        require(all(b < a - .002 for a, b in zip(visible_tops, visible_tops[1:])),
                f"missing downward motion: {visible_tops}")
    require(not contacts, "obstacle contact during turning loss")
    return dict(start_m=start, upper_box_m=upper, yaw_step_deg=1, vx_mps=vx, vz_mps=vz,
                visible_tops_m=visible_tops, disappeared_s=loss_frame/FPS, frames=frame+1,
                contacts=contacts, wheel_contacts=wheels,
                statuses={name: d.status for name, d in decisions.items()}, **extra)


def v6_static_exterior():
    """Drive straight past the lower-edge loss of the stationary +45° box."""
    world = World(oblique_deg=45, oblique_height_m=.35)
    center = (1.325, .760919, .175)
    world.data.mocap_pos[0] = center
    guards = {name: DepthGuard(intrinsics=world.intr, require_vectorized=True)
              for name in ("with_pose", "without_pose")}
    cam = chest_d435()
    dz = cam.rotation[2][2] - cam.rotation[2][1]*world.ray_y
    visible = 0
    last_row = False
    for frame in range(3*FPS):
        t = frame/FPS
        x = .25*t
        require(not world.place(x)[0], "exterior box overlaps robot")
        depth = world.depth()
        z = cam.translation[2] + depth*dz
        box = (z > .04) & (z < .351)
        if np.any(box):
            visible += 1
            last_row = bool(np.any(box[-1]))
        for name, guard in guards.items():
            result = guard.process(depth, timestamp_s=t, now_s=t, speed_mps=.25,
                                   pose=Pose2D(x, 0., 0.) if name == "with_pose" else None)
            require(not result.stop and not result.latched,
                    f"stationary +45 deg exterior box, {name}, frame {frame}: {result}")
    require(0 < visible < frame+1 and last_row, "exterior box did not pass through the lower edge")
    return dict(center_m=center, degrees=45, robot_mps=.25, frames=frame+1,
                visible_frames=visible, pose_modes=list(guards), false_blind_latches=0)


WALL_HEIGHTS = (.50, .60, .80, 1.60, 1.80)
WALL_DISTANCES = (.55, .60, .70, .80, 1., 1.20)


def wall_matrix_case(geometry, quantized=False):
    """Run all 80 independent histories for one fixed wall geometry.

    Pose and time affect tracking, not ray intersections or voxelization.
    Measure each unique 640x480 frame once, then replay that exact measurement
    through the production update with a fresh guard for each sweep.
    """
    world = World(wall=geometry)
    sensor = DepthGuard(intrinsics=world.intr, require_vectorized=True)
    frames = {}
    for angle in range(-90, 91):
        yaw = math.radians(angle)
        require(not world.place(0., yaw=yaw)[0], f"wall overlaps robot at {geometry}, {angle}")
        depth = world.depth()
        frames[angle] = sensor._vector_hits(depth_mm(depth) if quantized else depth,
                                           sensor.braking["d_min"], world.intr)

    statuses = {"CLEAR": 0, "STOP_OBSTACLE": 0}
    sweeps = 0
    for step, sign, returning, with_pose in itertools.product(
            range(1, 11), (-1, 1), (False, True), (False, True)):
        guard = DepthGuard(intrinsics=world.intr, require_vectorized=True)
        angles = range(90, -1, -step) if returning else range(0, 91, step)
        observed = False
        for frame, degree in enumerate(angles):
            angle = sign*degree
            pose = Pose2D(0., 0., math.radians(angle)) if with_pose else None
            t = frame/FPS
            result = guard._update(t, t, 0., None, False, pose, lambda _: (frames[angle], world.intr))
            require(not result.latched and result.status in statuses,
                    f"wall={geometry}, step={sign*step}, return={returning}, "
                    f"pose={with_pose}, angle={angle}: {result}")
            statuses[result.status] += 1
            observed |= result.status == "STOP_OBSTACLE"
        require(observed, f"wall never observed at {geometry}, step={sign*step}")
        sweeps += 1
    return sweeps, statuses


def static_wall_matrix(quantized=False):
    geometries = itertools.product(WALL_HEIGHTS, WALL_DISTANCES)
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 6)) as pool:
        results = list(pool.map(wall_matrix_case, geometries, itertools.repeat(quantized)))
    sweeps = sum(count for count, _ in results)
    require(sweeps == 2400, f"incomplete wall matrix: {sweeps}")
    statuses = {status: sum(rows[status] for _, rows in results)
                for status in ("CLEAR", "STOP_OBSTACLE")}
    require(sum(statuses.values()) == 65280, f"incomplete wall frame matrix: {statuses}")
    return dict(encoding="1mm" if quantized else "exact", heights_m=WALL_HEIGHTS,
                distances_m=WALL_DISTANCES, wheel_contacts=0,
                increments_deg=list(range(1, 11)), sweeps=sweeps, frames=sum(statuses.values()),
                statuses=statuses, false_blind_latches=0)


def static_wall_matrix_1mm():
    return static_wall_matrix(quantized=True)


def regressions(*modules, prefix=""):
    """Require every test in the selected modules to run and pass."""
    results = {}
    for module in modules:
        pattern = f"{prefix}{module}.py"
        suite = unittest.TestLoader().discover(str(ROOT / "tests"), pattern=pattern)
        stream = io.StringIO()
        run = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
        require(run.testsRun and not run.skipped and run.wasSuccessful(),
                f"{pattern} failed or skipped: {stream.getvalue()}")
        results[module] = run.testsRun
    return dict(passing_tests=results)


def v5_regressions():
    return regressions("depth", "mission", "vision", "map", "events", prefix="test_v5_")


def route(world, scene):
    folder = ROOT / "examples" / scene
    planner = MapPlanner(load_map(folder, scene=scene))
    stops = json.loads((folder / "waypoints.json").read_text())["waypoints"]
    path = [(stops[0]["x"], stops[0]["y"])]
    for stop in stops[1:]:
        leg = planner.plan(path[-1], (stop["x"], stop["y"]))
        require(leg.ok and planner.swept_clear(leg.path_xy), f"{scene} route failed {leg.code}")
        path.extend(leg.path_xy[1:])
    contacts = 0
    for n, pose in enumerate(interpolate(path), 1):
        contacts += world.place(*pose)[0]
    require(n == {"mall": 2616, "river": 1336}[scene] and not contacts,
            f"{scene} {n} poses, {contacts} obstacle contacts")
    return dict(poses=n, contacts=contacts, waypoints=len(stops), path_points=len(path))


def trace_ingest(world):
    trace = ROOT / "build/mall_trace.csv"
    if not trace.exists():
        with (ROOT / "examples/mall/path.csv").open() as f:
            path = [(float(row["x_m"]), float(row["y_m"])) for row in csv.DictReader(f)]
        verify(world.model, path, trace)
    history = PoseBuffer()
    large = 0
    with trace.open() as f:
        for i, row in enumerate(csv.DictReader(f)):
            yaw = float(row["yaw_rad"])
            large += abs(yaw) > math.pi
            sample = wrap_pose_sample(int(row["pose_index"]) / FPS, float(row["x_m"]),
                                      float(row["y_m"]), yaw, localization_epoch=1)
            history.add(sample)
            require(sample.unwrapped_yaw_rad == yaw and history.query(sample.timestamp_s).ok,
                    f"trace ingest failed at {i}")
    require((i+1, large) == (5046, 840), f"unexpected mall trace {i+1}, {large}")
    return dict(rows=i+1, unwrapped_rows=large)


def malformed_frames():
    cases = {"all_95m": np.full((H, W), 95., np.float32),
             "one_corner": np.zeros((H, W), np.float32),
             "all_1000m": np.full((H, W), 1000., np.float32),
             "masked": np.ma.array(np.full((H, W), 4., np.float32), mask=True),
             "wrong_shape": np.ones((H, W, 1), np.float32)}
    cases["one_corner"][0, 0] = 2.
    statuses = {}
    for name, frame in cases.items():
        guard = DepthGuard(intrinsics=native_intrinsics(W, H), require_vectorized=True)
        baseline = guard.process(np.full((H, W), 4., np.float32), timestamp_s=0., now_s=0.)
        require(not baseline.stop, "invalid-depth control did not start clear")
        result = guard.process(frame, timestamp_s=.01, now_s=.01)
        expected = "FAULT_MALFORMED_DEPTH" if name == "wrong_shape" else "FAULT_INVALID_DEPTH"
        watchdog = guard.watchdog(.02)
        require(result.stop and result.status == expected and watchdog == result,
                f"{name} returned {result}")
        statuses[name] = result.status
    return statuses


def capture_fixture(**fields):
    intr = native_intrinsics(W, H)
    return CaptureBundle("rgbd-01", np.float64(1), "mall", "P2", np.int64(2), "rgb.png",
                         "depth.npy", Pose2D(np.float32(0), np.float64(0), np.float32(0)),
                         np.int64(1), np.int64(2), "nominal", True, np.float32(.60),
                         intrinsics=Intrinsics(np.float32(intr.fx), np.float64(intr.fy),
                                               np.float32(intr.cx), np.float64(intr.cy),
                                               np.int64(W), np.int64(H)), **fields)


def ambiguous_recheck(rim=False):
    depth = np.full((H, W), 3.5, np.float32)
    if rim:
        det = Detection("设施外观异常", (321/W, 192/H, 353/W, 288/H))
        depth[192:288, 321:325] = 2.  # 4 of 32 columns, entirely in the old crop margin.
    else:
        det = Detection("设施外观异常", (288.5/W, 216/H, 352.5/W, 265/H))
        depth[233:248, 313:328] = 2.
    pipeline = VisionPipeline()
    event, = pipeline.process(capture_fixture(), [det], depth_m=depth).events
    require(event.loc_status == "pending_review" and event.target_xy_m is None
            and event.review_reason == "foreground_background_ambiguity",
            f"ambiguous foreground was used for localization {event}")
    req = RecheckRequest("request", "original", "mall", 1, ObservationPose("P2", "mall", 0, 0, 0),
                         chest_d435().apply((0, 0, 2))[:2], det.category, map_epoch=1)
    cap = capture_fixture(mission_mode="RECHECK", parent_event_id=req.event_id,
                          recheck_request_id=req.request_id)
    result = pipeline.process(cap, [det], depth_m=depth, recheck=req, target_visible=True)
    require(result.recheck_result.outcome == "unobservable"
            and all(e.target_xy_m is None for e in result.events), "unsafe wall clearance")
    report = dict(foreground_pixels=int((depth == 2.).sum()), status=event.loc_status,
                  reason=event.review_reason, outcome=result.recheck_result.outcome)
    if rim:
        report["foreground_fraction"] = report["foreground_pixels"] / (32*96)
        depth.fill(3.5)
        shifted = pipeline.process(cap, [det], depth_m=depth, recheck=req, target_visible=True)
        report["one_pixel_shift"] = shifted.recheck_result.outcome
        require(report["one_pixel_shift"] == "unobservable", "one-pixel shift closed an order")
    return report


def cancel_during_save():
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=1) as pool:
        mission = MissionFSM([ObservationPose("P1", "mall", 1, 0, 0)], map_epoch=1)
        store = EventStore(Path(tmp) / "events.json", mission=mission)
        goal = mission.start()
        store.drain_commands()
        saving = threading.Event()
        save = store._save

        def slow_save():
            saving.set()
            time.sleep(.300)
            save()

        store._save = slow_save
        future = pool.submit(store.invalidate_map, "mall", 2, now_s=.1)
        require(saving.wait(timeout=2), "save did not start")
        start = time.perf_counter_ns()
        commands = store.drain_commands()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        require(not future.done() and elapsed < 20., f"CANCEL delayed by {elapsed} ms")
        require([(c.command_type, c.goal_id) for c in commands] == [("CANCEL", goal.goal_id)],
                f"expected cancellation of the live goal: {commands}")
        future.result(timeout=2)
    return dict(save_stall_ms=300, cancel_delivery_ms=elapsed)


def numpy_ledger():
    pipeline = VisionPipeline(calibration=np.array(chest_d435().matrix, dtype=np.float32))
    det = Detection("通道占用", np.array([.3, .4, .7, .6], dtype=np.float32), np.float32(.95))
    cap = capture_fixture()
    event, = pipeline.process(cap, [det], depth_m=np.full((H, W), 2., np.float32)).events
    require(event.loc_status == "verified" and pipeline.calibration.calibrated and
            math.dist(event.target_xy_m, chest_d435().apply((0, 0, 2))[:2]) < 1e-5,
            "NumPy localization failed")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "events.json"
        EventStore(path).add(event)
        saved = json.loads(path.read_text(encoding="utf-8"))
        require(saved["events"] and EventStore(path).get(event.scene, event.event_id) == event,
                "NumPy ledger round trip failed")
    return dict(status=event.loc_status, target_xy_m=event.target_xy_m, round_trip=True)


def _overlap_history(pool, guard, pose, clear, plate, obstacle_index, first_done):
    """Start both reads in timestamp order, then control their publication order."""
    stamps = (1.030, 1.060)
    entered = [threading.Event(), threading.Event()]
    release = [threading.Event(), threading.Event()]

    def read(i):
        def measure(_):
            entered[i].set()
            require(release[i].wait(2), "overlapped depth read was never released")
            return (plate if i == obstacle_index else clear), guard.intrinsics

        return guard._update(stamps[i], stamps[i], 0., None, False, pose, measure)

    def background(t):
        return guard._update(t, t, 0., None, False, pose, lambda _: (clear, guard.intrinsics))

    require(background(1.).status == "CLEAR", "invalid overlap baseline")
    jobs = []
    try:
        for i in range(2):
            jobs.append(pool.submit(read, i))
            require(entered[i].wait(2), "depth acquisition blocked another read")
        for i in (first_done, 1-first_done):
            release[i].set()
            decision = jobs[i].result(timeout=2)
            if i == first_done:
                expected = "STOP_OBSTACLE" if i == obstacle_index else "CLEAR"
            elif obstacle_index == 0:
                expected = "STOP_BLIND_LATCHED"
            else:
                expected = "STOP_OBSTACLE" if i == 1 else "FAULT_STALE_DEPTH"
            require(decision.status == expected, f"overlap {i}, expected {expected}: {decision}")
    finally:
        for event in release:
            event.set()
    live = guard.watchdog(1.060)
    expected = "STOP_OBSTACLE" if obstacle_index == 1 else "STOP_BLIND_LATCHED"
    require(live.status == expected and guard._last_s == 1.060, f"lost overlapping plate: {live}")
    lost = background(1.090)
    require(lost.latched and lost.status == "STOP_BLIND_LATCHED" and guard.watchdog(1.090) == lost,
            f"released after plate loss: {lost}")


def v15_concurrent_overlap_obstacle():
    """A 10 mm plate briefly rises into the last rows, then drops below view."""
    world = World(oblique_deg=0, slider_size=(.001, .02, .005))
    plate_y = .169  # Align the plate with the left front wheel.
    images = []
    for z in (.432, .442):
        world.data.mocap_pos[0] = (.802, plate_y, z)
        require(not world.place(0.)[0], "plate overlaps robot")
        depth = world.depth()
        images.append(dict(zip(DEPTH_ENCODINGS, (depth, depth_mm(depth)))))

    histories = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for backend in (False, True):
            sensor = DepthGuard(intrinsics=world.intr, use_numpy=backend)
            # Decode outside the acquisition lease, as in the scalar turn matrices.
            readings = {e: [_pause_reading(sensor, frame[e]) for frame in images]
                        for e in DEPTH_ENCODINGS}
            for obstacle, first in itertools.product((0, 1), repeat=2):
                for (encoding, _, posed), guard in _depth_guards(world, vectorized=backend).items():
                    pose = Pose2D(0., 0., 0.) if posed else None
                    _overlap_history(pool, guard, pose, *readings[encoding], obstacle, first)
                    histories += 1
    # Compare holding the inhibit to driving forward into the hidden plate.
    contacts = wheels = unbraked = 0
    for tick in range(16*300+1):
        t = tick/300
        world.data.mocap_pos[0] = (.802, plate_y, max(.005, .432-.030*t))
        count, touching = world.place(0.)
        contacts += count
        wheels += touching
        unbraked += world.place(.05*t)[1]
    require(histories == 64 and not contacts and unbraked > 0,
            f"overlap control: {histories} histories, {contacts} held, {unbraked} released")
    return dict(encodings=DEPTH_ENCODINGS, backends=["scalar", "vectorized"],
                synthetic_modes=[False, True], pose_modes=[False, True], stamps_s=[1.030, 1.060],
                completion_orders=2, histories=histories, wheel_contacts=wheels,
                unbraked_control_wheel_contacts=unbraked)


def v8_watchdog():
    """Poll a live guard under load, then hold an association across expiry."""
    guard = DepthGuard(intrinsics=native_intrinsics(W, H), require_vectorized=True)
    rays, _ = guard._vector_rays(guard.intrinsics)
    # Exact floor depth with no return above the horizon or beyond sensor range.
    dz = rays[2]
    depth = np.divide(-guard.camera.translation[2], dz, out=np.zeros_like(dz), where=dz < 0)
    depth[depth > guard.max_range_m] = 0.
    rng = np.random.default_rng(4217)
    scatter = rng.uniform(.8, 1.85, size=(H, W))
    x, y, z = (p + scatter*r for p, r in zip(guard.camera.translation, rays))
    exterior = ((np.abs(y) > guard.half_width_m) &
                (np.abs(y) <= guard.half_width_m + guard.LATERAL_BUFFER_M) &
                (x > 0) & (x <= guard.x_blind_m + guard.warning_m) &
                (z >= guard.min_height_m) & (z <= guard.max_height_m))
    pixels = rng.choice(np.flatnonzero(exterior), 4072, replace=False)
    depth.flat[pixels] = scatter.flat[pixels]

    def stream(frames):
        for _ in range(frames):
            stamp = time.monotonic()
            result = guard.process(depth, timestamp_s=stamp, now_s=stamp, speed_mps=SPEED)
            require(not result.stop, f"scattered exterior frame: {result}")
        return stamp

    calls, delays = [], []

    def poll(due):
        # Small waits bound timer coalescing on clocks with coarse sleep granularity.
        while (remaining := due - time.monotonic()) > 0:
            time.sleep(min(.002, remaining))
        start = time.monotonic()
        result = guard.watchdog(start)
        end = time.monotonic()
        calls.append(1000*(end-start))
        delays.append(1000*(end-due))  # Includes GIL/scheduling delay before entry.
        return start, result

    entered, release = threading.Event(), threading.Event()
    associate = guard._lost

    def stalled(*args):
        entered.set()
        require(release.wait(2), "association was never released")
        return associate(*args)

    stream(1)
    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(stream, 10)
        due = time.monotonic()
        while not running.done():
            due += .010
            _, result = poll(due)
            require(not result.stop, "live depth expired during 10 ms polling")
        expiry = running.result() + guard.max_depth_age_s
        require(calls, "no watchdog samples during frame processing")

        # A fresh in-flight frame must not renew the last published lease.
        guard._lost = stalled
        time.sleep(max(0., expiry - guard.max_depth_age_s/2 - time.monotonic()))
        stamp = time.monotonic()
        pending = pool.submit(guard.process, depth, timestamp_s=stamp, now_s=stamp, speed_mps=SPEED)
        try:
            require(entered.wait(2), "association did not start")
            require(not guard.watchdog(time.monotonic()).stop, "association missed live lease")
            due = time.monotonic()
            while True:
                due += .010
                start, fault = poll(due)
                if start > expiry:
                    break
                require(not fault.stop, "premature watchdog fault")
            late_ms = 1000*(time.monotonic()-expiry)
            require(fault.status == "FAULT_STALE_DEPTH" and not pending.done() and late_ms < 20.,
                    f"stale watchdog blocked by association: {fault}, {late_ms} ms late")
        finally:
            release.set()
            del guard._lost
        require(pending.result().status == "FAULT_STALE_DEPTH"
                and guard.watchdog(time.monotonic()) == fault, "expired read replaced fault")
    require(max(calls) < 2., f"watchdog call took {max(calls)} ms")
    require(max(delays) < 20., f"watchdog delayed by {max(delays)} ms")
    return dict(shape=[H, W], exterior_returns=len(pixels), poll_period_ms=10, polls=len(calls),
                max_call_ms=max(calls), max_delay_ms=max(delays), stale_delay_ms=late_ms)


def latency():
    world = World(length=.6)
    world.place(0)
    depth = world.depth()
    guard = DepthGuard(intrinsics=world.intr, require_vectorized=True)
    pipeline = VisionPipeline()
    cap, detections = capture_fixture(), [Detection("通道占用", (.1, .1, .9, .9))]
    image = np.full((H, W), 2., np.float32)

    def measure(call):
        times = []
        for i in range(105):
            start = time.perf_counter_ns()
            result = call(i / FPS)
            ms = (time.perf_counter_ns() - start) / 1e6
            require(result, "benchmark returned a fault or no localization")
            if i >= 5:
                times.append(ms)
        return dict(samples=len(times), p50=float(np.median(times)),
                    p95=float(np.percentile(times, 95)), max=max(times))

    return dict(shape=[H, W], units="ms",
                depth_guard=measure(lambda t: not guard.process(depth, timestamp_s=t, now_s=t).stop),
                vision_pipeline=measure(lambda _: pipeline.process(
                    cap, detections, depth_m=image).events[0].loc_status == "verified"))


def glfw_depth():
    try:
        import glfw
    except (ImportError, OSError):
        return dict(skipped="GLFW is unavailable")
    if not glfw.init():
        return dict(skipped="GLFW could not initialize a display")
    glfw.window_hint(glfw.VISIBLE, False)
    window = glfw.create_window(W, H, "Depth acceptance", None, None)
    try:
        if not window:
            return dict(skipped="GLFW could not create a context")
        glfw.make_context_current(window)
        world = World(length=.6)
        world.place(0.)
        expected = world.depth()
        model = world.model
        camera = mj.MjvCamera()
        camera.type = mj.mjtCamera.mjCAMERA_FIXED
        camera.fixedcamid = model.camera(CAMERA).id
        opts = mj.MjvOption()
        opts.geomgroup[:] = [0, 0, 0, 0, 0, 1]
        scene = mj.MjvScene(model, maxgeom=1000)
        mj.mjv_updateScene(model, world.data, opts, None, camera, mj.mjtCatBit.mjCAT_ALL, scene)
        rect = mj.MjrRect(0, 0, W, H)
        window_z = np.empty((H, W), np.float32)
        context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_100)
        try:
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, context)
            context.readDepthMap = mj.mjtDepthMap.mjDEPTH_ZERONEAR
            mj.mjr_render(rect, scene, context)
            mj.mjr_readPixels(None, window_z, rect, context)
        finally:
            context.free()
        near = model.vis.map.znear * model.stat.extent
        far = model.vis.map.zfar * model.stat.extent
        depth = near*far / (far - window_z[::-1].astype(float)*(far-near))
    finally:
        if window:
            glfw.destroy_window(window)
        glfw.terminate()
    # Check a patch on the vertical box face, away from rasterized edges.
    roi = np.s_[339:347, 300:340]
    error = float(np.max(np.abs(depth[roi] - expected[roi])))
    require(error < .01, f"GLFW and ray depths disagree by {error} m")
    return dict(max_error_m=error)


def optional_glfw():
    """Some headless platform backends block instead of returning init failure."""
    try:
        probe = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--probe-glfw"],
                               capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired:
        return dict(skipped="GLFW display probe timed out")
    if probe.returncode:
        raise RuntimeError(probe.stderr or f"GLFW probe exited with {probe.returncode}")
    return json.loads(probe.stdout)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--glfw", action="store_true", help="also verify offscreen GLFW depth")
    cli.add_argument("--probe-glfw", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.probe_glfw:
        print(json.dumps(glfw_depth(), allow_nan=False))
        return 0
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    checks = {}
    report = dict(synthetic=True, mujoco_version=mj.__version__, numpy_version=np.__version__,
                  resolution=[W, H], depth="analytic optical Z checked against mj_ray", fps=FPS,
                  motion=dict(speed_mps=SPEED, reaction_s=REACTION, braking_mps2=BRAKE,
                              x_front_m=ENVELOPE, kinematic=True), checks=checks)

    def check(name, fn, *params):
        try:
            details = fn(*params)
            checks[name] = dict(passed=None if "skipped" in details else True, **details)
            verdict = "SKIP" if "skipped" in details else "PASS"
            print(f"{verdict} {name} {details}", flush=True)
        except Exception as exc:
            checks[name] = dict(passed=False, error=f"{type(exc).__name__}: {exc}")
            print(f"FAIL {name} {exc}", file=sys.stderr, flush=True)

    require(mj.__version__ == "3.3.7", "install the MuJoCo version pinned in requirements.txt")
    check("ray_geometry", ray_geometry)
    for angle in (-52, -45):
        check(f"oblique_{angle}deg", oblique_entry, angle)
    for angle, height, yaw in V5_CROSSINGS:
        check(f"v5_crossing_{round(100*height)}cm_{angle}deg_yaw{yaw}", v5_crossing, angle, height, yaw)
    for angle, exterior in itertools.product((-52, -45, 45), ("cube", "floor")):
        check(f"v6_masked_crossing_{angle}deg_{exterior}", v6_masked_crossing, angle, exterior)
    check("v6_detached_strip", v6_turning_loss, False)
    check("v6_downward_obstacle", v6_turning_loss, True)
    check("v6_static_exterior", v6_static_exterior)
    for angle in (-45, -52, 45):
        check(f"v7_merged_crossing_{angle}deg", v7_merged_crossing, angle)
    check("v7_slow_descent", v7_slow_descent)
    check("v7_wall_post", v7_wall_post)
    for x in V8_EXTERIOR_X:
        check(f"v8_crossing_{x:.3f}m", v8_crossing, x)
    for thickness, top, loss in V8_PLATES:
        check(f"v8_descent_{1000*thickness:g}mm_top{top:g}", v8_descent, thickness, top, loss)
    for x, y in V8_POSTS:
        check(f"v8_wall_post_{x:.2f}_{y:.2f}", v8_wall_post, x, y)
    check("v8_watchdog", v8_watchdog)
    check("v9_neighbor_crossing", v9_neighbor_crossing)
    check("v9_wall_post_matrix_96", v9_wall_post_matrix_96)
    check("v9_descending_1mm", v9_descending_1mm)
    check("v10_neighbor_crossing", v10_neighbor_crossing)
    check("v10_paused_wall_post_turn", v10_paused_wall_post_turn)
    check("v11_dropped_and_speed_crossings", v11_dropped_and_speed_crossings)
    check("v11_pause_jitter_and_low_wall", v11_pause_jitter_and_low_wall)
    check("v12_decision_driven_crossings", v12_decision_driven_crossings)
    check("v12_pause_quantization_boundary", v12_pause_quantization_boundary)
    check("v13_zero_cliff_crossings", v13_zero_cliff_crossings)
    check("v13_silhouette_pause", v13_silhouette_pause)
    check("v14_plateau_and_urgent_crossings", v14_plateau_and_urgent_crossings)
    check("v14_descending_plate_1mm_yaw", v14_descending_plate_1mm_yaw)
    check("v14_dense_micro_yaw_pause", v14_dense_micro_yaw_pause)
    check("v15_zero_step_free_space_crossings", v15_zero_step_free_space_crossings)
    check("v15_flush_detached_plate_1mm", v15_flush_detached_plate_1mm)
    check("v15_concurrent_overlap_obstacle", v15_concurrent_overlap_obstacle)
    check("v15_top_corner_silhouette_pause", v15_top_corner_silhouette_pause)
    check("v16_outward_and_neighbor_crossings", v16_outward_and_neighbor_crossings)
    check("v16_physically_flush_descending_plate", v16_physically_flush_descending_plate)
    check("v16_three_frame_overlap_crossing", v16_three_frame_overlap_crossing)
    check("v16_floor_flank_and_unposed_sliver_pause", v16_floor_flank_and_unposed_sliver_pause)
    check("v5_regressions", v5_regressions)
    check("closure_regressions", regressions, *CLOSURE_MODULES)
    check("static_wall_matrix", static_wall_matrix)
    check("static_wall_matrix_1mm", static_wall_matrix_1mm)
    for i, turn in enumerate(WALL_TURNS, 1):
        check(f"static_wall_{i}", static_wall, *turn)
    for length in (.2, .6, 1.):
        check(f"low_box_{round(length*100)}cm", approach, length)
    check("elevator_mismatch", approach, .6, .75)
    mall = World("mall")
    check("mall_wall_turn", wall_turn, mall)
    check("invalid_depth", malformed_frames)
    check("ambiguous_foreground", ambiguous_recheck)
    check("narrow_rim_recheck", ambiguous_recheck, True)
    check("cancel_during_save", cancel_during_save)
    check("mall_route", route, mall, "mall")
    check("river_route", route, World("river"), "river")
    check("mall_trace", trace_ingest, mall)
    check("numpy_ledger", numpy_ledger)
    check("latency", latency)
    if args.glfw:
        check("glfw_depth", optional_glfw)
    report["passed"] = all(item["passed"] is not False for item in checks.values())
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(f"Report saved to {REPORT.relative_to(ROOT)}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

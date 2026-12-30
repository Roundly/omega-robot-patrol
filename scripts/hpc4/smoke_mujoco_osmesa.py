#!/usr/bin/env python3
"""Render one synthetic chest frame on HPC4. Exit 77 if the GL backend is unavailable."""
import os

# MuJoCo and PyOpenGL select their backends at import time.
GL_BACKEND = os.environ.setdefault("MUJOCO_GL", "osmesa")
if GL_BACKEND in ("osmesa", "egl"):
    os.environ["PYOPENGL_PLATFORM"] = GL_BACKEND

import argparse
import json
import math
import struct
import sys
import traceback
import zlib
from dataclasses import asdict
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from patrol_vn.depth_guard import native_intrinsics
from patrol_vn.geo import chest_d435

CAMERA = "chest_d435"
W, H = 321, 241  # odd dimensions give an exact on-axis center pixel


def save_rgb(path, rgb):
    """Lossless RGB PNG, independent of Pillow or a display server."""
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data)))
    header = struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)
    raw = b"".join(b"\0" + row.tobytes() for row in rgb)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def model_with_box(mj):
    source = ROOT / "models" / "omega.xml"
    tree = ET.parse(source)
    for mesh in tree.findall("./asset/mesh[@file]"):
        mesh.set("file", str(source.parent / mesh.get("file")))
    ET.SubElement(tree.find("worldbody"), "geom", name="smoke_target", type="box",
                  pos="2.0 0 .60", size=".2 .45 .60", rgba=".75 .1 .1 1")
    return mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    try:
        import mujoco as mj
        import numpy as np
    except (ImportError, OSError, AttributeError, RuntimeError):
        traceback.print_exc()
        return 77
    model = model_with_box(mj)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    camera = data.camera(CAMERA)
    # Intersect the actual optical ray with the box's nearest x face.
    center = data.geom("smoke_target").xpos
    half = model.geom("smoke_target").size
    direction = -camera.xmat.reshape(3, 3)[:, 2]
    front_x = center[0] - half[0]
    expected_z = float((front_x - camera.xpos[0]) / direction[0])
    surface = camera.xpos + expected_z * direction
    if expected_z <= 0 or np.any(np.abs(surface[1:] - center[1:]) > half[1:]):
        raise ValueError("center ray misses target face")
    try:
        renderer = mj.Renderer(model, height=H, width=W)
    except (ImportError, OSError, RuntimeError, mj.FatalError):
        traceback.print_exc()
        return 77
    with renderer:
        renderer.update_scene(data, camera=CAMERA)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        # MuJoCo Renderer has already converted the GL depth buffer to metric Z.
        depth_m = renderer.render().copy()
    measured_z = float(depth_m[H // 2, W // 2])
    height = float(data.joint("elevator_joint").qpos[0])
    point = chest_d435(height).apply((0., 0., measured_z))
    error_m = math.dist(point, surface)
    intrinsics = native_intrinsics(W, H, math.radians(float(model.camera(CAMERA).fovy[0])))
    save_rgb(out / "rgb.png", rgb)
    np.save(out / "depth_m.npy", depth_m, allow_pickle=False)
    record = {
        "capture_id": "smoke_mall_01", "synthetic": True, "scene": "mall",
        "gl_backend": GL_BACKEND,
        "waypoint_id": "smoke", "timestamp_s": 0., "camera_name": CAMERA,
        "rgb_path": "rgb.png", "depth_path": "depth_m.npy", "elevator_h_m": height,
        "base_pose": {"x_m": 0., "y_m": 0., "yaw_rad": 0.},
        "intrinsics": asdict(intrinsics),
        "gt_annotations": [{"category": "通道占用", "state": "abnormal",
                            "surface_xyz_map_m": surface.tolist()}],
        "expected_depth_m": expected_z, "measured_depth_m": measured_z,
        "measured_surface_m": point, "error_m": error_m, "passed": error_m <= .01,
    }
    text = json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2)
    (out / "capture.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    sys.exit(main(parser.parse_args().out))

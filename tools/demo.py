"""Inspect the Omega patrol pose or preview its optional lift motion in MuJoCo."""
import argparse
import csv
import math
from pathlib import Path
import time
from xml.etree import ElementTree as ET

import mujoco as mj

ROOT = Path(__file__).resolve().parents[1]
CAMERAS = ("chest_d435", "left_wrist", "right_wrist")


def load_model(top):
    source = ROOT / "models/omega.xml"
    if top:
        tree = ET.parse(source)
        mast = tree.find(".//body[@name='elevator_base_link']")
        mast.append(ET.parse(ROOT / "models/top_camera.xml.inc").getroot())
        for mesh in tree.findall("asset/mesh[@file]"):
            mesh.set("file", "../models/" + mesh.get("file"))
        source = ROOT / "build/omega_top.xml"
        source.parent.mkdir(exist_ok=True)
        ET.indent(tree)
        tree.write(source, encoding="utf-8")
    return mj.MjModel.from_xml_path(str(source))


def frame(model, data, height, cameras):
    """Kinematics only. The chest camera travels with both arms."""
    mj.mj_resetData(model, data)
    data.joint("elevator_joint").qpos[0] = height
    data.actuator("drive_elevator_joint").ctrl[0] = height
    for side in ("left", "right"):
        data.actuator(f"drive_openarm_{side}_joint4").ctrl[0] = .30
    mj.mj_forward(model, data)
    # MuJoCo cameras look along local -Z. Check the optical axis in world space.
    optical = -data.camera("chest_d435").xmat.reshape(3, 3)[:, 2]
    angle = math.radians(15)
    if math.dist(optical, (math.cos(angle), 0, -math.sin(angle))) > 1e-7:
        raise ValueError("Expected the chest D435 to look forward and 15 degrees down")
    return tuple(float(data.camera(name).xpos[2]) for name in cameras)


def target(seconds, lift):
    return .60 + (.10 * (1 - math.cos(math.pi * seconds / 3)) if lift else 0.0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lift", action="store_true", help="Raise the carriage by 20 cm and return")
    p.add_argument("--viewer", action="store_true", help="Open the native MuJoCo viewer")
    p.add_argument("--top-camera", action="store_true", help="Add an optional fixed camera atop the mast")
    args = p.parse_args()
    model = load_model(args.top_camera)
    cameras = CAMERAS + (("top_rgb",) if args.top_camera else ())
    data = mj.MjData(model)
    original = frame(model, data, .60, cameras)
    stem = "lift" if args.lift else "patrol"
    out = ROOT / "build" / (stem + ("_top.csv" if args.top_camera else ".csv"))
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["time_s", "lift_m", *(name + "_z_m" for name in cameras)])
        for i in range(181):
            t = i / 30
            height = target(t, args.lift)
            current = frame(model, data, height, cameras)
            for idx, z in enumerate(current):
                expected = original[idx] + (0 if cameras[idx] == "top_rgb" else height - .60)
                if not math.isclose(z, expected, abs_tol=1e-7):
                    raise ValueError(f"Unexpected {cameras[idx]} height at {t} s")
            writer.writerow([round(x, 6) for x in (t, height, *current)])
    print(f"Chest D435 pitch -15 deg and camera heights verified. Output: {out.relative_to(ROOT)}")
    if args.viewer:
        from mujoco import viewer

        with viewer.launch_passive(model, data) as window:
            start = time.monotonic()
            while window.is_running():
                with window.lock():
                    frame(model, data, target(time.monotonic() - start, args.lift), cameras)
                window.sync()
                time.sleep(1 / 60)


if __name__ == "__main__":
    main()

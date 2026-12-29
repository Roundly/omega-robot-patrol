"""Assemble the Omega competition model and inspect a path without a viewer."""
import argparse
import csv
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj

ROOT = Path(__file__).resolve().parents[1]
WHEELS = ('fl', 'fr', 'rr', 'rl')


def expected_joints():
    names = [p + suffix for p in WHEELS for suffix in ('_steering_joint', '_wheel_joint')]
    names.append('elevator_joint')
    for side in ('left', 'right'):
        stem = 'openarm_' + side + '_'
        names.extend(stem + 'joint' + str(i) for i in range(1, 8))
        names.extend(stem + 'finger_joint' + str(i) for i in (1, 2))
    return names


def check_contract(model):
    """Compare names, never assume identical axis signs, offsets or control gains."""
    names = {model.joint(j).name for j in range(model.njnt)}
    actuators = {model.actuator(i).name for i in range(model.nu)}
    missing = set(expected_joints()) - names
    expected = {'drive_' + j for j in expected_joints() if not j.endswith('finger_joint2')}
    if missing or expected - actuators:
        raise ValueError(f'Missing joints: {sorted(missing)}. Missing actuators: {sorted(expected - actuators)}')
    print(f'Model: nq={model.nq}, nv={model.nv}, actuators={model.nu}, cameras={model.ncam}. '
          'Matched 27 named joints and 25 actuator names.')


def assemble(site, path, output):
    base = ET.parse(ROOT / 'models/omega.xml')
    # Generated scenes in build/ use the same OpenArm files as the model.
    for mesh in base.findall("asset/mesh[@file]"):
        mesh.set("file", "../models/" + mesh.get("file"))
    scene = ET.parse(ROOT / 'examples' / site / 'scene.xml')
    world = base.find('worldbody')
    world.remove(world.find("geom[@name='floor']"))
    for element in scene.find('worldbody'):
        if element.tag == 'geom':
            element.set('contype', '1')
            element.set('conaffinity', '2')
        if element.tag != 'light':
            world.append(element)
    world.find("body[@name='base_link']").set('pos', f'{path[0][0]} {path[0][1]} 0.002')
    stat = base.find('statistic')
    width, height, _ = map(float, world.find("geom[@name='ground']").get('size').split())
    stat.set('center', f'{width} {height} 0')
    stat.set('extent', str(2.4 * width))
    # Draw a thin path using non-colliding sites, simplifying collinear segments.
    start = 0
    for i in range(1, len(path)):
        if i < len(path)-1:
            u = direction(path[i-1], path[i])
            v = direction(path[i], path[i+1])
            if abs(u-v) < 1e-6:
                continue
        a, b = path[start], path[i]
        ET.SubElement(world, 'site', type='capsule', size='.015', rgba='.0 .6 .5 1',
                      fromto=f'{a[0]} {a[1]} .018 {b[0]} {b[1]} .018')
        start = i
    ET.indent(base)
    output.parent.mkdir(parents=True, exist_ok=True)
    base.write(output, encoding='utf-8')
    return mj.MjModel.from_xml_path(str(output))


def direction(a, b):
    return math.atan2(b[1] - a[1], b[0] - a[0])


def interpolate(path):
    """Visit cell centres and sample turns in place. No timing or motor commands."""
    yaw = 0.0
    yield (path[0][0], path[0][1], yaw)
    for a, b in zip(path, path[1:]):
        target = direction(a, b)
        angle = math.atan2(math.sin(target - yaw), math.cos(target - yaw))
        for i in range(1, math.ceil(abs(angle) / math.radians(5))):
            yield (a[0], a[1], yaw + angle * i / math.ceil(abs(angle) / math.radians(5)))
        yaw += angle
        length = math.dist(a, b)
        if abs(angle) > 1e-9:
            yield (a[0], a[1], yaw)
        count = max(1, math.ceil(length / .025 - 1e-9))
        for i in range(1, count):
            yield (a[0] + (b[0]-a[0])*i/count, a[1] + (b[1]-a[1])*i/count, yaw)
        yield (b[0], b[1], yaw)


def verify(model, path, trace):
    data = mj.MjData(model)
    data.joint('elevator_joint').qpos[0] = .60
    blocked = 0
    with trace.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('pose_index','x_m','y_m','yaw_rad','chest_x_m','chest_y_m','chest_z_m','contacts'))
        for i, (x, y, yaw) in enumerate(interpolate(path)):
            data.qpos[:7] = [x, y, .002, math.cos(yaw/2), 0, 0, math.sin(yaw/2)]
            mj.mj_forward(model, data)
            touching = sum(any((model.geom(int(g)).name or '').startswith('block_')
                               for g in pair) for pair in data.contact.geom)
            blocked += bool(touching)
            writer.writerow((i,x,y,yaw,*data.camera('chest_d435').xpos,touching))
    print(f'{i+1} kinematic poses, {blocked} poses touching obstacles. Saved {trace}')
    if blocked:
        raise SystemExit('Path intersects obstacles. Check the map, radius and posture.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('site', choices=('mall','river'), nargs='?')
    p.add_argument('--path', type=Path, help='Path CSV from plan.py')
    p.add_argument('--check-model', type=Path, help='Check only a trusted local MJCF against the joint contract')
    a = p.parse_args()
    if a.check_model:
        check_contract(mj.MjModel.from_xml_path(str(a.check_model)))
        return
    if not a.site:
        p.error('Supply mall, river or --check-model FILE')
    source = a.path or ROOT / 'examples' / a.site / 'path.csv'
    with source.open(encoding='utf-8', newline='') as f:
        path = [(float(t['x_m']),float(t['y_m'])) for t in csv.DictReader(f)]
    if len(path)<2 or not all(math.isfinite(x) and abs(x)<1000 for xy in path for x in xy):
        p.error('Invalid path coordinates')
    dest = ROOT / 'build' / (a.site + '_omega.xml')
    model = assemble(a.site, path, dest)
    check_contract(model)
    print('Scene:', dest)
    verify(model, path, dest.with_name(a.site + '_trace.csv'))


if __name__ == '__main__':
    main()

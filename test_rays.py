"""Check that the vectorized ray inputs (features.ray_distances) equal the per-polygon ray_distance loop.

Usage: python test_rays.py [LEVEL_MAP.json ...]   (default: every captured map in parsed_level/levels)
Points are random spots inside each map, many of them inside solids or liquids; devices sit at their captured poses.
"""
import glob
import json
import math
import random
import sys

import numpy as np

from features import CHANNELS, make_encoder, ray_distance


def reference(encoder, origin, devices):
    polygons = {'solid': encoder.solids + encoder._moving_solids(devices), **encoder.hazards}
    out = []
    for i in range(8):
        direction = (math.cos(i * math.pi / 4), math.sin(i * math.pi / 4))
        for channel in CHANNELS:
            out.append(min((ray_distance(origin, direction, p, encoder.ray_limit) for p in polygons[channel]), default=encoder.ray_limit) / encoder.ray_limit)
    return np.array(out)


def main():
    paths = sys.argv[1:] or sorted(glob.glob('parsed_level/levels/*.json'));rng = random.Random(0);worst = 0.;total = 0
    for path in paths:
        level = json.load(open(path, encoding='utf-8'));encoder = make_encoder(level, 'ego')
        devices = {}
        for e in level['entities']:
            if e.get('layer') != 'Objects':continue
            pose = e.get('collision_reference_pose') or {'position': e['authored_center'], 'angle_rad': 0.}
            shift = rng.uniform(-40, 40)
            devices[e['id']] = {'id': e['id'], 'bound': True, 'raw_state': 0, 'body': {'position': {'x': pose['position']['x'] + shift, 'y': pose['position']['y']},
                                'velocity': {'x': 0., 'y': 0.}, 'angle_rad': pose['angle_rad'] + rng.uniform(-.3, .3)}}
        for _ in range(100):
            origin = (rng.uniform(0, level['map']['width_px']), rng.uniform(0, level['map']['height_px']))
            got = np.array(encoder._ray_values(origin, devices));want = reference(encoder, origin, devices)
            worst = max(worst, float(np.abs(got - want).max()));total += 1
    print(f'{len(paths)} levels, {total} points, largest difference {worst:.2e}')
    if worst > 1e-9:raise SystemExit('FAILED')
    print('OK')


if __name__ == '__main__':main()

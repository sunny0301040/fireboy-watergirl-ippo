"""Check mirror.py: encoding a level whose geometry is flipped must equal the flipped encoding of the original level.

Usage: python test_mirror.py [--observation ego|ego2|ego3] [LEVEL_MAP.json ...]   (default: every captured map in parsed_level/levels)
States are synthetic: roles on random open tiles, random velocities, devices at their captured poses.

LevelGrid breaks two kinds of ties towards one side: a 45 degree slope through a tile centre (solid or not) and a door
centred on a tile boundary (left or right tile). The check nudges both off the tie, so it tests the flip itself. In play
these ties stay, so a mirrored slope tile can read as open where the flipped map would call it solid, and distances can
differ by a few tiles.
A third tie is counted instead: when the tiles left and right of the route are equally close to the door, the waypoint
always takes the left one, so there the flipped map may give the other, equally short, route.
"""
import copy
import glob
import math
import random
import sys

import json
import numpy as np

import level_navigation
from features import ROLES, level_grid, make_encoder
from mirror import MIRROR_ACTION, Mirror


def flip_level(node, width, key=None):
    """Reflect every position, box and direction of a captured map about the vertical centre line."""
    if isinstance(node, list):return [flip_level(v, width) for v in node]
    if not isinstance(node, dict):return node
    out = {k: flip_level(v, width, k) for k, v in node.items()}
    if isinstance(node.get('x'), (int, float)) and 'y' in node:
        out['x'] = width - node['x'] - (node['width'] if isinstance(node.get('width'), (int, float)) else 0)
    if isinstance(node.get('angle_rad'), (int, float)):out['angle_rad'] = -node['angle_rad']
    if key == 'properties' and isinstance(node.get('dx'), (int, float)):out['dx'] = -node['dx']  # a platform's travel
    return out


def state_for(level, grid, rng):
    cells = [tuple(c) for c in np.argwhere(grid.open)]
    def body(x, y):return {'position': {'x': x, 'y': y}, 'velocity': {'x': rng.uniform(-300, 300), 'y': rng.uniform(-300, 300)}, 'angle_rad': 0.}
    actors = {}
    for role in ROLES:
        r, c = rng.choice(cells)
        actors[role] = {'alive': True, 'is_dead': False, 'body': body((c + rng.uniform(.1, .9)) * grid.tile, (r + .5) * grid.tile - 16.)}
    devices = []
    for e in level['entities']:
        if e.get('layer') != 'Objects':continue
        pose = e.get('collision_reference_pose') or {'position': e['authored_center'], 'angle_rad': 0.}
        b = body(pose['position']['x'], pose['position']['y']);b['angle_rad'] = pose['angle_rad']
        devices.append({'id': e['id'], 'bound': True, 'raw_state': rng.choice((0, 1)), 'body': b})
    gems = [{'id': e['id'], 'exists': True, 'present_in_active_root': True} for e in level['entities'] if e['type'] == 'diamond']
    return {'actors': actors, 'devices': devices, 'gems': gems}


def flip_state(state, width):
    out = copy.deepcopy(state)
    for b in [a['body'] for a in out['actors'].values()] + [d['body'] for d in out['devices']]:
        b['position']['x'] = width - b['position']['x'];b['velocity']['x'] *= -1;b['angle_rad'] *= -1
    return out


def left_right_tie(distance, cells):
    """True if any step of this downhill route could equally well have gone left or right."""
    for (r, c), following in zip(cells, cells[1:]):
        if following[0] == r and 0 < c < distance.shape[1] - 1 and distance[r, c - 1] == distance[r, c + 1]:return True
    return False


def main():
    ties = [];downhill = level_navigation.LevelGrid._downhill
    def recorded(self, distance, r, c, steps):
        cells = downhill(self, distance, r, c, steps);ties.append(left_right_tie(distance, cells));return cells
    level_navigation.LevelGrid._downhill = recorded
    inside = level_navigation.inside
    level_navigation.inside = lambda point, polygon: inside((point[0], point[1] - .01), polygon)
    args = sys.argv[1:];observation = 'ego'
    if '--observation' in args:i = args.index('--observation');observation = args[i + 1];del args[i:i + 2]
    paths = args or sorted(glob.glob('parsed_level/levels/*.json'))
    rng = random.Random(0);worst = {};total = tied = 0
    assert all(MIRROR_ACTION[MIRROR_ACTION[a]] == a for a in range(6))
    for path in paths:
        level = json.load(open(path, encoding='utf-8'));width = level['map']['width_px']
        for e in level['entities']:
            if e['type'] == 'door':e['goal_anchor']['x'] += .01
        flipped = flip_level(level, width)
        flipped['level_path'] += '#mirrored'  # level_grid caches by path
        grid = level_grid(level);plain = make_encoder(level, observation);other = make_encoder(flipped, observation);mirror = Mirror(plain.names)
        for _ in range(20):
            state = state_for(level, grid, rng);mirrored = flip_state(state, width)
            for role in ROLES:
                ties.clear();got = mirror.observations({role: plain.encode(state, role, .5)});tie = any(ties)
                want = other.encode(mirrored, role, .5);total += 1
                back = mirror.observations(mirror.observations({role: want}))[role]
                assert np.array_equal(back, want)
                for i in np.flatnonzero(np.abs(got[role] - want) > 1e-3):
                    if tie and 'waypoint' in plain.names[i]:tied += 1;continue
                    worst[plain.names[i]] = worst.get(plain.names[i], 0) + 1
    print(f'{len(paths)} levels, {total} observations, waypoint inputs on equally short routes: {tied}, other inputs that differ:', dict(sorted(worst.items(), key=lambda kv: -kv[1])[:15]))
    if worst:raise SystemExit('FAILED')
    print('OK')


if __name__ == '__main__':main()

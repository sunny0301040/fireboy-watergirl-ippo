"""Check, level by level in the real web game, that the static part of the ego observation matches the game.

The static inputs of the 354-value ego observation all come from the level capture (level_capture.js, captured live
when training loads a level, as team_ippo.games.Game does):
  * 9x7 tile window: level_navigation.LevelGrid - a tile is solid when its centre is inside a captured ground polygon;
    a tile is fire/water/green when it lies in a pool's tile_extent rectangle;
  * rays: the captured ground polygons (solid channel) and the pools' sensor fixtures (fire/water/green channels);
  * door route features: LevelGrid's doors (goal anchors) and walking distances.
Ground truth is the running game's Box2D world (static_probe.js): every body, tagged by owner, with fixtures and
whether a character collides with them.

Per level, after a fresh capture done exactly as training does it:
  ground   - captured ground polygons against the live ground body's fixtures (same vertices within 0.6 px); ground
             fixtures characters do not collide with; static solid bodies that belong to no mechanism (missed terrain);
  mech     - static solid bodies that belong to a mechanism (fans, windows, seesaw bases): not in the capture's ground;
             and against the static solids ego_obs_v2 reads (static_parts.js, through LiveEgoEnv on this page);
  tiles    - every tile's solid flag against the real solid coverage (4 px samples): wrong flags (solid with nothing
             there, or free while fully solid), tiles whose centre test disagrees with the real fixtures, and partial
             tiles (the grid's approximation); tiles a mechanism's static solid covers at least half that read free;
  tiles_v2 - ego_obs_v2's solid layer (the real LiveEgoEncoder's) against ground and mechanisms' static solids together:
             solid with nothing there, free while covered at least half, solid while covered under half;
  liquids  - live pools against the captured pools (sensor shapes) and the fire/water/green tiles against the real
             sensor coverage;
  rays     - from every free tile centre, the 8 static ray distances per channel: the observation's (captured ground and
             pools; and ego_obs_v2's: captured ground plus the static solids its encoder puts in the solid channel,
             static_parts.js's and the static bodies among the live parts) against rays cast at the real fixtures
             (ground and every mechanism's static solid);
  doors    - each door's goal anchor against its live door sensor.
Output: map_check/results/static/<level>.json; --summary writes results/static_summary.json and .md
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
OUT = HERE / 'results' / 'static'
PROBE = (HERE / 'static_probe.js').read_text(encoding='utf-8')
STEP = 4            # px between coverage samples (8 x 8 per 32 px tile)
VERTEX_TOL = 0.6    # px, same polygon
RAY_TOL = 1.0       # px, same ray distance
RAY_LIMIT = 256.0   # features.ObservationEncoder's default ray_limit
LIQUIDS = ('fire', 'water', 'green')


def menu_order():
    return [f['filename'] for t in json.loads((HERE / 'web' / 'temples.json').read_text(encoding='utf-8')) for f in t['levels']]


def pts(vs):
    return [(float(v['x']), float(v['y'])) for v in vs]


def bbox(poly):
    xs = [x for x, _ in poly];ys = [y for _, y in poly]
    return (min(xs), max(xs), min(ys), max(ys))


def union_bbox(polys):
    boxes = [bbox(p) for p in polys]
    return [round(min(b[0] for b in boxes), 1), round(max(b[1] for b in boxes), 1),
            round(min(b[2] for b in boxes), 1), round(max(b[3] for b in boxes), 1)] if boxes else None


def match(a, b, tol=VERTEX_TOL):
    """Polygons of a and b that have no partner with the same vertices (within tol): (indices in a, indices in b)."""
    buckets = defaultdict(list)
    def cell(p):
        cx = sum(x for x, _ in p) / len(p);cy = sum(y for _, y in p) / len(p)
        return int(cx // 4), int(cy // 4)
    for j, q in enumerate(b):
        buckets[cell(q)].append(j)
    used, lone = set(), []
    for i, p in enumerate(a):
        cx, cy = cell(p);sp = sorted(p);hit = None
        for j in (j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for j in buckets.get((cx + dx, cy + dy), ())):
            if j in used or len(b[j]) != len(p):continue
            if max(math.hypot(x - u, y - v) for (x, y), (u, v) in zip(sp, sorted(b[j]))) <= tol:
                hit = j;break
        if hit is None:lone.append(i)
        else:used.add(hit)
    return lone, [j for j in range(len(b)) if j not in used]


def fill(polys, width, height, step=STEP):
    """Boolean sample grid (rows of y, columns of x, at step/2 + k*step) of the points inside any polygon (even-odd)."""
    xs = np.arange(step / 2, width, step);ys = np.arange(step / 2, height, step)
    grid = np.zeros((len(ys), len(xs)), bool)
    for poly in polys:
        x0, x1, y0, y1 = bbox(poly)
        i0, i1 = np.searchsorted(xs, x0), np.searchsorted(xs, x1, 'right')
        j0, j1 = np.searchsorted(ys, y0), np.searchsorted(ys, y1, 'right')
        if i0 >= i1 or j0 >= j1:continue
        X, Y = np.meshgrid(xs[i0:i1], ys[j0:j1])
        inside = np.zeros(X.shape, bool)
        for (ax, ay), (bx, by) in zip(poly, poly[1:] + poly[:1]):
            if ay == by:continue
            cond = (ay > Y) != (by > Y)
            inside ^= cond & (X < (bx - ax) * (Y - ay) / (by - ay) + ax)
        grid[j0:j1, i0:i1] |= inside
    return grid


def coverage(grid, rows, cols, tile):
    k = int(tile // STEP)
    g = np.zeros((rows * k, cols * k), bool);h, w = min(g.shape[0], grid.shape[0]), min(g.shape[1], grid.shape[1])
    g[:h, :w] = grid[:h, :w]
    return g.reshape(rows, k, cols, k).mean(axis=(1, 3))


def outside_fraction(part, terrain):
    """Share of a body's samples that lie outside the terrain (1: stands free, 0: buried in the ground)."""
    n = int(part.sum())
    return round(float((part & ~terrain).sum()) / n, 3) if n else 0.0


class Rays:
    """features.ray_distance against the polygons near the origin (the same function the encoder uses)."""

    def __init__(self, polys):
        from features import ray_distance
        self.ray = ray_distance
        self.polys = [[{'x': x, 'y': y} for x, y in p] for p in polys]
        self.boxes = np.array([bbox(p) for p in polys]) if polys else np.zeros((0, 4))

    def cast(self, origin):
        x, y = origin;L = RAY_LIMIT
        near = [] if not len(self.boxes) else np.nonzero((self.boxes[:, 1] >= x - L) & (self.boxes[:, 0] <= x + L) &
                                                         (self.boxes[:, 3] >= y - L) & (self.boxes[:, 2] <= y + L))[0]
        out = []
        for k in range(8):
            d = (math.cos(k * math.pi / 4), math.sin(k * math.pi / 4))
            out.append(min((self.ray(origin, d, self.polys[i], L) for i in near), default=L))
        return out


def fixture_polys(fixtures, want):
    return [pts(f['vertices']) for f in fixtures if want(f) and f['shape'] in (2,) and len(f['vertices']) >= 3]


def v2_encoder(page, cap):
    """The encoder ego_obs_v2.LiveEgoEnv builds for this level on this page (as training does, from this capture, kept
    in a temporary file), and the snapshot its reader gave when installed."""
    import os
    import tempfile
    from ego_obs_v2 import LiveEgoEnv
    fd, path = tempfile.mkstemp(suffix='.json');os.close(fd)
    try:
        Path(path).write_text(json.dumps(cap), encoding='utf-8')
        env = LiveEgoEnv(page, level_path=path, action_repeat=8, max_steps=100, observation='ego')
        return env.encoder, env._last_live
    finally:
        os.unlink(path)


def check_level(page, filename):
    from workflow_utils import URL, open_forest_level, wait_level_ready
    from level_navigation import LevelGrid, inside
    t0 = time.time()
    page.goto(URL, wait_until='domcontentloaded');open_forest_level(page, filename);wait_level_ready(page)
    cap = page.evaluate((ROOT / 'level_capture.js').read_text(encoding='utf-8'))  # as team_ippo.games.Game captures
    world = page.evaluate(PROBE, {})
    enc, snap = v2_encoder(page, cap)  # installs the driver: after the capture and the probe
    m = cap['map'];W, H, T = m['width_px'], m['height_px'], float(m['tile_width']);rows, cols = int(m['rows']), int(m['columns'])
    grid = LevelGrid(cap)
    report = {'level': Path(filename).stem, 'map': {'width_px': W, 'height_px': H, 'tile': T, 'rows': rows, 'columns': cols}}

    # --- ground
    bodies = world['bodies']
    ground = [b for b in bodies if b['tag']['kind'] == 'ground']
    gfix = [f for b in ground for f in b['fixtures']]
    live_ground = fixture_polys(gfix, lambda f: f['solid'])
    cap_ground = [pts(p['vertices']) for p in cap['physics']['ground_polygons_map_pixels']]
    only_cap, only_live = match(cap_ground, live_ground)
    unowned_solid = [{'bbox': union_bbox(fixture_polys(b['fixtures'], lambda f: f['solid'])) or [round(b['x']), round(b['y'])],
                      'shapes': [f['shape'] for f in b['fixtures'] if f['solid']]}
                     for b in bodies if b['tag']['kind'] in ('unowned', 'door') and any(f['solid'] for f in b['fixtures'])]
    report['ground'] = {
        'captured_polygons': len(cap_ground), 'live_solid_fixtures': len(live_ground),
        'only_in_capture': [union_bbox([cap_ground[i]]) for i in only_cap],
        'only_in_game': [union_bbox([live_ground[j]]) for j in only_live],
        'ground_fixtures_not_solid': sum(1 for f in gfix if not f['solid']),
        'ground_edge_or_chain_fixtures': sum(1 for f in gfix if f['shape'] in (1, 3)),
        'static_solids_without_owner': unowned_solid}

    # --- mechanisms' static solids (window, seesaw base, ...)
    mech = []
    for b in bodies:
        if b['tag']['kind'] != 'device' or b['type'] != 0:continue
        polys = fixture_polys(b['fixtures'], lambda f: f['solid'])
        if polys:mech.append({'type': b['tag']['type'], 'path': b['tag']['path'], 'bbox': union_bbox(polys), 'polys': polys})
    mech_polys = [p for x in mech for p in x['polys']]
    v2_boxes = [union_bbox([pts(q) for q in x['polygons']]) for x in enc.static_parts]
    probe_boxes = [x['bbox'] for x in mech]
    def unmatched(a, b):
        left = list(b);out = []
        for box in a:
            hit = next((j for j, o in enumerate(left) if max(abs(u - v) for u, v in zip(box, o)) <= VERTEX_TOL + .1), None)
            if hit is None:out.append(box)
            else:left.pop(hit)
        return out
    report['v2_static_parts'] = {'probe': len(mech), 'encoder': len(enc.static_parts),
                                 'only_in_probe': unmatched(probe_boxes, v2_boxes), 'only_in_encoder': unmatched(v2_boxes, probe_boxes)}

    # --- tiles (solid channel of the 9x7 window)
    terrain = live_ground + [p for b in bodies if b['tag']['kind'] in ('unowned', 'door')
                             for p in fixture_polys(b['fixtures'], lambda f: f['solid'])]  # everything solid but mechanisms
    truth = fill(terrain, W, H)
    cov = coverage(truth, rows, cols, T)
    mech_fill = fill(mech_polys, W, H) if mech_polys else np.zeros_like(truth)
    mech_cov = coverage(mech_fill, rows, cols, T)
    solid = grid.solid
    centre_truth = np.zeros((rows, cols), bool)
    terrain_dicts = [[{'x': x, 'y': y} for x, y in p] for p in terrain]  # level_navigation.inside takes {'x', 'y'} points
    for r in range(rows):
        for c in range(cols):
            centre = ((c + .5) * T, (r + .5) * T)
            centre_truth[r, c] = any(inside(centre, p) for p in terrain_dicts)
    def cells(mask):
        return [[int(r), int(c)] for r, c in zip(*np.nonzero(mask))]
    report['tiles'] = {
        'solid_with_nothing_there': cells(solid & (cov == 0)),
        'free_but_fully_solid': cells(~solid & (cov == 1)),
        'centre_test_differs': cells(solid != centre_truth),
        'partial_tiles': int(((cov > 0) & (cov < 1)).sum()),
        'partial_read_solid_under_half': cells(solid & (cov > 0) & (cov < .5)),
        'partial_read_free_over_half': cells(~solid & (cov < 1) & (cov >= .5)),
        'mechanism_static_read_free': cells(~solid & (mech_cov >= .5))}
    report['mechanism_static'] = [{k: v for k, v in x.items() if k != 'polys'} | {
        'tiles_at_least_half': int((coverage(fill(x['polys'], W, H), rows, cols, T) >= .5).sum()),
        'outside_terrain_fraction': outside_fraction(fill(x['polys'], W, H), truth)} for x in mech]
    k = enc.pad;v2_solid = enc.padded[0][k:k + rows, k:k + cols] > .5
    all_cov = coverage(truth | mech_fill, rows, cols, T)
    report['tiles_v2'] = {
        'added': [list(t) for t in enc.static_tiles], 'changed_from_original': int((v2_solid != solid).sum()),
        'solid_with_nothing_there': cells(v2_solid & (all_cov == 0)),
        'free_but_half_or_more': cells(~v2_solid & (all_cov >= .5)),
        'solid_under_half': cells(v2_solid & (all_cov < .5)),
        'mechanism_static_read_free': cells(~v2_solid & (mech_cov >= .5))}

    # --- liquids
    pools = [b for b in bodies if b['tag']['kind'] == 'unowned' and len(b['fixtures']) > 1 and any(f['sensor'] for f in b['fixtures'])]
    cap_pools = []
    for l in cap['liquids']:
        sens = [pts(f['vertices_map_pixels']) for f in l['collision_fixtures_map_pixels'] if f['sensor'] is True and f['vertices_map_pixels']]
        cap_pools.append({'id': l['id'], 'kind': l['kind'], 'sensors': sens, 'extent': l['tile_extent']})
    live_pools = [{'sensors': fixture_polys(b['fixtures'], lambda f: f['sensor']), 'at': [round(b['x']), round(b['y'])]} for b in pools]
    lone_cap, lone_live = match([p for c in cap_pools for p in c['sensors']], [p for l in live_pools for p in l['sensors']])
    kind_polys = {k: [] for k in LIQUIDS}
    for c in cap_pools:  # a live pool takes the kind of the captured pool whose sensors it matches
        for l in live_pools:
            if not match(c['sensors'], l['sensors'])[0] and len(c['sensors']) == len(l['sensors']):
                kind_polys[c['kind']].extend(l['sensors']);l['kind'] = c['kind']
    liquid_tiles = {}
    for k in LIQUIDS:
        kc = coverage(fill(kind_polys[k], W, H), rows, cols, T) if kind_polys[k] else np.zeros((rows, cols))
        liquid_tiles[k] = {'tiles': int(grid.liquid[k].sum()),
                           'marked_without_liquid': cells(grid.liquid[k] & (kc == 0)),
                           'liquid_over_half_not_marked': cells(~grid.liquid[k] & (kc >= .5))}
    report['liquids'] = {'captured_pools': len(cap_pools), 'live_pools': len(live_pools),
                         'live_pools_without_kind': [l['at'] for l in live_pools if 'kind' not in l],
                         'sensor_shapes_only_in_capture': len(lone_cap), 'sensor_shapes_only_in_game': len(lone_live),
                         'tiles': liquid_tiles}

    # --- rays from every free tile centre (static part only: moving mechanisms are checked by observation_check.py)
    hazards_obs = {k: [] for k in LIQUIDS}
    for c in cap_pools:hazards_obs[c['kind']].extend(c['sensors'])
    all_sensors = [p for l in live_pools for p in l['sensors']]
    sens_grid = fill(all_sensors, W, H) if all_sensors else np.zeros_like(truth)
    obs_solid, real_solid = Rays(cap_ground), Rays(terrain + mech_polys)
    from ego_obs_v2.encoder import shape_polygons  # ego_obs_v2's static solids: static_parts.js's, and live parts' static bodies
    live_static = [q for d in snap['devices'] if d['id'] in enc.live_ids for part in (d.get('live_parts') or [])
                   if part['body_type'] == 0 for q in shape_polygons(part['solids'])]
    v2_solid = Rays(cap_ground + [pts(q) for q in enc.static_polys + live_static])
    obs_liq = {k: Rays(hazards_obs[k]) for k in LIQUIDS};real_liq = {k: Rays(kind_polys[k]) for k in LIQUIDS}
    spots = 0;diff = {'solid': [], 'solid_v2': [], 'liquid': []}
    k8 = int(T // STEP)
    for r in range(rows):
        for c in range(cols):
            jr, ic = r * k8 + k8 // 2, c * k8 + k8 // 2
            if jr >= truth.shape[0] or ic >= truth.shape[1] or truth[jr, ic] or sens_grid[jr, ic]:continue
            if mech_cov[r, c] > 0:continue
            o = ((c + .5) * T, (r + .5) * T);spots += 1
            real = real_solid.cast(o)
            for name, rays in (('solid', obs_solid), ('solid_v2', v2_solid)):
                got = rays.cast(o);bad = [k for k in range(8) if abs(got[k] - real[k]) > RAY_TOL]
                if bad:diff[name].append({'spot': [round(o[0]), round(o[1])], 'rays': bad, 'obs': [round(got[k], 1) for k in bad], 'real': [round(real[k], 1) for k in bad]})
            for kind in LIQUIDS:
                if not hazards_obs[kind] and not kind_polys[kind]:continue
                got, want = obs_liq[kind].cast(o), real_liq[kind].cast(o)
                bad = [k for k in range(8) if abs(got[k] - want[k]) > RAY_TOL]
                if bad:diff['liquid'].append({'spot': [round(o[0]), round(o[1])], 'kind': kind, 'rays': bad})
    report['rays'] = {'spots': spots, **{f'{k}_differs': len(v) for k, v in diff.items()},
                      **{f'{k}_max_abs_px': max((abs(a - b) for d in diff[k] for a, b in zip(d['obs'], d['real'])), default=0)
                         for k in ('solid', 'solid_v2')},
                      **{f'{k}_rays_over_8px': sum(abs(a - b) > 8 for d in diff[k] for a, b in zip(d['obs'], d['real']))
                         for k in ('solid', 'solid_v2')},
                      'examples': {k: v[:5] for k, v in diff.items()}}

    # --- doors
    doors = []
    for e in (e for e in cap['entities'] if e['type'] == 'door'):
        live = [b for b in bodies if b['tag']['kind'] == 'door' and b['tag']['role'] == ('fire' if e['role'] == 'fireboy' else 'water')]
        polys = [p for b in live for p in fixture_polys(b['fixtures'], lambda f: True)]
        bb = union_bbox(polys);a = e['goal_anchor']
        doors.append({'role': e['role'], 'anchor': [a['x'], a['y']], 'sensor_bbox': bb,
                      'anchor_minus_sensor': None if not bb else [round(a['x'] - (bb[0] + bb[1]) / 2, 1), round(a['y'] - bb[3], 1)]})
    report['doors'] = doors
    report['seconds'] = round(time.time() - t0, 1)
    return report


def problems(r):
    """Problems in the observation's static part (empty: matches the game)."""
    p = []
    g = r['ground']
    if g['only_in_capture'] or g['only_in_game']:
        p.append(f"地形多邊形不符：只在擷取 {len(g['only_in_capture'])} 個、只在實機 {len(g['only_in_game'])} 個")
    if g['ground_fixtures_not_solid']:p.append(f"地形裡有 {g['ground_fixtures_not_solid']} 個角色穿得過的形狀")
    if g['ground_edge_or_chain_fixtures']:p.append(f"地形有 {g['ground_edge_or_chain_fixtures']} 個線段形狀（未比對）")
    if g['static_solids_without_owner']:p.append(f"{len(g['static_solids_without_owner'])} 個不屬於地形的靜態實心物")
    t = r['tiles']
    for key, text in (('solid_with_nothing_there', '格子標實心但實機沒東西'), ('free_but_fully_solid', '格子標空但實機整格實心'),
                      ('centre_test_differs', '格子中心判斷和實機不同')):
        if t[key]:p.append(f'{text} {len(t[key])} 格')
    v = r.get('tiles_v2')
    if v:
        for key, text in (('solid_with_nothing_there', '新觀測格子標實心但實機沒東西'), ('free_but_half_or_more', '新觀測格子標空但實機過半實心'),
                          ('solid_under_half', '新觀測格子標實心但實機不到一半')):
            if v[key]:p.append(f'{text} {len(v[key])} 格')
    sp = r.get('v2_static_parts')
    if sp and (sp['only_in_probe'] or sp['only_in_encoder']):
        p.append(f"新觀測讀到的機關靜態實心物和實機不符：漏 {len(sp['only_in_probe'])}、多 {len(sp['only_in_encoder'])}")
    if r['rays'].get('solid_v2_differs'):
        p.append(f"新觀測地形射線不同 {r['rays']['solid_v2_differs']} 點（最大 {r['rays'].get('solid_v2_max_abs_px', 0):.1f} px）")
    l = r['liquids']
    if l['captured_pools'] != l['live_pools'] or l['live_pools_without_kind']:p.append(f"水池數不符：擷取 {l['captured_pools']}、實機 {l['live_pools']}")
    if l['sensor_shapes_only_in_capture'] or l['sensor_shapes_only_in_game']:p.append('水池形狀不符')
    for k, v in l['tiles'].items():
        if v['marked_without_liquid'] or v['liquid_over_half_not_marked']:
            p.append(f"{k} 格子不符：多 {len(v['marked_without_liquid'])}、漏 {len(v['liquid_over_half_not_marked'])}")
    ry = r['rays']
    if ry['liquid_differs']:p.append(f"液體射線不同 {ry['liquid_differs']} 點")
    return p


def fmt(x):
    return '—' if x is None else f'{x:.1f}'


def mech_text(r):
    kinds = defaultdict(int)
    for x in r.get('mechanism_static', []):kinds[x['type']] += 1
    return '、'.join(f'{k} {v}' for k, v in kinds.items()) or '—'


def summary():
    rows = []
    for stem in (Path(f).stem for f in menu_order()):
        f = OUT / f'{stem}.json'
        if not f.exists():continue
        r = json.loads(f.read_text(encoding='utf-8'))
        rows.append({'level': stem, 'error': r.get('error'), 'problems': [] if r.get('error') else problems(r),
                     'mechanism_static': '' if r.get('error') else mech_text(r),
                     'v2_tiles_added': len(r['tiles_v2']['added']) if 'tiles_v2' in r else None,
                     'partial_tiles': r.get('tiles', {}).get('partial_tiles'),
                     'rays': {k: r['rays'][k] for k in ('spots', 'solid_differs', 'solid_v2_differs', 'liquid_differs', 'solid_max_abs_px', 'solid_v2_max_abs_px') if k in r['rays']} if 'rays' in r else None,
                     'mechanism_outside_terrain': [[m['type'], m.get('outside_terrain_fraction')] for m in r.get('mechanism_static', [])],
                     'doors': [d['anchor_minus_sensor'] for d in r.get('doors', [])]})
    (HERE / 'results' / 'static_summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    lines = ['問題：地形、液體、門，以及新觀測（ego_obs_v2）的格子和射線仍有的錯；「機關靜態實心物」是原觀測（features.py）看不到的機關固定實心部分。', '',
             '| 關卡 | 問題 | 機關靜態實心物 | 新觀測補成實心的格子 | 斜坡等不滿一格的格子 | 射線檢查點 | 地形射線不同（原 / 新） | 最大射線誤差 px（原 / 新） | 門錨點 − 門感應區（x 置中, y 底） |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in rows:
        ry = r['rays'] or {}
        lines.append(f"| {r['level']} | {'error: ' + r['error'] if r['error'] else ('；'.join(r['problems']) or '—')} | {r['mechanism_static']} | "
                     f"{r['v2_tiles_added']} | {r['partial_tiles']} | {ry.get('spots')} | {ry.get('solid_differs')} / {ry.get('solid_v2_differs')} | "
                     f"{fmt(ry.get('solid_max_abs_px', 0 if ry.get('solid_differs') == 0 else None))} / {fmt(ry.get('solid_v2_max_abs_px', 0 if ry.get('solid_v2_differs') == 0 else None))} | {r['doors']} |")
    (HERE / 'results' / 'static_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('levels', nargs='*', help='level stems (default: all, menu order)')
    ap.add_argument('--summary', action='store_true')
    args = ap.parse_args()
    if args.summary:return summary()
    from playwright.sync_api import sync_playwright
    files = {Path(f).stem: f for f in menu_order()}
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome', headless=True)
        page = browser.new_page(viewport={'width': 1280, 'height': 720})
        for stem in args.levels or list(files):
            try:
                r = check_level(page, files[stem])
            except Exception as error:  # one level's failure is reported, not fatal
                r = {'level': stem, 'error': f'{type(error).__name__}: {error}'}
            (OUT / f'{stem}.json').write_text(json.dumps(r, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
            print(stem, r.get('seconds'), r.get('error', '') or '; '.join(problems(r)), flush=True)
        browser.close()


if __name__ == '__main__':
    main()

"""Compare each cached map in parsed_level/levels/ with what the web game holds for the same level.

Two checks per level, from map_check/web/ (written by collect_web.py):

1. cached vs runtime: the cached capture against a fresh level_capture.js capture of the same level today
   (same capture code, so any difference means the cache is stale or was captured in another state).
2. runtime vs raw: the capture against the level's raw Tiled file on the web: map size, terrain tiles, liquid
   pools, gems, doors, spawn points and every mechanism (type, position, group and other properties).

forest_01 is also checked in parsed_level/level_map.json, the map the single-level forest_01 environment uses.
Writes map_check/results/compare.json and prints one line per level.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEB = HERE / 'web'
CACHE = ROOT / 'parsed_level' / 'levels'
RESULTS = HERE / 'results'
TOL = 0.6            # px, static values
DYNAMIC_TOL = 4.0    # px, bodies that move under gravity right after the level starts (boxes, balls, pulleys, swings)
DYNAMIC = {'box', 'boxheavy', 'ball', 'pulley', 'hanging', 'lever', 'roman', 'window'}
LIQUID_KIND = {5: 'water', 6: 'fire', 7: 'green'}
COLOR = {'fb': 'red', 'wg': 'blue'}


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def inside(x, y, poly):
    result = False
    for a, b in zip(poly, poly[1:] + poly[:1]):
        if (a['y'] > y) != (b['y'] > y) and x < (b['x'] - a['x']) * (y - a['y']) / (b['y'] - a['y']) + a['x']:
            result = not result
    return result


# ---------------------------------------------------------------- cached vs runtime

def diff(a, b, path='', tol=TOL, out=None):
    """Paths where two JSON values differ (numbers within tol count as equal)."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append((f'{path}.{k}', 'only in ' + ('cached' if k in a else 'runtime')))
            else:
                diff(a[k], b[k], f'{path}.{k}', tol, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, f'length {len(a)} vs {len(b)}'))
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f'{path}[{i}]', tol, out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if not (abs(a - b) <= tol or (math.isnan(a) and math.isnan(b))):
            out.append((path, f'{a} vs {b}'))
    elif a != b:
        out.append((path, f'{a!r} vs {b!r}'))
    return out


def cached_vs_runtime(cached, runtime):
    issues, drift = [], []
    for key in ('schema_version', 'level_path', 'map'):
        for p, d in diff(cached.get(key), runtime.get(key), key):
            issues.append(f'{p}: {d}')
    ce, re_ = cached['entities'], runtime['entities']
    if Counter(e['type'] for e in ce) != Counter(e['type'] for e in re_):
        issues.append(f"entity types {dict(Counter(e['type'] for e in ce))} vs {dict(Counter(e['type'] for e in re_))}")
    for a, b in zip(ce, re_):
        dynamic = a.get('type') in DYNAMIC
        name = f"entity {a.get('id')} {a.get('type')}"
        for p, d in diff(a, b, name, DYNAMIC_TOL if dynamic else TOL):
            # A dynamic body's pose right after the start is not a map difference; record it separately.
            if dynamic and any(k in p for k in ('collision_reference_pose', 'collision_fixture_snapshot', '.pulley', '.hanging')):
                drift.append(f'{p}: {d}')
            else:
                issues.append(f'{p}: {d}')
    for p, d in diff(cached['liquids'], runtime['liquids'], 'liquids'):
        issues.append(f'{p}: {d}')
    for p, d in diff(cached['physics'], runtime['physics'], 'physics'):
        issues.append(f'{p}: {d}')
    if 'starts' in cached:
        for p, d in diff(cached['starts'], runtime.get('starts'), 'starts', 1.0):
            issues.append(f'{p}: {d}')
    return issues, drift


# ---------------------------------------------------------------- runtime vs raw Tiled level

class Tilesets:
    def __init__(self):
        self.sets = {p.stem: load(p) for p in (WEB / 'tilesets').glob('*.json')}

    def resolve(self, raw, gid):
        """(tileset name, local index, tile type, default properties) of a gid in this level."""
        gid &= 0x1FFFFFFF
        best = None
        for ts in raw['tilesets']:
            if ts['firstgid'] <= gid and (best is None or ts['firstgid'] > best['firstgid']):
                best = ts
        name = Path(best['source']).stem
        data = self.sets[name];idx = gid - best['firstgid']
        props = dict(data.get('tileproperties', {}).get(str(idx), {}))
        kind = (data.get('tiles', {}).get(str(idx)) or {}).get('type')
        if name == 'Ground':
            kind = props.get('type')
        return name, idx, kind, props


def expected_center(o, kind):
    """Where the game puts a raw Tiled object (its options.x/y), following the game's constructors."""
    if 'gid' in o:
        # Tile object anchored bottom-left and rotated about that corner (Tiled, y down): the centre of its w x h box.
        rot = math.radians(o.get('rotation', 0) or 0)
        vx, vy = o['width'] / 2, -o['height'] / 2
        x, y = o['x'] + vx * math.cos(rot) - vy * math.sin(rot), o['y'] + vx * math.sin(rot) + vy * math.cos(rot)
        if kind == 'ball':  # ball constructor: b.x -= mpx(0.5), b.y += mpx(0.65)
            x, y = x - 16, y + 20.8
        return x, y
    if 'polygon' in o:  # e.g. roman: the device base class shifts by half its 2x2 box
        return o['x'] + 32, o['y'] - 32
    if 'polyline' not in o and o.get('width') and o.get('height'):  # rectangle objects (platform, window): their centre
        return o['x'] + o['width'] / 2, o['y'] + o['height'] / 2
    return o['x'], o['y']


def raw_vs_runtime(raw, runtime, ts):
    issues, notes = [], []
    W, H = raw['width'], raw['height']
    m = runtime['map']
    if (m['columns'], m['rows'], m['tile_width'], m['tile_height']) != (W, H, raw['tilewidth'], raw['tileheight']):
        issues.append(f"map size {m['columns']}x{m['rows']} vs raw {W}x{H}")
    layers = {L['name']: L for L in raw['layers']}
    # ---- terrain: share of each tile covered by the captured ground polygons, by raw tile type
    polys = [p['vertices'] for p in runtime['physics']['ground_polygons_map_pixels']]
    boxes = [(min(v['x'] for v in p), max(v['x'] for v in p), min(v['y'] for v in p), max(v['y'] for v in p)) for p in polys]
    def covered(x, y):
        return any(b[0] <= x <= b[1] and b[2] <= y <= b[3] and inside(x, y, p) for p, b in zip(polys, boxes))
    samples = [(i + .5) / 4 for i in range(4)]
    coverage = defaultdict(list);bad_tiles = []
    data = layers['Ground']['data']
    for r in range(H):
        for c in range(W):
            gid = data[r * W + c]
            kind = ts.resolve(raw, gid)[2] if gid else None
            share = sum(covered((c + sx) * 32, (r + sy) * 32) for sx in samples for sy in samples) / 16
            coverage[kind].append(share)
            if (kind == 0 and share < 1) or (kind is None and share > 0):
                bad_tiles.append((r, c, kind, share))
    terrain = {str(k): {'tiles': len(v), 'mean_cover': round(sum(v) / len(v), 3), 'min': min(v), 'max': max(v)} for k, v in coverage.items()}
    if bad_tiles:
        issues.append(f'{len(bad_tiles)} tiles disagree with the raw terrain (solid tile not filled or empty tile filled), e.g. {bad_tiles[:5]}')
    # ---- liquids: connected raw liquid tiles per kind vs captured pools
    cells = {(r, c): LIQUID_KIND[k] for r in range(H) for c in range(W)
             if (g := data[r * W + c]) and (k := ts.resolve(raw, g)[2]) in LIQUID_KIND}
    pools = [];seen = set()
    for start, kind in cells.items():
        if start in seen:continue
        stack = [start];seen.add(start);group = []
        while stack:
            r, c = stack.pop();group.append((r, c))
            for n in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if n in cells and n not in seen and cells[n] == kind:
                    seen.add(n);stack.append(n)
        pools.append((kind, min(c for _, c in group) * 32, (max(c for _, c in group) + 1) * 32, min(r for r, _ in group) * 32))
    captured = [(l['kind'], l['tile_extent']['x'], l['tile_extent']['x'] + l['tile_extent']['width'], l['tile_extent']['y']) for l in runtime['liquids']]
    unmatched = list(captured)
    for kind, x0, x1, y0 in pools:
        hit = next((q for q in unmatched if q[0] == kind and q[1] < x1 and q[2] > x0 and abs(q[3] - y0) <= 32), None)
        if hit:unmatched.remove(hit)
        else:issues.append(f'raw {kind} pool x {x0}-{x1} y {y0} has no captured liquid')
    for q in unmatched:
        issues.append(f'captured {q[0]} liquid x {q[1]}-{q[2]} has no raw pool')
    # ---- Chars layer: gems, doors, spawns
    gems_raw, doors_raw, spawns_raw = [], {}, {}
    for o in layers['Chars']['objects']:
        if 'gid' not in o:  # e.g. forest_05 #38: an empty object above the map that the game does not create
            notes.append(f"raw Chars object #{o['id']} has no tile (type {o.get('type')!r}, at {o['x']}, {o['y']}); the game ignores it")
            continue
        _, _, kind, props = ts.resolve(raw, o['gid'])
        x, y = o['x'] + 32, o['y'] - 32
        if kind == 'diamond':gems_raw.append((round(x, 1), round(y, 1), props.get('char')))
        elif kind == 'door':doors_raw[{'fb': 'fireboy', 'wg': 'watergirl'}[props['char']]] = (x, y)
        elif kind == 'char':spawns_raw[{'fb': 'fireboy', 'wg': 'watergirl'}[props['char']]] = (x, y)
    gems_cap = [(round(e['authored_center']['x'], 1), round(e['authored_center']['y'], 1), e['properties'].get('char'))
                for e in runtime['entities'] if e['type'] == 'diamond']
    if Counter(gems_raw) != Counter(gems_cap):
        issues.append(f'gems differ: raw only {sorted((Counter(gems_raw) - Counter(gems_cap)).elements())}, '
                      f'captured only {sorted((Counter(gems_cap) - Counter(gems_raw)).elements())}')
    for e in runtime['entities']:
        if e['type'] == 'door':
            want = doors_raw.get(e['role'])
            got = (e['authored_center']['x'], e['authored_center']['y'])
            if want is None or abs(want[0] - got[0]) > TOL or abs(want[1] - got[1]) > TOL:
                issues.append(f"{e['role']} door at {got}, raw {want}")
    for role, (x, y) in spawns_raw.items():
        got = (runtime.get('starts') or {}).get(role)
        if got is None:
            issues.append(f'{role} start missing in capture')
        elif abs(got['x'] - x) > TOL or not (0 <= y - got['y'] <= 8):
            issues.append(f"{role} start at ({got['x']}, {got['y']}), raw spawn ({x}, {y})")
    # ---- Objects layer: every mechanism, matched by type and position
    raw_objects = []
    for o in layers.get('Objects', {}).get('objects', []):
        if 'gid' in o:
            _, _, kind, defaults = ts.resolve(raw, o['gid'])
        else:
            kind, defaults = o.get('type'), {}
        props = {**defaults, **(o.get('properties') or {})}
        raw_objects.append({'id': o['id'], 'type': kind, 'center': expected_center(o, kind), 'props': props})
    cap_objects = [e for e in runtime['entities'] if e.get('layer') == 'Objects']
    if Counter(o['type'] for o in raw_objects) != Counter(e['type'] for e in cap_objects):
        issues.append(f"mechanism types: raw {dict(Counter(o['type'] for o in raw_objects))}, captured {dict(Counter(e['type'] for e in cap_objects))}")
    left = list(cap_objects);matched = 0
    for o in raw_objects:
        options = [e for e in left if e['type'] == o['type']]
        if not options:
            issues.append(f"raw {o['type']} #{o['id']} at {o['center']} not captured");continue
        e = min(options, key=lambda e: math.dist(o['center'], (e['authored_center']['x'], e['authored_center']['y'])))
        dist = math.dist(o['center'], (e['authored_center']['x'], e['authored_center']['y']))
        left.remove(e);matched += 1
        if dist > TOL:
            issues.append(f"{o['type']} #{o['id']}: captured at ({e['authored_center']['x']}, {e['authored_center']['y']}), raw expects {tuple(round(v, 2) for v in o['center'])}")
        wrong = {k: (v, e['properties'].get(k)) for k, v in o['props'].items() if e['properties'].get(k) != v}
        if wrong:
            issues.append(f"{o['type']} #{o['id']} properties raw->captured {wrong}")
    for e in left:
        issues.append(f"captured {e['type']} {e['id']} has no raw object")
    summary = {'gems': len(gems_raw), 'mechanisms_matched': matched, 'mechanisms_raw': len(raw_objects),
               'liquid_pools_raw': len(pools), 'liquid_pools_captured': len(captured),
               'groups': sorted({o['props'].get('group') for o in raw_objects if o['props'].get('group') is not None})}
    return issues, notes, terrain, summary


def forest01_legacy(raw, ts):
    """parsed_level/level_map.json (single-level forest_01 map, older schema) against the raw level."""
    legacy = load(ROOT / 'parsed_level' / 'level_map.json');issues = []
    layers = {L['name']: L for L in raw['layers']}
    if legacy['terrain']['grid_gids'] != [layers['Ground']['data'][r * raw['width']:(r + 1) * raw['width']] for r in range(raw['height'])]:
        issues.append('terrain gids differ from the raw Ground layer')
    want = Counter()
    for L in ('Chars', 'Objects'):
        for o in layers[L]['objects']:
            kind = ts.resolve(raw, o['gid'])[2] if 'gid' in o else o.get('type')
            want[(kind, o['id'])] += 1
    got = Counter((o['type'], o['id']) for o in legacy['entities'])
    if want != got:
        issues.append(f'entities by (type, Tiled id): raw only {sorted((want - got).elements())}, legacy only {sorted((got - want).elements())}')
    return issues


def main():
    RESULTS.mkdir(exist_ok=True)
    ts = Tilesets()
    temples = load(WEB / 'temples.json')
    files = [lv['filename'] for t in temples for lv in t['levels']]
    sets = load(ROOT / 'level_sets.json')
    listed = set(sets['train']) | set(sets['heldout'])
    report = {'menu_levels': files, 'menu_vs_level_sets': {'menu_only': sorted(set(files) - listed), 'level_sets_only': sorted(listed - set(files))},
              'levels': {}}
    terrain_all = defaultdict(lambda: [0, 0.0])
    for f in files:
        stem = Path(f).stem
        raw = load(WEB / 'raw' / f'{stem}.json');runtime = load(WEB / 'runtime' / f'{stem}.json')
        entry = {'file': f}
        cache_path = CACHE / f'{stem}.json'
        if cache_path.exists():
            cached = load(cache_path)
            entry['cached_capture_time'] = cached.get('source_capture')
            entry['cached_vs_runtime'], entry['dynamic_drift'] = cached_vs_runtime(cached, runtime)
        else:
            entry['cached_vs_runtime'] = ['no cached map'];entry['dynamic_drift'] = []
        entry['raw_vs_runtime'], entry['raw_notes'], terrain, entry['summary'] = raw_vs_runtime(raw, runtime, ts)
        entry['terrain_cover_by_tile_type'] = terrain
        for k, v in terrain.items():
            terrain_all[k][0] += v['tiles'];terrain_all[k][1] += v['mean_cover'] * v['tiles']
        if stem == 'forest_01':
            entry['legacy_level_map_vs_raw'] = forest01_legacy(raw, ts)
        report['levels'][stem] = entry
        ok1 = not entry['cached_vs_runtime'];ok2 = not entry['raw_vs_runtime']
        print(f"{stem:15s} cache=runtime:{'OK' if ok1 else 'DIFF(' + str(len(entry['cached_vs_runtime'])) + ')':10s} "
              f"runtime=raw:{'OK' if ok2 else 'DIFF(' + str(len(entry['raw_vs_runtime'])) + ')':10s} drift:{len(entry['dynamic_drift'])} "
              f"{entry['summary']}")
    report['terrain_cover_all_levels'] = {k: {'tiles': n, 'mean_cover': round(s / n, 3)} for k, (n, s) in sorted(terrain_all.items(), key=str)}
    (RESULTS / 'compare.json').write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('menu vs level_sets.json:', report['menu_vs_level_sets'])
    print('terrain cover by raw tile type:', report['terrain_cover_all_levels'])


if __name__ == '__main__':
    main()

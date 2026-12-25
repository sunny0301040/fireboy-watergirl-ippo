"""Level variants: new layouts made from the original Tiled maps, to train and measure generalization on more than 36 maps.

The game is not changed. A variant is a Tiled map that the browser receives instead of its base level's file
(workflow_utils.open_level_page swaps the file in the page), so the game builds its physics, liquids and devices from it as usual.

Three kinds:
- edit: a training level with some of these changes: a role's spawn or door moved to another standing spot, pools
  (fire, water or green) cut into flat floor, short ledges added in open space, gems moved.
- room: a new map built from scratch: a walled room with random floors, ledges, slopes and pools, spawns and doors on
  them, no devices. These are the small single-skill levels: walking, jumping to ledges and over pools of each colour.
- device room (droom): 1 to 4 storeys with levers, pushers, boxes, gates, bridges and lifts (device_rooms.py). Each comes with a
  plan that clears it, and is kept only when playing that plan in the game clears the level; the actions are stored with it.

Every edit and room is loaded in the browser and captured (level_capture.js); it is kept only when the captured map
gives both roles a finite walking distance from their spawn to their own door (level_navigation.LevelGrid, which
knows jumps, slopes and which liquids kill which role). LevelGrid ignores devices, so an edit can still put a spawn or
door behind a gate that cannot be opened from that side; the original levels' devices are left where they are and
spawns, doors, pools and ledges are kept at least DEVICE_CLEARANCE tiles away from them, which makes this rare, but
the check does not prove that a variant can be cleared.

Usage:
  python level_variants.py make NAME [--from train|LEVEL_FILE ...] [--edits N] [--rooms N] [--device-rooms N] [--chained P | --mix devices2|devices3] [--exclude SET ...] [--seed S] [--workers W]
Writes level_variants/NAME/*.json (base level, changes, seed, Tiled map) and level_variants/NAME/index.json (kept
variants with their walking distances, and the rejected ones with the reason). Use the set as
--levels variants/NAME (not level_variants/NAME) in train_levels.py and evaluate_levels.py, or one variant as variants/NAME/FILE.json.
The original maps are downloaded once into level_variants/original/.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import multiprocessing as mp
import random
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / 'level_variants'
GAME_DATA = 'https://apps.ak-ioi.com/fireboy-and-watergirl/A/dist/data/'
GID_MASK = 0x1FFFFFFF
SOLID = 1
SLOPES = {2, 3, 4, 5}
LIQUID_GID = {'water': 6, 'fire': 7, 'green': 8}
# Tiles of the Chars tileset, counted from its firstgid (which differs between maps).
SPAWN_GID = {'fireboy': 0, 'watergirl': 1}
DOOR_GID = {'fireboy': 2, 'watergirl': 3}
GEM_GIDS = {4, 5, 6}
DEVICE_CLEARANCE = 3
ROOM_BASE = 'forest/levels/forest_02.json'  # any level of the menu; a room replaces its whole map


def original(filename):
    """The game's own Tiled map for a level file (cached in level_variants/original/)."""
    path = ROOT / 'original' / filename
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(GAME_DATA + filename, timeout=30) as response:path.write_bytes(response.read())
    return json.loads(path.read_text(encoding='utf-8'))


class Map:
    """A Tiled map's ground grid and character objects, with the queries the edits need."""

    def __init__(self, tiled):
        self.tiled = tiled;self.w, self.h = tiled['width'], tiled['height']
        self.ground = next(l for l in tiled['layers'] if l['name'] == 'Ground')
        self.chars = next(l for l in tiled['layers'] if l['name'] == 'Chars')
        objects = next((l for l in tiled['layers'] if l['name'] == 'Objects'), {'objects': []})['objects']
        self.devices = [(o['x'] / 32, o['y'] / 32) for o in objects]
        self.chars_first = next(s['firstgid'] for s in tiled['tilesets'] if s.get('source', '').endswith('Chars.json'))
        self.reserved = []  # (column, row) of spawns and doors placed or kept

    def get(self, r, c):
        if not (0 <= r < self.h and 0 <= c < self.w):return SOLID
        return self.ground['data'][r * self.w + c] & GID_MASK

    def set(self, r, c, gid):self.ground['data'][r * self.w + c] = gid

    def objects(self, local_ids):
        return [o for o in self.chars['objects'] if 'gid' in o and (o['gid'] & GID_MASK) - self.chars_first in local_ids]

    def near_device(self, r, c, margin=DEVICE_CLEARANCE):
        return any(abs(c - x) <= margin + 2 and abs(r - y) <= margin + 2 for x, y in self.devices)

    def near_reserved(self, r, c, margin):
        return any(abs(c - x) <= margin and abs(r - y) <= margin for x, y in self.reserved)

    def standing_spots(self, width=2, margin=2):
        """(row, column) where a 2-wide object fits on flat solid floor with two open rows above."""
        spots = []
        for r in range(2, self.h - 1):
            for c in range(1, self.w - width):
                cols = range(c, c + width)
                if all(self.get(r, k) == 0 and self.get(r - 1, k) == 0 and self.get(r + 1, k) == SOLID for k in cols) \
                        and not self.near_device(r, c) and not self.near_reserved(r, c, margin):spots.append((r, c))
        return spots

    def place(self, obj, r, c):
        """Put a 64 px Chars object (spawn, door or gem) with its bottom-left corner on tile (r + 1, c)."""
        obj['x'] = c * 32;obj['y'] = (r + 1) * 32;self.reserved.append((c, r))


def move_role_object(m, rng, gids, role):
    obj = m.objects({gids[role]})[0];spots = m.standing_spots()
    if not spots:return None
    r, c = rng.choice(spots);m.place(obj, r, c);return {'role': role, 'tile': [r, c]}


def add_pool(m, rng, kind=None):
    kind = kind or rng.choice(sorted(LIQUID_GID));length = rng.randint(2, 5);options = []
    for r in range(2, m.h - 1):
        for c in range(2, m.w - length - 1):
            span = range(c - 1, c + length + 1)
            if all(m.get(r, k) == SOLID and m.get(r - 1, k) == 0 and m.get(r + 1, k) != 0 for k in span) \
                    and not m.near_device(r, c) and not m.near_reserved(r, c + length // 2, length // 2 + 3):options.append((r, c))
    if not options:return None
    r, c = rng.choice(options)
    for k in range(c, c + length):m.set(r, k, LIQUID_GID[kind])
    return {'kind': kind, 'row': r, 'columns': [c, c + length - 1]}


def add_ledge(m, rng):
    length = rng.randint(2, 5);options = []
    for r in range(4, m.h - 4):
        for c in range(2, m.w - length - 2):
            if all(m.get(rr, k) == 0 for rr in range(r - 3, r + 3) for k in range(c - 1, c + length + 1)) \
                    and not m.near_device(r, c) and not m.near_reserved(r, c + length // 2, length // 2 + 3):options.append((r, c))
    if not options:return None
    r, c = rng.choice(options)
    for k in range(c, c + length):m.set(r, k, SOLID)
    return {'row': r, 'columns': [c, c + length - 1]}


GEM_SPAWN_CLEARANCE = 96  # px between a gem and a spawn; original levels keep at least this, and a gem on a spawn is gone at reset


def _gem_spots(m, taken):
    """Free 2x2 tiles for a gem away from devices, spawns and the gems already at taken (bottom-left pixels)."""
    spawns = [(o['x'], o['y']) for o in m.objects(set(SPAWN_GID.values()))]
    return [(r, c) for r in range(1, m.h - 1) for c in range(1, m.w - 2)
            if all(m.get(rr, k) == 0 for rr in (r - 1, r) for k in (c, c + 1)) and not m.near_device(r, c, 0)
            and all(max(abs(c * 32 - x), abs((r + 1) * 32 - y)) >= GEM_SPAWN_CLEARANCE for x, y in spawns)
            and all(max(abs(c * 32 - x), abs((r + 1) * 32 - y)) >= 64 for x, y in taken)]


def move_gems(m, rng):
    gems = m.objects(GEM_GIDS);moved = 0;taken = []
    for gem in gems:
        free = _gem_spots(m, taken)
        if free:r, c = rng.choice(free);gem['x'] = c * 32;gem['y'] = (r + 1) * 32;moved += 1
        taken.append((gem['x'], gem['y']))
    return {'gems': moved} if moved else None


def fix_gems(m, rng):
    """Move gems that share a spot with another gem or sit near a spawn (moved spawns can land on gems); returns how many."""
    spawns = [(o['x'], o['y']) for o in m.objects(set(SPAWN_GID.values()))];taken = [];fixed = 0
    for gem in m.objects(GEM_GIDS):
        bad = any(max(abs(gem['x'] - x), abs(gem['y'] - y)) < GEM_SPAWN_CLEARANCE for x, y in spawns) or \
              any(max(abs(gem['x'] - x), abs(gem['y'] - y)) < 64 for x, y in taken)
        if bad:
            free = _gem_spots(m, taken)
            if free:r, c = rng.choice(free);gem['x'] = c * 32;gem['y'] = (r + 1) * 32;fixed += 1
        taken.append((gem['x'], gem['y']))
    return fixed


def edit_variant(base, rng):
    """A training level with 2 to 5 random changes; returns (tiled map, list of changes)."""
    tiled = copy.deepcopy(original(base));m = Map(tiled);changes = []
    for gids in (SPAWN_GID, DOOR_GID):
        for o in m.objects(set(gids.values())):m.reserved.append((o['x'] / 32, o['y'] / 32 - 1))
    plan = []
    for role in SPAWN_GID:
        if rng.random() < .5:plan.append(('spawn', role))
        if rng.random() < .4:plan.append(('door', role))
    plan += [('pool', None)] * rng.choice((0, 1, 1, 2)) + [('ledge', None)] * rng.randint(0, 3)
    if rng.random() < .5:plan.append(('gems', None))
    while len(plan) < 2:plan.append(rng.choice((('pool', None), ('ledge', None), ('spawn', rng.choice(list(SPAWN_GID))))))
    rng.shuffle(plan)
    for kind, role in plan:
        if kind in ('spawn', 'door'):
            m.reserved = [p for p in m.reserved if p != _object_tile(m, (SPAWN_GID if kind == 'spawn' else DOOR_GID)[role])]
            done = move_role_object(m, rng, SPAWN_GID if kind == 'spawn' else DOOR_GID, role)
        else:done = {'pool': add_pool, 'ledge': add_ledge, 'gems': move_gems}[kind](m, rng)
        if done:changes.append({'change': kind, **done})
    fix_gems(m, rng)
    return tiled, changes


def _object_tile(m, gid):
    o = m.objects({gid})[0];return (o['x'] / 32, o['y'] / 32 - 1)


def room_variant(rng):
    """A walled room with 3 to 6 floors joined by reachable steps, optional pools on the floors, spawns and doors on them."""
    tiled = copy.deepcopy(original(ROOM_BASE));m = Map(tiled)
    w, h = m.w, m.h;data = [0] * (w * h);m.ground['data'] = data;m.devices = []
    for layer in tiled['layers']:
        if layer['name'] == 'Objects':layer['objects'] = []
    for r in range(h):
        for c in range(w):
            if r in (0, h - 1) or c in (0, w - 1):m.set(r, c, SOLID)
    changes = [{'change': 'room'}]
    # Floors: horizontal runs at rows spaced 3 to 5 apart, so a jump (about 3 tiles) or a slope connects them.
    row = h - 1
    while row > 6:
        row -= rng.randint(3, 5)
        for _ in range(rng.randint(1, 3)):
            length = rng.randint(4, 14);c = rng.randint(1, w - length - 1)
            for k in range(c, c + length):m.set(row, k, SOLID)
            if rng.random() < .3:  # a slope at one end
                end = c - 1 if rng.random() < .5 else c + length
                if 1 <= end < w - 1 and m.get(row - 1, end) == 0:m.set(row, end, rng.choice((2, 3, 4, 5)))
    for _ in range(rng.randint(0, 3)):
        done = add_pool(m, rng)
        if done:changes.append({'change': 'pool', **done})
    spots = m.standing_spots(margin=0)
    if len(spots) < 4:return tiled, None
    for role in SPAWN_GID:
        for gids in (SPAWN_GID, DOOR_GID):
            spots = m.standing_spots(margin=1)
            if not spots:return tiled, None
            r, c = rng.choice(spots);m.place(m.objects({gids[role]})[0], r, c)
    done = move_gems(m, rng);fix_gems(m, rng)
    return tiled, changes


def device_room_variant(rng, chained=0., mix=None):
    from device_rooms import MIXES, build
    tiled = copy.deepcopy(original(ROOM_BASE));m = Map(tiled)
    changes, plan = build(tiled, m, rng, SPAWN_GID, DOOR_GID, GEM_GIDS, chained, MIXES[mix] if mix else None)
    move_gems(m, rng);fix_gems(m, rng)
    return tiled, changes, plan


def layout_key(tiled, mirrored=False):
    """Ground and devices of a map (not spawns, doors or gems), optionally mirrored, to find rooms with the same layout."""
    m = Map(tiled);first = next((s['firstgid'] for s in tiled['tilesets'] if s.get('source', '').endswith('/Objects.json')), 0)
    rows = [m.ground['data'][r * m.w:(r + 1) * m.w] for r in range(m.h)];objects = []
    for o in next((l for l in tiled['layers'] if l['name'] == 'Objects'), {'objects': []})['objects']:
        local = o['gid'] - first if 'gid' in o else None;x = o['x']
        if mirrored:x = m.w * 32 - x - o['width'];local = {1: 2, 2: 1}.get(local, local)  # the two lever directions
        objects.append((str(local), x, o['y'], o['width'], o['height'], json.dumps(o.get('properties'), sort_keys=True)))
    return json.dumps([[row[::-1] for row in rows] if mirrored else rows, sorted(objects)])


def set_layouts(names):
    """Layouts of the device rooms in other sets, and their mirror images."""
    docs = [json.loads(p.read_text(encoding='utf-8')) for n in names for p in sorted((ROOT / n).glob('droom_*.json'))]
    return {layout_key(d['tiled'], mirrored) for d in docs for mirrored in (False, True)}


def make_candidates(name, bases, edits, rooms, device_rooms, seed, exclude=(), chained=0., mix=None):
    out = ROOT / name;out.mkdir(parents=True, exist_ok=True);made = []
    for i, base in enumerate(bases):
        for k in range(edits):
            rng = random.Random(f'{seed}/{base}/{k}');tiled, changes = edit_variant(base, rng)
            made.append((f'{Path(base).stem}_e{k:03d}.json', {'kind': 'edit', 'base': base, 'seed': f'{seed}/{base}/{k}', 'changes': changes, 'tiled': tiled}))
    for k in range(rooms):
        rng = random.Random(f'{seed}/room/{k}');tiled, changes = room_variant(rng)
        if changes is None:continue
        made.append((f'room_{k:04d}.json', {'kind': 'room', 'base': ROOM_BASE, 'seed': f'{seed}/room/{k}', 'changes': changes, 'tiled': tiled}))
    seen = set_layouts(exclude)
    for k in range(device_rooms):
        rng = random.Random(f'{seed}/droom/{k}');tiled, changes, plan = device_room_variant(rng, chained, mix);key = layout_key(tiled)
        if key in seen:continue  # few single-storey layouts exist, so repeats are common
        seen.add(key)
        made.append((f'droom_{k:04d}.json', {'kind': 'device_room', 'base': ROOM_BASE, 'seed': f'{seed}/droom/{k}', 'changes': changes, 'plan': plan, 'tiled': tiled}))
    for filename, doc in made:(out / filename).write_text(json.dumps(doc, separators=(',', ':')), encoding='utf-8')
    return [f'variants/{name}/{filename}' for filename, _ in made]


def _check(level_files, queue):
    """Load each candidate in one browser, capture it and measure both roles' walking distance to their doors."""
    from playwright.sync_api import sync_playwright
    from features import ROLES
    from level_navigation import LevelGrid
    from workflow_utils import open_level_page
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome', headless=True);page = browser.new_page(viewport={'width': 1280, 'height': 720})
        for level_file in level_files:
            try:
                level = json.loads(Path(open_level_page(page, level_file)).read_text(encoding='utf-8'));grid = LevelGrid(level)
                distance = {role: grid.door_distance(role, level['starts'][role]['x'], level['starts'][role]['y']) for role in ROLES}
                ok = all(math.isfinite(d) and d > 2 for d in distance.values())
                queue.put((level_file, ok, {r: (d if math.isfinite(d) else None) for r, d in distance.items()}, None if ok else 'no walking route to a door'))
            except Exception as error:
                queue.put((level_file, False, None, f'{type(error).__name__}: {str(error)[:200]}'))
                try:page.close()
                except Exception:pass
                page = browser.new_page(viewport={'width': 1280, 'height': 720})
        browser.close()


def _check_device_rooms(level_files, queue):
    """Play each room's plan in one browser; keep the rooms it clears and store its actions in the variant file."""
    from device_rooms import play_plan
    from features import REWARD_V8, ROLES
    from workflow_utils import game_environment, switch_level, variant_document
    left = list(level_files)
    while left:
        try:
            with game_environment(max_steps=1200, action_repeat=8, on_error=lambda *_: None, headless=True,
                                  reward_condition=REWARD_V8, level_file=left[0], observation='ego3') as env:
                while left:
                    level_file = left[0];switch_level(env, level_file);doc = variant_document(level_file)
                    grid = env.rewards.door_distance.grid
                    distance = {role: grid.door_distance(role, env.level['starts'][role]['x'], env.level['starts'][role]['y']) for role in ROLES}
                    ok, actions, reason = play_plan(env, doc['plan'], doc['tiled'])
                    if ok and not all(math.isfinite(d) for d in distance.values()):ok, reason = False, 'no finite door distance'
                    if ok:
                        doc['solution'] = dict(zip(('fireboy', 'watergirl'), actions))
                        (ROOT / level_file[len('variants/'):]).write_text(json.dumps(doc, separators=(',', ':')), encoding='utf-8')
                    queue.put((level_file, ok, {r: (d if math.isfinite(d) else None) for r, d in distance.items()}, reason));left.pop(0)
        except Exception as error:queue.put((left.pop(0), False, None, f'{type(error).__name__}: {str(error)[:200]}'))


def check(level_files, workers):
    queue = mp.Queue();procs = []
    for target, files in ((_check, [f for f in level_files if '/droom_' not in f]), (_check_device_rooms, [f for f in level_files if '/droom_' in f])):
        procs += [mp.Process(target=target, args=(files[i::workers], queue)) for i in range(workers) if files[i::workers]]
    for p in procs:p.start()
    results = {}
    for i in range(len(level_files)):
        level_file, ok, distance, reason = queue.get();results[level_file] = (ok, distance, reason)
        if (i + 1) % 25 == 0:print(f'checked {i + 1}/{len(level_files)}, kept {sum(v[0] for v in results.values())}', flush=True)
    for p in procs:p.join()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    make = sub.add_parser('make');make.add_argument('name')
    make.add_argument('--from', dest='bases', nargs='+', default=['train'], help='Base levels: train (level_sets.json) or level files.')
    make.add_argument('--edits', type=int, default=10, help='Edited variants per base level.')
    make.add_argument('--rooms', type=int, default=0, help='Rooms built from scratch.')
    make.add_argument('--device-rooms', type=int, default=0, help='Rooms with devices, checked by playing their plan.')
    make.add_argument('--chained', type=float, default=0., help='Device rooms: chance that a storey gets a puzzle chaining two devices '
                      '(lever_pusher, hold_bridge in device_rooms.py). Default 0, which keeps the rooms of earlier seeds.')
    from device_rooms import MIXES
    make.add_argument('--mix', choices=tuple(MIXES), help='Device rooms: draw puzzles and links from device_rooms.MIXES[NAME], '
                      'devices2 adds fan lifts and one-role levers (solo_bridge) to the earlier kinds and chained puzzles; devices3 also the pulley (pulley_box).')
    make.add_argument('--exclude', nargs='+', default=[], help='Sets whose device rooms (and their mirror images) must not appear, such as a probe set.')
    make.add_argument('--seed', default='0');make.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    sets = json.loads((HERE / 'level_sets.json').read_text(encoding='utf-8'))
    bases = [f for b in args.bases for f in (sets[b] if b in sets and isinstance(sets[b], list) else [b])]
    if args.mix and args.chained:parser.error('--mix sets the puzzles itself; leave out --chained.')
    if any(b not in sets['train'] for b in bases) and args.edits:parser.error('Edit only training levels, so validation and test layouts stay unseen.')
    files = make_candidates(args.name, bases if args.edits else [], args.edits, args.rooms, args.device_rooms, args.seed, args.exclude, args.chained, args.mix)
    print(f'{len(files)} candidates; loading each in the browser', flush=True)
    results = check(files, args.workers)
    kept = {f: v[1] for f, v in results.items() if v[0]};rejected = {f: v[2] for f, v in results.items() if not v[0]}
    index = {'description': 'Variants that passed the check (level_variants.py): a walking route to both doors, or for device rooms a played clear.', 'seed': args.seed,
             'kept': {f: kept[f] for f in files if f in kept}, 'rejected': {f: rejected[f] for f in files if f in rejected}}
    (ROOT / args.name / 'index.json').write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding='utf-8')
    from collections import Counter
    print(f'kept {len(kept)} of {len(files)}; rejected:', dict(Counter(v.split(':')[0] for v in rejected.values())))


if __name__ == '__main__':main()

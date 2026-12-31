"""Rooms with devices, each generated together with a plan that clears it (used by level_variants.py --device-rooms).

A room has 1 to 4 storeys, 7 tiles apart. The roles start on the lowest one and walk each storey from its arrival side to
its exit side, where stairs or a lift lead to the next storey; the doors are at the end of the last one. The middle
of a storey holds one device puzzle:
- lever_gate: a lever opens a gate for good.
- pusher_gate: a pusher on each side of a gate; it is open only while one is held, so the roles let each other through.
- box_gate: a box has to be pushed onto a pusher to keep the gate open.
- bridge: a lever lowers a platform over a green pool that is too wide to jump.
- plain: up to two pools.
- solo_bridge (new): only one role can reach the lever, past a pool of its own liquid too wide to jump; the lever
  lowers a bridge over the pool for the other role.
With chained > 0 (level_variants.py make --chained P), each storey is, with probability P, one of two puzzles that
chain two devices or need both roles in turn:
- lever_pusher: a lever opens the first gate for good; behind it a second gate is open only while a pusher on
  either side of it is held, so one role holds it for the other and then the other way round.
- hold_bridge: a green pool too wide to jump, with a bridge that is down only while a pusher on either side is
  held: one role holds the near pusher while the other crosses and holds the far one for the first.
A lift between two storeys has a pusher below and one above and rises only while one is held: one role holds it for the
other, then the other way round.

A fan_lift (new) is a lift made of an upward fan at the foot of a 3-tile shaft: off at the start, it blows only while
the pusher below or the one above is held, and the rider floats up in its air stream.
mix (level_variants.py make --mix NAME, MIXES) draws storeys and links from its own lists instead, new kinds included.

The plan is a list of steps {role: [x, floor row, mode]}; a step ends when its roles stand there. Mode 'push' never jumps (it
pushes a box), 'jump' starts with a jump, 'walk' jumps by itself over pools and up steps. play_plan turns it into the
game's actions, so a room is kept only when the game itself reports the level as cleared.
"""
from __future__ import annotations
import copy
import math

T = 32
PITCH = 7           # rows between floors: 6 open rows and the floor
WALK_ZONE = 13      # first column of a storey's puzzle, counted from its arrival side
GREEN = 8;LIQUIDS = (6, 7, 8)
PUZZLES = ('lever_gate', 'pusher_gate', 'box_gate', 'bridge')
CHAINED = ('lever_pusher', 'hold_bridge')
NEW_PUZZLES = ('solo_bridge', 'pulley_box')
BAR = 5             # px from a pulley bar's centre to its top
PULLEY_BAR = 2.5    # tiles of a pulley_box bar (the game makes it about 0.2 tile wider): A fits its 3-tile slot
POOL = 8            # tiles of the pulley_box pool, more than a running jump
SAFE = {'watergirl': 6, 'fireboy': 7}   # the liquid each role can walk through (water, fire)
OTHER = {'fireboy': 'watergirl', 'watergirl': 'fireboy'}
FOOT = 35           # px from the floor to the centre of a standing body
FAN_LENGTH = 9      # tiles of air stream above a fan_lift's fan
OBJECT_TILES = 16   # tiles in the Objects tileset (forest_21: Objects at 23, LargeObjects at 39)


class Builder:
    """dy of a platform counts tiles upwards. Writes tiles, devices and plan steps in a storey's own coordinates (columns counted from its arrival side)."""

    def __init__(self, m, first):
        self.m = m;self.first = first;self.objects = [];self.plan = [];self.groups = 0;self.flip = False;self.floor = 0
        self.next_id = 1000

    def col(self, c, width=1):return self.m.w - c - width if self.flip else c

    def tiles(self, row, c, width, gid=1):
        for k in range(width):self.m.set(row, self.col(c + k), gid)

    def x(self, c):
        """Pixel x of column position c (may be fractional; 2.0 is the left edge of column 2 in storey coordinates)."""
        return (self.m.w - c) * T if self.flip else c * T

    def add(self, **o):
        o = {'id': self.next_id, 'name': '', 'rotation': 0, 'visible': True, 'type': '', **o};self.next_id += 1
        o['propertytypes'] = {k: 'float' if isinstance(v, float) else 'int' for k, v in o.get('properties', {}).items()}
        self.objects.append(o);self.m.devices.append((o['x'] / T + o['width'] / 64, o['y'] / T - (0 if o['type'] else 1)))

    def group(self):self.groups += 1;return self.groups

    def tile_object(self, local, c, bottom_row, **properties):
        self.add(gid=self.first + local, x=self.col(c, 2) * T, y=bottom_row * T, width=64, height=64, properties=properties)

    def pusher(self, c, group):self.tile_object(0, c, self.floor + 1, group=group)

    def lever(self, c, group):  # switched on by walking through it away from the arrival side
        self.tile_object(2 if self.flip else 1, c, self.floor + 1, group=group)

    def box(self, c):self.tile_object(4, c, self.floor)

    def fan(self, c, floor, group, length, rotation=-90, on=False):
        """An upward fan (LargeObjects tile 2) whose 3x2-tile body stands on floor from column c on, blowing length tiles
        up; on=True starts it on (initialState 1), else it blows only while its group's lever or pusher is on."""
        props = {'group': group, 'length': length, **({'initialState': 1} if on else {})}
        # Turned -90 degrees about its bottom-left corner, the body lies 3 tiles wide and 2 high, left of x. (Side fans,
        # rotation 0 or 180, stand 3 tiles high in the way; no puzzle uses them yet.)
        left = self.col(c, 3) * T
        self.add(gid=self.large + 2, x=left + 96, y=floor * T, width=64, height=96, rotation=rotation, properties=props)

    def pulley(self, ca, cb, ya, yb, top, bar=2.5):
        """A pulley: bars bar tiles wide centred on columns ca and cb, at pixel heights ya and yb (bar centres), hung from a
        rope over row top. Weight on one bar lowers it and raises the other by as much. The roles weigh the same, so
        one cannot lift the other; a box outweighs a role."""
        xa, xb = self.x(ca), self.x(cb)
        self.add(type='pulley', x=xa, y=ya, width=0, height=0, properties={'barWidth': bar},
                 polyline=[{'x': 0, 'y': 0}, {'x': 0, 'y': top * T - ya}, {'x': xb - xa, 'y': top * T - ya},
                           {'x': xb - xa, 'y': yb - ya}])

    def platform(self, c, row, width, height, dy, group):
        self.add(type='platform', x=self.col(c, width) * T, y=row * T, width=width * T, height=height * T,
                 properties={'dx': 0, 'dy': dy, 'group': group})

    def gate(self, c, group, floor=None):
        floor = self.floor if floor is None else floor
        for row in range(self.floor - PITCH + 1, floor - 3):self.tiles(row, c, 1)
        self.platform(c, floor - 3, 1, 3, 3, group)

    def go(self, floor=None, mode='walk', **targets):
        self.plan.append({role: [round(self.x(c)), self.floor if floor is None else floor, mode] for role, c in targets.items()})

    def both(self, c, first, **kw):
        """Both roles to about column c, one after the other so they do not block a narrow spot."""
        self.go(**{first: c + .6}, **kw);self.go(**{OTHER[first]: c}, **kw)


def puzzle(b, kind, rng):
    """Build a storey's puzzle and its plan; both roles end past it."""
    z = WALK_ZONE + rng.randint(0, 1);first = rng.choice(('fireboy', 'watergirl'));second = OTHER[first]
    if kind == 'plain':
        c = z
        for _ in range(rng.randint(0, 2)):
            n = rng.randint(2, 4);b.tiles(b.floor, c + 1, n, rng.choice(LIQUIDS));c += n + 4  # room for a run-up
        b.both(z + 14, first)
        return
    g = b.group()
    if kind == 'lever_gate':
        c = z + rng.randint(6, 10);b.lever(z + rng.randint(1, 2), g);b.gate(c, g)
        b.go(**{first: c - 1.5});b.both(z + 14, first)
    elif kind == 'pusher_gate':
        c = z + rng.randint(6, 7);near, far = c - rng.randint(4, 5), c + rng.randint(3, 4)
        b.pusher(near, g);b.pusher(far, g);b.gate(c, g)
        b.go(**{first: near + 1});b.go(**{second: far + 1});b.go(**{first: far + 3.5});b.both(z + 14, first)
    elif kind == 'box_gate':
        p = z + rng.randint(6, 7);b.tiles(b.floor - 1, z, 2);b.box(z + 3);b.pusher(p, g)
        b.tiles(b.floor - 1, p + 2, 4);b.gate(p + 4, g, b.floor - 1)
        b.go(**{first: z + 1}, floor=b.floor - 1);b.go(**{first: p - .2}, mode='push')
        b.go(**{first: p + 2.8}, floor=b.floor - 1, mode='jump');b.go(**{first: z + 14.6});b.go(**{second: p - .8})
        b.go(**{second: p + 2.8}, floor=b.floor - 1, mode='jump');b.go(**{second: z + 14})
    elif kind == 'bridge':
        z = WALK_ZONE;b.lever(z + 1, g);b.tiles(b.floor, z + 4, 10, GREEN)
        b.platform(z + 4, b.floor - PITCH + 1, 10, 1, 2 - PITCH, g)
        b.go(**{first: z + 3.3});b.plan.append({'wait': 14});b.both(z + 15, first)
    elif kind == 'solo_bridge':
        # Only one role can reach the lever: it lies past a pool of that role's own liquid, too wide to jump. The lever
        # lowers a bridge over the pool for the other role.
        z = WALK_ZONE;solo = first;b.tiles(b.floor, z + 1, 10, SAFE[solo]);b.lever(z + 12, g)
        b.platform(z + 1, b.floor - PITCH + 1, 10, 1, 2 - PITCH, g)
        b.go(**{solo: z + 14.6}, mode='push');b.plan.append({'wait': 14});b.go(**{second: z + 14});b.go(**{solo: z + 15.4})
    elif kind == 'pulley_box':
        # A pool too wide to jump, with pulley bar B lying on its surface. Stepping on B alone sinks it into the pool,
        # since the roles weigh the same and bar A, 2 tiles up beside a 3-tile-high block, has nothing on it. Pushing the box
        # off the block onto A sinks A to the floor and lifts B 2 tiles; the box outweighs a role, so B then holds as a
        # stepping stone.
        # (all of it right of column WALK_ZONE - 1: a role that came up a lift waits around column 11)
        z = WALK_ZONE;f = b.floor;ca, cb = z + 3.5, z + 7 + POOL / 2
        for r in (f - 3, f - 2, f - 1):b.tiles(r, z - 1, 3)  # room for a role behind the box
        b.tiles(f - 1, z + 5, 1)  # a 1-tile step past A keeps the box on it
        b.tiles(f, z + 7, POOL, GREEN);b.floor = f - 3;b.box(z);b.floor = f
        b.pulley(ca, cb, (f - 2) * T + BAR, f * T - BAR, f - 5, PULLEY_BAR)  # A a tile below the block top: the box drops on it
        b.go(**{first: z - 2.5});b.go(**{first: z - .5}, floor=f - 3, mode='jump');b.go(**{first: z + 1}, floor=f - 3, mode='push')
        b.plan.append({'wait': 12})
        for role in (first, second):  # over the block and the box, from near the pool's edge onto B, then on over the pool
            if role == second:b.go(**{role: z - 2.5});b.go(**{role: z - .5}, floor=f - 3, mode='jump')
            b.go(**{role: z + .8}, floor=f - 3);b.go(**{role: ca}, floor=f - 2)
            b.go(**{role: z + 5.5}, floor=f - 1);b.go(**{role: z + 6.4})  # stop on the step, then just past it
            b.go(**{role: cb}, floor=f - 2, mode='jump')
            # aim the jump well past the pool (the player slows down for a near target), then come back: a lift's
            # pusher lies at w - 9
            b.go(**{role: z + 16.4}, mode='jump');b.go(**{role: z + 15.2 + (role == second) * .7})  # the second past the first
    elif kind == 'lever_pusher':
        z = WALK_ZONE;b.lever(z - 3, g);b.gate(z + 1, g)
        h = b.group();near, gate, far = z + 3, z + 7, z + 10
        b.pusher(near, h);b.gate(gate, h);b.pusher(far, h)
        b.go(**{first: z - .5});b.go(**{first: near + 1});b.go(**{second: far + 1});b.go(**{first: far + 3.5})
        b.both(z + 14, first)
    elif kind == 'hold_bridge':
        z = WALK_ZONE;near, far = z, z + 12;b.pusher(near, g);b.pusher(far, g)
        b.tiles(b.floor, z + 3, 8, GREEN);b.platform(z + 3, b.floor - PITCH + 1, 8, 1, 2 - PITCH, g)
        b.go(**{first: near + 1});b.plan.append({'wait': 14});b.go(**{second: far + 1})
        b.plan.append({'wait': 4});b.go(**{first: far + 3.5});b.both(z + 15, first)


def stairs(b, rng):
    """Ledges 2 and 4 tiles up and a lip at 6 below the next floor, against the exit wall."""
    w, f = b.m.w, b.floor;first = rng.choice(('fireboy', 'watergirl'))
    b.tiles(f - 2, w - 4, 3);b.tiles(f - 4, w - 8, 3)
    b.tiles(f - PITCH, w - 11, 10, 0);b.tiles(f - PITCH + 1, w - 11, 2)
    for role in (first, OTHER[first]):
        b.go(**{role: w - 4.8});b.go(**{role: w - 3}, floor=f - 2, mode='jump')
        b.go(**{role: w - 3.6}, floor=f - 2);b.go(**{role: w - 6.5}, floor=f - 4, mode='jump')
        b.go(**{role: w - 7.5}, floor=f - 4);b.go(**{role: w - 10}, floor=f - 6, mode='jump')
        if role == first:b.go(**{role: w - 12.5}, floor=f - PITCH)  # the other one waits on the lip


def lift(b, rng):
    """A 3-tile platform against the exit wall that rises while the pusher below or above is held."""
    w, f = b.m.w, b.floor;first = rng.choice(('fireboy', 'watergirl'));second = OTHER[first];g = b.group()
    b.tiles(f - PITCH, w - 4, 3, 0);b.platform(w - 4, f - 1, 3, 1, PITCH - 1, g)
    b.pusher(w - 9, g);b.floor = f - PITCH;b.pusher(w - 9, g);b.floor = f
    low, ride, high = w - 8, w - 2.5, f - PITCH
    b.go(**{first: ride}, floor=f - 1);b.go(**{second: low});b.plan.append({'wait': 1, 'lift': [first, high]})
    b.go(**{first: low}, floor=high);b.go(**{second: low + 2.4});b.go(**{first: low - 2.5}, floor=high)
    b.plan.append({'wait': 24});b.go(**{second: ride}, floor=f - 1);b.go(**{first: low}, floor=high)
    b.plan.append({'wait': 1, 'lift': [second, high]});b.go(**{second: low + 2}, floor=high)
    b.go(**{first: low - 3}, floor=high);b.go(**{second: low - 2}, floor=high)


def fan_lift(b, rng):
    """A 3-tile shaft against the exit wall with a fan at its foot that blows only while the pusher below or the one
    above is held, like lift but the rider floats up in the air stream."""
    w, f = b.m.w, b.floor;first = rng.choice(('fireboy', 'watergirl'));second = OTHER[first];g = b.group()
    b.tiles(f - PITCH, w - 4, 3, 0);b.fan(w - 4, f, g, FAN_LENGTH)
    b.pusher(w - 9, g);b.floor = f - PITCH;b.pusher(w - 9, g);b.floor = f
    low, ride, high = w - 8, w - 2.5, f - PITCH
    b.go(**{first: ride}, floor=f - 2);b.go(**{second: low});b.plan.append({'wait': 1, 'lift': [first, high]})
    b.go(**{first: low}, floor=high);b.go(**{second: low + 2.4});b.go(**{first: low - 2.5}, floor=high)
    b.plan.append({'wait': 8});b.go(**{second: ride}, floor=f - 2);b.go(**{first: low}, floor=high)
    b.plan.append({'wait': 1, 'lift': [second, high]});b.go(**{second: low + 2}, floor=high)
    b.go(**{first: low - 3}, floor=high);b.go(**{second: low - 2}, floor=high)


LINKS = {'stairs': stairs, 'lift': lift, 'fan_lift': fan_lift}
# level_variants.py make --mix NAME: the puzzles and links of earlier sets plus new ones (repeats weight them). devices2
# is kept as it was when train_devices2 and probe_devices2 were made; devices3 adds the pulley.
MIXES = {'devices2': {'puzzles': list(PUZZLES) + list(CHAINED) * 2 + ['solo_bridge'] * 2 + ['plain'],
                      'links': ['stairs', 'lift', 'fan_lift', 'fan_lift']}}
MIXES['devices3'] = {'puzzles': MIXES['devices2']['puzzles'] + ['pulley_box'] * 3, 'links': MIXES['devices2']['links']}


def large_objects(tiled):
    """firstgid of the LargeObjects tileset (fans), added after the last tileset when the map has none."""
    sets = tiled['tilesets']
    for s in sets:
        if s.get('source', '').endswith('/LargeObjects.json'):return s['firstgid']
    objects = next(s for s in sets if s.get('source', '').endswith('/Objects.json'))
    first = objects['firstgid'] + OBJECT_TILES
    if any(s['firstgid'] >= first for s in sets):raise ValueError('No room for the LargeObjects tileset.')
    sets.append({'firstgid': first, 'source': objects['source'].replace('/Objects.json', '/LargeObjects.json')})
    return first


def build(tiled, m, rng, spawn_gids, door_gids, gem_gids, chained=0., mix=None):
    """Turn the map into a device room; returns (changes, plan). chained: chance that a storey gets a CHAINED puzzle
    (0 keeps the rooms of earlier sets: the random draws are then the same as before)."""
    first = next(s['firstgid'] for s in tiled['tilesets'] if s.get('source', '').endswith('/Objects.json'))
    m.ground['data'] = [1] * (m.w * m.h);m.devices = [];b = Builder(m, first);b.large = large_objects(tiled) if mix else None
    storeys = rng.choice((1, 1, 2, 2, 3, 4));b.floor = m.h - 1 - PITCH * rng.randint(0, 4 - storeys);b.flip = rng.random() < .5
    if mix:  # {'puzzles': [...], 'links': [...]}: draw from these instead
        kinds = [rng.choice(mix['puzzles']) for _ in range(storeys)];links = [rng.choice(mix['links']) for _ in range(storeys - 1)]
    else:
        kinds = [rng.choice(PUZZLES + ('plain',)) for _ in range(storeys)]
        if chained:kinds = [rng.choice(CHAINED) if rng.random() < chained else k for k in kinds]
        links = [rng.choice(('stairs', 'lift')) for _ in range(storeys - 1)]
    if all(k == 'plain' for k in kinds) and not any(l in ('lift', 'fan_lift') for l in links):
        kinds[rng.randrange(storeys)] = rng.choice(mix['puzzles'] if mix and set(mix['puzzles']) - {'plain'} else PUZZLES)
    for k in range(storeys):
        for row in range(b.floor - PITCH * k - PITCH + 1, b.floor - PITCH * k):
            for c in range(1, m.w - 1):m.set(row, c, 0)
    spots = [2, 5];rng.shuffle(spots)
    for role, c in zip(spawn_gids, spots):m.place(m.objects({spawn_gids[role]})[0], b.floor - 1, b.col(c, 2))
    for k, kind in enumerate(kinds):
        puzzle(b, kind, rng)
        if k < storeys - 1:
            LINKS[links[k]](b, rng);b.floor -= PITCH;b.flip = not b.flip
    spots = [m.w - 9, m.w - 5];rng.shuffle(spots);doors = {}
    for role, c in zip(door_gids, spots):
        m.place(m.objects({door_gids[role]})[0], b.floor - 1, b.col(c, 2));doors[role] = c + 1
    b.go(**doors);b.plan.append({'wait': 60})
    next(l for l in tiled['layers'] if l['name'] == 'Objects')['objects'] = b.objects
    gems = m.objects(gem_gids);keep = rng.randint(3, 7)
    drop = {o['id'] for o in rng.sample(gems, max(0, len(gems) - keep))}
    m.chars['objects'] = [o for o in m.chars['objects'] if o['id'] not in drop]
    return [{'change': 'device_room', 'storeys': storeys, 'puzzles': kinds, 'links': links}], b.plan


class PlanPlayer:
    """Chooses both roles' actions so that the plan's steps are carried out in order."""

    def __init__(self, plan, tiled):
        self.plan = plan;self.k = 0;self.age = 0;self.jumped = {};w = tiled['width']
        data = next(l for l in tiled['layers'] if l['name'] == 'Ground')['data']
        self.tile = lambda row, col: data[row * w + col] & 0x1FFFFFFF if 0 <= col < w and 0 <= row < tiled['height'] else 1

    def _at(self, body, target):
        x, row, _ = target;p, v = body['position'], body['velocity']
        return abs(p['x'] - x) < 14 and abs(v['x']) < 60 and abs(v['y']) < 40 and abs(p['y'] - (row * T - FOOT)) < 14

    def _act(self, role, body, target):
        x, row, mode = target;p, v = body['position'], body['velocity']
        ahead = x - p['x'] - v['x'] * .07;side = 0 if abs(ahead) < 7 else 1 if ahead > 0 else -1
        grounded = abs(v['y']) < 25;jump = False
        if grounded and side and mode != 'push':
            feet = int((p['y'] + FOOT - 8) // T)
            near = int((p['x'] + side * 26) // T);wall = self.tile(feet, near) == 1 and self.tile(feet - 2, near) != 1
            pool = self.tile(feet + 1, int((p['x'] + side * 30) // T)) in LIQUIDS and abs(x - p['x']) > 40
            stuck = self.age > 12 and abs(v['x']) < 12 and abs(ahead) > 20 and self.age % 6 == 0
            jump = wall or pool or stuck or (mode == 'jump' and not self.jumped.get(role))
        if jump:self.jumped[role] = True
        return (3 if jump else 0) if side == 0 else (4 if jump else 1) if side < 0 else (5 if jump else 2)

    def actions(self, snapshot):
        """(fireboy, watergirl) actions, or None when the plan is finished."""
        bodies = {role: snapshot['actors'][role]['body'] for role in OTHER}
        while self.k < len(self.plan):
            step = self.plan[self.k];self.age += 1
            if 'lift' in step:
                role, row = step['lift'];done = bodies[role]['position']['y'] < row * T - FOOT + 8
            elif 'wait' in step:done = self.age > step['wait']
            else:done = all(self._at(bodies[r], t) for r, t in step.items())
            if not done:break
            self.k += 1;self.age = 0;self.jumped = {}
        else:return None
        step = self.plan[self.k]
        return tuple(self._act(r, bodies[r], step[r]) if r in step else 0 for r in ('fireboy', 'watergirl'))


def play_plan(env, plan, tiled, stall=110, trace=None):
    """Play the plan from a reset; returns (cleared, joint action strings, reason it stopped)."""
    _, info = env.reset();player = PlanPlayer(plan, tiled);log = ['', ''];snapshot = info['snapshot']
    while True:
        actions = player.actions(snapshot)
        if actions is None:return False, log, 'plan finished without a clear'
        _, _, terminated, truncated, info = env.step(actions);snapshot = info['snapshot']
        for i in (0, 1):log[i] += str(actions[i])
        if trace is not None:trace.append((player.k, actions, snapshot))
        if terminated:return bool(info['success']), log, None if info['success'] else f'died at plan step {player.k}'
        if truncated:return False, log, f'time limit at plan step {player.k}'
        if player.age > stall:return False, log, f'stuck at plan step {player.k}'

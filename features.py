"""Fixed-size observations from map pixels, captured geometry and live state."""
from __future__ import annotations
import math
import numpy as np

ROLES = ('fireboy','watergirl')
DEVICE_IDS = (20,22,25,30,32,33)
# Observation slots are named after forest_01: device slots keep its device types, gem slots its 7 gem ids.
# Other levels fill each device slot with the next unused device of the same type (in map order) and
# the gem slots with their first 7 gems; a missing device or gem reads as zeros.
DEVICE_SLOT_TYPES = ('pusher','pusher','lever','platform','box','platform')
GEM_SLOT_IDS = (12,13,14,15,16,17,18)
MOVING_SOLID_TYPES = ('platform','box','boxheavy','hanging')
RAY_NAMES = ('right','down_right','down','down_left','left','up_left','up','up_right')
CHANNELS = ('solid','fire','water','green')
REWARD_V1 = 'shared_task_reward_v1'
REWARD_V2 = 'shared_progress_reward_v2'
REWARD_V3 = 'shared_pool_crossing_reward_v3'
REWARD_V4 = 'shared_dual_pool_crossing_reward_v4'
REWARD_V5 = 'shared_switch_exit_route_reward_v5'
REWARD_V6 = 'shared_novelty_explore_reward_v6'
REWARD_V7 = 'shared_switch_exit_door_reward_v7'
REWARD_V8 = 'generic_door_distance_reward_v8'
REWARD_V9 = 'generic_door_novelty_reward_v9'
REWARD_V10 = 'generic_device_door_reward_v10'
REWARD_V11 = 'generic_device_group_best_reward_v11'
REWARD_CONDITIONS = (REWARD_V1, REWARD_V2, REWARD_V3, REWARD_V4, REWARD_V5, REWARD_V6, REWARD_V7, REWARD_V8, REWARD_V9, REWARD_V10, REWARD_V11)
GENERIC_REWARDS = (REWARD_V8, REWARD_V9, REWARD_V10, REWARD_V11)
# V11: paid once per episode for each lever/pusher group whose platforms or fans first leave their starting state.
DEVICE_GROUP_REWARD = 1.0
EPISODE_NOVELTY_BETA = 0.02
OBSERVATIONS = ('forest01', 'ego', 'ego2', 'ego3')
FOREST_LEVEL_PATH = 'data/tutorials/levels/forest_01.json'
FIRST_MILESTONE_X = 320.0
FIRST_MILESTONE_REWARD = 3.0
WATER_CROSSING_REWARD = 3.0
LAVA_CROSSING_REWARD = 3.0
SWITCH_REWARD = 0.2
V5_SWITCH_REWARD = 2.0
# forest_01 climbs floor by floor from the lower lane (standing y=864) to the doors (standing y=160).
BOTTOM_STAND_Y = 864.0
DOOR_STAND_Y = 160.0
CLIMB_REWARD = 4.0
EXIT_REWARD = 2.0
EXIT_SPAN_X = 640.0
# V7: standing in front of the own door (top floor, within DOOR_HALF_WIDTH px of its anchor) is worth DOOR_REWARD,
# paid as a potential difference so stepping away costs the same amount.
DOOR_REWARD = 1.0
DOOR_HALF_WIDTH = 20.0
STAND_CLEARANCE = 36.0
NOVELTY_CELL_PX = 32.0
NOVELTY_BETA = 0.05
# Egocentric (level-independent) observation and the V8 reward; see EgocentricEncoder and DoorDistance.
EGO_GRID_COLS = (-4, 4)
EGO_GRID_ROWS = (-4, 2)
EGO_DEVICES = 4
EGO_DEVICE_TYPES = ('pusher', 'lever', 'platform', 'box', 'hanging', 'other')
EGO_GEMS = 3
# ego3: six nearest devices instead of four, the device types that ego folds into 'other', and for each device where
# it moves (a platform's travel) and what it is linked to (a switch's platforms, wind or windows, or a platform's switch).
EGO3_DEVICES = 6
EGO3_EXTRA_TYPES = ('boxheavy', 'wind', 'ball', 'pulley')
EGO3_DEVICE_FIELDS = (*('is_' + k for k in EGO3_EXTRA_TYPES), 'travel.dx', 'travel.dy', 'link.dx', 'link.dy', 'link.state', 'link.present')
SWITCHES = ('lever', 'pusher')
SWITCHED = ('platform', 'wind', 'window')
NAV_NORM_TILES = 160.0
NAV_REWARD_PER_TILE = 0.1
NAV_STEP_CLIP_TILES = 3.0
SWITCH_TYPES = ('pusher', 'lever')


def cross(a,b): return a[0]*b[1]-a[1]*b[0]


def ray_distance(origin, direction, polygon, limit):
    points=[(p['x'],p['y']) for p in polygon]
    inside=False;x,y=origin
    for a,b in zip(points,points[1:]+points[:1]):
        if (a[1]>y)!=(b[1]>y) and x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]: inside=not inside
    if inside:return 0.
    answer=limit
    for a,b in zip(points,points[1:]+points[:1]):
        edge=(b[0]-a[0],b[1]-a[1]);denom=cross(direction,edge)
        if abs(denom)<1e-10:continue
        delta=(a[0]-x,a[1]-y);t=cross(delta,edge)/denom;u=cross(delta,direction)/denom
        if t>=0 and -.000001<=u<=1.000001:answer=min(answer,t)
    return answer


RAY_DIRECTIONS = np.array([(math.cos(i * math.pi / 4), math.sin(i * math.pi / 4)) for i in range(8)])


def polygon_edges(polygons):
    """(start points, end points, polygon index) of every edge, for ray_distances."""
    a, b, owner = [], [], []
    for k, polygon in enumerate(polygons):
        points = [(q['x'], q['y']) for q in polygon]
        a += points;b += points[1:] + points[:1];owner += [k] * len(points)
    return np.array(a, float).reshape(-1, 2), np.array(b, float).reshape(-1, 2), np.array(owner, int), len(polygons)


def ray_distances(origin, edges, limit):
    """ray_distance along the eight RAY_DIRECTIONS against all polygons at once (min over polygons, 0 inside any)."""
    a, b, owner, count = edges
    if not len(a):return np.full(8, limit)
    x, y = origin
    with np.errstate(divide='ignore', invalid='ignore'):
        crossing = ((a[:, 1] > y) != (b[:, 1] > y)) & (x < (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / (b[:, 1] - a[:, 1]) + a[:, 0])
    if (np.bincount(owner[crossing], minlength=count) % 2).any():return np.zeros(8)
    edge = b - a;delta = a - np.array(origin, float);d = RAY_DIRECTIONS
    denom = d[:, :1] * edge[None, :, 1] - d[:, 1:] * edge[None, :, 0]
    valid = np.abs(denom) >= 1e-10;safe = np.where(valid, denom, 1.)
    t = (delta[None, :, 0] * edge[None, :, 1] - delta[None, :, 1] * edge[None, :, 0]) / safe
    u = (delta[None, :, 0] * d[:, 1:] - delta[None, :, 1] * d[:, :1]) / safe
    hit = valid & (t >= 0) & (u >= -.000001) & (u <= 1.000001)
    return np.minimum(np.where(hit, t, limit).min(axis=1), limit)


def gem_present(gem):
    if gem.get('ambiguous'):raise ValueError(f"Ambiguous gem binding: {gem['id']}")
    return bool(gem['present_in_active_root']) and gem.get('exists') is not False


class ObservationEncoder:
    def __init__(self,level,velocity_scale=512.,ray_limit=256.):
        self.level=level;self.width=level['map']['width_px'];self.height=level['map']['height_px']
        self.velocity_scale=velocity_scale;self.ray_limit=ray_limit
        self.entities={e['id']:e for e in level['entities']}
        gem_ids=sorted(e['id'] for e in level['entities'] if e['type']=='diamond')
        self.gem_ids=tuple(gem_ids[:len(GEM_SLOT_IDS)])
        if all(i in self.entities for i in DEVICE_IDS):
            self.device_slots=DEVICE_IDS
        else:
            pool=[e for e in level['entities'] if e.get('layer')=='Objects'];slots=[]
            for kind in DEVICE_SLOT_TYPES:
                match=next((e for e in pool if e['type']==kind),None)
                if match:pool.remove(match)
                slots.append(match['id'] if match else None)
            self.device_slots=tuple(slots)
        self.moving_solid_ids=tuple(e['id'] for e in level['entities'] if e.get('layer')=='Objects'
            and e['type'] in MOVING_SOLID_TYPES and e.get('collision_fixture_snapshot'))
        self.solids=[p['vertices'] for p in level['physics']['ground_polygons_map_pixels']]
        self.hazards={color:[] for color in ('fire','water','green')}
        for pool in level['liquids']:
            for fixture in pool['collision_fixtures_map_pixels']:
                if fixture['sensor'] is True and fixture['vertices_map_pixels']:
                    self.hazards[pool['kind']].append(fixture['vertices_map_pixels'])
        self.names=[]
        for who in ('self','partner'):
            self.names.extend(who+'.'+n for n in ('x','y','vx','vy','alive'))
        self.names.extend(['self_is_fire','self_is_water','partner_dx','partner_dy'])
        self.names.extend(who+'.'+n for who in ('own_exit','partner_exit') for n in ('x','y'))
        self.names.extend(f'device_{i}.{n}' for i in DEVICE_IDS for n in ('x','y','vx','vy','state','angle'))
        self.names.extend(f'gem_{i}.{n}' for i in GEM_SLOT_IDS for n in ('x','y','present'))
        self.names.extend(f'ray_{direction}.{channel}' for direction in RAY_NAMES for channel in CHANNELS)
        self.names.append('steps_remaining_fraction')
        self.size=len(self.names)

    def _moving_solids(self,devices):
        result=[]
        for i in self.moving_solid_ids:
            entity=self.entities[i];device=devices[i]
            reference=entity['collision_reference_pose'];current=device['body']
            angle=current['angle_rad']-reference['angle_rad'];c,s=math.cos(angle),math.sin(angle)
            rp,cp=reference['position'],current['position']
            for fixture in entity['collision_fixture_snapshot']:
                vertices=fixture['vertices_map_pixels']
                if fixture['sensor'] is not False or not vertices:continue
                result.append([{'x':cp['x']+c*(p['x']-rp['x'])-s*(p['y']-rp['y']),
                                'y':cp['y']+s*(p['x']-rp['x'])+c*(p['y']-rp['y'])} for p in vertices])
        return result

    def encode(self,state,role,remaining):
        if role not in ROLES:raise ValueError('Unknown role')
        partner=ROLES[1-ROLES.index(role)];values=[]
        for who in (role,partner):
            actor=state['actors'][who];b=actor['body'];p,v=b['position'],b['velocity']
            alive=actor.get('alive') is True and actor.get('is_dead') is not True
            values.extend([p['x']/self.width,p['y']/self.height,v['x']/self.velocity_scale,v['y']/self.velocity_scale,float(alive)])
        own=state['actors'][role]['body']['position'];other=state['actors'][partner]['body']['position']
        values.extend([float(role=='fireboy'),float(role=='watergirl'),(other['x']-own['x'])/self.width,(other['y']-own['y'])/self.height])
        for who in (role,partner):
            entity=next(e for e in self.level['entities'] if e['type']=='door' and e['role']==who)
            p=entity['goal_anchor'];values.extend([p['x']/self.width,p['y']/self.height])
        devices={d['id']:d for d in state['devices']}
        for i in self.device_slots:
            if i is None:
                values.extend([0.]*6);continue
            d=devices[i]
            if not d['bound'] or not isinstance(d['raw_state'],(int,float)):
                raise ValueError(f'Device {i} is not readable.')
            b=d['body'];p,v=b['position'],b['velocity'];angle=b['angle_rad']
            values.extend([p['x']/self.width,p['y']/self.height,v['x']/self.velocity_scale,v['y']/self.velocity_scale,d['raw_state'],math.atan2(math.sin(angle),math.cos(angle))/math.pi])
        gems={g['id']:g for g in state['gems']}
        for i in self.gem_ids:
            p=self.entities[i]['authored_center'];values.extend([p['x']/self.width,p['y']/self.height,float(gem_present(gems[i]))])
        values.extend([0.]*3*(len(GEM_SLOT_IDS)-len(self.gem_ids)))
        polygons={'solid':self.solids+self._moving_solids(devices),**self.hazards}
        origin=(own['x'],own['y'])
        for angle in (i*math.pi/4 for i in range(8)):
            direction=(math.cos(angle),math.sin(angle))
            for channel in CHANNELS:
                distance=min((ray_distance(origin,direction,p,self.ray_limit) for p in polygons[channel]),default=self.ray_limit)
                values.append(distance/self.ray_limit)
        values.append(remaining)
        out=np.asarray(values,dtype=np.float32)
        if out.shape!=(self.size,) or not np.isfinite(out).all():raise ValueError('Invalid observation values.')
        return np.clip(out,-1.,1.)


_GRIDS = {}


def level_grid(level):
    """Navigation grid for a captured level, cached by level path (variants: by variant name)."""
    from level_navigation import LevelGrid
    key = level.get('variant') or level['level_path']
    if key not in _GRIDS:_GRIDS[key] = LevelGrid(level)
    return _GRIDS[key]


_ROUTES = {}


def device_routes(level):
    """Device-aware walking distances (level_navigation.DeviceRoutes) for a captured level, cached by level path."""
    from level_navigation import DeviceRoutes
    key = level.get('variant') or level['level_path']
    if key not in _ROUTES:_ROUTES[key] = DeviceRoutes(level, level_grid(level))
    return _ROUTES[key]


SUBGOAL_SWITCHES = 2
SWITCH_FIELDS = ('waypoint_dx', 'waypoint_dy', 'path_tiles', 'on', 'present')


def subgoal_names():
    """The ego2 additions: walking routes to levers and pushers (see EgocentricEncoder)."""
    names = [f'switch_near{i}.{n}' for i in range(SUBGOAL_SWITCHES) for n in SWITCH_FIELDS]
    names += ['partner_switch.' + n for n in SWITCH_FIELDS]
    names += ['own_block.' + n for n in ('present', 'on', 'partner_path_tiles')]
    return names


def device_names():
    """The inputs ego3 adds to ego (features.EgocentricEncoder with devices=True)."""
    base = ('dx', 'dy', 'vx', 'vy', 'state', *('is_' + k for k in EGO_DEVICE_TYPES))
    names = []
    for i in range(EGO3_DEVICES):
        if i >= EGO_DEVICES:names += [f'device_near{i}.{n}' for n in base]
        names += [f'device_near{i}.{n}' for n in EGO3_DEVICE_FIELDS]
    return names


def observation_names(observation):
    return egocentric_names(observation == 'ego2', observation == 'ego3')


def egocentric_names(subgoals=False, devices=False):
    names = ['self.' + n for n in ('vx', 'vy', 'alive', 'is_fire', 'is_water')]
    names += ['partner.' + n for n in ('dx', 'dy', 'vx', 'vy', 'alive')]
    names += ['own_door.' + n for n in ('dx', 'dy', 'path_tiles', 'waypoint_dx', 'waypoint_dy')]
    names += ['partner_door.path_tiles']
    names += [f'tile_{dr}_{dc}.{channel}' for dr in range(EGO_GRID_ROWS[0], EGO_GRID_ROWS[1] + 1)
              for dc in range(EGO_GRID_COLS[0], EGO_GRID_COLS[1] + 1) for channel in CHANNELS]
    names += [f'device_near{i}.{n}' for i in range(EGO_DEVICES)
              for n in ('dx', 'dy', 'vx', 'vy', 'state', *('is_' + k for k in EGO_DEVICE_TYPES))]
    names += [f'gem_near{i}.{n}' for i in range(EGO_GEMS) for n in ('dx', 'dy', 'present')]
    names += [f'ray_{direction}.{channel}' for direction in RAY_NAMES for channel in CHANNELS]
    if subgoals:names += subgoal_names()
    if devices:names += device_names()
    names.append('steps_remaining_fraction')
    return names


def observation_of(feature_names):
    """'ego', 'ego2', 'ego3' or 'forest01' for a checkpoint's feature names."""
    names = list(feature_names)
    return next((o for o in ('ego', 'ego2', 'ego3') if names == observation_names(o)), 'forest01')


class EgocentricEncoder(ObservationEncoder):
    """Level-independent observation: everything is relative to the role itself.

    A 9x7 tile window around the role's feet (ground and the three liquids), the walking distance and
    a waypoint towards its own door from level_navigation, the partner and the nearest devices and
    collectible gems as offsets, and the same eight rays (which also see moving solids).

    With subgoals (the ego2 observation) it adds walking routes to levers and pushers, from the same tile model
    as the door route (level_navigation.LevelGrid.target_distance; the role stands at the switch):
    - switch_near0/1: waypoint, walking distance, whether its group is switched on, present; the two switches
      nearest by walking distance.
    - partner_switch: the nearest switch whose group's platforms lie on the partner's route to its door, i.e.
      a switch that would let the partner through (route tiles inside a platform's start box, or the tile above).
    - own_block: whether the role's own door route crosses such a platform, whether that group is on, and the
      partner's walking distance to the nearest switch of that group.
    Moving platforms are ignored by the routes themselves, so a closed gate shows up as a platform on the route.
    Pulleys, fans, hanging platforms and boxes are not covered.
    """

    def __init__(self, level, velocity_scale=512., ray_limit=256., subgoals=False, devices=False):
        super().__init__(level, velocity_scale, ray_limit)
        self.grid = level_grid(level)
        self.devices = [e for e in level['entities'] if e.get('layer') == 'Objects']
        self.gems = [e for e in level['entities'] if e['type'] == 'diamond']
        self.subgoals = subgoals
        self.device_inputs = devices
        self.names = egocentric_names(subgoals, devices);self.size = len(self.names)
        if subgoals:self._init_subgoals()
        g = self.grid;pad = 6
        layers = [g.solid] + [g.liquid[k] for k in ('fire', 'water', 'green')]
        self.padded = [np.pad(layer.astype(np.float32), pad, constant_values=1. if i == 0 else 0.) for i, layer in enumerate(layers)]
        self.pad = pad
        self.static_edges = {channel: polygon_edges(self.solids if channel == 'solid' else self.hazards[channel]) for channel in CHANNELS}

    def _ray_values(self, origin, devices):
        """The 8 x 4 ray inputs, ordered by direction, then channel (the same values as ray_distance)."""
        a, b, owner, count = self.static_edges['solid'];ma, mb, mo, mc = polygon_edges(self._moving_solids(devices))
        solid = (np.vstack([a, ma]), np.vstack([b, mb]), np.concatenate([owner, mo + count]), count + mc)
        columns = [ray_distances(origin, solid, self.ray_limit)]
        columns += [ray_distances(origin, self.static_edges[channel], self.ray_limit) for channel in CHANNELS[1:]]
        return list((np.stack(columns, axis=1) / self.ray_limit).ravel())

    def encode(self, state, role, remaining):
        if role not in ROLES:raise ValueError('Unknown role')
        partner = ROLES[1 - ROLES.index(role)];g = self.grid;values = []
        me, other = state['actors'][role], state['actors'][partner]
        def alive(actor):return float(actor.get('alive') is True and actor.get('is_dead') is not True)
        p, v = me['body']['position'], me['body']['velocity']
        values += [v['x'] / self.velocity_scale, v['y'] / self.velocity_scale, alive(me), float(role == 'fireboy'), float(role == 'watergirl')]
        q, w = other['body']['position'], other['body']['velocity']
        values += [(q['x'] - p['x']) / self.width, (q['y'] - p['y']) / self.height, w['x'] / self.velocity_scale, w['y'] / self.velocity_scale, alive(other)]
        door = g.doors[role];wx, wy = g.waypoint(role, p['x'], p['y'])
        own = g.door_distance(role, p['x'], p['y']);far = g.door_distance(partner, q['x'], q['y'])
        values += [(door['x'] - p['x']) / self.width, (door['y'] - 32. - p['y']) / self.height,
                   min(own, NAV_NORM_TILES) / NAV_NORM_TILES, wx / (4 * g.tile), wy / (4 * g.tile)]
        values.append(min(far, NAV_NORM_TILES) / NAV_NORM_TILES)
        r, c = g.cell(p['x'], p['y']);k = self.pad
        for dr in range(EGO_GRID_ROWS[0], EGO_GRID_ROWS[1] + 1):
            for dc in range(EGO_GRID_COLS[0], EGO_GRID_COLS[1] + 1):
                values += [float(layer[r + dr + k, c + dc + k]) for layer in self.padded]
        devices = {d['id']: d for d in state['devices']}
        nearby = []
        for e in self.devices:
            d = devices.get(e['id'])
            if not d or not d.get('body'):continue
            b = d['body'];dx, dy = b['position']['x'] - p['x'], b['position']['y'] - p['y']
            nearby.append((dx * dx + dy * dy, dx, dy, b['velocity'], d.get('raw_state'), e['type'], e))
        nearby.sort(key=lambda item: item[0])
        self._nearby = nearby
        for i in range(EGO_DEVICES):
            if i >= len(nearby):
                values += [0.] * (5 + len(EGO_DEVICE_TYPES));continue
            _, dx, dy, vel, raw, kind, _ = nearby[i];kind = kind if kind in EGO_DEVICE_TYPES else 'other'
            values += [dx / self.width, dy / self.height, vel['x'] / self.velocity_scale, vel['y'] / self.velocity_scale,
                       float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else 0.]
            values += [float(kind == t) for t in EGO_DEVICE_TYPES]
        present = {gem['id'] for gem in state['gems'] if gem_present(gem)}
        mine = sorted((((e['authored_center']['x'] - p['x']) ** 2 + (e['authored_center']['y'] - p['y']) ** 2, e)
                       for e in self.gems if e['id'] in present and e.get('role') in (role, 'silver')), key=lambda item: item[0])
        for i in range(EGO_GEMS):
            if i >= len(mine):
                values += [0., 0., 0.];continue
            e = mine[i][1];values += [(e['authored_center']['x'] - p['x']) / self.width, (e['authored_center']['y'] - p['y']) / self.height, 1.]
        values += self._ray_values((p['x'], p['y']), devices)
        if self.subgoals:values += self._subgoals(state, role, partner, p, q, devices)
        if self.device_inputs:values += self._device_values(nearby, devices, p)
        values.append(remaining)
        out = np.asarray(values, dtype=np.float32)
        if out.shape != (self.size,) or not np.isfinite(out).all():raise ValueError('Invalid observation values.')
        return np.clip(out, -1., 1.)

    def _device_values(self, nearby, devices, p):
        def number(raw):return float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else 0.
        values = []
        for i in range(EGO3_DEVICES):
            if i >= len(nearby):
                values += [0.] * ((5 + len(EGO_DEVICE_TYPES) if i >= EGO_DEVICES else 0) + len(EGO3_DEVICE_FIELDS));continue
            _, dx, dy, vel, raw, kind, entity = nearby[i]
            if i >= EGO_DEVICES:
                values += [dx / self.width, dy / self.height, vel['x'] / self.velocity_scale, vel['y'] / self.velocity_scale, number(raw)]
                values += [float((kind if kind in EGO_DEVICE_TYPES else 'other') == t) for t in EGO_DEVICE_TYPES]
            values += [float(kind == t) for t in EGO3_EXTRA_TYPES]
            props = entity.get('properties') or {}
            moves = kind == 'platform' and isinstance(props.get('dx', 0), (int, float)) and isinstance(props.get('dy', 0), (int, float))
            values += [props.get('dx', 0) / 8 if moves else 0., props.get('dy', 0) / 8 if moves else 0.]
            values += self._link(entity, kind, devices, p, number)
        return values

    def _link(self, entity, kind, devices, p, number):
        """Offset (from the role) and state of the nearest device this one switches or is switched by (same group)."""
        group = (entity.get('properties') or {}).get('group')
        wanted = SWITCHED if kind in SWITCHES else SWITCHES if kind in SWITCHED else ()
        if group is None or not wanted:return [0., 0., 0., 0.]
        here = devices[entity['id']]['body']['position'];best = None
        for other in self.devices:
            if other['type'] not in wanted or (other.get('properties') or {}).get('group') != group:continue
            d = devices.get(other['id'])
            if not d or not d.get('body'):continue
            q = d['body']['position'];far = (q['x'] - here['x']) ** 2 + (q['y'] - here['y']) ** 2
            if best is None or far < best[0]:best = (far, q, d.get('raw_state'))
        if best is None:return [0., 0., 0., 0.]
        return [(best[1]['x'] - p['x']) / self.width, (best[1]['y'] - p['y']) / self.height, number(best[2]), 1.]

    def _init_subgoals(self):
        g = self.grid;t = g.tile
        groups = {}
        for e in self.devices:
            group = (e.get('properties') or {}).get('group')
            if group is None or e['type'] not in SWITCH_TYPES + ('platform',):continue
            entry = groups.setdefault(group, {'switches': [], 'platforms': [], 'tiles': set()})
            if e['type'] == 'platform':
                entry['platforms'].append(e['id'])
                xs = [v['x'] for f in e.get('collision_fixture_snapshot', []) for v in f.get('vertices_map_pixels', [])]
                ys = [v['y'] for f in e.get('collision_fixture_snapshot', []) for v in f.get('vertices_map_pixels', [])]
                if xs:
                    # Tiles of the start box, plus the row above it (where a role standing on it is counted).
                    for r in range(int(min(ys) // t) - 1, int((max(ys) - 1) // t) + 1):
                        for c in range(int(min(xs) // t), int((max(xs) - 1) // t) + 1):entry['tiles'].add((r, c))
            else:
                a = e['authored_center']
                entry['switches'].append({'id': e['id'], 'x': a['x'], 'y': a['y'] - 32.,
                                          'distance': {r: g.target_distance(r, a['x'], a['y'] - 32.) for r in ROLES}})
        self.switch_groups = {k: v for k, v in groups.items() if v['switches']}

    def _group_on(self, entry, devices):
        if entry['platforms']:
            return float(any((devices.get(i) or {}).get('raw_state') == 1 for i in entry['platforms']))
        return float(any((devices.get(s['id']) or {}).get('raw_state') not in (0, None) for s in entry['switches']))

    def _switch_fields(self, switch, role, p, on):
        g = self.grid;d = g.map_distance(switch['distance'][role], p['x'], p['y'])
        wx, wy = g.map_waypoint(switch['distance'][role], p['x'], p['y'])
        return [wx / (4 * g.tile), wy / (4 * g.tile), min(d, NAV_NORM_TILES) / NAV_NORM_TILES, on, 1.]

    def _subgoals(self, state, role, partner, p, q, devices):
        g = self.grid;empty = [0., 0., 1., 0., 0.];values = []
        def own(s):return g.map_distance(s['distance'][role], p['x'], p['y'])
        switches = sorted(((own(s), id(s), s, k) for k, entry in self.switch_groups.items() for s in entry['switches']),
                          key=lambda item: item[:2])
        for i in range(SUBGOAL_SWITCHES):
            if i < len(switches):
                _, _, s, k = switches[i];values += self._switch_fields(s, role, p, self._group_on(self.switch_groups[k], devices))
            else:values += empty
        def blocking(who, at):
            route = set(g.path(g.distance[who], at['x'], at['y']))
            return [k for k, entry in self.switch_groups.items() if route & entry['tiles']]
        helps = [(own(s), id(s), s, k) for k in blocking(partner, q) for s in self.switch_groups[k]['switches']]
        if helps:
            _, _, s, k = min(helps, key=lambda item: item[:2])
            values += self._switch_fields(s, role, p, self._group_on(self.switch_groups[k], devices))
        else:values += empty
        mine = blocking(role, p)
        if mine:
            def partner_distance(k):
                return min(g.map_distance(s['distance'][partner], q['x'], q['y']) for s in self.switch_groups[k]['switches'])
            k = min(mine, key=partner_distance)
            values += [1., self._group_on(self.switch_groups[k], devices), min(partner_distance(k), NAV_NORM_TILES) / NAV_NORM_TILES]
        else:values += [0., 0., 1.]
        return values


def make_encoder(level, observation='forest01'):
    if observation not in OBSERVATIONS:raise ValueError(f'Unknown observation: {observation}')
    if observation == 'forest01':return ObservationEncoder(level)
    return EgocentricEncoder(level, subgoals=observation == 'ego2', devices=observation == 'ego3')


def device_group_members(level):
    """{group: platform, wind and window ids} for every group that a lever or pusher of the level controls."""
    objects = [e for e in (level or {}).get('entities', ()) if 'group' in (e.get('properties') or {})]
    controlled = {e['properties']['group'] for e in objects if e['type'] in SWITCHES}
    members = {}
    for e in objects:
        if e['type'] in SWITCHED and e['properties']['group'] in controlled:members.setdefault(e['properties']['group'], []).append(e['id'])
    return members


class DoorDistance:
    """V8 shaping: NAV_REWARD_PER_TILE for every tile of walking distance a living role gains towards its own door
    (and the same lost when it moves away), plus the V7 door-standing potential using each level's door anchor."""

    def __init__(self, level, devices=False, best=False):
        self.grid = level_grid(level);self.best = best  # V11: pay only for new closest distances, never take back
        self.routes = device_routes(level) if devices else None  # V10: distance in the live device layer
        self.reset_distances = {}

    def _distance(self, snapshot, role):
        p = snapshot['actors'][role]['body']['position']
        if self.routes is None:return self.grid.door_distance(role, p['x'], p['y'])
        return self.routes.door_distance(role, p['x'], p['y'], self.routes.layer(snapshot))

    def _here(self, actor, role):
        p = actor['body']['position'];door = self.grid.doors[role]
        return abs(p['x'] - door['x']) <= DOOR_HALF_WIDTH and abs(p['y'] - (door['y'] - 32.)) <= 16.

    def reset(self, snapshot):
        self.distance = {r: self._distance(snapshot, r) for r in ROLES}
        self.at_door = {r: self._here(snapshot['actors'][r], r) for r in ROLES}

    def evaluate(self, snapshot):
        nav = door = 0.0
        for role in ROLES:
            actor = snapshot['actors'][role]
            if actor.get('alive') is not True or actor.get('is_dead') is True:continue
            now = self._distance(snapshot, role)
            before = self.distance[role]
            if self.best:
                if math.isfinite(now) and (not math.isfinite(before) or now < before):
                    if math.isfinite(before):nav += NAV_REWARD_PER_TILE * min(NAV_STEP_CLIP_TILES, before - now)
                    self.distance[role] = now
            elif math.isfinite(now) and math.isfinite(before):
                nav += NAV_REWARD_PER_TILE * max(-NAV_STEP_CLIP_TILES, min(NAV_STEP_CLIP_TILES, before - now))
            if not self.best and math.isfinite(now):self.distance[role] = now
            here = self._here(actor, role)
            door += DOOR_REWARD * (here - self.at_door[role]);self.at_door[role] = here
        return nav, door


class SafePoolCrossing:
    """Recognize a left-to-right jump with a live landing on the lower right bank."""

    # Calibrated against the captured forest_01 lower lane and safe landings.
    LOWER_LANE_TOP = 740.0
    BANK_TOP = 850.0
    BANK_BOTTOM = 872.0
    BANK_APPROACH_WIDTH = 128.0
    LANDING_CLEARANCE = 16.0
    LANDED_VERTICAL_SPEED = 30.0

    def __init__(self, pool):
        self.left = pool['x']
        self.right = pool['x'] + pool['width']
        self.reset()

    def reset(self):
        self.phase = None
        self.crossed = False

    def update(self, frames):
        if self.crossed:
            return False
        for actor in frames:
            if not actor or actor.get('alive') is not True or actor.get('is_dead') is True:
                self.phase = None
                continue
            body = actor.get('body') or {}
            position = body.get('position') or {}
            x, y, vy = position.get('x'), position.get('y'), (body.get('velocity') or {}).get('y')
            if x is None or y is None or vy is None:
                self.phase = None
            elif x < self.left - self.BANK_APPROACH_WIDTH or not self.LOWER_LANE_TOP <= y <= self.BANK_BOTTOM:
                self.phase = None
            elif x < self.left:
                if y >= self.BANK_TOP:
                    self.phase = 'left_bank'
                elif self.phase == 'over_water':
                    self.phase = None
            elif x <= self.right:
                if y >= self.BANK_TOP:
                    self.phase = None
                elif self.phase == 'left_bank':
                    self.phase = 'over_water'
            elif self.phase == 'over_water':
                if (x >= self.right + self.LANDING_CLEARANCE and y >= self.BANK_TOP
                        and abs(vy) <= self.LANDED_VERTICAL_SPEED):
                    self.crossed = True
                    return True
            else:
                self.phase = None
        return False


FireboyWaterCrossing = SafePoolCrossing


class ExitRoute:
    """V5 route shaping after a role has crossed its pool.

    Heights count only while standing (slow vertical speed with solid ground just below),
    so a jump apex is not rewarded. On the top floor, the horizontal gap to the role's own
    door is rewarded as it shrinks. Both terms only pay for new bests within an episode.
    """

    def __init__(self, level):
        self.encoder = ObservationEncoder(level)
        self.door_x = {e['role']: float(e['goal_anchor']['x']) for e in level['entities'] if e['type'] == 'door'}
        self.reset()

    def reset(self):
        self.best_y = dict.fromkeys(ROLES, BOTTOM_STAND_Y)
        self.best_door_dx = dict.fromkeys(ROLES, EXIT_SPAN_X)
        self.at_door = dict.fromkeys(ROLES, False)

    def door_potential(self, snapshot):
        """V7 door term: +DOOR_REWARD when a role arrives in front of its door, -DOOR_REWARD when it leaves."""
        reward = 0.0
        for role in ROLES:
            actor = snapshot['actors'][role];p = actor['body']['position']
            alive = actor.get('alive') is True and actor.get('is_dead') is not True
            here = alive and p['y'] <= DOOR_STAND_Y + 8. and abs(p['x'] - self.door_x[role]) <= DOOR_HALF_WIDTH
            reward += DOOR_REWARD * (here - self.at_door[role])
            self.at_door[role] = here
        return reward

    def standing_y(self, actor, devices):
        if not actor or actor.get('alive') is not True or actor.get('is_dead') is True:
            return None
        body = actor['body'];p = body['position']
        if abs(body['velocity']['y']) > SafePoolCrossing.LANDED_VERTICAL_SPEED:
            return None
        polygons = self.encoder.solids + self.encoder._moving_solids(devices)
        below = min((ray_distance((p['x'], p['y']), (0., 1.), polygon, STAND_CLEARANCE + 1) for polygon in polygons),
                    default=STAND_CLEARANCE + 1)
        return p['y'] if below <= STAND_CLEARANCE else None

    def evaluate(self, snapshot, crossed):
        devices = {d['id']: d for d in snapshot['devices']}
        climb = exit_ = 0.0
        for role in ROLES:
            if not crossed[role]:
                continue
            actor = snapshot['actors'][role]
            y = self.standing_y(actor, devices)
            if y is None:
                continue
            y = min(max(y, DOOR_STAND_Y), BOTTOM_STAND_Y)
            if y < self.best_y[role]:
                climb += CLIMB_REWARD * (self.best_y[role] - y) / (BOTTOM_STAND_Y - DOOR_STAND_Y)
                self.best_y[role] = y
            if y <= DOOR_STAND_Y:
                dx = min(abs(actor['body']['position']['x'] - self.door_x[role]), EXIT_SPAN_X)
                if dx < self.best_door_dx[role]:
                    exit_ += EXIT_REWARD * (self.best_door_dx[role] - dx) / EXIT_SPAN_X
                    self.best_door_dx[role] = dx
        return climb, exit_


class PositionNovelty:
    """V6 count-based exploration bonus: beta / sqrt(visits) for each role's 32 px cell (beta defaults to NOVELTY_BETA).

    Counts persist across episodes for the life of the environment (they are not saved in
    checkpoints), and a role earns the bonus only while alive and after crossing its pool.
    """

    def __init__(self, beta=NOVELTY_BETA):
        self.beta = beta
        self.counts = {role: {} for role in ROLES}

    def evaluate(self, snapshot, crossed):
        bonus = 0.0
        for role in ROLES:
            actor = snapshot['actors'][role]
            if not crossed[role] or actor.get('alive') is not True or actor.get('is_dead') is True:
                continue
            p = actor['body']['position']
            cell = (int(p['x'] // NOVELTY_CELL_PX), int(p['y'] // NOVELTY_CELL_PX))
            visits = self.counts[role][cell] = self.counts[role].get(cell, 0) + 1
            bonus += self.beta / math.sqrt(visits)
        return bonus

    def cells_visited(self):
        return {role: len(cells) for role, cells in self.counts.items()}


class EpisodeNovelty:
    """V9 exploration bonus: beta / n each time a living role enters a 32 px tile for the n-th time this episode.

    Counts restart every episode, so the bonus pushes a role away from the few tiles it keeps pacing
    over instead of rewarding the same level layout forever. Standing still earns nothing.
    """

    def __init__(self, grid, beta=EPISODE_NOVELTY_BETA):
        self.grid = grid;self.beta = beta
        self.reset()

    def reset(self, snapshot=None):
        self.counts = {role: {} for role in ROLES};self.cell = dict.fromkeys(ROLES)
        if snapshot:
            for role in ROLES:
                p = snapshot['actors'][role]['body']['position'];cell = self.grid.cell(p['x'], p['y'])
                self.cell[role] = cell;self.counts[role][cell] = 1

    def evaluate(self, snapshot):
        bonus = 0.0
        for role in ROLES:
            actor = snapshot['actors'][role]
            if actor.get('alive') is not True or actor.get('is_dead') is True:
                continue
            p = actor['body']['position'];cell = self.grid.cell(p['x'], p['y'])
            if cell == self.cell[role]:
                continue
            self.cell[role] = cell
            visits = self.counts[role][cell] = self.counts[role].get(cell, 0) + 1
            bonus += self.beta / visits
        return bonus

    def cells_visited(self):
        return {role: len(cells) for role, cells in self.counts.items()}


class TeamReward:
    """Shared task reward with optional starting progress, safe pool crossings, exit route or novelty."""

    def __init__(self, reward_condition=REWARD_V1, *, level=None):
        if reward_condition not in REWARD_CONDITIONS:
            raise ValueError(f'Unknown reward condition: {reward_condition}')
        self.reward_condition = reward_condition
        pools = {}
        if level and level['level_path'] == FOREST_LEVEL_PATH:
            pools = {liquid['kind']:liquid['tile_extent'] for liquid in level['liquids']}
        if reward_condition in (REWARD_V3,REWARD_V4,REWARD_V5,REWARD_V6,REWARD_V7) and 'water' not in pools:
            raise ValueError('The water-crossing reward requires the captured forest_01 water pool.')
        if reward_condition in (REWARD_V4,REWARD_V5,REWARD_V6,REWARD_V7) and 'fire' not in pools:
            raise ValueError('The lava-crossing reward requires the captured forest_01 lava pool.')
        self.water_crossing = SafePoolCrossing(pools['water']) if 'water' in pools else None
        self.lava_crossing = SafePoolCrossing(pools['fire']) if 'fire' in pools else None
        self.route = ExitRoute(level) if reward_condition in (REWARD_V5, REWARD_V7) else None
        self.novelty = PositionNovelty() if reward_condition == REWARD_V6 else None
        self.door_distance = (DoorDistance(level, devices=reward_condition == REWARD_V10, best=reward_condition == REWARD_V11)
                              if reward_condition in GENERIC_REWARDS else None)
        self.group_members = device_group_members(level) if reward_condition == REWARD_V11 else {}
        self.group_start = {};self.groups_switched = set()
        self.episode_novelty = EpisodeNovelty(self.door_distance.grid) if reward_condition == REWARD_V9 else None
        self.switch_ids = tuple(e['id'] for e in (level or {}).get('entities', ()) if e['type'] in SWITCH_TYPES)
        self.initial_switch_state = {}
        # Shaped rewards (V2 and later) end a failed episode with -death_penalty.
        self.death_penalty = 2.0
        self.initial_gems = set()
        self.collected = set()
        self.activated = set()
        self.spawn_x = {}
        self.progress_px = dict.fromkeys(ROLES, 0.0)
        self.milestone_roles = set()

    def reset(self, snapshot):
        self.initial_gems = {gem['id'] for gem in snapshot['gems'] if gem_present(gem)}
        self.collected.clear()
        self.activated.clear()
        actors = snapshot.get('actors', {})
        self.spawn_x = {role: actors[role]['body']['position']['x'] for role in ROLES if role in actors}
        self.progress_px = dict.fromkeys(ROLES, 0.0)
        self.milestone_roles.clear()
        if self.route:
            self.route.reset()
        if self.door_distance:
            self.door_distance.reset(snapshot)
            if self.episode_novelty:
                self.episode_novelty.reset(snapshot)
            self.initial_switch_state = {d['id']: d.get('raw_state') for d in snapshot['devices'] if d['id'] in self.switch_ids}
        if self.group_members:
            self.group_start = {d['id']: d.get('raw_state') for d in snapshot['devices']};self.groups_switched = set()
        for role,crossing in zip(ROLES,(self.water_crossing,self.lava_crossing)):
            if crossing:
                crossing.reset()
                crossing.update([actors.get(role)])

    def evaluate(self, snapshot, *, terminated, success, fireboy_frames=(), watergirl_frames=()):
        current = {gem['id'] for gem in snapshot['gems'] if gem_present(gem)}
        new_gems = self.initial_gems - current - self.collected
        self.collected.update(new_gems)
        if self.door_distance:
            new_switches = {d['id'] for d in snapshot['devices'] if d['id'] in self.initial_switch_state
                            and d.get('raw_state') != self.initial_switch_state[d['id']]} - self.activated
        else:
            new_switches = {d['id'] for d in snapshot['devices'] if d['id'] in (20, 22, 25) and d['raw_state'] == 1} - self.activated
        self.activated.update(new_switches)
        progress_reward = 0.0
        first_milestone_roles = []
        for role, spawn_x in self.spawn_x.items():
            actor = snapshot['actors'][role]
            x = actor['body']['position']['x']
            previous = self.progress_px[role]
            progress = max(previous, x - spawn_x)
            self.progress_px[role] = progress
            distance = FIRST_MILESTONE_X - spawn_x
            if terminated or actor.get('is_dead') is True or distance <= 0:
                continue
            progress_reward += FIRST_MILESTONE_REWARD * (min(progress, distance) - min(previous, distance)) / distance
            if x >= FIRST_MILESTONE_X and role not in self.milestone_roles:
                self.milestone_roles.add(role)
                first_milestone_roles.append(role)

        new_crossing = self.water_crossing.update(fireboy_frames) if self.water_crossing and not terminated else False
        new_lava_crossing = self.lava_crossing.update(watergirl_frames) if self.lava_crossing and not terminated else False
        water_crossed = self.water_crossing.crossed if self.water_crossing else False
        lava_crossed = self.lava_crossing.crossed if self.lava_crossing else False
        shaped = self.reward_condition != REWARD_V1
        parts = {
            'step': -0.001 if shaped else -0.005,
            'gems': 0.2 * len(new_gems),
            'switches': (V5_SWITCH_REWARD if self.route or self.novelty else SWITCH_REWARD) * len(new_switches),
            'terminal': 0.0,
        }
        if terminated:
            parts['terminal'] = 20.0 if success else (-self.death_penalty if shaped else -20.0)
        if shaped and not self.door_distance:
            parts['progress'] = progress_reward
        if self.door_distance and not terminated:
            parts['nav'], parts['door'] = self.door_distance.evaluate(snapshot)
        if self.group_members:
            state = {d['id']: d.get('raw_state') for d in snapshot['devices']}
            new_groups = {g for g, ids in self.group_members.items() if g not in self.groups_switched
                          and any(i in state and state[i] != self.group_start.get(i) for i in ids)}
            self.groups_switched |= new_groups
            parts['groups'] = DEVICE_GROUP_REWARD * len(new_groups)
            if self.episode_novelty:
                parts['explore'] = self.episode_novelty.evaluate(snapshot)
        if self.reward_condition in (REWARD_V3,REWARD_V4,REWARD_V5,REWARD_V6,REWARD_V7):
            parts['fireboy_water_crossing'] = WATER_CROSSING_REWARD if new_crossing else 0.0
        if self.reward_condition in (REWARD_V4,REWARD_V5,REWARD_V6,REWARD_V7):
            parts['watergirl_lava_crossing'] = LAVA_CROSSING_REWARD if new_lava_crossing else 0.0
        if self.route and not terminated:
            parts['climb'], parts['exit'] = self.route.evaluate(
                snapshot, {'fireboy': water_crossed, 'watergirl': lava_crossed})
            if self.reward_condition == REWARD_V7:
                parts['door'] = self.route.door_potential(snapshot)
        if self.novelty and not terminated:
            parts['novelty'] = self.novelty.evaluate(snapshot, {'fireboy': water_crossed, 'watergirl': lava_crossed})
        return sum(parts.values()), {
            'reward_parts': parts,
            'new_gem_ids': sorted(new_gems),
            'new_switch_ids': sorted(new_switches),
            'gems_collected': len(self.collected),
            'progress_px': self.progress_px.copy(),
            'first_milestone_roles': first_milestone_roles,
            'milestone_roles': [role for role in ROLES if role in self.milestone_roles],
            'new_fireboy_water_crossing': new_crossing,
            'fireboy_water_crossed': water_crossed,
            'new_watergirl_lava_crossing': new_lava_crossing,
            'watergirl_lava_crossed': lava_crossed,
            'both_pools_crossed': water_crossed and lava_crossed,
        }

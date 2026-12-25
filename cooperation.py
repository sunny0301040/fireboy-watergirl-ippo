"""Cooperation events of one episode, read from the per-step game snapshots.

Levers and pushers (buttons) move the platforms of the same group: a platform's raw_state is 1 while its group
is switched away from the start. Everything below is measured on those lever/pusher -> platform groups only;
pulleys, fans, hanging platforms and boxes are not covered (pulley and hanging bodies are not in the snapshot).

- activation: a group switches on. Its operator is the role nearest one of the group's levers or pushers
  (within OPERATOR_PX of its anchor); with nobody near (a box on a button), the activation has no operator.
- assist: while the group is on, the operator's partner enters the area of one of the group's platforms
  (its start pose and current pose, widened a little and extended upwards so standing on top counts).
  At most one assist per activation; response time = steps from switching on to the partner's entry.
- waiting: over the WAIT_WINDOW steps before an assisted activation, the steps the partner stood still
  (moved less than IDLE_PX in a step) within WAIT_PX of the platform area.
- premature release: the group switches off while the partner is in the platform area, or left it at most
  RELEASE_GRACE step earlier and is still within WAIT_PX; it counts as a coordination failure when the
  partner dies within FAILURE_STEPS steps afterwards.
- toggling: a group switched back on within REOPEN_STEPS of switching off continues the same activation
  (its off step and any premature release are dropped), so flicking a lever or stepping on and off a button
  counts once.
- shared goal: the first step each role is within DOOR_PX of its own door, and the gap between the two.
Positions are body centres in map pixels; one step is 8 physics frames.
"""
from __future__ import annotations
import math

ROLES = ('fireboy', 'watergirl')
CONTROLLERS = ('lever', 'pusher')
OPERATOR_PX = 96
X_PAD, ABOVE, BELOW = 12, 56, 12
WAIT_PX, IDLE_PX, WAIT_WINDOW = 200, 1.5, 60
RELEASE_GRACE, FAILURE_STEPS = 1, 30
REOPEN_STEPS = 30
DOOR_PX = 40


def _pos(body):
    p = (body or {}).get('position') or {}
    return (p['x'], p['y']) if 'x' in p else None


def _box(entity):
    """Bounding box of a platform entity relative to its reference position."""
    ref = entity['collision_reference_pose']['position']
    xs = [v['x'] for f in entity.get('collision_fixture_snapshot', []) for v in f.get('vertices_map_pixels', [])]
    ys = [v['y'] for f in entity.get('collision_fixture_snapshot', []) for v in f.get('vertices_map_pixels', [])]
    if not xs:
        return (-32, -16, 32, 16), (ref['x'], ref['y'])
    return (min(xs) - ref['x'], min(ys) - ref['y'], max(xs) - ref['x'], max(ys) - ref['y']), (ref['x'], ref['y'])


def _inside(point, box, at):
    x0, y0, x1, y1 = box
    return at[0] + x0 - X_PAD <= point[0] <= at[0] + x1 + X_PAD and at[1] + y0 - ABOVE <= point[1] <= at[1] + y1 + BELOW


def _gap(point, box, at):
    x0, y0, x1, y1 = box
    dx = max(at[0] + x0 - X_PAD - point[0], 0, point[0] - (at[0] + x1 + X_PAD))
    dy = max(at[1] + y0 - ABOVE - point[1], 0, point[1] - (at[1] + y1 + BELOW))
    return math.hypot(dx, dy)


class CooperationTracker:
    def __init__(self, level):
        self.level = level
        objects = [e for e in level['entities'] if e.get('layer') == 'Objects']
        self.groups = {}
        for e in objects:
            g = (e.get('properties') or {}).get('group')
            if g is None or e['type'] not in CONTROLLERS + ('platform',):
                continue
            entry = self.groups.setdefault(g, {'controllers': [], 'platforms': {}})
            if e['type'] == 'platform':
                entry['platforms'][e['id']] = _box(e)
            else:
                entry['controllers'].append(e['id'])
        self.groups = {g: v for g, v in self.groups.items() if v['controllers'] and v['platforms']}
        self.doors = {e['role']: e['goal_anchor'] for e in level['entities'] if e['type'] == 'door'}
        self.gems_total = sum(e['type'] == 'diamond' for e in level['entities'])
        self.t = 0
        self.on = {g: False for g in self.groups}
        self.window = {}           # group -> open activation record
        self.last_closed = {}      # group -> its latest closed record, reopened if switched back on soon
        self.events = []           # closed activation records
        self.history = {r: [] for r in ROLES}   # (pos, moved_px)
        self.arrival = {r: None for r in ROLES}
        self.releases = []         # (step, partner, group) premature releases awaiting a death check
        self.alive = {r: True for r in ROLES}
        self.death_step = {r: None for r in ROLES}

    def _platform_states(self, snapshot):
        devices = {d['id']: d for d in snapshot.get('devices') or []}
        return devices

    def _in_area(self, point, group, devices):
        for pid, (box, ref) in self.groups[group]['platforms'].items():
            cur = _pos((devices.get(pid) or {}).get('body')) or ref
            if _inside(point, box, ref) or _inside(point, box, cur):
                return True
        return False

    def _gap_to_area(self, point, group, devices):
        best = math.inf
        for pid, (box, ref) in self.groups[group]['platforms'].items():
            cur = _pos((devices.get(pid) or {}).get('body')) or ref
            best = min(best, _gap(point, box, ref), _gap(point, box, cur))
        return best

    def observe(self, snapshot):
        """Feed the snapshot after each step (step 1 is the first action's result)."""
        self.t += 1
        t = self.t
        devices = self._platform_states(snapshot)
        actors = snapshot.get('actors') or {}
        pos = {}
        for r in ROLES:
            a = actors.get(r) or {}
            p = _pos(a.get('body'))
            prev = self.history[r][-1][0] if self.history[r] else p
            moved = math.dist(p, prev) if p and prev else 0.
            self.history[r].append((p, moved))
            pos[r] = p
            if a.get('alive') is False and self.alive[r]:
                self.alive[r] = False;self.death_step[r] = t
            door = self.doors.get(r)
            if p and door and self.arrival[r] is None and math.hypot(p[0] - door['x'], p[1] - (door['y'] - 32)) < DOOR_PX:
                self.arrival[r] = t
        for g, entry in self.groups.items():
            on = any((devices.get(pid) or {}).get('raw_state') == 1 for pid in entry['platforms'])
            last = self.last_closed.get(g)
            if on and not self.on[g] and last is not None and t - last['off'] <= REOPEN_STEPS:
                # Toggled back on right after switching off: the same activation continues, so rapid toggling
                # counts as one activation, at most one assist, and at most one premature release.
                self.events.remove(last);del self.last_closed[g]
                if last['premature'] and self.alive[ROLES[1 - ROLES.index(last['operator'])]]:
                    self.releases = [r for r in self.releases if r[3] is not last]
                    last['premature'] = False
                last['off'] = None;last['toggles'] = last.get('toggles', 0) + 1
                self.window[g] = last
            elif on and not self.on[g]:
                operator, best = None, OPERATOR_PX
                for cid in entry['controllers']:
                    d = devices.get(cid) or {}
                    anchor = d.get('anchor_position') or _pos(d.get('body'))
                    if not anchor:
                        continue
                    anchor = (anchor['x'], anchor['y']) if isinstance(anchor, dict) else anchor
                    for r in ROLES:
                        if pos[r] and math.dist(pos[r], anchor) < best:
                            operator, best = r, math.dist(pos[r], anchor)
                self.window[g] = {'group': g, 'operator': operator, 'on': t, 'off': None, 'assist_step': None,
                                  'wait_steps': None, 'premature': False, 'last_in_area': None}
            rec = self.window.get(g)
            if rec and rec['operator']:
                partner = ROLES[1 - ROLES.index(rec['operator'])]
                if pos[partner] and self.alive[partner] and self._in_area(pos[partner], g, devices):
                    rec['last_in_area'] = t
                    if rec['assist_step'] is None:
                        rec['assist_step'] = t
                        rec['wait_steps'] = self._waiting(partner, g, devices, rec['on'])
            if not on and self.on[g] and rec:
                rec['off'] = t
                if rec['operator'] and rec['last_in_area'] is not None:
                    partner = ROLES[1 - ROLES.index(rec['operator'])]
                    near = pos[partner] and self._gap_to_area(pos[partner], g, devices) < WAIT_PX
                    if t - rec['last_in_area'] <= RELEASE_GRACE and near and self.alive[partner]:
                        rec['premature'] = True
                        self.releases.append((t, partner, g, rec))
                self.events.append(self.window.pop(g))
                self.last_closed[g] = rec
            self.on[g] = on

    def _waiting(self, partner, group, devices, on_step):
        start = max(0, on_step - WAIT_WINDOW)
        steps = 0
        for p, moved in self.history[partner][start:on_step]:
            if p and moved < IDLE_PX and self._gap_to_area(p, group, devices) < WAIT_PX:
                steps += 1
        return steps

    def summary(self, success, gems_by_role):
        events = self.events + list(self.window.values())
        operated = [e for e in events if e['operator']]
        assisted = [e for e in operated if e['assist_step'] is not None]
        premature = [e for e in operated if e['premature']]
        failures = sum(1 for t, partner, g, _ in self.releases
                       if self.death_step[partner] is not None and 0 <= self.death_step[partner] - t <= FAILURE_STEPS)
        both = all(self.arrival[r] is not None for r in ROLES)
        return {
            'device_groups': len(self.groups),
            'groups_activated': sorted({e['group'] for e in events}, key=str),
            'activations': len(events),
            'activations_by_role': {r: sum(e['operator'] == r for e in events) for r in ROLES},
            'activations_without_operator': sum(e['operator'] is None for e in events),
            'toggles': sum(e.get('toggles', 0) for e in events),
            'assists': len(assisted),
            'assists_by_operator': {r: sum(e['operator'] == r for e in assisted) for r in ROLES},
            'response_steps': [e['assist_step'] - e['on'] for e in assisted],
            'wait_steps': [e['wait_steps'] for e in assisted],
            'premature_releases': len(premature),
            'coordination_failures': failures,
            'door_arrival_step': dict(self.arrival),
            'door_arrival_gap': abs(self.arrival['fireboy'] - self.arrival['watergirl']) if both else None,
            'gems_by_role': gems_by_role,
            'gems_total': self.gems_total,
            'disturbed': bool(premature or failures),
            'recovered': bool((premature or failures) and success),
        }

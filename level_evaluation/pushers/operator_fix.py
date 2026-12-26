"""cooperation.py with the operator read on every step, recorded beside the original measures (evaluation only).

cooperation.CooperationTracker names a group's operator once, when the group switches on: the role nearest one of its
controllers. Two things then keep the credit on the wrong role:
- switched back on within REOPEN_STEPS (30), the same activation continues and keeps its first operator. In the pusher
  rooms Fireboy, walking ahead, often steps over the pusher first; Watergirl then stands on it and holds the gate open
  for him, and that assist is never counted, because the record names Fireboy, the role who passes;
- while the group stays on, nobody new becomes operator, and an activation has at most one assist, so a hand-over
  (Watergirl holds one pusher, Fireboy passes and holds the other, Watergirl passes) counts once.
OperatorTracker keeps every definition of cooperation.py (activations, toggling, platform area, waiting, premature
release, coordination failure), except that:
- the operator is the role pressing one of the group's pushers: for each pusher whose raw_state is 1, the living role
  nearest it within OPERATOR_PX. It is read when the group switches on (also when switched back on) and on every step
  while it stays on: the operator changes only when the current one presses none of them and the other role does. With
  no pusher pressed (levers, or a box on the button) cooperation.py's rule stands: the role nearest any controller;
- an assist is counted once per activation and operator, so one activation can have an assist by each role. Its
  response is counted from the step that role became operator, and its waiting over the WAIT_WINDOW steps before then.
cooperation.py is not changed and keeps its own numbers: Both runs the two trackers on the same snapshots, and
'cooperation' in the output keeps cooperation.py's summary, with this one under 'cooperation' -> 'operator_fix'.

Usage (from the repository root):
  python level_evaluation/pushers/operator_fix.py evaluate CHECKPOINT EPISODES OUT.json LEVELS... [ego_obs_v2.evaluate_levels options]
  python level_evaluation/pushers/operator_fix.py plan OUT.json [LEVELS ...] [--workers N]      (plan_control.py)
  python level_evaluation/pushers/operator_fix.py summary RESULT.json [...] [--set variants/probe_pushers]
evaluate is ego_obs_v2.evaluate_levels and plan is plan_control.py, both unchanged apart from the tracker; summary
compares the two trackers per kind of room (as summary.py groups them).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:sys.path.insert(0, p)

import cooperation  # noqa: E402
from cooperation import FAILURE_STEPS, OPERATOR_PX, RELEASE_GRACE, REOPEN_STEPS, ROLES, WAIT_PX, _pos  # noqa: E402

Original = cooperation.CooperationTracker


def _anchor(device):
    a = device.get('anchor_position') or _pos(device.get('body'))
    if not a:
        return None
    return (a['x'], a['y']) if isinstance(a, dict) else tuple(a)


def _other(role):
    return ROLES[1 - ROLES.index(role)]


class OperatorTracker(Original):
    """CooperationTracker with the operator read on every step (see the module doc)."""

    def _nearest(self, entry, devices, pos):
        """cooperation.py's rule: the role nearest any of the group's controllers, within OPERATOR_PX."""
        operator, best = None, OPERATOR_PX
        for cid in entry['controllers']:
            anchor = _anchor(devices.get(cid) or {})
            if not anchor:
                continue
            for r in ROLES:
                if pos[r] and math.dist(pos[r], anchor) < best:
                    operator, best = r, math.dist(pos[r], anchor)
        return operator

    def _holders(self, entry, devices, pos):
        """{role: distance} for the roles pressing the group's pushers: each pressed pusher's nearest living role."""
        holders = {}
        for cid in entry['controllers']:
            d = devices.get(cid) or {}
            if d.get('type') != 'pusher' or d.get('raw_state') != 1:
                continue
            anchor = _anchor(d)
            if not anchor:
                continue
            near = [(math.dist(pos[r], anchor), r) for r in ROLES if pos[r] and self.alive[r] and math.dist(pos[r], anchor) < OPERATOR_PX]
            if near:
                dist, r = min(near)
                holders[r] = min(dist, holders.get(r, math.inf))
        return holders

    def _take(self, rec, operator, t):
        if operator is None or operator == rec['operator']:
            return
        if rec['operator'] is not None:
            rec['handovers'] += 1
        rec['operator'] = operator;rec['since'] = t;rec['last_in_area'] = None
        rec['operators'].append(operator)

    def observe(self, snapshot):
        self.t += 1
        t = self.t
        devices = self._platform_states(snapshot)
        actors = snapshot.get('actors') or {}
        pos = {}
        for r in ROLES:  # as cooperation.py
            a = actors.get(r) or {}
            p = _pos(a.get('body'))
            prev = self.history[r][-1][0] if self.history[r] else p
            moved = math.dist(p, prev) if p and prev else 0.
            self.history[r].append((p, moved))
            pos[r] = p
            if a.get('alive') is False and self.alive[r]:
                self.alive[r] = False;self.death_step[r] = t
            door = self.doors.get(r)
            if p and door and self.arrival[r] is None and math.hypot(p[0] - door['x'], p[1] - (door['y'] - 32)) < cooperation.DOOR_PX:
                self.arrival[r] = t
        for g, entry in self.groups.items():
            on = any((devices.get(pid) or {}).get('raw_state') == 1 for pid in entry['platforms'])
            holders = self._holders(entry, devices, pos)
            pressing = min(holders, key=holders.get) if holders else None
            last = self.last_closed.get(g)
            if on and not self.on[g] and last is not None and t - last['off'] <= REOPEN_STEPS:
                # the same activation continues, as in cooperation.py; its operator is read again
                self.events.remove(last);del self.last_closed[g]
                if last['premature'] and self.alive[_other(last['operator'])]:
                    self.releases = [r for r in self.releases if r[3] is not last]
                    last['premature'] = False
                last['off'] = None;last['toggles'] = last.get('toggles', 0) + 1
                self.window[g] = last
                self._take(last, pressing or self._nearest(entry, devices, pos), t)
            elif on and not self.on[g]:
                operator = pressing or self._nearest(entry, devices, pos)
                self.window[g] = {'group': g, 'operator': operator, 'operators': [operator] if operator else [], 'on': t,
                                  'since': t, 'off': None, 'assists': {}, 'handovers': 0, 'premature': False, 'last_in_area': None}
            rec = self.window.get(g)
            if rec and on and holders and rec['operator'] not in holders:
                self._take(rec, pressing, t)  # hand-over while the group stays on
            if rec and rec['operator']:
                o = rec['operator'];partner = _other(o)
                if pos[partner] and self.alive[partner] and self._in_area(pos[partner], g, devices):
                    rec['last_in_area'] = t
                    if o not in rec['assists']:
                        rec['assists'][o] = {'step': t, 'response': t - rec['since'],
                                             'wait': self._waiting(partner, g, devices, rec['since'])}
            if not on and self.on[g] and rec:  # as cooperation.py, with the operator of the moment
                rec['off'] = t
                if rec['operator'] and rec['last_in_area'] is not None:
                    partner = _other(rec['operator'])
                    near = pos[partner] and self._gap_to_area(pos[partner], g, devices) < WAIT_PX
                    if t - rec['last_in_area'] <= RELEASE_GRACE and near and self.alive[partner]:
                        rec['premature'] = True
                        self.releases.append((t, partner, g, rec))
                self.events.append(self.window.pop(g))
                self.last_closed[g] = rec
            self.on[g] = on

    def summary(self, success, gems_by_role):
        events = self.events + list(self.window.values())
        assists = [(o, a) for e in events for o, a in e['assists'].items()]
        premature = [e for e in events if e['premature']]
        failures = sum(1 for t, partner, g, _ in self.releases
                       if self.death_step[partner] is not None and 0 <= self.death_step[partner] - t <= FAILURE_STEPS)
        return {
            'activations': len(events),
            'operated_by_role': {r: sum(r in e['operators'] for e in events) for r in ROLES},
            'activations_without_operator': sum(not e['operators'] for e in events),
            'handovers': sum(e['handovers'] for e in events),
            'assists': len(assists),
            'assists_by_operator': {r: sum(o == r for o, _ in assists) for r in ROLES},
            'activations_assisted': sum(bool(e['assists']) for e in events),
            'response_steps': [a['response'] for _, a in assists],
            'wait_steps': [a['wait'] for _, a in assists],
            'premature_releases': len(premature),
            'premature_by_operator': {r: sum(e['operator'] == r for e in premature) for r in ROLES},
            'coordination_failures': failures,
        }


class Both(Original):
    """cooperation.CooperationTracker as it is, with OperatorTracker fed the same snapshots beside it."""

    def __init__(self, level):
        super().__init__(level)
        self.fixed = OperatorTracker(level)

    def observe(self, snapshot):
        super().observe(snapshot)
        self.fixed.observe(snapshot)

    def summary(self, success, gems_by_role):
        out = super().summary(success, gems_by_role)
        out['operator_fix'] = self.fixed.summary(success, gems_by_role)
        return out


# Before evaluate_levels or plan_control read it (evaluate_levels binds the name when imported, plan_control.play when
# it runs). At top level, so plan_control's spawned workers, which import this main module again, use it too.
cooperation.CooperationTracker = Both


def summary(argv):
    import json
    import statistics
    from collections import defaultdict
    from make_sets import kind
    from summary import rooms
    set_name = None
    if '--set' in argv:
        i = argv.index('--set');set_name = argv[i + 1];del argv[i:i + 2]
    if not argv:raise SystemExit(__doc__)
    keep = rooms(set_name)
    for path in argv:
        result = json.loads(Path(path).read_text(encoding='utf-8'))
        groups = defaultdict(list)
        for level in result['levels']:
            if level['level'] not in keep:continue
            label = kind(json.loads((ROOT / 'level_variants' / level['level'][len('variants/'):]).read_text(encoding='utf-8')))[0]
            groups[label] += level['episodes'];groups['all'] += level['episodes']
        missing = sum('operator_fix' not in e['cooperation'] for E in groups.values() for e in E)
        print(f"== {path}: {result.get('source')}{', mirrored' if result.get('mirrored') else ''}"
              + (f' ({missing} episodes without operator_fix)' if missing else ''))
        print('  | rooms | cleared | activations | assists before -> after | by Fireboy / Watergirl, before -> after | hand-overs | response after | early after (FB / WG) |')
        for label in ['all'] + sorted(k for k in groups if k != 'all'):
            E = [e for e in groups[label] if 'operator_fix' in e['cooperation']];n = len(E)
            if not n:continue
            c = [e['cooperation'] for e in E];f = [x['operator_fix'] for x in c]
            ob = {r: sum(x['assists_by_operator'][r] for x in c) for r in ROLES}
            fb = {r: sum(x['assists_by_operator'][r] for x in f) for r in ROLES}
            pe = {r: sum(x['premature_by_operator'][r] for x in f) for r in ROLES}
            resp = [s for x in f for s in x['response_steps']]
            print(f"  | {label} | {sum(e['success'] for e in E)}/{n} | {sum(x['activations'] for x in c) / n:.2f} | "
                  f"{sum(x['assists'] for x in c) / n:.2f} -> {sum(x['assists'] for x in f) / n:.2f} | "
                  f"{ob['fireboy']} / {ob['watergirl']} -> {fb['fireboy']} / {fb['watergirl']} | {sum(x['handovers'] for x in f)} | "
                  f"{statistics.median(resp) if resp else '-'} | {pe['fireboy']} / {pe['watergirl']} |")


def main():
    argv = sys.argv[1:]
    if not argv or argv[0] not in ('evaluate', 'plan', 'summary'):
        raise SystemExit(__doc__)
    command, rest = argv[0], argv[1:]
    if command == 'summary':
        return summary(rest)
    sys.argv = [sys.argv[0]] + rest
    if command == 'evaluate':
        from ego_obs_v2.levels import install, installed
        install()  # before evaluate_levels is imported, as ego_obs_v2.evaluate_levels does
        import evaluate_levels
        if not installed():raise SystemExit('ego_obs_v2 is not installed.')
        assert evaluate_levels.CooperationTracker is Both
        evaluate_levels.main()
    else:
        import plan_control
        plan_control.main()


if __name__ == '__main__':
    main()

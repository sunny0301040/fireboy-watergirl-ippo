"""Credit for enabling the partner, added to the operator's own reward (still pure IPPO).

The team reward (joint_progress_v1) stays shared. On top of it, the role that switched on a lever/pusher -> platform
group (cooperation.py's operator: the role within 96 px of one of the group's controllers) earns a bonus of its own
when its partner uses that group's platform:
- ASSIST: the partner enters the platform area while the group is on (cooperation.py's assist), once per group and
  episode;
- HOLD: each later step the partner is still in the area while the group stays on, up to HOLD_CAP per group;
- FAILURE: the episode ends in a death within FAILURE_STEPS of a premature release (cooperation.py's coordination
  failure), charged once to the operator who released.
Positive bonuses are capped at CAP per role and episode. Only the operator's reward changes; the partner keeps the
team reward. Each role still has its own actor, critic and optimizer, and no demonstrations are used.

The events come from the same CooperationTracker that evaluate_levels.py uses, so for runs trained with this credit
the assist count is a training target and no longer independent evidence of cooperation; clear rates on levels
that need a partner and partner-replacement tests remain independent.
"""
from __future__ import annotations

from cooperation import FAILURE_STEPS, ROLES, CooperationTracker

ASSIST = 2.0
HOLD, HOLD_CAP = .05, 1.0
FAILURE = -2.0
CAP = 6.0
FIELDS = ('enable_fireboy', 'enable_watergirl', 'enable_assists', 'enable_holds', 'enable_failures')


class EnablingCredit:
    def __init__(self, level, start_snapshot):
        self.tracker = CooperationTracker(level)
        # The start state (spawn or a restored cell) is observed first and never paid: a group already on there gets
        # the operator standing at its controller, if any, but its assist is not counted.
        self.tracker.observe(start_snapshot)
        self.assisted, self.held, self.charged = set(), {}, False
        self.total = dict.fromkeys(ROLES, 0.)
        self.counts = dict(assists=0, holds=0, failures=0)

    def _pay(self, bonus, role, amount):
        if amount > 0:
            amount = max(0., min(amount, CAP - self.total[role] - bonus[role]))
        bonus[role] += amount
        return amount

    def step(self, snapshot, *, death=False):
        """Observe the snapshot after one step; return each role's bonus for it."""
        tracker = self.tracker
        tracker.observe(snapshot)
        t = tracker.t
        bonus = dict.fromkeys(ROLES, 0.)
        closed_now = [rec for rec in tracker.last_closed.values() if rec.get('off') == t]
        for rec in list(tracker.window.values()) + closed_now:
            operator, group = rec['operator'], rec['group']
            if not operator:
                continue
            if rec['assist_step'] == t and group not in self.assisted:
                self.assisted.add(group)
                if self._pay(bonus, operator, ASSIST) > 0:
                    self.counts['assists'] += 1
            elif (rec['off'] is None and rec['assist_step'] is not None and rec['assist_step'] < t
                  and rec['last_in_area'] == t and self.held.get(group, 0.) < HOLD_CAP):
                paid = self._pay(bonus, operator, min(HOLD, HOLD_CAP - self.held.get(group, 0.)))
                if paid > 0:
                    self.held[group] = self.held.get(group, 0.) + paid
                    self.counts['holds'] += 1
        if death and not self.charged:
            for step, _partner, _group, rec in reversed(tracker.releases):
                if 0 <= t - step <= FAILURE_STEPS and rec['operator']:
                    self._pay(bonus, rec['operator'], FAILURE)
                    self.counts['failures'] += 1
                    self.charged = True
                    break
        for role in ROLES:
            self.total[role] += bonus[role]
        return bonus

    def fields(self):
        return dict(enable_fireboy=round(self.total['fireboy'], 4), enable_watergirl=round(self.total['watergirl'], 4),
                    enable_assists=self.counts['assists'], enable_holds=self.counts['holds'],
                    enable_failures=self.counts['failures'])

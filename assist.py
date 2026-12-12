"""Conservative contact-based recognition for forest_01 group 5."""
import math

ABC = ('reward_a', 'reward_b', 'reward_c')
ROLES = ('fireboy', 'watergirl')


def valid(f):
    def number(x):
        return type(x) in (int, float) and math.isfinite(x)

    return (isinstance(f, dict) and type(f.get('frame')) is int and number(f.get('y'))
            and all(number(f.get(k)) for k in ('lower_depth','upper_depth'))
            and all(f.get(k) in (0, 1) for k in ('upper', 'lower', 'lift'))
            and all(isinstance(f.get(r), dict)
                    and all(type(f[r].get(k)) is bool for k in ('alive','upper','lower','riding','ground'))
                    and all(number(f[r].get(k)) for k in ('x','y','vy')) for r in ROLES))


class LiftTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.paid = set()
        self.previous = self.trip = None

    def advance(self, frames, expected, step, failed):
        events = []
        attempts = missing = 0
        if len(frames) != expected or not frames:
            self.previous = self.trip = None
            return [], max(1, abs(expected-len(frames))), 0
        for f in frames:
            if not valid(f):
                missing += 1
                self.previous = self.trip = None
                continue
            prev, self.previous = self.previous, f
            if not prev or f['frame'] != prev['frame'] + 1:
                missing += int(prev is not None)
                self.trip = None
                continue
            if failed or not all(f[r]['alive'] and prev[r]['alive'] for r in ROLES):
                self.trip = None
                continue
            pressed = [k for k in ('lower','upper') if f[k]]
            operators = [(r,k) for r in ROLES for k in ('lower','upper') if f[r][k]]
            if self.trip is None:
                # A new, exclusive rising edge at the top. No late attribution.
                if (len(pressed) != 1 or len(operators) != 1 or operators[0][1] != pressed[0]
                        or not f['lift'] or prev['lift'] or prev['upper'] or prev['lower']
                        or abs(prev['y']-400)>2):
                    continue
                helper, key = operators[0]
                rider = ROLES[1-ROLES.index(helper)]
                if (30,rider) in self.paid or prev[rider]['riding'] or f[rider]['riding']:
                    continue
                attempts += 1
                self.trip = dict(helper=helper, beneficiary=rider, button=22 if key=='lower' else 20,
                                 platform=30, contact_streak=0, pressed_frame=f['frame'])
            t = self.trip
            key = 'lower' if t['button']==22 else 'upper'
            rider = t['beneficiary']
            a = f[rider]
            # Spring return can lag physical release. Reject any competing contact.
            if (any(pair != (t['helper'],key) for pair in operators)
                    or any(k != key for k in pressed) or bool(pressed) != bool(f['lift'])
                    or abs(f['y']-prev['y'])>2):
                self.trip = None
                continue
            # A foot can leave before the spring crosses the switch threshold.
            # Verify the release itself from strictly decreasing displacement,
            # with uninterrupted support and no new operator or re-press.
            if 'spring_frame' in t and 'released_frame' not in t:
                if (operators or not a['riding'] or (pressed and f[key+'_depth']<=0)
                        or f['frame']-t['spring_frame']>12
                        or f[key+'_depth'] >= prev[key+'_depth']):
                    self.trip = None
                    continue
                if pressed:
                    continue
            if pressed:
                if 'released_frame' in t:
                    self.trip = None
                    continue
                # The moving button can separate from the foot during initial
                # compression. Require physical depression throughout, and a
                # continuous verified hold before boarding through release.
                if 'boarded_frame' in t and not operators:
                    if (not a['riding'] or f[key+'_depth']<=0
                            or f[key+'_depth']>=prev[key+'_depth']):
                        self.trip = None
                    else:
                        t['spring_frame'] = f['frame']
                    continue
                t['contact_streak'] = t['contact_streak'] + 1 if operators else 0
                if f[key+'_depth'] <= 0 or (not operators and f['y'] >= 490):
                    self.trip = None
                elif a['riding']:
                    if f['y'] < 490 or t['contact_streak'] < 30:
                        self.trip = None
                    else:
                        t.setdefault('boarded_frame', f['frame'])
                elif 'boarded_frame' in t:
                    self.trip = None
                continue
            if 'boarded_frame' not in t:
                self.trip = None
                continue
            if 'released_frame' not in t:
                t.update(released_frame=f['frame'], start_y=prev['y'], rider_y=prev[rider]['y'])
            if 'top_frame' not in t:
                if (not a['riding'] or f['y'] > prev['y']+.5
                        or abs((prev[rider]['y']-a['y'])-(prev['y']-f['y']))>2
                        or f['frame']-t['released_frame']>150):
                    self.trip = None
                elif f['y'] <= 402 and min(t['start_y']-f['y'],t['rider_y']-a['y'])>=88:
                    t['top_frame'] = f['frame']
                continue
            if a['y']>355 or f['frame']-t['top_frame']>180:
                self.trip = None
            elif (not a['riding'] and a['ground'] and 928<=a['x']<=1072
                  and 312<=a['y']<=322 and abs(a['vy'])<10):
                events.append(dict(t, step=step, frame=f['frame']))
                self.paid.add((30,rider))
                self.trip = None
        return events, missing, attempts

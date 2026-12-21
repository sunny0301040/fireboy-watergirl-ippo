import math
import unittest
from collections import Counter

from .doors import DoorScore
from .train import schedule


def frame(a=0., b=0., opened=(False, False)):
    return dict(fire=dict(current_fraction=3+a, is_up=opened[0]),
                water=dict(current_fraction=25+b, is_up=opened[1]))


class OpeningTests(unittest.TestCase):
    def test_offsets_and_idle_noise(self):
        s = DoorScore(frame())
        s.observe(frame(.42, .42))
        self.assertEqual(s.total, 0.)
        s.observe(frame(10.5, 10.5))
        self.assertEqual(s.best, [.45, .45])
        with self.assertRaises(ValueError):
            s.observe(frame(math.nan))

    def test_open_together_not_apart(self):
        s = DoorScore(frame())
        s.observe(frame(21, 0, (True, False)))
        s.observe(frame(0, 21, (False, True)))
        self.assertEqual(s.total, 2.)
        s.observe(frame(21, 21, (True, True)))
        self.assertEqual(s.total, 6.)
        s.observe(frame())
        self.assertEqual(s.total, 4.5)
        for _ in range(8):
            s.observe(frame(21, 21, (True, True)))
            s.observe(frame())
        self.assertEqual(s.total, 4.5)

    def test_telescoping_and_control(self):
        for variant in ('control', 'opening'):
            s = DoorScore(frame())
            total, last = 0., 0.
            for i, (a, b, original) in enumerate(((21,0,2.),(0,21,4.),(21,21,5.),(0,0,5.))):
                s.observe(frame(a,b,(a==21,b==21)), success=i==3)
                row = dict(team_return=original+50, doors=original) if i==3 else None
                result = dict(reward=original-last+(50 if i==3 else 0), episode=row)
                s.replace(result, original, variant)
                total += result['reward']
                last = original
            self.assertEqual(total, 56. if variant=='opening' else 55.)
            self.assertEqual(row['team_return'], total)
            self.assertEqual(row['doors'], total-50)

    def test_stale_terminal(self):
        s = DoorScore(frame())
        s.observe(frame(21,21,(True,True)), death=True)
        self.assertEqual(s.total, 0.)
        s.observe(frame(), success=True)
        self.assertEqual(s.total, 6.)

    def test_equal_coverage(self):
        progress = {str(i):i/36 for i in range(36)}
        plan = schedule(list(progress), progress)
        counts = Counter(level for block in plan for level in block)
        self.assertEqual(counts, {str(i):3 if i>=30 else 1 for i in range(36)})
        self.assertTrue(all(len(set(block))==6 for block in plan))

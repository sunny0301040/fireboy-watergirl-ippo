import math
import unittest

from .reward import Frame, Progress, MAX_SHAPING, WIN, PARTS
from .train import weight


def frame(fire=100, water=100, doors=(False, False)):
    return Frame((fire, water), doors, ((0, 0), (200, 200)))


class RewardTests(unittest.TestCase):
    def test_loop_cannot_farm_clipped_progress(self):
        p = Progress(frame())
        for d in (97, 94, 100):
            p.advance(frame(d))
        for _ in range(10):
            self.assertAlmostEqual(sum(p.advance(frame(d)) for d in (97, 94, 100)), -.006)
        self.assertAlmostEqual(p.total['route'], .24)

    def test_simultaneous_progress_and_single_door_hold(self):
        p = Progress(frame())
        p.advance(frame(0, 100, (True, False)))
        p.advance(frame(100, 0, (False, True)))
        self.assertEqual(p.total['together'], 0)
        self.assertEqual(p.total['doors'], 4)
        for _ in range(9):
            p.advance(frame(0, 0, (True, True)))
        self.assertEqual(p.total['together'], 6)
        self.assertEqual(p.total['doors'], 6)
        self.assertAlmostEqual(p.advance(frame(0, 0, (True, True))), -.002)

    def test_partner_only_and_expiry(self):
        p = Progress(frame())
        event = dict(devices=[dict(id=1, anchor_position=dict(x=0, y=0))], new_ids=[1])
        p.advance(frame(), **event)
        p.advance(frame(95, 99), **event)
        self.assertEqual(p.total['assist'], 0)
        p.advance(frame(95, 97))
        self.assertEqual(p.total['assist'], 2.5)
        p.advance(frame(90, 90), **event)
        self.assertEqual(p.total['switches'], .5)
        self.assertEqual(p.total['assist'], 2.5)
        p = Progress(frame())
        p.advance(frame(), **event)
        for _ in range(40):
            p.advance(frame())
        p.advance(frame(95, 96))
        self.assertEqual(p.total['assist'], 0)

    def test_bounds_and_terminals(self):
        p = Progress(frame())
        rewards = [p.advance(frame(100-i, 100-i, (True, True)), new_gems=1, new_ids=[i],
                             devices=[dict(id=i, anchor_position=dict(x=0, y=0))]) for i in range(101)]
        self.assertAlmostEqual(sum(p.total[k] for k in PARTS if k not in ('time', 'outcome')), MAX_SHAPING)
        self.assertAlmostEqual(sum(rewards), sum(p.total.values()))
        self.assertAlmostEqual(p.advance(frame(), success=True), WIN-.002)
        self.assertGreater(WIN - 2000*.002, MAX_SHAPING)
        self.assertAlmostEqual(Progress(frame()).advance(frame(), death=True), -5.002)

    def test_stall_and_missing_distance(self):
        p = Progress(frame())
        for _ in range(400):
            p.advance(frame(math.inf, math.inf))
        self.assertTrue(p.stalled(400))
        self.assertFalse(p.stalled(0))
        p.advance(frame(99))
        self.assertFalse(p.stalled(400))

    def test_training_sampler(self):
        self.assertGreater(weight(.9, 0.), weight(.1, 0.))
        self.assertGreater(weight(.9, 0.), weight(.9, 1.))
        self.assertGreaterEqual(weight(0., 1.), 1.)

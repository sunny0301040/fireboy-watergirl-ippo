import unittest
from pathlib import Path

from team_ippo.reward import Frame, Progress, MAX_SHAPING, WIN
from workflow_utils import HERE
from .practice import PracticeProgress
from .train import schedule, START, END, BLOCK, MILESTONES, FAMILIAR, read
from .assess import batches, screen_jobs, scores, rank


def frame(x):
    return Frame((100,100), (False,False), ((x,0), (-500,0)))


DEVICES = [dict(id=i, anchor_position=dict(x=350, y=0)) for i in range(5)]


class TestPractice(unittest.TestCase):
    def test_no_return_bonus_or_retrigger(self):
        p = PracticeProgress(frame(0), DEVICES, {0})
        self.assertAlmostEqual(p.advance(frame(350)), .998)
        self.assertAlmostEqual(p.advance(frame(0)), -.002)
        self.assertAlmostEqual(p.advance(frame(350)), -.002)
        activation = dict(devices=DEVICES, new_ids=[0])
        self.assertAlmostEqual(p.advance(frame(350), **activation), 1.998)
        self.assertAlmostEqual(p.advance(frame(350), **activation), -.002)

    def test_both_caps_and_accounting(self):
        p = PracticeProgress(frame(0), DEVICES, range(5))
        total = p.advance(frame(350))
        total += p.advance(frame(350), devices=DEVICES, new_ids=range(5))
        self.assertAlmostEqual(p.total['approach'], 2.)
        self.assertAlmostEqual(p.total['activation'], 3.)
        self.assertAlmostEqual(sum(p.total.values()), total)
        self.assertLess(MAX_SHAPING + 5, WIN - .002 * 2000)

    def test_no_false_credits(self):
        for kw in ({'death':True},{'success':True}):
            p = PracticeProgress(frame(0), DEVICES, range(5))
            self.assertAlmostEqual(p.advance(frame(350),devices=DEVICES,new_ids=[1],**kw),
                                   Progress(frame(0)).advance(frame(350),**kw))
        p = PracticeProgress(frame(0), DEVICES, [])
        self.assertAlmostEqual(p.advance(frame(350)), -.002)
        p = PracticeProgress(frame(350), DEVICES, range(5))
        self.assertAlmostEqual(p.advance(frame(350)), -.002)

    def test_training_and_selection(self):
        split = read(HERE/'level_sets.json')
        plan = schedule()
        self.assertEqual(END-START, len(plan)*BLOCK)
        self.assertEqual(MILESTONES[-1], len(plan))
        for b in plan:
            self.assertTrue({Path(f).stem[7:] for f in b['levels']}.intersection(FAMILIAR))
            self.assertLessEqual(set(b['levels']), set(split['train']))
        jobs = list(screen_jobs({'k':None}, Path()))
        self.assertLessEqual({j[1] for j in jobs}, set(split['train']))
        selection = {s for j in jobs for s in range(j[3], j[3]+j[2])}
        self.assertEqual(len(selection), 20)
        for group in ('diagnostics','validation'):
            matched = batches(Path(), {'k':None}, group)
            seeds = {s for j in matched for s in range(j[3], j[3]+j[2])}
            self.assertEqual(len(seeds), 48)
            self.assertTrue(selection.isdisjoint(seeds))
            self.assertTrue(set(split['test']).isdisjoint(j[1] for j in matched))

    def test_ranking_by_clears(self):
        row = dict(level='forest_16.json',episode_steps=100,reason='win',success=1,
                   progress=1.,joint_progress=1.,gems_collected=0)
        win = dict(row,level='forest_07.json')
        late = dict(row,reason='timeout',success=0,episode_steps=2000)
        self.assertGreater(rank(scores([row,win])),rank(scores([late,win])))
        self.assertGreater(rank(scores([row,win,late])),rank(scores([win,win,late])))

    def test_consolidation_is_separate(self):
        from collections import Counter
        from .consolidate import plan
        levels = [p for b in plan() for p in b['levels']]
        self.assertEqual(Counter(Path(p).stem[7:] for p in levels),
                         {'06_1':3, '26':3, '07':6, '12':6})
        self.assertFalse(set(levels).intersection(read(HERE/'level_sets.json')['heldout']))
        self.assertEqual(BLOCK*len(plan()),36864)

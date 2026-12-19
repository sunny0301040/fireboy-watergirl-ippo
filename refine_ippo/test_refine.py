import unittest

from .assess import SCREEN, ranking, comparison
from .train import BLOCK, END, PLAN, ROLLOUT, START, LENGTH, schedule


def trial(seed, success, steps):
    return dict(level='train', seed=seed, success=success, episode_steps=steps,
                reason='win' if success else 'death', progress=.5, joint_progress=.4, gems_collected=0)


class RefineTests(unittest.TestCase):
    def test_plan(self):
        maps=schedule()
        selected={f for row in maps for f in row}
        self.assertEqual(len(selected),8)
        self.assertTrue(all(f'forest/levels/forest_{k}.json' in selected for k in SCREEN))
        self.assertEqual(LENGTH%ROLLOUT,0)
        self.assertEqual(BLOCK*len(PLAN),END-START)
        self.assertEqual(sum(len(row)*LENGTH for row in maps),73_728)

    def test_win_priority_and_tiebreak(self):
        self.assertGreater(ranking([trial(0,1,2000)]), ranking([trial(0,0,1)]))
        self.assertEqual(ranking([trial(0,0,2000)]),ranking([trial(0,0,1)]))
        self.assertGreater(ranking([trial(0,1,20)]), ranking([trial(0,1,200)]))

    def test_matched_seeds(self):
        before=[trial(8,0,50),trial(5,1,500)]
        after=[trial(5,0,50),trial(8,1,500)]
        stats=comparison(before,after)
        self.assertEqual((stats['gained'],stats['lost']),(1,1))
        with self.assertRaises(ValueError):
            comparison(before,[trial(8,0,50),trial(7,1,500)])

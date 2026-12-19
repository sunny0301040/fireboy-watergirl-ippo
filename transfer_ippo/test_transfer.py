import unittest
from collections import defaultdict

import numpy as np

from features import egocentric_names
from .assess import rank, screen_jobs
from .mirror import ACTION, flip
from .train import FAMILIAR, BLOCK, MILESTONES, START, END, RESERVE, schedule
from pathlib import Path


class TransferTests(unittest.TestCase):
    def test_inverse(self):
        obs={'fireboy':np.linspace(-1.,1.,354,dtype=np.float32)}
        self.assertTrue(np.array_equal(flip(flip(obs))['fireboy'],obs['fireboy']))
        self.assertEqual(tuple(ACTION[i] for i in ACTION),tuple(range(6)))
        self.assertEqual(ACTION,(0,2,1,3,5,4))

    def test_horizontal_components(self):
        names=egocentric_names()
        x=np.arange(len(names),dtype=np.float32)+1
        y=flip({'watergirl':x})['watergirl']
        for i,name in enumerate(names):
            if name.endswith(('.dx','.vx','.waypoint_dx')):
                self.assertEqual(y[i],-x[i])
            elif not name.startswith(('ray_','tile_')):
                self.assertEqual(y[i],x[i])
        for a,b in [('tile_0_-4','tile_0_4'),('ray_left','ray_right'),('ray_down_left','ray_down_right'),
                    ('ray_up_right','ray_up_left'),('ray_up','ray_up')]:
            self.assertEqual(y[names.index(a+'.solid')],x[names.index(b+'.solid')])

    def test_split_and_budget(self):
        plan=schedule()
        self.assertEqual(plan,schedule())
        maps=defaultdict(list)
        for block in plan:
            for i,level in enumerate(block['levels']):
                name=level.split('/')[-1][7:-5]
                maps[name].append(i==block['mirror'])
        self.assertEqual(len(maps),30)
        self.assertTrue(set(RESERVE).isdisjoint(maps))
        for name in FAMILIAR:
            self.assertEqual(len(maps[name]),3)
        self.assertTrue(all(not all(v) for v in maps.values() if len(v)>1))
        self.assertEqual(sum(sum(v) for v in maps.values()),MILESTONES[-1])
        self.assertEqual(END-START,len(plan)*BLOCK)

    def test_selection(self):
        jobs=list(screen_jobs(Path('.'),{'test_model': Path('model.pt')}))
        seeds = [seed for _,_,n,first,_ in jobs for seed in range(first,first+n)]
        self.assertEqual(len(seeds),24)
        self.assertEqual(len(set(seeds)),24)
        self.assertTrue(set(seeds).isdisjoint(range(32000,33030)))
        def key(new,all_wins,deaths,joint):
            return rank(dict(reserve=dict(wins=new,deaths=deaths,mean_joint_progress=joint),
                             all=dict(wins=all_wins)))
        self.assertGreater(key(1,7,3,.2),key(0,11,0,.9))
        self.assertGreater(key(0,9,2,.2),key(0,7,0,.9))
        self.assertGreater(key(0,9,0,.2),key(0,9,2,.9))

    def test_mixed_batch_composition(self):
        batches=schedule(True)
        self.assertEqual(len(batches),6)
        for row in batches:
            codes={Path(p).stem.removeprefix('forest_') for p in row['levels']}
            self.assertEqual(len(codes.intersection(FAMILIAR)),2)
            self.assertFalse(codes.intersection(RESERVE))
            self.assertIsNone(row['mirror'])

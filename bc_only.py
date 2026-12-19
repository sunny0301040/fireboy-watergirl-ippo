"""Behaviour cloning only: fit fresh actors to level demonstrations and save a checkpoint, with no RL.

Usage: python bc_only.py DEMO.npz|DIR ... [--updates 1000] [--seed 2029] [--max-steps 1200]

The actors start from a random initialisation (critics stay untrained) and get the same minibatch cross-entropy
as train_levels.py --bc-pretrain-updates. The checkpoint (ippo_levels_run_*/checkpoints/step_000000000_u00000_bc_only.pt)
loads like any other in evaluate_levels.py; run_config.max_steps sets its evaluation limit, and demonstrations
are cut to that limit as in training.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from features import egocentric_names
from ippo_core import IndependentPPO, ROLES
from level_demos import Demonstrations
from workflow_utils import new_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('demos', nargs='+', type=Path)
    parser.add_argument('--updates', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=2029)
    parser.add_argument('--max-steps', type=int, default=1200)
    args = parser.parse_args()
    torch.set_num_threads(1);random.seed(args.seed);np.random.seed(args.seed % (2**32));torch.manual_seed(args.seed)
    names = egocentric_names()
    pair = IndependentPPO(len(names), names)
    demos = Demonstrations(args.demos, names, max_steps=args.max_steps)
    print(f'Demonstrations: {len(demos.episodes)} episodes, {demos.size} steps per role', flush=True)
    fit = demos.pretrain(pair, args.updates)
    print('BC accuracy:', {r: f"{fit['before'][r]['accuracy']:.2f} -> {fit['after'][r]['accuracy']:.2f}" for r in ROLES}, flush=True)
    out = new_directory('ippo_levels_run')
    run_config = {'trainer': 'bc_only.py', 'demos': [str(p) for p in args.demos], 'updates': args.updates, 'seed': args.seed,
                  'max_steps': args.max_steps, 'observation': 'ego', 'run_directory': str(out.resolve()),
                  'demonstrations': demos.summary(), 'bc_pretrain': fit}
    path = pair.save(out / 'checkpoints' / 'step_000000000_u00000_bc_only.pt', steps=0, updates=0, run_config=run_config)
    (out / 'config.json').write_text(json.dumps(run_config, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Checkpoint:', path.resolve(), flush=True)


if __name__ == '__main__':
    main()

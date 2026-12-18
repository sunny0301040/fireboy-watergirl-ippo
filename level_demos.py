"""Behaviour cloning from record_demo.py files for train_levels.py.

Each .npz file holds one episode of one level: both roles' ego observations and the actions taken.
Before PPO, each actor is fitted to its role's demonstrated actions (cross-entropy, --bc-pretrain-updates
minibatches). During PPO the same cross-entropy, on a fresh random batch of demonstrations, is added to
every minibatch with weight --bc-coef, so the demonstrated behaviour is not simply washed out by RL.
Only successful episodes are used unless include_failed. With max_steps, steps past the training episode limit
are dropped and the steps-remaining feature is recomputed for that limit, so demonstrations recorded with another
limit match what the policy sees in training.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ippo_core import ROLES


def demo_files(paths):
    files = []
    for path in map(Path, paths):
        files += sorted(path.glob('*.npz')) if path.is_dir() else [path]
    if not files:raise ValueError('No demonstration files found.')
    return files


class Demonstrations:
    def __init__(self, paths, feature_names, include_failed=False, max_steps=None):
        obs_dim = len(feature_names);remaining = list(feature_names).index('steps_remaining_fraction')
        obs = {r: [] for r in ROLES};actions = {r: [] for r in ROLES};self.episodes = [];self.skipped = []
        for file in demo_files(paths):
            with np.load(file) as data:
                meta = json.loads(str(data['meta']))
                if meta.get('schema_version') != 'firewater.level_demo.v1':raise ValueError(f'{file} is not a record_demo.py file.')
                if meta['feature_count'] != obs_dim:raise ValueError(f'{file} has {meta["feature_count"]} features, the model {obs_dim}.')
                if not meta['success'] and not include_failed:
                    self.skipped.append(str(file));continue
                n = meta['steps'] if max_steps is None else min(meta['steps'], max_steps)
                for r in ROLES:
                    o = data[f'{r}_obs'][:n].copy()
                    if max_steps is not None:o[:, remaining] = np.maximum(0., 1 - np.arange(n) / max_steps)
                    obs[r].append(o);actions[r].append(data[f'{r}_actions'][:n].astype(np.int64))
                self.episodes.append({'file': str(file), 'level': Path(meta['level_file']).stem, 'steps': n, 'recorded_steps': meta['steps'],
                                      'recorded_max_steps': meta['max_steps'], 'success': meta['success']})
        if not self.episodes:raise ValueError('No usable demonstrations (only failed episodes; see include_failed).')
        self.obs = {r: torch.as_tensor(np.concatenate(obs[r])) for r in ROLES}
        self.actions = {r: torch.as_tensor(np.concatenate(actions[r])) for r in ROLES}
        self.size = len(self.actions[ROLES[0]])

    def summary(self):
        counts = {r: np.bincount(self.actions[r].numpy(), minlength=6).tolist() for r in ROLES}
        return {'episodes': self.episodes, 'skipped_failed': self.skipped, 'steps': self.size, 'action_counts': counts}

    def anchors(self, batch=256):
        """Per-role objects whose loss(actor) is the cross-entropy on a random batch (ippo_core.update_policy's anchor)."""
        return {r: _RoleLoss(self.obs[r], self.actions[r], batch) for r in ROLES}

    def evaluate(self, pair):
        result = {}
        with torch.no_grad():
            for r in ROLES:
                logits = pair.models[r].actor(self.obs[r])
                result[r] = {'loss': float(F.cross_entropy(logits, self.actions[r])),
                             'accuracy': float((logits.argmax(1) == self.actions[r]).float().mean())}
        return result

    def pretrain(self, pair, updates, batch=256, lr=1e-3):
        """Fit both actors to the demonstrations; returns loss and accuracy before and after."""
        before = self.evaluate(pair)
        for r in ROLES:
            actor = pair.models[r].actor;optimizer = torch.optim.Adam(actor.parameters(), lr=lr)
            for _ in range(updates):
                rows = torch.randint(self.size, (min(batch, self.size),))
                loss = F.cross_entropy(actor(self.obs[r][rows]), self.actions[r][rows])
                if not torch.isfinite(loss):raise RuntimeError(f'Non-finite {r} demonstration loss.')
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        return {'updates': updates, 'before': before, 'after': self.evaluate(pair)}


class _RoleLoss:
    def __init__(self, obs, actions, batch):
        self.obs = obs;self.actions = actions;self.batch = batch

    def loss(self, actor):
        rows = torch.randint(len(self.actions), (min(self.batch, len(self.actions)),))
        return (F.cross_entropy(actor(self.obs[rows]), self.actions[rows]),)

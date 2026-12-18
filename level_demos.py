"""Behaviour cloning from record_demo.py files for train_levels.py.

Each .npz file holds one episode of one level: both roles' ego observations and the actions taken.
Before PPO, each actor is fitted to its role's demonstrated actions (cross-entropy, --bc-pretrain-updates
minibatches). During PPO the same cross-entropy, on a fresh random batch of demonstrations, is added to
every minibatch with weight --bc-coef, so the demonstrated behaviour is not simply washed out by RL.
Only successful episodes are used unless include_failed. With max_steps, steps past the training episode limit
are dropped and the steps-remaining feature is recomputed for that limit, so demonstrations recorded with another
limit match what the policy sees in training.

The model's feature names must match the file's (files from before feature names were stored count as ego). A file
whose names differ but that keeps its game snapshots (record_demo.py does since 2026-12-19) is encoded again for the
model's observation from those snapshots and the captured level in parsed_level/levels/.
"""
from __future__ import annotations
import json
from pathlib import Path
import zlib

import numpy as np
import torch
from torch.nn import functional as F

from features import egocentric_names, make_encoder, observation_of
from ippo_core import ROLES

LEVELS = Path(__file__).resolve().parent / 'parsed_level' / 'levels'


def reencode(data, meta, feature_names):
    """Observations for feature_names from the file's stored snapshots."""
    level = json.loads((LEVELS / (Path(meta['level_file']).stem + '.json')).read_text(encoding='utf-8-sig'))
    encoder = make_encoder(level, observation_of(feature_names))
    if list(encoder.names) != list(feature_names):raise ValueError('Cannot encode demonstrations for these features.')
    snapshots = json.loads(zlib.decompress(data['snapshots'].tobytes()))
    n = len(snapshots)
    return {r: np.stack([encoder.encode(s, r, max(0., 1 - i / meta['max_steps'])) for i, s in enumerate(snapshots)]) for r in ROLES}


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
                names = meta.get('feature_names') or egocentric_names()
                if meta['feature_count'] != len(names):raise ValueError(f'{file}: inconsistent feature count.')
                if not meta['success'] and not include_failed:
                    self.skipped.append(str(file));continue
                stored = {r: data[f'{r}_obs'] for r in ROLES}
                if list(names) != list(feature_names):
                    if 'snapshots' not in data:
                        raise ValueError(f'{file} was recorded with the {observation_of(names)} observation and keeps no snapshots; '
                                         f'replay it with record_demo.py --replay FILE --observation {observation_of(feature_names)}.')
                    stored = reencode(data, meta, feature_names)
                n = meta['steps'] if max_steps is None else min(meta['steps'], max_steps)
                for r in ROLES:
                    o = stored[r][:n].copy()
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

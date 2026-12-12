"""Teach the green-goo jump to an existing policy while keeping what it already does elsewhere.

Cloning the lift demonstrations again overwrote learned behaviour: the demonstrations leave out the
operator's wait beside lever 25, so the refitted operator walked back into the goo. Here the starting
policy first plays from lift practice starts and the original start. Each actor is then fitted to the
goo_demonstrations.py jumps (cross-entropy) and to the starting policy's own action distribution on
the recorded observations (KL). States in the corridor beside the goo, and a dying role's last steps,
are left out of the KL term. The same loss can stay active during PPO (see ippo_core.update_policy).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from features import ROLES

GOO_ZONE_X = (760., 1060.)
GOO_ZONE_Y = (560., 705.)
DEATH_STEPS = 12
EPISODE_STEPS = 400
FIT_UPDATES = 3000


class Anchor:
    """Demonstrated actions plus the starting policy's action probabilities for one role."""
    def __init__(self, demo_obs, demo_actions, keep_obs, keep_logp, device='cpu'):
        self.demo_obs = torch.as_tensor(demo_obs, dtype=torch.float32, device=device)
        self.demo_actions = torch.as_tensor(demo_actions, dtype=torch.long, device=device)
        self.keep_obs = torch.as_tensor(keep_obs, dtype=torch.float32, device=device)
        self.keep_logp = torch.as_tensor(keep_logp, dtype=torch.float32, device=device)

    def loss(self, actor, demo_batch=128, keep_batch=256):
        """(cross-entropy, KL(start || current)) on random batches; None uses every sample."""
        def pick(n, batch):
            return slice(None) if batch is None else torch.randint(n, (batch,), device=self.demo_obs.device)
        d, k = pick(len(self.demo_obs), demo_batch), pick(len(self.keep_obs), keep_batch)
        cross_entropy = F.cross_entropy(actor(self.demo_obs[d]), self.demo_actions[d])
        kl = F.kl_div(F.log_softmax(actor(self.keep_obs[k]), dim=1), self.keep_logp[k], log_target=True, reduction='batchmean')
        return cross_entropy, kl


def in_goo_zone(snapshot, role):
    p = snapshot['actors'][role]['body']['position']
    return GOO_ZONE_X[0] < p['x'] < GOO_ZONE_X[1] and GOO_ZONE_Y[0] < p['y'] < GOO_ZONE_Y[1]


def record_policy(pair, env, starts):
    """Play one episode per start (None is the original start); return each role's kept observations."""
    from workflow_utils import reset_episode
    kept = {role: [] for role in ROLES}
    deaths = 0
    for number, start in enumerate(starts, 1):
        observation, _ = reset_episode(env, start_actions=start)
        snapshot = env._last_live
        episode = {role: [] for role in ROLES}
        terminated = False
        for _ in range(EPISODE_STEPS):
            for role in ROLES:
                episode[role].append(None if in_goo_zone(snapshot, role) else
                                     np.array(observation[role], dtype=np.float32, copy=True))
            observation, _, terminated, truncated, info = env.step(pair.act(observation)[0])
            snapshot = info['snapshot']
            if terminated or truncated:
                break
        for role in ROLES:
            actor = snapshot['actors'][role]
            dead = terminated and (actor.get('alive') is not True or actor.get('is_dead'))
            kept[role].extend(o for o in (episode[role][:-DEATH_STEPS] if dead else episode[role]) if o is not None)
        deaths += bool(terminated)
        if number % 10 == 0:
            print(f'Recorded {number}/{len(starts)} episodes of the starting policy.', flush=True)
    return kept, deaths


def fit_with_preservation(pair, env, goo_path, starts):
    """Fit both actors in place; return ({role: Anchor}, metrics)."""
    from goo_demonstrations import goo_transitions
    started = time.perf_counter()
    kept, deaths = record_policy(pair, env, starts)
    demos = goo_transitions(env, goo_path)
    anchors, metrics = {}, {}
    for role in ROLES:
        actor = pair.models[role].actor
        keep_obs = torch.as_tensor(np.stack(kept[role]), device=pair.device)
        with torch.no_grad():
            keep_logp = F.log_softmax(actor(keep_obs), dim=1)
        observations, actions = zip(*demos[role])
        anchor = anchors[role] = Anchor(np.stack(observations), np.array(actions), keep_obs, keep_logp, pair.device)
        with torch.no_grad():
            before = anchor.loss(actor, None, None)
        optimizer = torch.optim.Adam(actor.parameters(), lr=1e-3)
        for _ in range(FIT_UPDATES):
            loss = sum(anchor.loss(actor))
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite {role} preservation loss.')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            after = anchor.loss(actor, None, None)
            accuracy = (actor(anchor.demo_obs).argmax(1) == anchor.demo_actions).float().mean()
        metrics[role] = {'goo_actions': len(actions), 'kept_observations': len(keep_obs),
                         'goo_cross_entropy_before': float(before[0]), 'goo_cross_entropy': float(after[0]),
                         'goo_accuracy': float(accuracy), 'kl_to_start': float(after[1])}
    return anchors, {'method': 'goo_cloning_with_policy_preservation', 'goo_demonstrations': str(goo_path),
                     'recorded_episodes': len(starts), 'recorded_deaths': deaths,
                     'seconds': time.perf_counter() - started, 'metrics': metrics}


def recording_starts(goo_path, archives, boundary_repeats=5, normal_episodes=6):
    """Lift starts in the archives, extra repeats of the demonstrations' block boundaries, original starts."""
    from goo_demonstrations import load_goo
    from lift_demonstrations import practice_starts
    starts = []
    for path in archives:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if data.get('source') == 'lift_demonstrations':
            starts += [(s['fireboy'], s['watergirl']) for s in data['starts']]
    if not starts:
        raise ValueError('--preserve-init needs a lift_demonstrations.py starts file in --explore-archive.')
    demos = [Path(d.replace('\\', '/')) for d in load_goo(goo_path)['demos']]
    starts += [(s['fireboy'], s['watergirl']) for s in practice_starts(demos)] * boundary_repeats
    return starts + [None] * normal_episodes

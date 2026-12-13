"""Teach the green-goo jump to an existing policy while keeping what it already does elsewhere.

Cloning the lift demonstrations again overwrote learned behaviour: the demonstrations leave out the
operator's wait beside lever 25, so the refitted operator walked back into the goo. Here the starting
policy first plays from lift practice starts and the original start. Each actor is then fitted to the
jumps of a goo_demonstrations.py or goo_takeover.py file (cross-entropy) and to the starting policy's
own action distribution on the recorded observations (KL). States beside the goo (corridor and left bank), the bottom lane past a role's own pool, and a dying role's last steps,
and every state once a role is up on the 480 level are left out of the KL term. Successful pool crossings from the original start are short, so they get
their own batch; otherwise they are about 2% of the recorded states and fade. The same loss can stay active during PPO (see ippo_core.update_policy).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from features import ROLES

GOO_ZONE_X = (600., 1060.)      # the corridor, the goo and its left bank, where roles used to wander back in
GOO_ZONE_Y = (555., 705.)
PAST_LIFT_X, PAST_LIFT_Y = 170., 470.   # the 480 level and above, right of platform 33
DEATH_STEPS = 12
EPISODE_STEPS = 400
FIT_UPDATES = 3000
OPENING_EPISODES = 60
OPENING_STEPS = 80


class Anchor:
    """Demonstrated actions plus the starting policy's action probabilities for one role."""
    def __init__(self, demo_obs, demo_actions, keep_obs, keep_logp, opening_obs, opening_logp, device='cpu'):
        self.demo_obs = torch.as_tensor(demo_obs, dtype=torch.float32, device=device)
        self.demo_actions = torch.as_tensor(demo_actions, dtype=torch.long, device=device)
        self.keep_obs = torch.as_tensor(keep_obs, dtype=torch.float32, device=device)
        self.keep_logp = torch.as_tensor(keep_logp, dtype=torch.float32, device=device)
        self.opening_obs = torch.as_tensor(opening_obs, dtype=torch.float32, device=device)
        self.opening_logp = torch.as_tensor(opening_logp, dtype=torch.float32, device=device)

    def loss(self, actor, demo_batch=128, keep_batch=256, opening_batch=128):
        """(goo cross-entropy, KL(start || current) elsewhere, the same KL during pool crossings) on random batches; None uses every sample."""
        def pick(n, batch):
            return slice(None) if batch is None else torch.randint(n, (batch,), device=self.demo_obs.device)
        def kl(observations, logp, rows):
            return F.kl_div(F.log_softmax(actor(observations[rows]), dim=1), logp[rows], log_target=True, reduction='batchmean')
        d = pick(len(self.demo_obs), demo_batch)
        cross_entropy = F.cross_entropy(actor(self.demo_obs[d]), self.demo_actions[d])
        return (cross_entropy, kl(self.keep_obs, self.keep_logp, pick(len(self.keep_obs), keep_batch)),
                kl(self.opening_obs, self.opening_logp, pick(len(self.opening_obs), opening_batch)))


def past_lift(snapshot):
    """True once either role stands on the 480 level or higher, right of platform 33 (after the lift)."""
    return any(snapshot['actors'][r]['body']['position']['y'] < PAST_LIFT_Y and snapshot['actors'][r]['body']['position']['x'] > PAST_LIFT_X
               for r in ROLES)


def in_goo_zone(snapshot, role):
    """Places whose old behaviour is not kept: beside the goo, the bottom lane between a role's own pool
    and the stairs (reached only after crossing that pool, where roles used to walk back in), and every
    state after the lift, where the climb and later routes are being taught."""
    from goo_takeover import near_pools
    p = snapshot['actors'][role]['body']['position']
    return ((GOO_ZONE_X[0] < p['x'] < GOO_ZONE_X[1] and GOO_ZONE_Y[0] < p['y'] < GOO_ZONE_Y[1])
            or near_pools(role, p['x'], p['y']) or past_lift(snapshot))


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


def record_openings(pair, env, episodes=OPENING_EPISODES):
    """Each role's observations from the original start up to its own successful pool crossing."""
    from workflow_utils import reset_episode
    kept, crossed = {role: [] for role in ROLES}, {role: 0 for role in ROLES}
    for _ in range(episodes):
        observation, _ = reset_episode(env)
        episode, done = {role: [] for role in ROLES}, set()
        for _ in range(OPENING_STEPS):
            for role in ROLES:
                if role not in done:
                    episode[role].append(np.array(observation[role], dtype=np.float32, copy=True))
            observation, _, terminated, truncated, info = env.step(pair.act(observation)[0])
            for role, flag in zip(ROLES, ('fireboy_water_crossed', 'watergirl_lava_crossed')):
                if info[flag] and role not in done:
                    done.add(role);crossed[role] += 1;kept[role].extend(episode[role])
            if terminated or truncated or len(done) == len(ROLES):
                break
    return kept, crossed


def fit_with_preservation(pair, env, goo_path, starts):
    """Fit both actors in place; return ({role: Anchor}, metrics)."""
    from goo_demonstrations import goo_transitions
    started = time.perf_counter()
    kept, deaths = record_policy(pair, env, starts)
    openings, crossed = record_openings(pair, env)
    print(f'Recorded pool crossings: {crossed} of {OPENING_EPISODES} episodes.', flush=True)
    demos = goo_transitions(env, goo_path)
    anchors, metrics = {}, {}
    for role in ROLES:
        actor = pair.models[role].actor
        keep_obs = torch.as_tensor(np.stack(kept[role]), device=pair.device)
        with torch.no_grad():
            keep_logp = F.log_softmax(actor(keep_obs), dim=1)
            opening_obs = torch.as_tensor(np.stack(openings[role]), device=pair.device)
            opening_logp = F.log_softmax(actor(opening_obs), dim=1)
        observations, actions = zip(*demos[role])
        anchor = anchors[role] = Anchor(np.stack(observations), np.array(actions), keep_obs, keep_logp,
                                        opening_obs, opening_logp, pair.device)
        with torch.no_grad():
            before = anchor.loss(actor, None, None, None)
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
            after = anchor.loss(actor, None, None, None)
            accuracy = (actor(anchor.demo_obs).argmax(1) == anchor.demo_actions).float().mean()
        metrics[role] = {'goo_actions': len(actions), 'kept_observations': len(keep_obs),
                         'goo_cross_entropy_before': float(before[0]), 'goo_cross_entropy': float(after[0]),
                         'goo_accuracy': float(accuracy), 'kl_to_start': float(after[1]),
                         'opening_observations': len(opening_obs), 'opening_kl_to_start': float(after[2])}
    return anchors, {'method': 'goo_cloning_with_policy_preservation', 'goo_demonstrations': [str(p) for p in goo_path] if isinstance(goo_path, (list, tuple)) else str(goo_path),
                     'recorded_episodes': len(starts), 'recorded_deaths': deaths,
                     'opening_episodes': OPENING_EPISODES, 'opening_crossings': crossed,
                     'seconds': time.perf_counter() - started, 'metrics': metrics}


def recording_starts(archives, boundary_repeats=5, normal_episodes=6):
    """Lift starts in the archives, extra repeats of the demonstrations' block boundaries, original starts."""
    from lift_demonstrations import practice_starts
    starts, demos = [], set()
    for path in archives:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if data.get('source') == 'lift_demonstrations':
            starts += [(s['fireboy'], s['watergirl']) for s in data['starts']]
            demos |= {s['demo'].replace('\\', '/') for s in data['starts']}
    if not starts:
        raise ValueError('--preserve-init needs a lift_demonstrations.py starts file in --explore-archive.')
    starts += [(s['fireboy'], s['watergirl']) for s in practice_starts(sorted(demos))] * boundary_repeats
    return starts + [None] * normal_episodes

"""Rollout collection for the frontier trainer: team_ippo.train.collect with scaled rewards and every result passed on.
A result's 'bonus' (the enabling credit, when the games add one) goes into that role's own reward only."""
from __future__ import annotations

from features import ROLES


def collect(pair, games, count, reward_scale, on_result):
    """Gather count joint transitions from all games; on_result(worker, offset, result) sees each step's result
    (episode row, visited-cell report and restart outcome) before the next action is sent."""
    from ippo_core import Rollout
    buffers = [{role: Rollout(count, games.size) for role in ROLES} for _ in games.observations]
    pending = {}
    taken = 0

    def send(i):
        obs = games.observations[i]
        pending[i] = obs, pair.act(obs)
        games.send(i, pending[i][1][0])

    for i in range(min(len(buffers), count)):
        send(i)
    while pending:
        for i, result in games.finished(list(pending)):
            obs, (actions, logp, values) = pending.pop(i)
            terminal = result['terminated']
            value = dict.fromkeys(ROLES, 0.) if terminal else pair.values(result['final_obs'])
            bonus = result.get('bonus') or {}
            for j, role in enumerate(ROLES):
                reward = reward_scale * (result['reward'] + bonus.get(role, 0.))
                buffers[i][role].add(obs[role], actions[j], logp[role], values[role], reward, value[role], terminal,
                                     result['truncated'])
            taken += 1
            on_result(i, taken, result)
            if taken + len(pending) < count:
                send(i)
    return {role: Rollout.concatenate([b[role] for b in buffers]) for role in ROLES}

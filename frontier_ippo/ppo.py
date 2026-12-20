"""PPO update for the frontier trainer.

The same clipped PPO as ippo_core.update_policy, with two changes:
- the actor's and the critic's gradients are clipped separately, so large value errors (a new discount or reward
  scale) cannot shrink the policy gradient through one shared norm;
- a critic-only phase trains just the value network while the policy stays fixed, for the first steps after the
  discount or reward scale changed.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ippo_core import compute_gae, flat_parameters

FIELDS = ('update', 'env_steps', 'rollout_steps', 'role', 'phase', 'policy_loss', 'value_loss', 'entropy', 'approx_kl',
          'clip_fraction', 'actor_grad_norm', 'critic_grad_norm', 'minibatches', 'early_stop', 'actor_parameter_change',
          'critic_parameter_change', 'explained_variance', 'return_mean')


def update_role(model, optimizer, rollout, cfg, device, critic_only=False):
    n = rollout.size
    if n < 2:
        raise ValueError('Need at least two transitions for a PPO update.')
    actor_before, critic_before = flat_parameters(model.actor), flat_parameters(model.critic)
    advantages, returns = compute_gae(rollout.rewards[:n], rollout.values[:n], rollout.next_values[:n],
                                      rollout.terminated[:n], rollout.truncated[:n], cfg.gamma, cfg.gae_lambda)
    variance = float(np.var(returns))
    explained = 1. - float(np.var(returns - rollout.values[:n])) / variance if variance > 1e-12 else 0.
    obs = torch.as_tensor(rollout.observations[:n], device=device)
    actions = torch.as_tensor(rollout.actions[:n], device=device)
    old_logp = torch.as_tensor(rollout.log_probs[:n], device=device)
    adv = torch.as_tensor(advantages, device=device)
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    targets = torch.as_tensor(returns, device=device)
    zero = torch.zeros((), device=device)
    logs, early_stop = [], False
    for _ in range(cfg.epochs):
        permutation = torch.randperm(n, device=device)
        for start in range(0, n, cfg.minibatch_size):
            index = permutation[start:start + cfg.minibatch_size]
            value_loss = .5 * (model.value(obs[index]) - targets[index]).square().mean()
            if critic_only:
                policy_loss = entropy = kl = clip_fraction = zero
                loss = cfg.value_coef * value_loss
            else:
                distribution = model.distribution(obs[index])
                logp = distribution.log_prob(actions[index])
                logratio = logp - old_logp[index]
                ratio = logratio.exp()
                policy_loss = torch.maximum(-adv[index] * ratio,
                                            -adv[index] * ratio.clamp(1 - cfg.clip_range, 1 + cfg.clip_range)).mean()
                entropy = distribution.entropy().mean()
                with torch.no_grad():
                    kl = ((ratio - 1) - logratio).mean()
                    clip_fraction = ((ratio - 1).abs() > cfg.clip_range).float().mean()
                if kl.item() > 1.5 * cfg.target_kl:
                    early_stop = True
                    break
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite PPO loss.')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            actor_norm = 0. if critic_only else float(nn.utils.clip_grad_norm_(model.actor.parameters(), cfg.max_grad_norm,
                                                                                error_if_nonfinite=True))
            critic_norm = float(nn.utils.clip_grad_norm_(model.critic.parameters(), cfg.max_grad_norm, error_if_nonfinite=True))
            optimizer.step()
            logs.append(dict(policy_loss=policy_loss.item(), value_loss=value_loss.item(), entropy=entropy.item(),
                             approx_kl=kl.item(), clip_fraction=clip_fraction.item(), actor_grad_norm=actor_norm,
                             critic_grad_norm=critic_norm))
        if early_stop:
            break
    if not logs:
        raise RuntimeError('No minibatch update completed.')
    result = {k: float(np.mean([r[k] for r in logs])) for k in logs[0]}
    result.update(phase='critic' if critic_only else 'ppo', minibatches=len(logs), early_stop=early_stop,
                  actor_parameter_change=float((flat_parameters(model.actor) - actor_before).norm()),
                  critic_parameter_change=float((flat_parameters(model.critic) - critic_before).norm()),
                  explained_variance=explained, return_mean=float(np.mean(returns)))
    return result


def update(pair, rollouts, critic_only=False):
    if len({r.size for r in rollouts.values()}) != 1:
        raise RuntimeError('Agent rollout lengths differ.')
    return {role: update_role(pair.models[role], pair.optimizers[role], rollouts[role], pair.cfg, pair.device, critic_only)
            for role in pair.models}

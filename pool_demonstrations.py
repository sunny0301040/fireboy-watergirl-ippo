"""Initialize one actor from successful pool crossings in the original level."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch.nn import functional as F

from features import ROLES

IDLE = 0
RIGHT = 2
RIGHT_JUMP = 5
APPROACH_ACTIONS = {
    'fireboy': (RIGHT,) * 21,
    'watergirl': (RIGHT,) * 11 + (IDLE,) * 4 + (RIGHT,) * 4,
}
CROSSING_EVENTS = {
    'fireboy': 'new_fireboy_water_crossing',
    'watergirl': 'new_watergirl_lava_crossing',
}
MAX_EPISODE_STEPS = 36
MAX_ACTOR_UPDATES = 600
CONFIDENCE_TARGET = 0.98


def collect_crossing(env, pair, *, seed, deterministic, role='fireboy'):
    observation, reset_info = env.reset(seed=seed)
    if reset_info.get('start_mode') != 'normal':
        raise RuntimeError('Water-crossing demonstrations require the original start positions.')

    role_index = ROLES.index(role)
    approach = APPROACH_ACTIONS[role]
    trajectory = []
    for step in range(MAX_EPISODE_STEPS):
        expert_action = approach[step] if step < len(approach) else RIGHT_JUMP
        actions, _, _ = pair.act(observation, deterministic=deterministic)
        joint_actions = list(actions)
        joint_actions[role_index] = expert_action
        trajectory.append((np.array(observation[role], dtype=np.float32, copy=True), expert_action))
        observation, _, terminated, truncated, info = env.step(tuple(joint_actions))
        if info[CROSSING_EVENTS[role]]:
            return trajectory, True
        if terminated or truncated:
            break
    return trajectory, False


def fit_crossing_actions(pair, transitions, *, role='fireboy'):
    states, actions = zip(*transitions)
    inputs = torch.as_tensor(np.stack(states), device=pair.device)
    targets = torch.as_tensor(actions, dtype=torch.long, device=pair.device)
    actor = pair.models[role].actor
    optimizer = torch.optim.Adam(actor.parameters(), lr=3e-3)
    updates = 0

    for _ in range(MAX_ACTOR_UPDATES):
        logits = actor(inputs)
        loss = F.cross_entropy(logits, targets)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Non-finite {role} demonstration loss.')
        confidence = logits.detach().softmax(dim=1).gather(1, targets[:, None])
        if confidence.min().item() >= CONFIDENCE_TARGET:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        updates += 1

    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        logits = actor(inputs)
        confidence = logits.softmax(dim=1).gather(1, targets[:, None])
        return {
            'actor_updates': updates,
            'loss': float(F.cross_entropy(logits, targets)),
            'accuracy': float((logits.argmax(dim=1) == targets).float().mean()),
            'minimum_confidence': float(confidence.min()),
        }


def pretrain_pool_crossing(pair, env, *, role, demonstration_episodes, seed):
    """Collect successful native crossings and supervise the chosen actor."""
    if demonstration_episodes < 1:
        raise ValueError('Request at least one crossing demonstration episode.')

    partner = ROLES[1 - ROLES.index(role)]
    started = time.perf_counter()
    attempt_limit = max(8, 4 * demonstration_episodes)
    successful_attempts = []
    transitions = []
    attempted_transitions = 0
    cuda_devices = [pair.device] if pair.device.type == 'cuda' else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(seed)
        if cuda_devices:
            with torch.cuda.device(pair.device):
                torch.cuda.manual_seed(seed)

        for attempt in range(1, attempt_limit + 1):
            deterministic = attempt % 2 == 1
            trajectory, crossed = collect_crossing(env, pair, seed=seed + attempt - 1,
                deterministic=deterministic, role=role)
            attempted_transitions += len(trajectory)
            if not crossed:
                continue
            successful_attempts.append({'attempt': attempt, 'steps': len(trajectory),
                f'{partner}_policy': 'argmax' if deterministic else 'sample'})
            transitions.extend(trajectory)
            if len(successful_attempts) >= demonstration_episodes:
                break

    if not transitions:
        raise RuntimeError(f'No {role} pool crossing succeeded in {attempt} demonstration attempts.')

    fitting_started = time.perf_counter()
    print(f'{role} crossing demonstrations {len(successful_attempts)}/{attempt}; fitting {len(transitions)} actions.',
        flush=True)
    metrics = fit_crossing_actions(pair, transitions, role=role)
    ended = time.perf_counter()
    return {
        'method': 'behavior_cloning',
        'role': role,
        'requested_episodes': demonstration_episodes,
        'attempt_limit': attempt_limit,
        'attempted_episodes': attempt,
        'successful_episodes': len(successful_attempts),
        'attempted_transitions': attempted_transitions,
        'demonstration_transitions': len(transitions),
        'successful_attempts': successful_attempts,
        'approach_steps': len(APPROACH_ACTIONS[role]),
        'approach_actions': list(APPROACH_ACTIONS[role]),
        'max_episode_steps': MAX_EPISODE_STEPS,
        'confidence_target': CONFIDENCE_TARGET,
        'collection_seconds': fitting_started - started,
        'fitting_seconds': ended - fitting_started,
        **metrics,
    }


def pretrain_fireboy_crossing(pair, env, *, demonstration_episodes, seed):
    return pretrain_pool_crossing(pair, env, role='fireboy',
        demonstration_episodes=demonstration_episodes, seed=seed)

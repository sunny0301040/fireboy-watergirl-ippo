"""ego_obs_v2 in train_levels.py and evaluate_levels.py processes (python -m ego_obs_v2.train_levels / .evaluate_levels).

install() changes these names in the running process only (no file is changed):
  firewater_env.FirewaterEnv     LiveEgoEnv: workflow_utils.game_environment builds it for every game;
  mirror.mirror_name             the ego3 angle, turn and air stream across inputs change sign in a mirrored
                                 episode, as offsets do (dir.dx and gap.dx already do: their names end in dx);
  features.observation_names     'ego3' gives LiveEgoEncoder's 468 names (features.observation_of follows), so
                                 evaluate_levels.py recognises a checkpoint with them and mirrors them;
  ippo_core.IndependentPPO       CarryingPPO, whose load() carries an ego3 checkpoint with fewer inputs (features.py's
                                 436, or an earlier ego_obs_v2's) over to the 468 (carry below); every other
                                 checkpoint loads unchanged.
Call it at module top level before importing train_levels or evaluate_levels (they bind IndependentPPO and
observation_of when imported); vector_env's spawned workers import the main module, so they install it too.

carry(pair, flip_travel): the same networks for the 468 inputs. The first layers' weights are copied by input name
(ippo_core.IndependentPPO.copy_weights_from) and the inputs the checkpoint did not have (the 12 angle and 20 air stream
inputs for features.py's ego3) start at 0, so the policy and values do not change until they are trained. A features.py ego3 checkpoint's travel.dx/dy weights are negated: its travel was properties
dx, dy / 8 whatever the state, and ego_obs_v2's is where the platform goes if its state flips, which for a platform
resting in state 0 (most of them, most of the time) is exactly the negative, so on those the old policy sees what it
learned. Adam's moments follow the same columns (new inputs: first moment 0, second moment the row's mean, so their
first steps are not larger than the others'), and its step counts, the learning rate and the checkpoint's step count
are kept, so --resume goes on from where the run stopped. The random generators are left as load() restored them.
"""
from __future__ import annotations

import random
import re

import torch

from .encoder import observation_names as live_names

NEGATED = re.compile(r'device_near\d+\.(angle|turn)|wind_near\d+\.across')
TRAVEL = ('.travel.dx', '.travel.dy')
_original = {}


def mirror_name(name):
    if NEGATED.fullmatch(name):
        return name, -1.
    return _original['mirror_name'](name)


def observation_names(observation):
    return live_names(observation) if observation == 'ego3' else _original['observation_names'](observation)


def carry_plan(feature_names, run_config):
    """None if the checkpoint loads as it is, else whether its travel weights are negated (features.py's travel).
    Carried over: every ego3 layout with fewer inputs than today's (features.py's 436 names, all of them, and only
    names today's ego3 has)."""
    from ego_obs_v2 import NAME
    from features import egocentric_names
    names = list(feature_names);today = live_names('ego3')
    if names == today or not set(egocentric_names(False, True)) <= set(names) <= set(today):
        return None  # ego, ego2 or today's ego3 names: nothing to carry over
    return (run_config or {}).get('observation_reader') != NAME


def carry(source, flip_travel):
    """source (an IndependentPPO with an earlier ego3 layout, see carry_plan) for LiveEgoEncoder's 468 names."""
    import ippo_core
    names = live_names('ego3');rng = torch.get_rng_state(), random.getstate()
    pair = type(source)(len(names), names, cfg=source.cfg, device=source.device)
    torch.set_rng_state(rng[0]);random.setstate(rng[1])  # building the new networks drew from them
    pair.copy_weights_from(source)
    old = {n: i for i, n in enumerate(source.feature_names)}
    columns = torch.tensor([old.get(n, -1) for n in names]);have = columns >= 0
    sign = torch.tensor([-1. if flip_travel and n.endswith(TRAVEL) else 1. for n in names])
    for role in ippo_core.ROLES:
        params = [k for k, _ in pair.models[role].named_parameters()]
        first = {k for k, p in pair.models[role].named_parameters() if k.endswith('0.weight') and p.shape[-1] == len(names)}
        with torch.no_grad():
            for k, p in pair.models[role].named_parameters():
                if k in first:p.mul_(sign.to(p.device))
        before = source.optimizers[role].state_dict();state = {}
        for i, k in enumerate(params):
            if i not in before['state']:continue
            entry = {key: value.clone() if torch.is_tensor(value) else value for key, value in before['state'][i].items()}
            if k in first:
                for key in ('exp_avg', 'exp_avg_sq'):
                    if key not in entry:continue
                    value = entry[key];new = value.new_zeros((value.shape[0], len(names)))
                    new[:, have] = value[:, columns[have]]
                    if key == 'exp_avg':new *= sign.to(new.device)
                    else:new[:, ~have] = value.mean(dim=1, keepdim=True)
                    entry[key] = new
            state[i] = entry
        after = pair.optimizers[role].state_dict()
        groups = [{**old_group, 'params': new_group['params']} for old_group, new_group in zip(before['param_groups'], after['param_groups'])]
        pair.optimizers[role].load_state_dict({'state': state, 'param_groups': groups})
    return pair


def _carrying_class(base):
    class CarryingPPO(base):
        """ippo_core.IndependentPPO whose load() carries features.py ego3 checkpoints over to ego_obs_v2's 468 inputs."""
        carried = []  # one entry per checkpoint carried over in this process

        @classmethod
        def load(cls, path, *, device='cpu', restore_rng=False):
            pair, data = super().load(path, device=device, restore_rng=restore_rng)
            flip = carry_plan(pair.feature_names, data.get('run_config'))
            if flip is None:
                return pair, data
            before = set(pair.feature_names);pair = carry(pair, flip)
            added = [n for n in pair.feature_names if n not in before]
            note = {'path': str(path), 'from': (f"ego3, features.py's {len(before)} inputs" if flip else
                                                f'ego3 of an earlier ego_obs_v2 ({len(before)} inputs)'),
                    'added_inputs': added, 'travel_weights': 'negated' if flip else 'kept'}
            cls.carried.append(note)
            print(f"Carried {path} over to ego_obs_v2's ego3 ({len(pair.feature_names)} inputs; travel weights "
                  f"{note['travel_weights']}; the {len(added)} new inputs start at 0).", flush=True)
            return pair, data
    return CarryingPPO


def install():
    import features
    import firewater_env
    import ippo_core
    import mirror
    from .env import LiveEgoEnv
    if installed():
        return
    _original.setdefault('mirror_name', mirror.mirror_name)
    _original.setdefault('observation_names', features.observation_names)
    firewater_env.FirewaterEnv = LiveEgoEnv
    mirror.mirror_name = mirror_name
    features.observation_names = observation_names
    ippo_core.IndependentPPO = _carrying_class(ippo_core.IndependentPPO)


def installed():
    import features
    import firewater_env
    import ippo_core
    import mirror
    from .env import LiveEgoEnv
    return (firewater_env.FirewaterEnv is LiveEgoEnv and mirror.mirror_name is mirror_name
            and features.observation_names is observation_names and hasattr(ippo_core.IndependentPPO, 'carried'))

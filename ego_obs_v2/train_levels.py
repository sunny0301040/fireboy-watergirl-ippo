"""train_levels.py with the live observation (ego_obs_v2.LiveEgoEnv), for --observation ego or ego3.

Usage: python -m ego_obs_v2.train_levels [every train_levels.py option] --observation ego3

Everything is train_levels.py (pure IPPO: each role keeps its own actor, critic and optimizer), except that every game
builds LiveEgoEnv (ego_obs_v2.levels.install), and config.json (hence every checkpoint's run_config) adds
observation_reader='ego_obs_v2.live_parts' with the sha256 of this package's readers, encoder, env and levels.py.
ego keeps features.py's 354 names, so --resume and --init-weights-from take the same checkpoints as train_levels.py.
ego3 has 468 inputs: features.py's 436 (travel now means where a platform goes if its state flips), each device
slot's angle and turn, and the 2 nearest fans' air streams. A features.py ego3 checkpoint is carried over when loaded
(ego_obs_v2.levels.carry): the 32 new inputs start with zero weights and its travel weights are negated, so with
--resume it goes on with its optimizers and step count, as a 468-input checkpoint; config.json lists it under
observation_carried_over.
Not with --observation ego2 (no live version), nor with --bc-demos: level_demos.py encodes the recorded snapshots with
features.py, which has no live parts. Evaluate such checkpoints with python -m ego_obs_v2.evaluate_levels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ego_obs_v2 import tag
from ego_obs_v2.env import OBSERVATIONS
from ego_obs_v2.levels import install, installed

# Module top level, before train_levels is imported (it binds ippo_core.IndependentPPO): vector_env's spawned workers
# import this module as their main module, so they install it too.
install()

import ippo_core  # noqa: E402
import train_levels as base  # noqa: E402


def main():
    if not installed() or base.IndependentPPO is not ippo_core.IndependentPPO:
        raise SystemExit('ego_obs_v2 is not installed.')
    first = argparse.ArgumentParser(add_help=False)
    first.add_argument('--observation', default='ego')
    first.add_argument('--bc-demos', nargs='+')
    known, _ = first.parse_known_args()
    if known.observation not in OBSERVATIONS:
        raise SystemExit(f"ego_obs_v2 trains --observation {' or '.join(OBSERVATIONS)} only, not {known.observation}.")
    if known.bc_demos:
        raise SystemExit('--bc-demos is not supported: level_demos.py encodes the recordings with features.py, not ego_obs_v2.')
    write = base.save_json_new

    def save(path, data):
        if Path(path).name == 'config.json':
            data.update(tag())  # the same dict becomes every checkpoint's run_config
            if base.IndependentPPO.carried:
                data['observation_carried_over'] = list(base.IndependentPPO.carried)
        return write(path, data)

    base.save_json_new = save
    base.main()


if __name__ == '__main__':
    main()

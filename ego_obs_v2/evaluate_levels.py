"""evaluate_levels.py with the live observation (ego_obs_v2.LiveEgoEnv): ego and ego3 checkpoints.

Usage: python -m ego_obs_v2.evaluate_levels CHECKPOINT|random EPISODES OUT.json [levels ...] [evaluate_levels.py options]

Everything is evaluate_levels.py, except that each game builds LiveEgoEnv with the observation the checkpoint was
trained with (its feature names: ego, or ego3 with 468 inputs; ego2 and forest01 have no live version), and --mirror
also flips the angle and air stream inputs (ego_obs_v2.levels.install). A features.py ego3 checkpoint (436 inputs) is
carried over to the 468 when loaded, as ego_obs_v2.train_levels does (ego_obs_v2.levels.carry), and played on the new observation; a
checkpoint trained without ego_obs_v2 then plays an observation it did not see: python -m ego_obs_v2.check_checkpoint
says which one it had.
"""
from __future__ import annotations

from ego_obs_v2.levels import install, installed

install()  # before evaluate_levels is imported: it binds features.observation_of; ippo_core is read when it runs

import evaluate_levels as base  # noqa: E402


def main():
    if not installed():
        raise SystemExit('ego_obs_v2 is not installed.')
    base.main()


if __name__ == '__main__':
    main()

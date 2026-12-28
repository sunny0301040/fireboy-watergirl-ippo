"""diagnose_levels.py with the live observation (ego_obs_v2.LiveEgoEnv), for checkpoints trained with ego_obs_v2.

Usage: python -m ego_obs_v2.diagnose_levels CHECKPOINT EPISODES OUT.json [--argmax] [--no-trace] LEVEL_FILE|train|validation|variants/NAME ...

Everything is diagnose_levels.py, except that each game builds LiveEgoEnv (ego_obs_v2.levels.install), as
ego_obs_v2.evaluate_levels does; plain diagnose_levels.py would feed a 468-input checkpoint the old observation.
"""
from __future__ import annotations

from ego_obs_v2.levels import install, installed

install()  # before diagnose_levels is imported: it binds features.observation_of

import diagnose_levels as base  # noqa: E402


def main():
    if not installed():
        raise SystemExit('ego_obs_v2 is not installed.')
    base.main()


if __name__ == '__main__':
    main()

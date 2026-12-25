"""ego_obs_v2.train_levels with frontier_ippo's per-role enabling credit, as a controlled comparison (pure IPPO).

Usage: python -m ego_obs_v2.train_enabling [every ego_obs_v2.train_levels option] [--enabling]

With --enabling the role that switched on a lever/pusher -> platform group earns frontier_ippo/enabling.py's credit
on its own reward when its partner uses that group's platform (ego_obs_v2/enabling.py). Without it the same credit is
computed and logged to enabling.csv but not added, so the control arm runs the same code and trains on the team reward
alone. Both arms write config.json's 'enabling' entry; everything else is ego_obs_v2.train_levels (train_levels.py with
the live observation): each role keeps its own actor, critic and optimizer, and no demonstrations are used.
"""
from __future__ import annotations

import sys

# Module top level: vector_env's spawned workers import this module as their main module, so they install both too.
from ego_obs_v2 import train_levels as live  # installs ego_obs_v2 (LiveEgoEnv) when imported
from ego_obs_v2.enabling import install_trainer, install_workers

install_workers()


def main():
    enabled = '--enabling' in sys.argv
    if enabled:sys.argv.remove('--enabling')
    install_trainer(enabled)
    live.main()


if __name__ == '__main__':
    main()

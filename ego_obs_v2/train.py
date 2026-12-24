"""frontier_ippo.train with the live ego observation (ego_obs_v2.LiveEgoEnv).

Usage: python -m ego_obs_v2.train --targets forest_14 ... [every frontier_ippo.train option]

Everything is frontier_ippo.train (pure IPPO: each role keeps its own actor, critic and optimizer; no demonstrations),
except that every game builds LiveEgoEnv, and config.json (hence every checkpoint's run_config) adds
observation_reader='ego_obs_v2.live_parts' with the sha256 of this package's readers, encoder and env. The observation
keeps the 354 ego names, so --init may be any checkpoint frontier_ippo.train accepts. Evaluate such checkpoints with
python -m ego_obs_v2.evaluate.
"""
from __future__ import annotations

from pathlib import Path

from ego_obs_v2 import install, installed, tag

install()  # module top level: spawned workers import this module as their main module and install it too

import frontier_ippo.train as base  # noqa: E402


def main():
    if not installed():
        raise SystemExit('LiveEgoEnv is not installed.')
    write = base.save_json_new

    def save(path, data):
        if Path(path).name == 'config.json':
            data.update(tag())  # the same dict becomes every checkpoint's run_config
        return write(path, data)

    base.save_json_new = save
    base.main()


if __name__ == '__main__':
    main()

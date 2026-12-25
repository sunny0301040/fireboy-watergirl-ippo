"""frontier_ippo.evaluate with the live ego observation (ego_obs_v2.LiveEgoEnv).

Usage: python -m ego_obs_v2.evaluate OUT_DIR LABEL=CHECKPOINT [...] --levels forest_14 ... [frontier_ippo.evaluate options]
"""
from __future__ import annotations

from ego_obs_v2 import install, installed

install()  # module top level: the evaluator's worker processes import this module and install it too

import frontier_ippo.evaluate as base  # noqa: E402


def main():
    if not installed():
        raise SystemExit('LiveEgoEnv is not installed.')
    base.main()


if __name__ == '__main__':
    main()

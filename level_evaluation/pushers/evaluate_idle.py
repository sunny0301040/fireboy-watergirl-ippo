"""level_evaluation/coop_diag/evaluate_idle.py with the live observation (ego_obs_v2): an idle partner for ego and ego3
checkpoints, such as the pusher-room models.

Usage (from the repository root):
  python level_evaluation/pushers/evaluate_idle.py FIREBOY EPISODES OUT.json LEVEL... [--max-steps N] --watergirl WATERGIRL
FIREBOY and WATERGIRL are checkpoints or 'idle' (one of them idle). Other evaluate_levels.py options, such as --mirror
and --seed, pass through.

coop_diag/evaluate_idle.py imports evaluate_levels.py itself, so an ego3 checkpoint run through it gets features.py's
observation, not the 468 inputs it was trained with. This installs ego_obs_v2 first, as ego_obs_v2.evaluate_levels does,
and then runs that file unchanged: the idle role takes action 0 (no key) on every step, and a 436-input ego3 checkpoint
is carried over to 468 when loaded. For a random partner use python -m ego_obs_v2.evaluate_levels ... --watergirl random
(or random as FIREBOY).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0, str(ROOT))

from ego_obs_v2.levels import install, installed  # noqa: E402

install()  # before evaluate_levels is imported (coop_diag/evaluate_idle.py imports it inside main)


def main():
    if not installed():
        raise SystemExit('ego_obs_v2 is not installed.')
    spec = importlib.util.spec_from_file_location('coop_diag_evaluate_idle', ROOT / 'level_evaluation' / 'coop_diag' / 'evaluate_idle.py')
    base = importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    base.main()


if __name__ == '__main__':
    main()

"""evaluate_levels.py with an idle teammate: a role given as 'idle' takes action 0 (no key) on every step.

Usage (from the repository root):
  python level_evaluation/coop_diag/evaluate_idle.py FIREBOY EPISODES OUT.json LEVEL... [--max-steps N] --watergirl WATERGIRL
FIREBOY and WATERGIRL are checkpoints or 'idle'.

evaluate_levels.py plays a 'random' role with random.Random(13026).randrange(6). This wrapper runs it unchanged with
that generator replaced by one that always returns 0, so an idle role takes exactly the code path of a random one
(same environment, cooperation tracker and output), and then relabels the output's sources as 'idle'. A pair cannot
mix 'random' and 'idle'; use evaluate_levels.py for random partners.
"""
import json
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[2]


class Idle:
    def __init__(self, *args, **kwargs):
        pass

    def randrange(self, *args):
        return 0


def positional(argv):
    rest = list(argv)
    for flag in ('--max-steps', '--watergirl'):
        if flag in rest:
            i = rest.index(flag)
            del rest[i:i + 2]
    return rest


def main():
    argv = sys.argv[1:]
    if 'random' in argv:
        raise SystemExit("A pair cannot mix 'random' and 'idle'; use evaluate_levels.py for random partners.")
    fire = positional(argv)[0]
    water = argv[argv.index('--watergirl') + 1] if '--watergirl' in argv else fire
    if 'idle' not in (fire, water):
        raise SystemExit('No idle role given; use evaluate_levels.py.')
    sys.path.insert(0, str(ROOT))
    sys.argv = ['evaluate_levels.py'] + ['random' if a == 'idle' else a for a in argv]
    import evaluate_levels
    evaluate_levels.random = types.SimpleNamespace(Random=Idle)
    evaluate_levels.main()
    out = Path(positional(sys.argv[1:])[2])
    data = json.loads(out.read_text(encoding='utf-8'))
    data['source'] = 'idle' if fire == 'idle' else data['source']
    data['watergirl_source'] = 'idle' if water == 'idle' else data['watergirl_source']
    data['partner_note'] = 'idle roles take action 0 (no key) on every step'
    out.write_text(json.dumps(data, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

"""Cooperation diagnosis for any pairs of roles: evaluate_levels.py runs (evaluate_idle.py when a role is idle), four
at a time.

Usage (from the repository root):
  python level_evaluation/coop_diag/run_pairs.py OUT_DIR NAME=FIREBOY,WATERGIRL [NAME=...] [--episodes 5]
         [--max-steps 2000] [--workers 4] [--levels forest_07 forest_13 ...]
FIREBOY and WATERGIRL are checkpoint paths, 'random' or 'idle' (one pair cannot mix 'random' and 'idle'). Name runs
FIRE_WATER with short tags (final_random, idle_mixed): partner_report.py reads the roles from the names. The default
levels, episodes and step limit match run_diagnosis.py, so its random_random.json and mixed_*.json serve as shared
baselines. Writes OUT_DIR/<name>.json and .log, status.json and manifest.json; runs already complete are skipped
when the script is started again.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY = str(ROOT/'.venv'/'Scripts'/'python.exe')
LEVELS = ('forest_07', 'forest_13', 'forest_16', 'forest_10', 'forest_08', 'forest_05')
lock = threading.Lock()


def now():
    return datetime.datetime.now().isoformat(timespec='seconds')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def command(fire, water, episodes, max_steps, levels, out):
    if 'idle' in (fire, water):
        if 'random' in (fire, water):
            raise SystemExit(f'{fire},{water}: a pair cannot mix random and idle')
        script = 'level_evaluation/coop_diag/evaluate_idle.py'
    else:
        script = 'evaluate_levels.py'
    return [PY, script, fire, str(episodes), out, *levels, '--max-steps', str(max_steps), '--watergirl', water]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path)
    parser.add_argument('pairs', nargs='+', help='NAME=FIREBOY,WATERGIRL')
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--max-steps', type=int, default=2000)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--levels', nargs='+', default=list(LEVELS))
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT/args.out
    out.mkdir(parents=True, exist_ok=True)
    levels = [f'forest/levels/{Path(lv).stem}.json' for lv in args.levels]
    runs = []
    for item in args.pairs:
        name, _, roles = item.partition('=')
        fire, _, water = roles.partition(',')
        if not name or not fire or not water:
            parser.error(f'Expected NAME=FIREBOY,WATERGIRL: {item}')
        for side in (fire, water):
            if side not in ('random', 'idle') and not Path(side).exists():
                parser.error(f'No such checkpoint: {side}')
        runs.append((name, fire, water))
    status_path = out/'status.json'
    status = json.loads(status_path.read_text(encoding='utf-8')) if status_path.exists() else {}

    def save():
        tmp = out/'status.json.tmp'
        tmp.write_text(json.dumps(status, indent=1), encoding='utf-8')
        tmp.replace(status_path)

    def complete(name):
        p = out/f'{name}.json'
        if not p.exists() or status.get(name, {}).get('returncode') != 0:
            return False
        done = json.loads(p.read_text(encoding='utf-8')).get('levels', [])
        return len(done) == len(levels) and all(l['summary']['episodes'] == args.episodes for l in done)

    def run(spec):
        name, fire, water = spec
        cmd = command(fire, water, args.episodes, args.max_steps, levels, str(out/f'{name}.json'))
        with lock:
            status[name] = {'start': now(), 'end': None, 'returncode': None}
            save()
        with open(out/f'{name}.log', 'w', encoding='utf-8') as log:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        with lock:
            status[name].update(end=now(), returncode=rc)
            save()
        print(now(), name, 'exit', rc, flush=True)

    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    checkpoints = sorted({s for _, f, w in runs for s in (f, w) if s not in ('random', 'idle')})
    manifest = {'created': now(), 'git_head': head, 'episodes_per_level': args.episodes, 'max_steps': args.max_steps,
                'workers': args.workers, 'levels': levels,
                'checkpoints': {c: sha256(c) for c in checkpoints},
                'runs': [{'name': n, 'fireboy': f, 'watergirl': w,
                          'command': command(f, w, args.episodes, args.max_steps, levels, f'{n}.json')[1:]} for n, f, w in runs]}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=1), encoding='utf-8')
    todo = [r for r in runs if not complete(r[0])]
    print(now(), 'runs to do:', [r[0] for r in todo], flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run, todo))
    failed = [r[0] for r in runs if not complete(r[0])]
    print(now(), 'all done' if not failed else f'incomplete: {failed}', flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

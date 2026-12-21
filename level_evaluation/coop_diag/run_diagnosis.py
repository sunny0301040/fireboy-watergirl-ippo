"""Cooperation diagnosis: eight evaluate_levels.py runs on six lever/pusher -> platform levels, four at a time.

Usage (from the repository root): .venv/Scripts/python.exe level_evaluation/coop_diag/run_diagnosis.py

Each run writes <name>.json (evaluate_levels output, cooperation.py events per episode) and <name>.log here.
status.json tracks start, end and exit code of every run; manifest.json records the commit, checkpoint hashes
and the exact commands. A run whose JSON already holds every level with a recorded exit code 0 is skipped,
so the script can be started again after an interruption.
"""
import datetime
import hashlib
import json
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY = str(ROOT / '.venv' / 'Scripts' / 'python.exe')
EPISODES, MAX_STEPS, WORKERS = 5, 2000, 4
LEVELS = [f'forest/levels/{n}.json' for n in
          ('forest_07', 'forest_13', 'forest_16', 'forest_10', 'forest_08', 'forest_05')]
CHECKPOINTS = {
    'mixed': 'ippo_levels_run_mixed_20261219_1119/checkpoints/step_001827904_u02381_final.pt',
    'pure960k': 'ippo_levels_run_20261217_213957_902102/checkpoints/step_000960000_u01250_periodic.pt',
    'bc960k': 'ippo_levels_run_20261218_073525_477484/checkpoints/step_000960000_u01250_periodic.pt',
}
# (name, Fireboy, Watergirl, question); longest runs first so the four slots finish close together.
RUNS = [
    ('mixed_mixed', 'mixed', 'mixed', 'self-play of the best model: any cooperation events?'),
    ('pure960k_pure960k', 'pure960k', 'pure960k', '960k pair: pure IPPO'),
    ('bc960k_bc960k', 'bc960k', 'bc960k', '960k pair: BC+IPPO'),
    ('pure960k_bc960k', 'pure960k', 'bc960k', 'cross-play: pure Fireboy with BC+IPPO Watergirl'),
    ('bc960k_pure960k', 'bc960k', 'pure960k', 'cross-play: BC+IPPO Fireboy with pure Watergirl'),
    ('mixed_random', 'mixed', 'random', 'does mixed Fireboy depend on its partner?'),
    ('random_mixed', 'random', 'mixed', 'does mixed Watergirl depend on its partner?'),
    ('random_random', 'random', 'random', 'false-positive rate of the cooperation metrics'),
]
lock = threading.Lock()


def now():
    return datetime.datetime.now().isoformat(timespec='seconds')


def sha256(path):
    h = hashlib.sha256()
    with open(ROOT / path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def command(fire, water):
    source = 'random' if fire == 'random' else CHECKPOINTS[fire]
    water_source = 'random' if water == 'random' else CHECKPOINTS[water]
    return lambda out: [PY, 'evaluate_levels.py', source, str(EPISODES), out, *LEVELS,
                        '--max-steps', str(MAX_STEPS), '--watergirl', water_source]


def load_status():
    p = HERE / 'status.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}


def save_status(status):
    tmp = HERE / 'status.json.tmp'
    tmp.write_text(json.dumps(status, indent=1), encoding='utf-8')
    tmp.replace(HERE / 'status.json')


def complete(name, status):
    p = HERE / f'{name}.json'
    if not p.exists() or status.get(name, {}).get('returncode') != 0:
        return False
    levels = json.loads(p.read_text(encoding='utf-8')).get('levels', [])
    return len(levels) == len(LEVELS) and all(l['summary']['episodes'] == EPISODES for l in levels)


def run(spec, status):
    name, fire, water, _ = spec
    out = str((HERE / f'{name}.json').relative_to(ROOT))
    cmd = command(fire, water)(out)
    with lock:
        status[name] = {'start': now(), 'end': None, 'returncode': None}
        save_status(status)
    with open(HERE / f'{name}.log', 'w', encoding='utf-8') as log:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    with lock:
        status[name].update(end=now(), returncode=rc)
        save_status(status)
    print(now(), name, 'exit', rc, flush=True)


def main():
    status = load_status()
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
    manifest = {'created': now(), 'git_head': head, 'git_dirty': dirty, 'episodes_per_level': EPISODES,
                'max_steps': MAX_STEPS, 'workers': WORKERS, 'levels': LEVELS,
                'checkpoints': {k: {'path': v, 'sha256': sha256(v)} for k, v in CHECKPOINTS.items()},
                'runs': [{'name': n, 'fireboy': f, 'watergirl': w, 'question': q,
                          'command': command(f, w)(f'level_evaluation/coop_diag/{n}.json')[1:]} for n, f, w, q in RUNS]}
    (HERE / 'manifest.json').write_text(json.dumps(manifest, indent=1), encoding='utf-8')
    todo = [r for r in RUNS if not complete(r[0], status)]
    print(now(), 'runs to do:', [r[0] for r in todo], flush=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda r: run(r, status), todo))
    failed = [r[0] for r in RUNS if not complete(r[0], status)]
    print(now(), 'all done' if not failed else f'incomplete: {failed}', flush=True)


if __name__ == '__main__':
    main()

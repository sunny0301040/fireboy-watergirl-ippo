"""Run the frontier plan until a deadline, letting a step start only when it can still finish before it.

    .venv/Scripts/python.exe -m frontier_ippo.run_until --out ippo_levels_run_frontier_plan --deadline 09:30 --envs 5 --explorers 1

The plan (frontier_ippo.plan) carries on with its remaining steps in order: B_hazards training, its evaluation
(eval_B_hazards), final, coop_final. Every step has to end by the deadline minus --margin minutes ("finish by"), and one
starts only while its estimated length (ESTIMATES, from earlier runs without other load) still fits:
- eval_B_hazards follows B training with no STOP check in between. If training completes too late for it, this script
  stops the plan at once, before the evaluation has done much; the next plan run evaluates B again.
- final and coop_final start only without a STOP file in OUT_DIR. This script writes it once the next of them can no
  longer fit, and never while B is still training, so the plan's resume attempt after a crash stays available.
- Two minutes before "finish by", a batch still training is asked to stop (a STOP file in its directory): it stops at its
  next update and saves a checkpoint.
- At the deadline minus --kill-margin minutes, a plan still running (an evaluation) is stopped with its process tree.
When this script ends it leaves the STOP file in OUT_DIR, so the plan stays paused until someone removes it.
Its log is OUT_DIR/run_until.log; the plan's own output goes to OUT_DIR/<--plan-log>.
"""
import argparse
import datetime as dt
import json
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
BATCH = 'B_hazards'
ESTIMATES = {'eval_B': 35, 'final': 110, 'coop_final': 165}  # minutes
PROGRESS = re.compile(r'(\d+)/(\d+) \| ([\d.]+) steps/s')


def now():
    return dt.datetime.now().replace(microsecond=0)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def parse_deadline(text):
    text = text.strip()
    if len(text) <= 5:
        moment = dt.datetime.combine(dt.date.today(), dt.datetime.strptime(text, '%H:%M').time())
        return moment if moment > now() else moment + dt.timedelta(days=1)
    return dt.datetime.fromisoformat(text)


def attempts(out):
    return [out/BATCH, out/f'{BATCH}_resumed']


def progress(out):
    """(steps done, steps to do, steps/s) from the last progress line of the batch log, or None."""
    path = out/f'{BATCH}.log'
    try:
        with open(path, 'rb') as f:
            f.seek(max(0, path.stat().st_size - 8192))
            found = PROGRESS.findall(f.read().decode('utf-8', 'replace'))
    except OSError:
        return None
    return tuple(map(float, found[-1])) if found else None


def stop_tree(proc, log):
    subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'], capture_output=True)
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        log('the plan process is still running after taskkill:', proc.pid)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--deadline', required=True, help='HH:MM (the next such time) or an ISO date and time')
    parser.add_argument('--margin', type=float, default=10, help='minutes before the deadline by which steps must end')
    parser.add_argument('--kill-margin', type=float, default=5, help='minutes before the deadline when the plan is stopped')
    parser.add_argument('--envs', type=int, default=5)
    parser.add_argument('--explorers', type=int, default=1)
    parser.add_argument('--poll', type=float, default=20, help='seconds between checks')
    parser.add_argument('--plan-log', default='runner6.log')
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else HERE/args.out
    deadline = parse_deadline(args.deadline)
    finish_by = deadline - dt.timedelta(minutes=args.margin)
    stop_training_at = finish_by - dt.timedelta(minutes=2)
    kill_at = deadline - dt.timedelta(minutes=args.kill_margin)
    latest = {step: finish_by - dt.timedelta(minutes=minutes) for step, minutes in ESTIMATES.items()}
    stop_file = out/'STOP'

    def log(*parts):
        line = ' '.join([now().isoformat(), *map(str, parts)])
        print(line, flush=True)
        with open(out/'run_until.log', 'a', encoding='utf-8') as f:
            f.write(line + '\n')

    def pause(reason):
        if not stop_file.exists():
            stop_file.write_text(reason + '\n', encoding='utf-8')
            log('wrote STOP:', reason)

    log(f'deadline {deadline:%Y-%m-%d %H:%M}; steps must end by {finish_by:%H:%M}; latest starts:',
        ', '.join(f'{step} {moment:%H:%M}' for step, moment in latest.items()))
    if now() >= stop_training_at:
        log('too late to start anything')
        return
    if stop_file.exists():
        stop_file.unlink()
        log('removed', stop_file)
    cmd = [sys.executable, '-m', 'frontier_ippo.plan', '--out', str(args.out), '--envs', str(args.envs),
           '--explorers', str(args.explorers)]
    with open(out/args.plan_log, 'a', encoding='utf-8') as plan_log:
        plan = subprocess.Popen(cmd, cwd=HERE, stdout=plan_log, stderr=subprocess.STDOUT)
    log('started the plan, pid', plan.pid, ':', ' '.join(cmd))

    eval_checked = batch_asked = False
    next_report = now() + dt.timedelta(minutes=5)
    while True:
        code = plan.poll()
        if code is not None:
            log('the plan exited with code', code)
            break
        try:
            t = now()
            steps = read_json(out/'plan_status.json').get('steps', {})
            recorded = bool(steps.get(BATCH, {}).get('final'))
            final_done = 'final' in steps
            trained = recorded or any(read_json(path/'training_summary.json').get('status') == 'complete'
                                      for path in attempts(out))
            if trained and not recorded and not eval_checked:
                eval_checked = True
                if t > latest['eval_B']:
                    log(f'B training complete, too late for eval_B_hazards (about {ESTIMATES["eval_B"]} min, latest start '
                        f'{latest["eval_B"]:%H:%M}): stopping the plan before the evaluation')
                    pause(f'Paused at {t:%H:%M}: B training complete; eval_B_hazards could not finish by {finish_by:%H:%M}.')
                    stop_tree(plan, log)
                    break
                log('B training complete; eval_B_hazards fits and starts now')
            upcoming = 'final' if trained and not recorded else 'coop_final' if recorded and not final_done else None
            if upcoming and t > latest[upcoming]:
                pause(f'Paused at {t:%H:%M}: {upcoming} (about {ESTIMATES[upcoming]} min) could not finish by '
                      f'{finish_by:%H:%M}.')
            if t >= stop_training_at and not batch_asked:
                batch_asked = True
                pause(f'Paused at {t:%H:%M}: the run had to end by {deadline:%H:%M}.')
                for path in attempts(out):
                    status = read_json(path/'training_summary.json').get('status')
                    if path.exists() and status not in ('complete', 'stopped', 'error'):
                        (path/'STOP').write_text(f'Stopped at {t:%H:%M}: the run had to end by {deadline:%H:%M}.\n',
                                                 encoding='utf-8')
                        log('asked', path.name, 'to stop at its next update')
            if t >= kill_at:
                log('deadline: stopping the plan and its processes')
                stop_tree(plan, log)
                break
            if t >= next_report and not trained:
                found = progress(out)
                if found:
                    done, total, speed = found
                    end = t + dt.timedelta(seconds=(total - done) / max(speed, 0.1))
                    log(f'B {int(done):,}/{int(total):,} at {speed} steps/s; training ends about {end:%H:%M} '
                        f'(eval_B_hazards must start by {latest["eval_B"]:%H:%M})')
                next_report = t + dt.timedelta(minutes=15)
        except Exception:
            log('check failed:', traceback.format_exc().strip().splitlines()[-1])
        time.sleep(args.poll)
    pause(f'Paused at {now():%H:%M} after the run that had to end by {deadline:%H:%M}; remove this file to continue.')
    log('done; steps recorded in plan_status.json:', ', '.join(read_json(out/'plan_status.json').get('steps', {})))


if __name__ == '__main__':
    main()

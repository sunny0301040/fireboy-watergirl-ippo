"""Summarize the cooperation diagnosis (run_diagnosis.py outputs) into analysis.md and analysis.json.

Usage (from the repository root): .venv/Scripts/python.exe level_evaluation/coop_diag/analyze.py

Per run and level: wins, deaths, steps, each role's path progress (1 - closest/start walking distance to its own
door), lever/pusher activations (by operator), assists (partner enters the platform area while the group is on),
assists per activation, premature releases and coordination failures (cooperation.py definitions).
Comparisons use per-episode values with two-sided permutation tests (progress) and Fisher's exact test
(episodes with an assist); runs that are missing are skipped.
"""
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROLES = ('fireboy', 'watergirl')


def load(name):
    p = HERE / f'{name}.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def short(level):
    return Path(level).stem


def progress(e, role):
    start = e['start_path_tiles'][role]
    return 1 - e['closest_path_tiles'][role] / max(start, 1) if start is not None and e['closest_path_tiles'][role] is not None else None


def episodes(run, level=None):
    return [e for l in run['levels'] if level in (None, short(l['level'])) for e in l['episodes']]


def stats(eps):
    c = [e['cooperation'] for e in eps]
    act = sum(x['activations'] for x in c)
    assists = sum(x['assists'] for x in c)
    resp = [s for x in c for s in x['response_steps']]
    return {'episodes': len(eps), 'wins': sum(e['success'] for e in eps), 'deaths': sum(e['died'] for e in eps),
            'mean_steps': round(sum(e['steps'] for e in eps) / len(eps)) if eps else None,
            **{f'progress_{r}': mean([progress(e, r) for e in eps]) for r in ROLES},
            'activations': act, **{f'activations_{r}': sum(x['activations_by_role'][r] for x in c) for r in ROLES},
            'activations_no_operator': sum(x['activations_without_operator'] for x in c),
            'assists': assists, 'assists_per_activation': round(assists / act, 3) if act else None,
            'episodes_with_assist': sum(x['assists'] > 0 for x in c),
            'premature_releases': sum(x['premature_releases'] for x in c),
            'coordination_failures': sum(x['coordination_failures'] for x in c),
            'median_response_steps': sorted(resp)[len(resp) // 2] if resp else None}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def permutation_p(a, b, rounds=20000, seed=0):
    a = [x for x in a if x is not None];b = [x for x in b if x is not None]
    if not a or not b:return None
    observed = abs(sum(a) / len(a) - sum(b) / len(b));pooled = a + b;rng = random.Random(seed);hits = 0
    for _ in range(rounds):
        rng.shuffle(pooled)
        hits += abs(sum(pooled[:len(a)]) / len(a) - sum(pooled[len(a):]) / len(b)) >= observed - 1e-12
    return round((hits + 1) / (rounds + 1), 4)


def fmt_p(p):
    return 'n/a' if p is None else '<0.001' if p < 0.001 else p


def fisher_p(k1, n1, k2, n2):
    """Two-sided Fisher exact test for k1/n1 vs k2/n2."""
    K, N = k1 + k2, n1 + n2
    def prob(k):return math.comb(n1, k) * math.comb(n2, K - k) / math.comb(N, K)
    lo, hi = max(0, K - n2), min(K, n1);p0 = prob(k1)
    return round(min(1., sum(prob(k) for k in range(lo, hi + 1) if prob(k) <= p0 * (1 + 1e-9))), 4)


def table(rows, cols):
    out = ['| ' + ' | '.join(c for c, _ in cols) + ' |', '|' + '---|' * len(cols)]
    for r in rows:
        out.append('| ' + ' | '.join('' if r.get(k) is None else str(r.get(k)) for _, k in cols) + ' |')
    return '\n'.join(out)


def main():
    manifest = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
    names = [r['name'] for r in manifest['runs']];levels = [short(l) for l in manifest['levels']]
    runs = {n: load(n) for n in names};runs = {n: r for n, r in runs.items() if r}
    result = {'per_run': {}, 'per_level': {}, 'comparisons': []}
    md = ['# Cooperation diagnosis', '', f"Runs found: {len(runs)}/{len(names)}. Levels: {', '.join(levels)}. "
          f"{manifest['episodes_per_level']} episodes per level, {manifest['max_steps']} steps, git {manifest['git_head'][:7]}.", '']
    cols = [('run', 'run'), ('wins', 'wins'), ('deaths', 'deaths'), ('steps', 'mean_steps'), ('prog F', 'progress_fireboy'),
            ('prog W', 'progress_watergirl'), ('activ', 'activations'), ('by F', 'activations_fireboy'),
            ('by W', 'activations_watergirl'), ('no op', 'activations_no_operator'), ('assists', 'assists'),
            ('assist/activ', 'assists_per_activation'), ('eps w/ assist', 'episodes_with_assist'),
            ('premature', 'premature_releases'), ('coord fail', 'coordination_failures'), ('resp med', 'median_response_steps')]
    rows = []
    for n, r in runs.items():
        s = stats(episodes(r));result['per_run'][n] = s;rows.append({'run': n, **s})
    md += ['## All levels', '', table(rows, cols), '']
    for lv in levels:
        rows = []
        for n, r in runs.items():
            eps = episodes(r, lv)
            if eps:
                s = stats(eps);result['per_level'].setdefault(lv, {})[n] = s;rows.append({'run': n, **s})
        errors = [f"{n}: {l['error']}" for n, r in runs.items() for l in r['levels'] if short(l['level']) == lv and l.get('error')]
        md += [f'## {lv}', '', table(rows, cols), ''] + ([f'Errors: {"; ".join(errors)}', ''] if errors else [])

    def compare(title, a, b, role=None, level=None):
        if a not in runs or b not in runs:return
        ea, eb = episodes(runs[a], level), episodes(runs[b], level)
        if not ea or not eb:return
        row = {'comparison': title, 'level': level or 'all', 'a': a, 'b': b}
        for r in ([role] if role else ROLES):
            pa, pb = [progress(e, r) for e in ea], [progress(e, r) for e in eb]
            row[f'progress_{r}'] = f'{mean(pa)} vs {mean(pb)} (p={fmt_p(permutation_p(pa, pb))})'
        ka, kb = sum(e['cooperation']['assists'] > 0 for e in ea), sum(e['cooperation']['assists'] > 0 for e in eb)
        row['episodes_with_assist'] = f'{ka}/{len(ea)} vs {kb}/{len(eb)} (p={fmt_p(fisher_p(ka, len(ea), kb, len(eb)))})'
        result['comparisons'].append(row);return row

    specs = [('false positive: model vs Random+Random', n, 'random_random', None) for n in names if n != 'random_random']
    specs += [('Fireboy dependence (mixed partner -> Random)', 'mixed_mixed', 'mixed_random', 'fireboy'),
              ('Watergirl dependence (mixed partner -> Random)', 'mixed_mixed', 'random_mixed', 'watergirl'),
              ('960k pair: pure vs BC+IPPO', 'pure960k_pure960k', 'bc960k_bc960k', None),
              ('cross-play: pure Fireboy, partner pure -> BC', 'pure960k_pure960k', 'pure960k_bc960k', 'fireboy'),
              ('cross-play: pure Watergirl, partner pure -> BC', 'pure960k_pure960k', 'bc960k_pure960k', 'watergirl'),
              ('cross-play: BC Fireboy, partner BC -> pure', 'bc960k_bc960k', 'bc960k_pure960k', 'fireboy'),
              ('cross-play: BC Watergirl, partner BC -> pure', 'bc960k_bc960k', 'pure960k_bc960k', 'watergirl')]
    rows = [x for t, a, b, role in specs for lv in [None] + levels if (x := compare(t, a, b, role, lv))]
    md += ['## Comparisons (a vs b; p: permutation test on per-episode progress, Fisher test on episodes with an assist)', '',
           table(rows, [(k, k) for k in ('comparison', 'level', 'a', 'b', 'progress_fireboy', 'progress_watergirl', 'episodes_with_assist')]), '']
    (HERE / 'analysis.md').write_text('\n'.join(md), encoding='utf-8')
    (HERE / 'analysis.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    print('\n'.join(md[:12]))


if __name__ == '__main__':
    main()

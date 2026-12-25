"""Play a checkpoint (or uniform random actions) on other levels to measure how far the forest_01 policy generalizes.

Usage: python evaluate_levels.py CHECKPOINT|random EPISODES OUT.json [LEVEL_FILE|train|validation|test|heldout ...]
                                 [--max-steps N] [--watergirl CHECKPOINT|random]
                                 [--temperature T] [--seed N] [--mirror]

--watergirl plays Watergirl with another checkpoint's Watergirl policy (cross-play); CHECKPOINT then only
supplies Fireboy (and the episode limit).

--temperature T divides the action logits before sampling (1 = as trained, below 1 = less random, 0 = always the
most likely action). --seed N replaces the default sampling seed 13026.
--mirror plays the levels left-right mirrored (mirror.py).

Without LEVEL_FILE every level of the forest temple is played (forest_01 included, opened through the same
runtime map capture). Each level gets a fresh browser; its map is captured by level_capture.js into
parsed_level/levels/. Episodes last as long as the checkpoint's training limit (run_config max_steps, else 2,000; --max-steps N overrides; action_repeat 8, as in training), torch seed 13026 unless --seed is given.
Recorded per episode: success, death, steps, gems collected, the V8 reward summed over both roles, the
cooperation events of cooperation.py (groups switched on, lever/pusher -> platform assists, waiting, premature releases, door
arrival gap, gems and activations per role), and each role's closest distance to its own door,
both straight-line (px) and walking distance from level_navigation (tiles). Each level's summary adds
subgoals(): path milestones (share of role-episodes that closed 25/50/75% of the walking distance) and the mean
share of device groups switched on. train, validation, test and heldout (validation+test) expand to the lists in
level_sets.json. A checkpoint is played with the observation it was trained with (ego, ego2 or forest01); random play uses ego.
"""
import json
import math
import random
import sys

from cooperation import CooperationTracker
from features import REWARD_V8, ROLES, level_grid, observation_of
from workflow_utils import URL, expand_levels, game_environment
SET_NAMES=('train','validation','test','heldout')  # list names in level_sets.json; heldout = validation + test

MAX_STEPS = 2000   # random play and checkpoints without a recorded limit


def forest_levels():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome', headless=True)
        page = browser.new_page(viewport={'width': 1280, 'height': 720})
        page.goto(URL, wait_until='domcontentloaded')
        page.wait_for_function("() => {const g=window.Phaser?.GAMES?.find(Boolean);return g?.state?.current==='menu'"
                               "&&typeof g.state.getCurrentState().startTemple==='function';}", timeout=60000)
        files = page.evaluate("() => Phaser.GAMES.find(Boolean).progress.get('temples').find(t=>t.id==='forest')"
                              ".levels.map(l=>l.filename)")
        browser.close()
    return files


def door_distance(snapshot, level, role):
    door = next(e['goal_anchor'] for e in level['entities'] if e['type'] == 'door' and e['role'] == role)
    p = snapshot['actors'][role]['body']['position']
    return math.hypot(p['x'] - door['x'], p['y'] - (door['y'] - 32))


MILESTONES = (0.25, 0.5, 0.75)


def subgoals(episodes):
    """Finer progress than clears: the share of role-episodes whose walking distance to their door shrank by at
    least each MILESTONES fraction, and the mean share of lever/pusher -> platform groups switched on at least
    once per episode (None on levels without such groups)."""
    if not episodes:return {}
    progress = [1 - x['closest_path_tiles'][r] / max(x['start_path_tiles'][r], 1) for x in episodes for r in ROLES]
    out = {'path_milestones': {f'{m:.2f}': round(sum(p >= m for p in progress) / len(progress), 3) for m in MILESTONES}}
    groups = episodes[0]['cooperation']['device_groups']
    out['groups_activated'] = (round(sum(len(x['cooperation']['groups_activated']) for x in episodes) / (groups * len(episodes)), 3)
                               if groups else None)
    return out


def main():
    argv = sys.argv[1:];max_steps = None
    if '--max-steps' in argv:
        i = argv.index('--max-steps');max_steps = int(argv[i + 1]);del argv[i:i + 2]
    temperature = 1.;seed = 13026;mirrored = '--mirror' in argv
    if mirrored:argv.remove('--mirror')
    if '--temperature' in argv:
        i = argv.index('--temperature');temperature = float(argv[i + 1]);del argv[i:i + 2]
    if '--seed' in argv:
        i = argv.index('--seed');seed = int(argv[i + 1]);del argv[i:i + 2]
    if temperature < 0:raise SystemExit('--temperature must be 0 or more.')
    water_source = None
    if '--watergirl' in argv:
        i = argv.index('--watergirl');water_source = argv[i + 1];del argv[i:i + 2]
    source, episodes, out, files = argv[0], int(argv[1]), argv[2], argv[3:]
    files = expand_levels(files)
    files = files or forest_levels()
    rng = random.Random(seed)
    pair = None;water = None;observation = 'ego'
    if source != 'random' or water_source not in (None, 'random'):
        import torch
        from ippo_core import IndependentPPO
        torch.manual_seed(seed);torch.set_num_threads(1)  # a tiny net: more threads only spin and starve the parallel Chromes
    if source != 'random':
        pair, data = IndependentPPO.load(source)
        max_steps = max_steps or (data.get('run_config') or {}).get('max_steps')
    if water_source not in (None, 'random'):
        water, water_data = IndependentPPO.load(water_source)
        max_steps = max_steps or (water_data.get('run_config') or {}).get('max_steps')
    layouts = {observation_of(m.feature_names) for m in (pair, water) if m}
    if len(layouts) > 1:raise SystemExit('Both checkpoints must use the same observation.')
    observation = layouts.pop() if layouts else 'ego'
    water_model = water if water_source not in (None, 'random') else (pair if water_source is None else None)

    flip = None
    if mirrored:
        from features import observation_names
        from mirror import Mirror
        flip = Mirror(observation_names(observation))

    def act(obs):
        if flip:obs = flip.observations(obs)
        fire = pair.act(obs, temperature=temperature)[0][0] if pair else rng.randrange(6)
        wet = water_model.act(obs, temperature=temperature)[0][1] if water_model else rng.randrange(6)
        return flip.actions((fire, wet)) if flip else (fire, wet)
    max_steps = int(max_steps or MAX_STEPS)
    results = []
    for file in files:
        level_result = {'level': file, 'episodes': []}
        for attempt in range(3):  # several browsers loading the online game at once can time out before episode 1
          if attempt:
              print(file, f'retry {attempt} after', level_result.pop('error'), flush=True)
          try:
            with game_environment(max_steps=max_steps, action_repeat=8, on_error=lambda e, d: None, headless=True,
                                  level_file=file, observation=observation, reward_condition=REWARD_V8) as env:
                grid = level_grid(env.level)
                def path(snapshot, role):
                    p = snapshot['actors'][role]['body']['position'];return grid.door_distance(role, p['x'], p['y'])
                encoder = env.encoder
                level_result['device_slots'] = list(encoder.device_slots)
                level_result['devices'] = [e['type'] for e in env.level['entities'] if e.get('layer') == 'Objects']
                level_result['gems'] = sum(e['type'] == 'diamond' for e in env.level['entities'])
                level_result['liquids'] = [l['kind'] for l in env.level['liquids']]
                for _ in range(episodes):
                    obs, info = env.reset()
                    closest = {r: door_distance(info['snapshot'], env.level, r) for r in ROLES}
                    start = dict(closest);steps = 0
                    path_start = {r: path(info['snapshot'], r) for r in ROLES};path_best = dict(path_start)
                    tracker = CooperationTracker(env.level);episode_return = 0.
                    while True:
                        obs, reward, terminated, truncated, info = env.step(act(obs));steps += 1
                        episode_return += reward;tracker.observe(info['snapshot'])
                        for r in ROLES:
                            closest[r] = min(closest[r], door_distance(info['snapshot'], env.level, r))
                            path_best[r] = min(path_best[r], path(info['snapshot'], r))
                        if terminated or truncated:
                            break
                    success = info.get('success') is True
                    actors = (info['snapshot'] or {}).get('actors') or {}
                    gems_by_role = {r: (actors.get(r) or {}).get('collected_diamonds') for r in ROLES}
                    level_result['episodes'].append({'success': success, 'died': bool(terminated and not success), 'steps': steps,
                        'gems': info.get('gems_collected'), 'start_door_px': {r: round(start[r]) for r in ROLES},
                        'closest_door_px': {r: round(closest[r]) for r in ROLES},
                        'start_path_tiles': {r: path_start[r] for r in ROLES}, 'closest_path_tiles': {r: path_best[r] for r in ROLES},
                        'return': round(episode_return, 3), 'cooperation': tracker.summary(success, gems_by_role)})
          except Exception as error:
            level_result['error'] = f'{type(error).__name__}: {error}'
          if 'error' not in level_result or level_result['episodes']:
              break
        e = level_result['episodes']
        level_result['summary'] = {'episodes': len(e), 'success': sum(x['success'] for x in e), 'died': sum(x['died'] for x in e),
            'mean_steps': round(sum(x['steps'] for x in e) / len(e)) if e else None,
            'mean_door_progress': round(sum(1 - x['closest_door_px'][r] / max(x['start_door_px'][r], 1) for x in e for r in ROLES)
                                        / (2 * len(e)), 3) if e else None,
            'mean_path_progress': round(sum(1 - x['closest_path_tiles'][r] / max(x['start_path_tiles'][r], 1) for x in e for r in ROLES)
                                        / (2 * len(e)), 3) if e else None,
            **subgoals(e)}
        results.append(level_result)
        print(file, level_result['summary'], level_result.get('error', ''), flush=True)
        with open(out, 'w', encoding='utf-8', newline='\n') as f:
            json.dump({'source': source, 'watergirl_source': water_source or source, 'observation': observation, 'episodes_per_level': episodes, 'max_steps': max_steps, 'temperature': temperature, 'seed': seed, 'mirrored': mirrored, 'levels': results}, f, indent=1)


if __name__ == '__main__':
    main()

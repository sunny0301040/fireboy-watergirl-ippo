# frontier_ippo: pure IPPO with frontier starts

Goal: raise the clear rate of the pure IPPO policy on the training levels. No demonstrations; existing code is
imported, never changed.

## Why

In about 2,500 training episodes of the pure lineage after the 1M run (team, refine, transfer, mixed, skills,
consolidation), only four of the 36 training levels were ever cleared (forest_06_1, 12, 26, 07). The rest fall into
three groups:

| Group | Levels | Symptom |
|---|---|---|
| Finishing | forest_03, 03_1, 12_1 | Both roles reach their doors (door reward, progress above 0.9) but never clear |
| Early hazards | forest_01, 06, 10, 14, 23, 28, 32_1, ... | 75-100% of episodes die, median at step 23-76; random play survives longer |
| Mechanisms | forest_11, 16, 20, 27, 27_1, 31, ... | Rarely die, stall part way at levers, pushers and platforms |

Adding steps did not help: team trained another 1M steps on all 36 levels at learning rate 3e-4 and still cleared the
same four. The hard part of each level is reached a few times per episode or never, so it gives almost no signal.

## What changes

1. **Frontier starts.** The game replays deterministically from a fresh episode (go_explore.py relies on this), so a
   reached state is stored as the joint action string that led to it. Every training episode reports the startable
   cells it visited (both roles alive, out of deadly liquid, standing). On target levels half of the episodes begin at
   one of the highest-progress cells; the other half, and every review-level episode, begin at the spawn, which is what
   the evaluation measures. After a replay the reward state is rebuilt so only progress beyond the restored state pays.
2. **Explorers (Go-Explore phase 1).** One process replays archived cells of the target levels and continues with
   sticky random actions, adding the new cells it finds. It produces no PPO data.
3. **Longer discount.** gamma 0.997 instead of 0.99. Rewards are scaled by 0.1, the actor's and critic's gradients are
   clipped separately, and the first 20,000 steps train only the critic, because the parent's values were learned with
   another discount and scale.
4. **Batches.** One group of target levels at a time, 70% of the episodes, with 30% on levels already cleared so they
   are not forgotten. Targets cleared less often from the spawn are drawn more often. `plan.py` runs finishing (A,
   200k steps), then mechanisms (C), then early hazards (B, 250k): mechanism levels stall deep in the level, where a
   frontier start saves the most, while early hazards kill within about 25 steps of the spawn, where it saves little.
   Every batch stops early once all its targets clear from the spawn in at least 60% of recent episodes.
5. **Enabling credit, as a controlled comparison** (`enabling.py`, `--enabling`). A reviewer pointed out that a shared
   reward does not by itself lead to cooperation, and that the role whose action lets its partner progress gets no
   credit of its own. With `--enabling`, the role that switched on a lever/pusher -> platform group (cooperation.py's
   operator) earns +2 when its partner then enters that group's platform area (once per group and episode), +0.05 a
   step while the partner stays there with the group on (at most +1 per group), and -2 when the episode ends in a death
   within 30 steps of its premature release; positive credit is capped at +6 per role and episode (a clear pays +50).
   The team reward stays shared and unchanged. C is trained twice from A's result with the same steps (250k each):
   once with the credit and once without; both are evaluated on the same seeds and the better one continues into B.
   Mechanism groups exist on C and on five of the seven B levels, but not on A's levels, so A uses the team reward
   only.
6. **A reward that does not read through walls** (`nowall.py`, `--no-wall`, C and B). With `--no-wall` the reward, the
   archive's cell progress and the stall cutoff read `LevelGrid.door_distance` as before, except that a closed foot
   tile may not read closer than the last ordinary tile the role stood on in this episode. A reading through a wall
   never pays, and progress made inside closed tiles pays once the role is back on an ordinary tile. The reading is
   never closer than door_distance's, so the reward pays at most what joint_progress_v1 pays, and less only on
   closed-tile steps. Both C arms and B use it and record `joint_progress_v1_nowall`; A was already running when it
   was added and keeps `joint_progress_v1`. The observation is the same in every batch. `team_ippo.games.Game.step`
   reads the distance inline, so `games.py` writes that step out again for `--no-wall` instead of changing team_ippo.

forest_16 is left out of training and evaluation. `LevelGrid.door_distance` uses a tile's 8 neighbours when the foot
tile is closed; in a shaft next to forest_16's spawn that reads 5 tiles to Fireboy's door through a wall corner
instead of about 258, so one jump there pays nearly all of that role's route reward and shows as progress 0.98
(measured step by step in a game). The same function feeds the observation (own and partner door distance), which is
left as it is so the policy's input does not change. A scan of the cached maps finds closed tiles that could read
through a wall on almost every other plan level as well (all but forest_01 and forest_13_1), mostly tiles marked as
ground; whether a foot point reaches them depends on the ground's real shape, which the tile map cannot tell. That is
why C and B use the no-wall reward (item 6) and every evaluation reports a no-wall progress next to the usual one.

The budgets were cut from A 300k, C 500k per arm and B 500k once training ran at about 14 steps a second.

All of this stays pure IPPO: no demonstrations in training, each role its own actor, critic and optimizer, and each
critic sees only its own role's observation. The enabling credit is reward shaping on one role's own reward, not a
centralized critic or shared parameters, and the no-wall distance only changes what the shared reward reads.

## Files

| File | Purpose |
|---|---|
| `cells.py` | Cell key of a state on any level and the startable check |
| `games.py` | Training worker with archived starts, explorer process, `FrontierGames` |
| `archive.py` | Cells per level, training and explorer pools |
| `ppo.py` | PPO update with separate clipping and a critic-only phase |
| `enabling.py` | Enabling credit for the operator of a lever/pusher -> platform group, from cooperation.py's events |
| `nowall.py` | The door distance the C and B reward reads: door_distance, but on a closed foot tile never closer than the last ordinary tile |
| `collect.py` | Rollout collection (team_ippo's, with scaled rewards; a role's enabling credit goes into its own reward) |
| `train.py` | One training batch (`--enabling` adds the enabling credit, `--no-wall` the no-wall distance) |
| `evaluate.py` | Frozen evaluation from the spawn, sampled or greedy actions, several checkpoints on the same seeds; every episode also gets the no-wall progress; `--cooperation` adds cooperation.py's events |
| `plan.py` | Smoke tests, baseline, A, the two C arms and the choice between them, B, final comparison, cooperation checks |
| `run_until.py` | Runs the plan until a deadline: a step starts only if it can still finish, and a training batch still running is asked to stop and save before the deadline |
| `check_replay.py` | Checks that replays restore the recorded state and measures replay speed |
| `test_frontier.py` | Unit tests without a browser |

## Usage

```
.venv/Scripts/python.exe -m unittest frontier_ippo.test_frontier
.venv/Scripts/python.exe -m frontier_ippo.check_replay OUT forest_03 forest_07
.venv/Scripts/python.exe -m frontier_ippo.plan --out ippo_levels_run_frontier_plan --envs 5 --explorers 1 \
    --wait-log level_evaluation/coop_diag/runner.log   # starts once the cooperation diagnosis is done
.venv/Scripts/python.exe -m frontier_ippo.plan --out ippo_levels_run_frontier_plan --envs 5 --explorers 1 \
    --after-pid PID                                    # takes over once an earlier plan process has exited
.venv/Scripts/python.exe -m frontier_ippo.train --targets forest_03 forest_03_1 forest_12_1 \
    --review forest_06_1 forest_12 forest_26 forest_07 --steps 300000
.venv/Scripts/python.exe -m frontier_ippo.train --targets forest_20 forest_27 --init PATH --archive PATH --enabling --no-wall
.venv/Scripts/python.exe -m frontier_ippo.evaluate OUT mixed=PATH frontier=PATH --levels forest_03 --mode both --cooperation
```

A `STOP` file in a run directory ends training at the next update with a `stopped` checkpoint; in the plan directory
it stops the plan between steps. A plan started with `--after-pid` waits for the earlier plan to exit; if that plan was
stopped with both `STOP` and `STOP.handoff` in the plan directory, the new plan removes both files and carries on from
`plan_status.json`. Checkpoints use the `firewater.ippo.v1` format with `max_steps` 2000 and the ego
observation, so `evaluate_levels.py` (including cross-play and the cooperation metrics) reads them directly.

## Outputs of a training batch

`config.json`, `checkpoints/`, `episodes.csv` (with `start`, `start_steps`, `start_key`, `start_outcome`, and with
`--enabling` the per-role credit and the counts of assists, holds and failures it paid; with `--no-wall` the no-wall
progress and joint progress, each role's capped steps, and those capped by 10 or more tiles as `nowall_leaks_*`:
mostly wall reads, though not every one need be, and what they cost shows as progress minus no-wall progress),
`updates.csv`, `explore.csv`, `archive.json`, `training_summary.json` (per level: spawn and archived episodes and wins,
recent spawn clear rate, archive frontier; replay and explorer step counts; the enabling and no-wall totals).
`team_return` excludes the replayed part and the enabling credit; the reward-part columns include the replayed part.
`progress` and `joint_progress` always read door_distance, in every batch and evaluation, so they compare across
runs; with `--no-wall` the reward parts (`route`, `together`, `assist`) are the no-wall ones the reward paid.

## Cooperation checks

The reviewer's second question was how to tell cooperation from two individual strategies that happen to raise the
shared reward. The plan answers it with checks that do not use the training signal:

| Check | Tool | What it shows |
|---|---|---|
| Positive control | `level_evaluation/coop_diag/demo_control.py` | The recorded demonstrations replayed and measured with cooperation.py: what the metrics report for play that does cooperate. Evaluation only |
| Partner replacement | `level_evaluation/coop_diag/run_pairs.py` | The final checkpoint in self-play, and with each role's partner replaced by a random or an idle partner (`evaluate_idle.py`). A role that relies on its partner loses clears and progress when the partner is replaced |
| Report | `level_evaluation/coop_diag/partner_report.py` | Self-play against random play, and each role's drop when its partner is replaced, with permutation tests; the demonstrations as reference |
| Mechanism clears | `evaluate.py --cooperation` | Clears on C and B levels, which need one role to operate a lever or pusher for the other, with the events per episode |

For the enabling arm, assists are what the credit pays for, so their count is a training target and no longer
independent evidence; clears on mechanism levels and the partner-replacement drop remain independent. The diagnosis
of the existing checkpoints (`level_evaluation/coop_diag/analysis.md`) found no evidence of cooperation: mixed was no
better than random play in assists, and replacing either partner made no significant difference.

## Results

The plan finished on 2026-12-22 at 02:07. The full write-up is in
[level_evaluation/training_report/README.md](../level_evaluation/training_report/README.md) (sections "frontier 計畫" and
"合作評估三"), and the run files are in `level_evaluation/training_report/data/ippo_levels_run_frontier_plan/`.
The checkpoints at the end of A, both C arms and B are shared in `checkpoints/shared/` (names containing
`ippo_levels_run_frontier_plan_`); their SHA-256 hashes are in the training report's "共用 checkpoint" section.

- **Batches.** A trained 200,960 steps, each C arm 250,000 and B 250,000, so the final checkpoint is at 2,528,864 steps.
  B ran in two parts (183,040 steps, then 66,960 from its checkpoint) because the machine was only available until 09:30.
- **Clears from the spawn.** Of the 15 target levels, only forest_06 was ever cleared from the spawn during training
  (once in 33 spawn episodes, late in B). Every batch evaluation cleared 0 target episodes; all its clears were on the
  review levels.
- **Enabling credit.** The two C arms tied at 12/36 clears with 4 episodes with an assist each; neither cleared a
  mechanism target. The credit was paid in 20 of 401 C episodes (all forest_20) and 66 of 1,302 B episodes (64 on
  forest_32_1, which was never cleared).
- **Final comparison** (4 sampled episodes per level). Frontier 18/76 against mixed 14/76 on the 19 training levels
  (p = 0.55), 2/60 against 1/60 on the targets, and 0/24 for both on validation.
- **Cooperation checks** (5 levels x 5 episodes). Self-play 5/25 clears, all on forest_07; two random roles 0/25.
  Episodes with an assist: 5/25, the same as two random roles. With an idle partner, the remaining role's own progress
  did not drop (Fireboy 0.47 -> 0.50, Watergirl 0.48 -> 0.52). In every frontier evaluation that records cooperation
  events, none of the 77 clears had an assist.

## Notes

- Replay check (`check_replay.py`, 200-step sticky-random runs, then a replay of the last startable prefix):
  forest_03 and forest_16 replay exactly; forest_07 differs by 0.8 px after the game's own retry; forest_04, which
  has movable objects, differs by 5 px in the same page and 13 px in a fresh page. All four restored into the
  recorded cell. A replay can still end in a neighbouring cell (`mismatch`); such starts are states reached by real
  play from the spawn. A cell whose replay ends the episode or reaches an unsafe state twice is no longer offered.
- Replaying costs about 50-160 ms a step (fast steps, without observations or rewards). Explorers therefore explore
  for at least a quarter of the prefix length, and their reports are read during rollouts so they never wait.
- Six browsers (5 training games and 1 explorer) match the memory of earlier 6-game runs on this machine; each
  browser takes about 0.7-0.9 GB.
- Steps spent on replays and explorers are not training samples; they are logged separately.
- Starting from the mixed weights is meant to raise the clear rate. For a clean claim that cooperation emerges from
  pure RL, the final recipe should also be run from scratch on 2-3 seeds.

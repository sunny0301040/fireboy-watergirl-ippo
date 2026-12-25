"""FirewaterEnv with the live ego or ego3 observation (ego_obs_v2.encoder.LiveEgoEncoder).

The only differences from firewater_env.FirewaterEnv are in load_level: the encoder is LiveEgoEncoder, the reader
installed into controlled_driver.js is firewater_state_reader.js followed by live_parts.js, which adds d['live_parts']
to the devices the encoder reads live, and wind_state.js, which adds d['wind'] (blowing, and which characters the
air stream pushes) to every fan; once the driver is installed static_parts.js reads every device's static solid
bodies (they never move) for the encoder's rays and 9x7 grid, and for ego3 winds.js reads every fan's air stream and
the characters' weights. Both existing files are read, not changed. Every snapshot field the reader already gave is
unchanged, so rewards, cell keys and anything else that reads snapshots see the same values.
"""
from __future__ import annotations

import json
from pathlib import Path

from features import TeamReward
from firewater_env import HERE as ROOT, FirewaterEnv
from .encoder import LiveEgoEncoder

PACKAGE = Path(__file__).resolve().parent
OBSERVATIONS = ('ego', 'ego3')  # LiveEgoEncoder with devices=False / True


def reader_source(ids):
    """firewater_state_reader.js, then live_parts.js on its result for the given device ids, then wind_state.js: one
    function expression."""
    base = (ROOT/'firewater_state_reader.js').read_text(encoding='utf-8')
    extra = (PACKAGE/'live_parts.js').read_text(encoding='utf-8')
    wind = (PACKAGE/'wind_state.js').read_text(encoding='utf-8')
    return ('(request) => {\n const base = (\n' + base + '\n);\n const live = (\n' + extra + '\n);\n'
            ' const wind = (\n' + wind + '\n);\n'
            ' return wind(live(base(request), ' + json.dumps(sorted(ids)) + '));\n}')


class LiveEgoEnv(FirewaterEnv):
    def __init__(self, page, *, observation='ego', **kwargs):
        if observation not in OBSERVATIONS:
            raise ValueError('ego_obs_v2 extends the ego and ego3 observations only.')
        super().__init__(page, observation=observation, **kwargs)

    def load_level(self, page, level_path):
        """firewater_env.FirewaterEnv.load_level with LiveEgoEncoder and the extended reader."""
        self.page = page;self.level_path = str(level_path)
        self.level = json.loads(Path(level_path).read_text(encoding='utf-8-sig'))
        encoder = LiveEgoEncoder(self.level, devices=self.observation == 'ego3')
        if getattr(self, 'encoder', None) is not None and encoder.names != self.encoder.names:
            raise ValueError('The new level changes the observation layout; use the ego observation for several levels.')
        previous = getattr(self, 'rewards', None)
        self.encoder = encoder;self.rewards = TeamReward(self.reward_condition, level=self.level)
        if previous is not None:
            self.rewards.death_penalty = previous.death_penalty
        driver = (ROOT/'controlled_driver.js').read_text(encoding='utf-8')
        manifest = {k: self.level[k] for k in ('level_path', 'map', 'entities', 'liquids')}
        installed = page.evaluate(driver, {'level': manifest, 'reader_source': reader_source(encoder.live_ids), 'dt': self.dt})
        encoder.set_static_parts(page.evaluate((PACKAGE/'static_parts.js').read_text(encoding='utf-8')))
        if encoder.device_inputs:  # ego3's air stream inputs
            encoder.set_winds(page.evaluate((PACKAGE/'winds.js').read_text(encoding='utf-8')))
        self._last_live = installed['snapshot'];self._first_reset = True;self._needs_reset = True

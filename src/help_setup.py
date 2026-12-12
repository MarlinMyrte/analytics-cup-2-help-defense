"""Final-model assembly: threats(frame) with one defender's position optionally overridden."""

import numpy as np
from src.threat_model import E, threat_frame
from src.possession_setup import ball_handler
from src.court_data import WIN

_orig_snap = E.snapshot_n; DOVR = {}; DVEL = {}         # DOVR: defender id -> (x, y) override, velocity set to zero; DVEL: defender id -> velocity set after that

# A snapshot in which chosen defenders are moved to a given spot or given a given speed. Used for: pricing the helper at any spot of the search.
def _snap(fr_, f, side, flip, win=WIN):
    sn = _orig_snap(fr_, f, side, flip, win)
    for pid, xy in DOVR.items():
        if pid in sn['def']: sn['def'][pid]['xy'] = np.array(xy, float); sn['def'][pid]['v'] = np.zeros(2)
    for pid, v in DVEL.items():
        if pid in sn['def']: sn['def'][pid]['v'] = np.array(v, float)
    return sn
E.snapshot_n = _snap

# The threat of every offensive player at a frame, with any helper overrides applied. Used for: every price in the excess threat search and the walkthrough.
def threats(f, only=None): return threat_frame(f, ball_handler(f), only)

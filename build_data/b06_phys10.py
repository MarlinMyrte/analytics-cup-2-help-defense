"""How fast can a player speed up, and how hard can he brake?
Used for: physical_model, the speed curve and braking of every defender, and with it the time a helper needs to reach a spot.
phys10.json: closeout physics from all 10 games' tracking (25 fps, ft, ft/s).
Per player-game speed series -> (1) standing-start acceleration curve (gain in speed at the times GAIN_T after a standing start that reaches SPRINT_FT_S), (2) braking (decel) when a fast player stops."""

import os, sys, json, collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src import config, skc_data
from src.court_data import FPS, GAMES

STAND_FT_S, SPRINT_FT_S = 3.0, 12.0      # assumptions: a player is standing at or below STAND_FT_S; a sprint reaches SPRINT_FT_S
WINDOW_S = 2.0                           # assumption: time allowed to reach the sprint speed / to come to a stop
ONSET_WAIT_S = 1.0                       # assumption: longest a player stays at or below STAND_FT_S after the first frame before the run begins
SMOOTH = 3                               # assumption: frames of the running mean of the speed series
GAIN_T = np.array([.24, .48, .76, 1.0, 1.48, 2.0])   # assumption: times (s) after the start at which the speed gain is read
BRAKE_WIN_S = 0.48                       # assumption: window (s) over which the braking drop is measured
SPACING_S = 2.4                          # assumption: minimum time between two events of one player
W, WAIT, BW_, GAINF, SPACING = round(WINDOW_S * FPS), round(ONSET_WAIT_S * FPS), round(BRAKE_WIN_S * FPS), np.round(GAIN_T * FPS).astype(int), round(SPACING_S * FPS)

# Reads one game's tracking and returns each player's speed in every frame (detected positions only). Used for: measuring the speed gain after a standing start and the braking.
def load(game):
    sp = collections.defaultdict(dict)
    for line in skc_data.tracking_lines(game):
        r = json.loads(line); f = r['frameIdx']
        for p in r['homePlayers'] + r['awayPlayers']:
            if p.get('isDetected', 1) and p.get('speed') is not None and p.get('playerId') is not None: sp[p['playerId']][f] = p['speed']
    return sp
starts, brakes = [], []
for g in GAMES:
    sp = load(g); print(g, flush=True)
    for pid, d in sp.items():
        fs = np.array(sorted(d)); v = np.array([d[f] for f in fs]); v = np.convolve(v, np.ones(SMOOTH) / SMOOTH, mode='same'); n = len(v)
        i = 0
        while i < n - SPACING:
            if v[i] <= STAND_FT_S and fs[i + W] - fs[i] == W and v[i:i + W + 1].max() >= SPRINT_FT_S:
                j = i
                while j + 1 < n and v[j + 1] <= STAND_FT_S and j - i < WAIT: j += 1
                if j + W < n and fs[j + W] - fs[j] == W:
                    starts.append([v[j + k] - v[j] for k in GAINF] + [v[j:j + W].max()]); i = j + SPACING; continue
            i += 1
        i = 0                                                    # braking: fast (>= SPRINT_FT_S) then <= STAND_FT_S within WINDOW_S
        while i < n - SPACING:
            if v[i] >= SPRINT_FT_S and fs[i + W] - fs[i] == W and v[i:i + W + 1].min() <= STAND_FT_S:
                seg = v[i:i + W + 1]; k = int(np.argmax(seg <= STAND_FT_S)); best = max((seg[m] - seg[m + BW_]) / BRAKE_WIN_S for m in range(0, max(k - BW_, 0) + 1)) if k >= BW_ else np.nan
                brakes.append([best, seg[:k + 1].max() if k else v[i]]); i += SPACING; continue
            i += 1
S = np.array(starts); B = np.array([b for b in brakes if np.isfinite(b[0])]); T = GAIN_T
out = dict(n_starts=len(S), t=T.tolist(), gain_median=[float(np.median(S[:, k])) for k in range(len(GAIN_T))], n_brakes=len(B), brake_decel=float(np.median(B[:, 0])))
json.dump(out, open(os.path.join(config.DATA, 'phys10.json'), 'w'), indent=1); print(json.dumps(out))

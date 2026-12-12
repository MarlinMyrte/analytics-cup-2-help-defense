"""How far from the basket does each player take their shots?
Used for: threat_model, the distance band in which a player is assumed to take a shot (his comfort band).
Per-player d80 (the distance within which 80% of their attempts fall) from the SEASON AGGREGATES ONLY (zone shares + avg_attempts_distance). No shot events, no tracking."""

import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src import config, skc_data
from scipy.optimize import brentq
from src.court_data import ARC_R, CORNER_Y, MIN_ATTEMPTS

D_SHARE = 0.8          # assumption: d80 is the distance within which 80% of their attempts fall
a = skc_data.load_csv('aggregates/acb_shotsaggregates_20252026.csv')
tot = a[a.team_name == 'total']; a = pd.concat([a[~a.player_id.isin(tot.player_id)], tot])
K = a[a.attempts > MIN_ATTEMPTS].copy()

# zone order and distance ranges (ft from the hoop centre); far = far + backcourt + other
Z = ['RA', 'paint', 'mid', 'corner3', 'above3', 'far']; RNG = dict(RA=(0, 4), paint=(4, 16), mid=(16, ARC_R), corner3=(CORNER_Y, 23), above3=(ARC_R, 30), far=(30, 60))
col = dict(RA=['zone_restricted_area_attempts'], paint=['zone_paint_non_ra_attempts'], mid=['zone_mid_range_attempts'], corner3=['zone_corner_3_attempts'], above3=['zone_above_break_3_attempts'], far=['zone_far_attempts', 'zone_backcourt_attempts', 'zone_other_attempts'])
for z in Z: K['s_' + z] = K[col[z]].sum(axis=1) / K.attempts
S = K[['s_' + z for z in Z]].values

# ---- Tilt: uniform within zone, tilted by exp(lam * d) with one lam per player so the mean equals avg_attempts_distance
g = {z: np.linspace(RNG[z][0], RNG[z][1], int((RNG[z][1] - RNG[z][0]) * 100) + 1) for z in Z}

# Spreads a zone's attempts over the distances inside it; lam says whether they sit toward the far end, the near end or evenly. Used for: mean_of and d80_of.
def dens(lam):                                   # lam = +-inf puts every attempt of a zone at its far / near end
    out = []
    for z in Z:
        x = g[z]
        if np.isinf(lam): w = (x == (x.max() if lam > 0 else x.min())).astype(float)
        else: w = np.exp(lam * (x - (x.max() if lam >= 0 else x.min())))
        w /= w.sum(); out.append(w)
    return out

# The average shot distance that a given spread (lam) implies for a player. Used for: finding the spread that matches their season average distance.
def mean_of(s, lam):
    d = dens(lam); return sum(s[i] * (d[i] * g[Z[i]]).sum() for i in range(len(Z)))
# Solve the tilt so that the mean equals their average attempt distance. If the zone shares cannot reach it, the closest fit is the extreme tilt (all attempts at the far or near end of each zone).
lam_l = []
for s, target in zip(S, K.avg_attempts_distance.values):
    if target >= mean_of(s, np.inf): lam = np.inf
    elif target <= mean_of(s, -np.inf): lam = -np.inf
    else:
        lo, hi = -1.0, 1.0
        while mean_of(s, hi) < target: hi *= 2
        while mean_of(s, lo) > target: lo *= 2
        lam = brentq(lambda t: mean_of(s, t) - target, lo, hi)
    lam_l.append(lam)

# The distance within which 80% of a player's attempts fall under a given spread. Used for: the player's d80, their shooting range.
def d80_of(s, lam):
    d = dens(lam); x = np.concatenate([g[z] for z in Z]); p = np.concatenate([s[i] * d[i] for i in range(len(Z))]); o = np.argsort(x, kind='stable'); x, p = x[o], p[o]; c = np.cumsum(p); c /= c[-1]
    return float(np.interp(D_SHARE, c, x))
K['d80'] = [d80_of(s, lam) for s, lam in zip(S, lam_l)]
K[['player_id', 'attempts', 'd80']].round(3).to_csv(os.path.join(config.DATA, 'aggregates_d80.csv'), index=False)

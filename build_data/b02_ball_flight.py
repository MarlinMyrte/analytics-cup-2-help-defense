"""What the ball does in flight: duration, speed and height of a pass
Used for: pass_model, how long a pass takes in the air from its length.
ball_flight.json: what the ball does between release and catch on completed passes (all 10 games, raw ball tracking at 25 fps, ft).

Sample: completed passes, not inbounds, not backcourt, with a distance and start/end frames (3,025 passes).
 flight_a, flight_b : pass duration = a + b * distance, OLS on (endFrame - startFrame) / 25 against the event's passer-receiver distance
 vb_med, vb_sig     : ball speed of the Monte-Carlo pass model, lognormal (horizontal: the model divides the horizontal lane length by it).
                      vb_med = 1 / flight_b. In duration = a + D / v the slope isolates the speed of the ball in flight; plain distance / duration also folds in the fixed time
                      a at release and catch and would give a higher speed.
                      vb_sig = IQR / 1.349 of log(distance / duration) per pass, a robust sd: the duration is rounded to 25 fps frames and 1,000+ passes last 10 frames or fewer, so the plain sd
 peak_d, peak_z     : ball peak height by pass length. Passes are cut by distance at the quantiles 0, .2, .4, .6, .8, .9, 1 (quintiles, with the top quintile split in two so that the longest passes, which have the highest arcs, get their own knot instead of a flat extension); peak_d = median distance of the group,
                      peak_z = median of the per-pass maximum ball height inside the flight.
 z0                 : median ball height at the release frame."""

import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src import config, skc_data
from scipy.stats import norm
from src.court_data import GAMES, FPS, events

PEAK_EDGES = [0, .2, .4, .6, .8, .9, 1.0]   # distance quantiles of the ball-height groups (five fifths, the top fifth split in two)
NGRP = len(PEAK_EDGES) - 1
IQR_SDS = norm.ppf(.75) - norm.ppf(.25)     # interquartile range of a normal distribution in standard deviations (1.349)

# Reads the ball's position in the frames of the wanted passes of one game. Used for: measuring flight time, ball speed and ball height.
def ball_tracks(game, wanted):
    """{frame: (x, y, z)} for every frame inside any wanted [start, end] window"""
    need = set()
    for s, e in wanted: need.update(range(s, e + 1))
    out = {}
    for line in skc_data.tracking_lines(game):
        r = json.loads(line); f = r['frameIdx']
        if f in need and r.get('ball') and r['ball'].get('xyz'): out[f] = tuple(r['ball']['xyz'])
    return out

if __name__ == '__main__':
    os.makedirs(config.DATA, exist_ok=True)
    dist, dur, vb, pk, z0 = [], [], [], [], []
    for g in GAMES:
        P = [p for p in events(g)['passes'] if p['complete'] and not p['inbounds'] and not p['backcourt'] and p.get('startFrame') is not None and p.get('endFrame') is not None and p.get('distance')]
        B = ball_tracks(g, [(p['startFrame'], p['endFrame']) for p in P]); print(g, len(P), flush=True)
        for p in P:
            s, e = p['startFrame'], p['endFrame']; dist.append(p['distance']); dur.append((e - s) / FPS)
            if s in B: z0.append(B[s][2])
            vb.append(p['distance'] / ((e - s) / FPS) if e > s else None)
            inside = [f for f in range(s + 1, e) if f in B]; pk.append(float(max(B[f][2] for f in inside)) if len(inside) >= 3 else None)
    dist = np.array(dist); dur = np.array(dur); b, a = np.polyfit(dist, dur, 1)
    V = np.array([v for v in vb if v]); L = np.log(V); sig = float((np.quantile(L, .75) - np.quantile(L, .25)) / IQR_SDS)
    okp = np.array([x is not None for x in pk]); d_ok = dist[okp]; z_ok = np.array([x for x in pk if x is not None])
    edges = np.quantile(d_ok, PEAK_EDGES); grp = np.clip(np.searchsorted(edges, d_ok, side='right') - 1, 0, NGRP - 1)
    out = dict(n_passes=int(len(dist)), flight_a=float(a), flight_b=float(b), n_speed=int(len(V)), vb_med=float(1 / b), vb_sig=sig,
               peak_d=[float(np.median(d_ok[grp == k])) for k in range(NGRP)], peak_z=[float(np.median(z_ok[grp == k])) for k in range(NGRP)], n_peak=[int((grp == k).sum()) for k in range(NGRP)], z0=float(np.median(z0)))
    json.dump(out, open(os.path.join(config.DATA, 'ball_flight.json'), 'w'), indent=1); print(out)

"""How a catch-and-shoot unfolds: where the catch happens and how long until the shot
Used for: the pass model (where the receiver catches the ball, pass_model) and the shot timing (seconds from catch to release, threat_model).
catch_params.json: constants of the catch-and-shoot sequence, from one sample.

SAMPLE. Every catch-and-shoot type shot (catchAndShoot, offMove, shakeAndRaise; no dribbles; catch-to-release <= 1.5 s) that follows a completed pass that is not an inbound pass: 359 shots.
The 1.5 s is SkillCorner's own definition of a catch-and-shoot (data dictionary, shots.md: `catchAndShoot` = true if releaseTime <= 1.5 s OR complexShotType = 'catchAndShoot').

CATCH-SPOT FACTOR alpha. During the pass the receiver keeps a share alpha of his velocity: catch spot = start position + alpha * velocity * flight time.
   Least-squares fit against the receiver's tracked position at the frame the pass ends, with the observed pass duration (end frame - start frame) as the flight time.
   The mean catch-spot error and the error if he stood still are stored with it.
LAG_SHOT  median time from the catch to the release of the shot (s) over the same shots: the time the receiver keeps moving before he shoots."""

import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src import config, skc_data
from src.court_data import GAMES, FPS, snapshot_n, flip_for, side_of_team
CST = ('catchAndShoot', 'offMove', 'shakeAndRaise')
CNS_MAX_S = 1.5      # SkillCorner's catch-and-shoot release limit in seconds from the start of the touch (data dictionary, shots.md)

# Finds the catch-and-shoot shots that follow a completed pass and attaches the tracking at the pass start, at the catch and at the shot. Used for: fit_alpha and the catch-to-release delay.
def linked_shots():
    out = []
    for g in GAMES:
        ev = skc_data.load_json(f'matches/{g}/{g}_dynamic_events.json'); gd = skc_data.load_json(f'matches/{g}/{g}_game_data.json'); fr = pickle.load(open(os.path.join(config.WORK, f'frames_{g}.pkl'), 'rb'))
        T = {t['id']: t for t in ev['touches']}; P = {}
        for p in ev['passes']:
            if p.get('complete') and p.get('receiverId') is not None and p['endFrame'] is not None and not p['inbounds']: P.setdefault((p['receiverId'], p['endFrame']), p)
        for s in ev['shots']:
            t = T.get(s.get('touchId'))
            if t is None or not s['location'] or s['dribblesBefore'] != 0 or s['complexShotType'] not in CST or (s['startFrame'] - t['startFrame']) / FPS > CNS_MAX_S: continue
            p = P.get((s['shooterId'], t['startFrame']))
            if p is None or p['startFrame'] not in fr or s['closestDefDist'] is None: continue
            side = side_of_team(gd, s['offTeamId']); fl = flip_for(g, s['period'], side); sn = snapshot_n(fr, p['startFrame'], side, fl)
            if s['shooterId'] not in sn['off'] or p['passerId'] not in sn['off']: continue
            ce = None                                                             # tracked positions at the frame the pass ends (stored by b03)
            if p['endFrame'] in fr:
                se = snapshot_n(fr, p['endFrame'], side, fl)
                if s['shooterId'] in se['off']: ce = se
            out.append(dict(game=g, s=s, p=p, t=t, sn=sn, ce=ce))
    return out

# Fits how far a receiver runs on before he catches the ball (the share alpha of his velocity), from the tracked catches. Used for: the pass model's catch spot.
def fit_alpha(L):
    """least-squares catch-spot factor on the shots with a tracked catch frame; returns alpha, n, mean error, mean error standing still"""
    S = [r for r in L if r['ce'] is not None]; num = den = 0.0
    for r in S:
        h = r['sn']['off'][r['s']['shooterId']]; d = h['v'] * ((r['p']['endFrame'] - r['p']['startFrame']) / FPS); e = r['ce']['off'][r['s']['shooterId']]['xy'] - h['xy']; num += d @ e; den += d @ d
    a = num / den; err = []; err0 = []
    for r in S:
        h = r['sn']['off'][r['s']['shooterId']]; d = h['v'] * ((r['p']['endFrame'] - r['p']['startFrame']) / FPS); e = r['ce']['off'][r['s']['shooterId']]['xy'] - h['xy']; err.append(np.linalg.norm(e - a * d)); err0.append(np.linalg.norm(e))
    return a, len(S), float(np.mean(err)), float(np.mean(err0))
if __name__ == '__main__':
    os.makedirs(config.DATA, exist_ok=True); L = linked_shots(); alpha, n, e, e0 = fit_alpha(L)
    lag = float(np.median([(r['s']['startFrame'] - r['t']['startFrame']) / FPS for r in L]))
    out = dict(alpha=float(alpha), n_alpha=n, err=e, err_standing_still=e0, lag_shot=lag, n_lag=len(L))
    json.dump(out, open(os.path.join(config.DATA, 'catch_params.json'), 'w'), indent=1); print('catch_params.json:', out)

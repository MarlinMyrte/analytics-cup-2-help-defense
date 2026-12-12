"""Is a jump shot a two or a three? The chance from the distance to the line
Used for: option_evaluator, to split a player's jump shots into twos and threes from his distance to the line.
p3_logistic.json: P(a jump shot is a three) as a logistic of the shooter's signed distance to the three-point line (ft beyond the line, measured at the plant = 8 frames before the shot's start frame).
Sample = located jump shots (every shot type except layup, dunk, hook, tip, heave, lob, floater) whose shooter is tracked at the plant frame and stands within -4..+3 ft of the line (outside that band P(three) is 0 or 1).
P(three) = expit((sd + shift) / scale), fitted by maximum likelihood. Used by option_evaluator. Writes cache/data/p3_logistic.json."""

import os, sys, json, pickle
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src import config, skc_data
from src.court_data import GAMES, snapshot_n, flip_for, side_of_team, arc_sd

NOT_JUMP = ['layup', 'dunk', 'hook', 'tip', 'heave', 'lob', 'floater']; PLANT = 8; BAND = (-4.0, 3.0)

# Collects each jump shot's distance to the three-point line at the plant and whether it was a three, then fits the logistic curve between them. Used for: p3_logistic.json.
def run():
    d = pd.read_pickle(os.path.join(config.DATA, 'shots_feat.pkl')); d = d[~d.cst.isin(NOT_JUMP)]; rows = []
    for g in GAMES:
        fr = pickle.load(open(os.path.join(config.WORK, f'frames_{g}.pkl'), 'rb')); gd = skc_data.load_json(f'matches/{g}/{g}_game_data.json'); ev = skc_data.load_json(f'matches/{g}/{g}_dynamic_events.json'); sh = {s['id']: s for s in ev['shots']}
        for r in d[d.game == g].itertuples():
            s = sh[r.id]; side = side_of_team(gd, s['offTeamId']); f = r.f - PLANT
            if f not in fr: continue
            sn = snapshot_n(fr, f, side, flip_for(g, s['period'], side))
            if r.shooter in sn['off']: rows.append((arc_sd(sn['off'][r.shooter]['xy']), int(r.three)))
    a = np.array(rows); n_all = len(a); a = a[(a[:, 0] >= BAND[0]) & (a[:, 0] <= BAND[1])]; sd, y = a[:, 0], a[:, 1]
    # How badly a given shift and scale explain the observed twos and threes. Used for: the optimiser that finds the best curve.
    def nll(t): p = np.clip(expit((sd + t[0]) / t[1]), 1e-9, 1 - 1e-9); return -(y * np.log(p) + (1 - y) * np.log(1 - p)).sum()
    t = minimize(nll, [1.0, 0.7], method='Nelder-Mead').x     # [1.0, 0.7] = starting value (shift, scale) of the optimiser only; the fit is the same from any start
    out = dict(shift=float(t[0]), scale=float(t[1]), n_jump_shots=int(n_all), n_in_band=int(len(a)), band_ft=list(BAND))
    json.dump(out, open(os.path.join(config.DATA, 'p3_logistic.json'), 'w'), indent=1); print('p3_logistic.json:', out)
if __name__ == '__main__': run()

"""The ShotQuality re-creation.

SkillCorner gives every shot in the open data a `shotQuality` score: the expected points of that shot, given where it was taken from and how the defense stood. We use that score as the value of a shot.
But the score exists only for shots that were taken, and the model needs the value of shots that were not, at any spot of the court and with the defenders wherever a helper could put them.
So we learn the score from the shots of the 10 games with a gradient-boosting model and ask it for any spot and any defender distance. Shots under 6 ft use a second model that also sees the second-nearest defender and where the two nearest defenders stand;
all other shots use the five-input model (distance, angle, three or two, off the dribble, closest defender distance). The model value rises with the distance of the closest defender, and the outputs stay inside the range of the real scores.
How well the re-creation reproduces SkillCorner's score is measured on games the model did not see (leave-one-game-out R2)."""

import os, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from src import config
from src.court_data import HOOP, GAMES, RIM_FT, angle, events, training_shots
warnings.filterwarnings('ignore')

# ShotQuality re-creation: gradient-boosting settings (depth 3, learning rate 0.06, 250 iterations, min leaf 15, increasing in defender distance, outputs clipped to the range of the ShotQuality values in the training shots);.
# The boosted-tree model with the shared settings. Used for: both ShotQuality models.
def gbm(mono): return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.06, max_iter=250, min_samples_leaf=15, monotonic_cst=mono, random_state=0)

# Where the two nearest defenders stand relative to the shooter and the basket. Used for: the rim model's inputs.
def def_feats(hxy, defs):
    """d1, d2, a1, s1, a2, s2 for a shooter at hxy and an iterable of defender xy"""
    h = np.asarray(hxy, float); to = HOOP - h; L = float(np.linalg.norm(to)); u = to / max(L, 1e-9); l = np.array([u[1], -u[0]])
    P = np.asarray(defs, float).reshape(-1, 2); rel = P - h; r = np.hypot(rel[:, 0], rel[:, 1]); o = np.argsort(r)[:2]; a = rel @ u; s = np.abs(rel @ l)
    return [float(r[o[0]]), float(r[o[1]]), float(a[o[0]]), float(s[o[0]]), float(a[o[1]]), float(s[o[1]])]
F_NEW = ['dist', 'ang', 'three', 'od', 'd1', 'd2', 'a1', 's1', 'a2', 's2']

# Reads the shot snapshots from b07, adds the defender features and the shot group. Used for: training the rim model.
def load_rim():
    s = pd.read_pickle(os.path.join(config.DATA, 'shot_snaps.pkl')); X = np.array([def_feats((r.hx, r.hy), r.defs) for r in s.itertuples()]); 
    for k, n in enumerate(['d1', 'd2', 'a1', 's1', 'a2', 's2']): s[n] = X[:, k]
    s['group'] = np.where(s.dist < RIM_FT, 'rim', np.where(s.three == 1, 'three', 'mid')); return s

# Fits the rim model from the chosen features, with ShotQuality rising with defender distances. Used for: the second-defender model M3.
def fit_rim(d, feats): return gbm([1 if f in ('d1', 'd2') else 0 for f in feats]).fit(d[feats].values, d.sq.values)

# Builds the training table for the jump-shot model from every usable shot of the 10 games. Used for: the fit at import.
def build_jump():
    rows = []
    for g in GAMES:
        for s in training_shots(events(g)):
            rows.append(dict(game=g, dist=s['distance'], ang=angle(np.array(s['location'])), three=int(s['three']), od=int((s['dribblesBefore'] or 0) > 0), cdd=s['closestDefDist'], sq=s['shotQuality'], made=int(s['outcome'])))
    d = pd.DataFrame(rows); d['group'] = np.where(d.dist < RIM_FT, 'rim', np.where(d.three == 1, 'three', 'mid')); return d
D2 = build_jump(); F = ['dist', 'ang', 'three', 'od', 'cdd']
SQ_MIN, SQ_MAX = float(D2.sq.min()), float(D2.sq.max())   # clip range: lowest and highest ShotQuality value in the training shots

# Fits the boosted-tree model for jump shots, with ShotQuality rising with defender distance. Used for: the five-input ShotQuality model.
def fit_jump(d): return gbm([0, 0, 0, 0, 1]).fit(d[F].values, d.sq.values)
SQM2 = fit_jump(D2)

# Predicted ShotQuality of a shot from distance, angle, three or two, off the dribble and defender distance. Used for: sq_p away from the rim.
def sq_p2(dist, ang, three, od, cdd): return float(np.clip(SQM2.predict([[dist, ang, three, od, cdd]])[0], SQ_MIN, SQ_MAX)) / 100
_S = load_rim(); M3 = fit_rim(_S, F_NEW)

# ShotQuality (0 to 1) of a shot: the second-defender model near the rim, the five-input model elsewhere. Used for: sq_value.
def sq_p(dist, ang, three, od, cdd, xy=None, defs=None):
    """ShotQuality (0-1) of a shot; xy = shooter spot and defs = defender positions, both needed for the second-defender model used under RIM_FT"""
    if defs is not None and xy is not None and dist < RIM_FT:
        d1, d2, a1, s1, a2, s2 = def_feats(xy, defs)
        return float(np.clip(M3.predict([[dist, ang, three, od, cdd, d2, a1, s1, a2, s2]])[0], SQ_MIN, SQ_MAX)) / 100
    return sq_p2(dist, ang, three, od, cdd)
if __name__ == '__main__':
    print('rows used', len(D2)); print(D2.groupby('group').agg(n=('sq', 'size'), sq=('sq', 'mean'), made=('made', 'mean'), dmin=('dist', 'min'), dmax=('dist', 'max')).round(2))
    pred = np.zeros(len(D2))                                                       # leave-one-game-out
    for g in GAMES:
        tr = D2.game != g; pred[~tr.values] = fit_jump(D2[tr]).predict(D2.loc[~tr, F].values)
    D2['pred'] = np.clip(pred, SQ_MIN, SQ_MAX); r2 = lambda y, p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print('leave-one-game-out R2:', {k: round(r2(g.sq.values, g.pred.values), 3) for k, g in D2.groupby('group')}, 'all', round(r2(D2.sq.values, D2.pred.values), 3))
    print()
    S = _S; r2 = lambda y, p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(); print('rows', len(S), S.group.value_counts().to_dict())
    pr = np.zeros(len(S))                                                           # leave-one-game-out
    for g in GAMES:
        te = (S.game == g).values; pr[te] = fit_rim(S[~te], F_NEW).predict(S.loc[te, F_NEW].values)
    pr = np.clip(pr, S.sq.min(), S.sq.max()); print('leave-one-game-out R2:', {k: round(r2(S[S.group == k].sq.values, pr[(S.group == k).values]), 3) for k in ('rim', 'mid', 'three')}, 'all', round(r2(S.sq.values, pr), 3))

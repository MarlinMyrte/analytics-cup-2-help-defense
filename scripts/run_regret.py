"""Help-defense excess threat of one helper over the window from the pick to the shot (for the Campazzo-Tavares pick and roll).
Game run: HELPDEF_PROFILE=game PICK_ID=<pick id> HELPER_ID=<player id> python scripts/run_regret.py (scripts/run_game.py starts them all; settings in config.GAME_SETTINGS)
 - 12 time steps (WINDOW_FRAMES in possession_setup, about 0.3 s apart).
 - Responsibility: at every step each offensive player belongs to the helper who can reach him first (median-effort movement profile, straight run). A helper's cost at a step = the sum of the threats of the players in his cell,
   priced with the helper placed at the spot in question and everyone else as tracked.
 - ACTUAL path = his tracked positions. BEST path = minimum-cost route found by dynamic programming over a 5 ft grid (start spot and velocity as observed, at most 12.85 ft/s, every step priced for real).
 - Steps where his actual cost is below THR (0.15) are pinned to his tracked position: no better path is sought there.
 - Excess threat = trapezoid integral of (actual cost - best cost), in threat-seconds; also reported as a share of the actual cost."""

import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src import config
import time, json, itertools, pickle
from src.court_data import FPS, HALF_LEN, HALF_WID
import numpy as np
from src import help_setup as DH
from src.possession_setup import FLIP, HELPERS, NM, NOT_IN_CELLS, PICK_ID, REF_FRAME, SIDE, WINDOW_FRAMES, fr
from src.threat_model import PR50
from src import physical_model as CM2

SP = config.GAME_SETTINGS['GRID_FT'] if config.PROFILE == 'game' else 5.0      # computation setting: grid spacing of the path search (ft)
VCAP = PR50['V']              # speed cap of the best path = top speed of the median movement curve
PID = int(os.environ.get('HELPER_ID', HELPERS[0])); assert PID in HELPERS; F = WINDOW_FRAMES; K = len(F)
tt = np.array([f / FPS for f in F])
s0 = DH._orig_snap(fr, F[0], SIDE, FLIP); p0 = np.array(s0['def'][PID]['xy'], float); v0 = np.array(s0['def'][PID]['v'], float)
ACT = {k: tuple(map(float, DH._orig_snap(fr, F[k], SIDE, FLIP)['def'][PID]['xy'])) for k in range(len(F))}

# Court position of a grid cell, or of the helper's real spot at a step. Used for: every pricing and every path step.
def xy(c): return np.array(ACT[c[1]], float) if isinstance(c[0], str) else p0 + SP * np.array(c, float)

# True if a spot is inside the attacking half court. Used for: keeping the search grid on the court.
def inside(q): return -HALF_LEN <= q[0] <= 0 and abs(q[1]) <= HALF_WID      # the attacking half court

# True if the helper could reach a grid cell by step k from his start position and speed. Used for: keeping the search to cells he could actually run to.
def in_env(c, k):
    q = xy(c); d = float(np.hypot(*(q - p0)))
    if d < 1e-9: return True
    return d <= float(CM2.dist_covered(tt[k] - tt[0], float(np.dot(v0, (q - p0) / d)), PR50))
R = int(np.ceil(VCAP * (tt[-1] - tt[0]) / SP));      # grid radius: farthest he can run in the window
cells = [(i, j) for i in range(-R, R + 1) for j in range(-R, R + 1) if inside(xy((i, j)))]
env = [[c for c in cells if in_env(c, k)] for k in range(K)]
print('nodes per step', [len(e) for e in env], 'total', sum(len(e) for e in env), flush=True)

RESP = []
for _f in F:
    _sn = DH._orig_snap(fr, _f, SIDE, FLIP); _off = {p_: np.array(o['xy'], float) for p_, o in _sn['off'].items()}; _de = {p_: (np.array(o['xy'], float), np.array(o['v'], float)) for p_, o in _sn['def'].items()}
    RESP.append([NM[n] for n, q in _off.items() if n not in NOT_IN_CELLS and min(HELPERS, key=lambda h: float(CM2.time_to_reach(_de[h][0], _de[h][1], q, PR50))) == PID])   # names of the offensive players in his cell
print('responsibility (offensive players in his cell) per step:', [(F[k], RESP[k]) for k in range(len(F))], flush=True)
AGGK = lambda d, k: sum(d[n] for n in RESP[k])

# Threats at step k, of the players in his cell only in a game run (the cost of a step is the sum over his cell, so the others do not matter and an empty cell needs no pricing), of everyone for the shown possession.
def thr(k): return {} if config.AREA_ONLY and not RESP[k] else DH.threats(F[k], set(RESP[k]) if config.AREA_ONLY else None)
ACTV = {}
THR = 0.15   # assumed pin threshold (threat-seconds per step), not fitted
for _k in range(len(F)):
    DH.DOVR.clear(); DH.DVEL.clear(); ACTV[_k] = {a: float(b) for a, b in thr(_k).items()}   # actual path priced with everyone's real velocity
print('actual area cost with real velocity:', [round(AGGK(ACTV[_k], _k), 2) for _k in range(len(F))], flush=True)
LOWACT = {k: AGGK(ACTV[k], k) for k in range(len(F)) if AGGK(ACTV[k], k) < THR}; print('steps with actual area threat < %.2f (no best sought):' % THR, [(F[k], round(v, 2)) for k, v in LOWACT.items()], flush=True)
os.makedirs(config.PRICES, exist_ok=True); CP = os.path.join(config.PRICES, 'campm_%s%d.pkl' % ('%s_' % PICK_ID if PICK_ID else '', PID))
cache = pickle.load(open(CP, 'rb')) if os.path.exists(CP) else {}; t_start = time.time(); print('resumed cache', len(cache), flush=True)

# Threats of all offensive players with the helper at a cell at step k, computed once and then reused from the cache. Used for: the cost of every cell the search looks at.
def price(k, c):
    key = (k, c)
    if key not in cache:
        DH.DOVR.clear(); DH.DOVR[PID] = tuple(map(float, xy(c))); T = thr(k); cache[key] = {a: float(b) for a, b in T.items()}
        if len(cache) % 25 == 0: print('  priced %d  %.0f s' % (len(cache), time.time() - t_start), flush=True)
    return cache[key]
CA = {k: AGGK(ACTV[k], k) for k in range(len(F))}
for _k in range(len(F)):
    env[_k] = [('act', _k)] if _k in LOWACT else env[_k] + [('act', _k)]
cost = lambda k, c: CA[k] if (k in LOWACT or isinstance(c[0], str)) else AGGK(price(k, c), k)
wt = np.zeros(K)
for k in range(K):
    wt[k] = ((tt[k] - tt[k - 1]) if k > 0 else 0) / 2 + ((tt[k + 1] - tt[k]) if k < K - 1 else 0) / 2
EDGE = {}; PRICE_V = {}

# Prices a multi-step move step by step with the speed the move implies. Used for: replacing the straight-line estimate for the moves the best path uses.
def real_edge(k, a, b, m):
    e = 0.0; prev = xy(a)
    for j in range(k - m + 1, k + 1):
        f = (tt[j] - tt[k - m]) / (tt[k] - tt[k - m]); q = xy(a) * (1 - f) + xy(b) * f; dt = tt[j] - tt[j - 1]
        if float(np.hypot(*(q - np.array(ACT[j])))) < 1e-9: cj = CA[j]
        else:
            v = (q - prev) / dt; key = (j, round(float(q[0]), 3), round(float(q[1]), 3), round(float(v[0]), 3), round(float(v[1]), 3))
            if key not in PRICE_V:
                DH.DOVR.clear(); DH.DVEL.clear(); DH.DOVR[PID] = tuple(map(float, q)); DH.DVEL[PID] = tuple(map(float, v)); PRICE_V[key] = AGGK({a_: float(b_) for a_, b_ in thr(j).items()}, j); DH.DOVR.clear(); DH.DVEL.clear()
            cj = PRICE_V[key]
        e += wt[j] * cj; prev = q
    return e

# Dynamic programming over the steps and grid cells: the cheapest route that stays within his top speed. Used for: finding the best path.
def run_dp():
    best = [dict() for _ in range(K)]; back = [dict() for _ in range(K)]
    c0 = ('act', 0); best[0][c0] = wt[0] * cost(0, c0)
    for k in range(1, K):
        for b in env[k]:
            bb = None
            for m in range(1, k + 1):
                for a, va in best[k - m].items():
                    d = float(np.hypot(*(xy(b) - xy(a))))
                    if m == 1 and d > 1e-9 and not (isinstance(a[0], str) and isinstance(b[0], str)): continue
                    if m > 1 and any((j in LOWACT) for j in range(k - m + 1, k)): continue
                    if d > VCAP * (tt[k] - tt[k - m]) + 1e-9: continue
                    key = (k, a, b, m)
                    if key in EDGE: e = EDGE[key]
                    else:
                        e = 0.0
                        for j in range(k - m + 1, k + 1):
                            f = (tt[j] - tt[k - m]) / (tt[k] - tt[k - m]); cj = cost(j, a) * (1 - f) + cost(j, b) * f if j < k else cost(k, b); e += wt[j] * cj
                    tot = va + e
                    if bb is None or tot < bb[0]: bb = (tot, a, m)
            if bb: best[k][b] = bb[0]; back[k][b] = (bb[1], bb[2])
    return best, back

# Reads the cheapest route back out of the dynamic-programming tables as a list of moves. Used for: pricing it for real and drawing it.
def route(best, back):
    kf = K - 1; c = min(best[kf], key=best[kf].get); k = kf; E_ = []
    while k > 0:
        a, m = back[k][c]; E_.append((k, a, c, m)); k -= m; c = a
    return E_
for it in itertools.count(1):
    best, back = run_dp(); rt = route(best, back); new = [e for e in rt if e[3] > 1 and e not in EDGE]
    print('DP run %d: estimated best cost %.3f, %d moves on the route still to price for real' % (it, min(best[K - 1].values()), len(new)), flush=True)
    if not new: break
    for (k, a, b, m) in new: EDGE[(k, a, b, m)] = real_edge(k, a, b, m)
    print('  priced %d real middle steps  [%.0f s]' % (len(PRICE_V), time.time() - t_start), flush=True)
for k in range(K): print('step', k, 'frame', F[k], 'nodes with a path', len(best[k]), flush=True)
kf = K - 1; bend = min(best[kf], key=best[kf].get); Cbest = best[kf][bend]
# backtrack
path = {kf: tuple(xy(bend))}; k = kf; c = bend
while k > 0:
    a, m = back[k][c]
    for j in range(k - m + 1, k):
        f = (tt[j] - tt[k - m]) / (tt[k] - tt[k - m]); path[j] = tuple(xy(a) * (1 - f) + xy(c) * f)
    path[k - m] = tuple(xy(a)); k -= m; c = a
bxy = {k: tuple(map(float, q)) for k, q in path.items()}
act = ACT
ca = np.array([AGGK(ACTV[k], k) for k in range(K)]); Cact = float(np.sum(wt * ca))
cb = []
for k in range(K):
    q = np.array(bxy[k])
    if k in LOWACT or np.hypot(*(q - np.array(act[k]))) < 1e-9: cb.append(AGGK(ACTV[k], k))      # pinned, or on his actual spot: his real motion
    else:
        v_imp = (q - np.array(bxy[k - 1])) / ((F[k] - F[k - 1]) / FPS) if k > 0 else np.zeros(2)     # velocity the best path implies on the way in
        DH.DOVR.clear(); DH.DVEL.clear(); DH.DOVR[PID] = tuple(q); DH.DVEL[PID] = tuple(v_imp); cb.append(AGGK({a: float(b) for a, b in thr(k).items()}, k)); DH.DOVR.clear(); DH.DVEL.clear()
cb = np.array(cb); Cbest_chk = float(np.sum(wt * cb))
print('\nCost (integral of max threat, threat-seconds): actual %.3f  best(DP) %.3f  best path re-priced %.3f  excess threat %.3f  (%s of actual)' % (Cact, Cbest, Cbest_chk, Cact - Cbest_chk, '%.1f%%' % (100 * (Cact - Cbest_chk) / Cact) if Cact > 0 else 'n/a'))
sp_ = [float(np.hypot(*(np.array(bxy[k]) - np.array(bxy[k - 1]))) / (tt[k] - tt[k - 1])) for k in range(1, K)]
print('best path step speeds (ft/s):', np.round(sp_, 1).tolist())
print('%-7s %-18s %-18s %6s %6s %6s %6s' % ('t (s)', 'actual xy', 'best xy', 'c_act', 'c_best', 'diff', 'cumReg'))
cum = 0.0
for k in range(K):
    cum += wt[k] * (ca[k] - cb[k]); print('%+6.2f  (%6.1f,%6.1f)   (%6.1f,%6.1f)   %6.2f %6.2f %+6.2f %+6.2f' % ((F[k] - REF_FRAME) / FPS, *act[k], *bxy[k], ca[k], cb[k], ca[k] - cb[k], cum))
OUT = os.path.join(config.RESULTS_GAME, 'regret_%s_%d.json' % (PICK_ID, PID)) if PICK_ID else config.RESULTS + '/regret_%d.json' % PID
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(dict(**(dict(pick=PICK_ID, helper=PID) if PICK_ID else {}), LOW=sorted(LOWACT), RESP=RESP, F=F, act=act, best=bxy, ca=ca.tolist(), cb=cb.tolist(), Cact=Cact, Cbest=Cbest_chk, wt=wt.tolist()), open(OUT, 'w'))
pickle.dump(cache, open(CP, 'wb')); print('done %.0f s' % (time.time() - t_start))

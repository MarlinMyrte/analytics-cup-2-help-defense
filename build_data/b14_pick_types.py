"""Is the screener tying up the defense? Engaged or clear picks
Used for: possession_setup, which uses the type of the possession's pick to decide who may help and whether the ball handler belongs to someone's area.
pick_types.json {pick id: 'engaged' | 'clear'} for every pick of the 10 games: does the screener of a pick-and-roll tie up the defenders (engaged), or leave at once (clear)?
Six distances are measured in the 2 s after each pick; a two-group k-means over all picks of all games splits them.
Engaged picks: only the three defenders not involved in the pick are helpers, the ball handler is left out of the responsibility cells.
Clear picks: every defender except the ball handler's defender is a helper, the ball handler is part of the responsibility cells."""

import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src import config, skc_data
from src.court_data import FPS, GAMES

WINDOW = 50          # assumption: frames after the pick that are measured (2 s)
STEP = 5             # assumption: every 5th frame is sampled (0.2 s), 11 moments per window
MIN_MOMENTS = 8      # assumption: a pick needs at least 8 of the 11 moments with all four players tracked
DWELL_RADIUS = 8.0   # assumption (ft): the screener counts as near the ball handler within this distance
NEAR_RADIUS = 10.0   # assumption (ft): a defender counts as near the ball handler within this distance
FEATURES = ['dwell', 'screener_dist_end', 'defenders_near', 'sdef_closest', 'sdef_hedge', 'hdef_farthest']  # assumption: these six distances describe how much the pick ties up the defense
N_GROUPS = 2         # assumption: engaged and clear
STARTS, ITERATIONS, SEED = 30, 50, 0   # k-means settings: they only decide which solution is found
# the group with the larger mean dwell is called engaged

# Measures six distances between the screener, the handler and their defenders in the 2 s after every pick of one game. Used for: pick_types(), the input of the grouping.
def pick_features(game):
    """one row per pick of the game with the six features; picks missing one of their four players in the tracking are left out"""
    ev = skc_data.load_json(f'matches/{game}/{game}_dynamic_events.json'); picks = ev['picks']
    chances = {c['id']: c for c in ev['chances']}
    need = set()
    for p in picks: need.update(range(p['frame'], p['frame'] + WINDOW + 1))
    fr = {}
    for line in skc_data.tracking_lines(game):
        r = json.loads(line)
        if r['frameIdx'] in need:
            fr[r['frameIdx']] = {q['playerId']: np.array(q['xyz'][:2], float) for q in r['homePlayers'] + r['awayPlayers'] if q.get('xyz')}
    dist = lambda a, b: float(np.hypot(*(a - b)))
    rows = []
    for p in picks:
        f0 = p['frame']; H, S, HD, SD = p['ballhandlerId'], p['screenerId'], p['ballhandlerDefId'], p['screenerDefId']
        defenders = chances[p['chanceId']]['defPlayerIds']; p0 = fr.get(f0, {})
        if any(i not in p0 for i in (H, S, HD, SD)): continue
        ks = [k for k in range(f0, f0 + WINDOW + 1, STEP) if k in fr and all(i in fr[k] for i in (H, S, HD, SD))]
        if len(ks) < MIN_MOMENTS: continue
        s_h = [dist(fr[k][S], fr[k][H]) for k in ks]
        sd_s = [dist(fr[k][SD], fr[k][S]) for k in ks]; sd_h = [dist(fr[k][SD], fr[k][H]) for k in ks]
        hd_h = [dist(fr[k][HD], fr[k][H]) for k in ks]
        near = [sum(1 for i in defenders if i in fr[k] and dist(fr[k][i], fr[k][H]) < NEAR_RADIUS) for k in ks]
        rows.append(dict(game=game, pick=p['id'], frame=f0, dwell=sum(x < DWELL_RADIUS for x in s_h) * STEP / FPS, screener_dist_end=s_h[-1],
                         defenders_near=float(np.mean(near)), sdef_closest=min(sd_h), sdef_hedge=float(np.mean(np.array(sd_h) < np.array(sd_s))), hdef_farthest=max(hd_h)))
    return rows

# Splits the picks into two groups with a k-means and calls the group where the screener stays near the handler longer 'engaged'. Used for: the engaged or clear label.
def classify(rows):
    """'engaged' or 'clear' for every row: z-scored features, k-means with the best of STARTS random starts"""
    X = np.array([[r[f] for f in FEATURES] for r in rows]); Z = (X - X.mean(0)) / X.std(0)
    rng = np.random.default_rng(SEED); best = None
    for _ in range(STARTS):
        C = Z[rng.choice(len(Z), N_GROUPS, replace=False)]
        for _ in range(ITERATIONS):
            L = np.argmin(((Z[:, None] - C[None]) ** 2).sum(2), 1)
            C = np.array([Z[L == k].mean(0) if (L == k).any() else C[k] for k in range(N_GROUPS)])
        sse = ((Z - C[L]) ** 2).sum()
        if best is None or sse < best[0]: best = (sse, L, C)
    _, L, C = best
    return np.where(L == int(np.argmax(C[:, 0])), 'engaged', 'clear')

# Runs pick_features on all 10 games and attaches the label to every pick. Used for: pick_types.json and the helper rule in possession_setup.
def pick_types():
    """all picks of all games, each with its type"""
    rows = [r for g in GAMES for r in pick_features(g)]
    for r, t in zip(rows, classify(rows)): r['type'] = str(t)
    return rows

if __name__ == '__main__':
    rows = pick_types(); os.makedirs(config.DATA, exist_ok=True)
    json.dump({r['pick']: r['type'] for r in rows}, open(os.path.join(config.DATA, 'pick_types.json'), 'w'))
    print(len(rows), 'picks:', sum(r['type'] == 'engaged' for r in rows), 'engaged,', sum(r['type'] == 'clear' for r in rows), 'clear')

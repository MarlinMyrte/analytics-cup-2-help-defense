"""How often is a finish at the rim open, and how often is it made?
Used for: threat_model, the share of rim finishes that are open and the make rate of open and contested finishes, which decide the value of a drive to the rim.
Sample = every drive whose end type is a shot near the basket or a pull-up, whose ball handler is detected at the start and at the end frame, and whose end spot is within R_LAY ft of the hoop
(R_LAY = the layup | floater edge of drive_tendencies (8.325 ft)). A finish is open when no defender is within RADIUS = 4 ft of the end spot (any direction)."""

import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src import config, skc_data
from src.court_data import GAMES, HOOP, game_data, side_of_team, flip_for
from src.drive_tendencies import R_LAY

RADIUS = 4.0 # assumption

# For drives that end around the rim, checks whether a defender is within 4 ft of the finish spot and whether the finish is made. Used for: the open and contested shares and make rates in rim_finish.json.
def run():
    rows = []
    for g in GAMES:
        ev = skc_data.load_json(f'matches/{g}/{g}_dynamic_events.json'); gd = game_data(g); want = {}
        for d in ev['drives']:
            if not (d['location'] and d['endLoc']) or d['endType'] not in ('shotNearBasket', 'pullup'): continue
            side = side_of_team(gd, d['offTeamId']); sg = -1.0 if flip_for(g, d['period'], side) else 1.0
            for kind, f in (('start', d['startFrame']), ('end', d['endFrame'])): want.setdefault(f, []).append((d, kind, side, sg))
        lo, hi = min(want), max(want); snap = {}
        for line in skc_data.tracking_lines(g):
            r = json.loads(line); i = r['frameIdx']
            if i < lo: continue
            if i > hi: break
            if i not in want: continue
            pl = {0: r['homePlayers'], 1: r['awayPlayers']}
            for d, kind, side, sg in want[i]:
                me = [p for p in pl[side] if p['playerId'] == d['ballhandlerId']]
                if me: snap[(d['id'], kind)] = (np.array([sg * me[0]['xyz'][0], sg * me[0]['xyz'][1]]), me[0]['isDetected'], [np.array([sg * p['xyz'][0], sg * p['xyz'][1]]) for p in pl[1 - side]])
        for d in ev['drives']:
            s, e = snap.get((d['id'], 'start')), snap.get((d['id'], 'end'))
            if s is None or e is None or s[1] != 1 or e[1] != 1: continue
            o = d['bhrOutcomes']; rows.append((float(np.linalg.norm(e[0] - HOOP)), sum(np.linalg.norm(q - e[0]) <= RADIUS for q in e[2]), int('FGM' in o)))
    a = np.array(rows); a = a[a[:, 0] <= R_LAY]; op = a[:, 1] == 0
    out = dict(n=int(len(a)), n_open=int(op.sum()), p_open=float(op.mean()), made_open=float(a[op, 2].mean()), made_contested=float(a[~op, 2].mean()))
    os.makedirs(config.DATA, exist_ok=True); json.dump(out, open(os.path.join(config.DATA, 'rim_finish.json'), 'w'), indent=1); print('rim_finish.json:', out)
if __name__ == '__main__': run()

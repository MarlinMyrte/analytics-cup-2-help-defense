"""Where were the defenders when each shot was taken?
Used for: shot_quality, which learns from these shots how defender positions change the value of a shot at the rim.
shot_snaps.pkl: defender positions at the start frame of every shot used to train the ShotQuality re-creation (event convention, attack toward -x)."""

import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src import config, skc_data
from src.court_data import GAMES, angle, flip_for, side_of_team, training_shots

out = []
for g in GAMES:
    ev = skc_data.load_json(f'matches/{g}/{g}_dynamic_events.json'); gd = skc_data.load_json(f'matches/{g}/{g}_game_data.json'); want = {}; meta = {}
    for s in training_shots(ev):
        side = side_of_team(gd, s['offTeamId']); flip = flip_for(g, s['period'], side); f = s['startFrame']
        want.setdefault(f, []).append((s['id'], s['shooterId'], side, flip)); meta[s['id']] = dict(game=g, frame=f, dist=s['distance'], ang=angle(np.array(s['location'])), three=int(s['three']), od=int((s['dribblesBefore'] or 0) > 0), cdd=s['closestDefDist'], sq=s['shotQuality'])
    lo, hi = min(want), max(want); n = 0
    for line in skc_data.tracking_lines(g):
        r = json.loads(line); i = r['frameIdx']
        if i < lo: continue
        if i > hi: break
        if i not in want: continue
        pl = {0: r['homePlayers'], 1: r['awayPlayers']}
        for sid, pid, side, flip in want[i]:
            sg = -1.0 if flip else 1.0; me = [p for p in pl[side] if p['playerId'] == pid]
            if not me: continue
            out.append(dict(sid=sid, hx=sg * me[0]['xyz'][0], hy=sg * me[0]['xyz'][1], defs=[(sg * p['xyz'][0], sg * p['xyz'][1]) for p in pl[1 - side]], **meta[sid])); n += 1
    print(g, n, '/', sum(len(v) for v in want.values()), flush=True)
df = pd.DataFrame(out); df.to_pickle(os.path.join(config.DATA, 'shot_snaps.pkl')); print('done', len(df))

"""How do drives start and end?
Used for: drive_tendencies: the chance that a ball handler starts a drive from a given spot (drive_rate_exposure.pkl and drive_rate_drives.pkl), and how drives finish (layup, floater or pull-up) and from where (drive_shot_types.pkl).
drive_rate_exposure.pkl / drive_rate_drives.pkl:
Exposure for the drive-start rate: ball-handler positions during every frontcourt touch (sampled every STEP = 5 frames; `dt` = STEP / FPS seconds per sample), up to the start of a drive within that touch
(after a drive has started the handler is already driving, so that time is not exposure). Positions rotated into the event convention (attack toward -x).
drive_shot_types.pkl: every drive with its start / end location and end type, and the complexShotType (stype) of the shot (if any) taken by the driver at the end of the drive."""

import os, sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src import config, skc_data
from src.court_data import FPS, GAMES, flip_for, side_of_team

STEP = 5      # sampling step in frames
# assumption: a drive's shot starts within this many seconds of the end of the drive.
# The matched shots are almost all exactly at the end of the drive. The median gap is 0 frames, the 90th percentile is also 0, and the extremes are −102 and +10 frames.
SHOT_MATCH_S = 0.8
MATCH = round(SHOT_MATCH_S * FPS)

# Links every drive with the shot (if any) its driver takes at the end: start, end, end type and shot type. Used for: drive_shot_types.pkl, which drive_tendencies reads.
def build():
    rows = []
    for g in GAMES:
        ev = skc_data.load_json(f'matches/{g}/{g}_dynamic_events.json'); by = {}
        for s in ev['shots']:
            if s['location']: by.setdefault(s['shooterId'], []).append(s)
        for d in ev['drives']:
            if not (d['location'] and d['endLoc']): continue
            s = None
            if d['endType'] in ('shotNearBasket', 'pullup', 'interiorPass'):       # the shot the driver takes at the end of the drive: same shooter, closest in time to the end of the drive
                c = [x for x in by.get(d['ballhandlerId'], []) if abs(x['startFrame'] - d['endFrame']) <= MATCH]
                if c: s = min(c, key=lambda x: abs(x['startFrame'] - d['endFrame']))
            rows.append(dict(sx=d['location'][0], sy=d['location'][1], ex=d['endLoc'][0], ey=d['endLoc'][1], end=d['endType'], stype=s['complexShotType'] if s else np.nan))
    return pd.DataFrame(rows)

# Measures where ball handlers are before they drive (exposure) and where the drives start. Used for: drive_rate_exposure.pkl and drive_rate_drives.pkl, which give the drive-start rate in drive_tendencies.
def drive_rate():
    rows = []; drv = []
    for g in GAMES:
        t0 = time.time(); ev = skc_data.load_json(f'matches/{g}/{g}_dynamic_events.json'); gd = skc_data.load_json(f'matches/{g}/{g}_game_data.json'); want = {}
        drives = {}
        for d in ev['drives']:
            if d['location'] and d['endLoc']: drives.setdefault((d['ballhandlerId'], d['period']), []).append(d)
        for t in ev['touches']:
            side = side_of_team(gd, t['offTeamId']); flip = flip_for(g, t['period'], side); pid = t['playerId']; f1 = t['endFrame']
            ds = [d for d in drives.get((pid, t['period']), []) if t['startFrame'] <= d['startFrame'] <= t['endFrame']]
            if ds: f1 = min(d['startFrame'] for d in ds)
            for f in range(t['startFrame'], f1, STEP): want.setdefault(f, []).append((pid, side, flip, t['id']))
        for d in ev['drives']:
            if d['location'] and d['endLoc']: drv.append(dict(game=g, sx=d['location'][0], sy=d['location'][1], pid=d['ballhandlerId'], end=d['endType']))
        lo, hi = min(want), max(want)
        for line in skc_data.tracking_lines(g):
            r = json.loads(line); i = r['frameIdx']
            if i < lo: continue
            if i > hi: break
            if i not in want: continue
            pos = {}
            for side, pl in ((0, r['homePlayers']), (1, r['awayPlayers'])):
                for p in pl: pos[(side, p['playerId'])] = p['xyz']
            for pid, side, flip, tid in want[i]:
                p = pos.get((side, pid))
                if p is None: continue
                x, y = (-p[0], -p[1]) if flip else (p[0], p[1]); rows.append((g, pid, tid, i, x, y))
        print(g, len(rows), '%.0f s' % (time.time() - t0), flush=True)
    pd.DataFrame(rows, columns=['game', 'pid', 'touch', 'frame', 'x', 'y']).assign(dt=STEP / FPS).to_pickle(os.path.join(config.DATA, 'drive_rate_exposure.pkl')); pd.DataFrame(drv).to_pickle(os.path.join(config.DATA, 'drive_rate_drives.pkl')); print('done')
if __name__ == '__main__':
    drive_rate()
    n = build(); n.to_pickle(os.path.join(config.DATA, 'drive_shot_types.pkl')); print('drive_shot_types.pkl:', n.shape)

"""Keep only the tracking the models need, and list every shot
Used for: the working copy of the tracking (frames) that b04 and b12 read so the full tracking files are streamed only once for these steps, and the shot list (shots_feat.pkl) that b12 needs for each shot's type and shooter.
Output 1 (cache/work/frames_{game}.pkl, intermediate only) = {frameIdx: dict(pid, team(0 home/1 away), xy, spd, det, pe, ball, clock, shotClock)} (skc_data.tracking_frames)
Output 2 (shots_feat.pkl): one row per located shot with tracking in the 25 frames before it (id, start frame, shooter, three flag, complexShotType)."""

import os, sys, pickle
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src import config, skc_data
from src.court_data import GAMES, WIN, SHOT_WIN

# Lists the frame numbers worth keeping in a game: the frames before every shot and every pass, and the frame where a pass is caught. Used for: run(), so only those frames are saved.
def needed(ev):
    need = set()
    for s in ev['shots']:
        if s['location']: f = s['startFrame']; need.update(range(f - SHOT_WIN, f + 1))
    for p in ev['passes']:
        if p['passerLoc'] and p['startFrame'] is not None:
            f = p['startFrame']; need.update(range(f - WIN, f + 1))
            if p['complete'] and p['endFrame'] is not None: need.add(p['endFrame'])      # catch frame (receiver's catch spot)
    return need

# Streams one game's tracking and keeps only the frames from needed(), with the players, the ball and the clocks. Used for: the frames file that the shot list below and b04 and b12 read.
def run(game):
    ev = skc_data.load_json(f'matches/{game}/{game}_dynamic_events.json'); need = needed(ev); out = skc_data.tracking_frames(game, need)
    os.makedirs(config.WORK, exist_ok=True); pickle.dump(out, open(os.path.join(config.WORK, f'frames_{game}.pkl'), 'wb'))
    return game, len(need), len(out)
MIN_TRACKED = 20      # of the SHOT_WIN + 1 = 25 frames up to the shot; the 3 excluded shots have 11-14 of 25 tracked, all kept ones 21+, so any value from 15 to 21 keeps the same shots (extraction setting)

# Collects every located shot that has enough tracking before it: shooter, three or two, shot type. Used for: shots_feat.pkl, which b12 reads to fit the three-point curve.
def build():
    rows = []
    for g in GAMES:
        ev = skc_data.load_json(f'matches/{g}/{g}_dynamic_events.json'); fr = pickle.load(open(os.path.join(config.WORK, f'frames_{g}.pkl'), 'rb'))
        for s in ev['shots']:
            if not s['location']: continue
            f = s['startFrame']
            if sum(k in fr for k in range(f - SHOT_WIN, f + 1)) < MIN_TRACKED: continue     # tracking gap before the shot
            rows.append(dict(game=g, id=s['id'], f=f, shooter=s['shooterId'], three=s['three'], cst=s['complexShotType']))
    return pd.DataFrame(rows)
if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex:
        for res in ex.map(run, GAMES): print(res, flush=True)
    n = build(); n.to_pickle(os.path.join(config.DATA, 'shots_feat.pkl')); print('shots_feat.pkl:', n.shape)

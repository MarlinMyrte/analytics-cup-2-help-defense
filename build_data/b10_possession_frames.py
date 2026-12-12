"""Cut out the tracking of the possession we analyse
Used for: possession_setup, the frames of the possession that every threat and every path in the notebook is computed on.
frames_184439_poss1.pkl: tracking frames of the chance (possession) analysed in game 184439, from its first to its last frame (skc_data.tracking_frames)."""

import os, sys, pickle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src import config, skc_data
from src.court_data import GAME, possession
LO, HI = possession()['start'], possession()['end']
if __name__ == '__main__':
    out = skc_data.tracking_frames(GAME, set(range(LO, HI + 1)))
    os.makedirs(config.DATA, exist_ok=True); pickle.dump(out, open(os.path.join(config.DATA, f'frames_{GAME}_poss1.pkl'), 'wb')); print(f'frames_{GAME}_poss1.pkl:', len(out), 'frames')

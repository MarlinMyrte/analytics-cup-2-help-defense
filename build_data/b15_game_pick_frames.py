"""Which picks of the game go into the game run, and the tracking at their steps
Used for: possession_setup in the game profile (the picks, their frames and their helpers) and scripts/run_game.py (the list of runs).
game_picks.json: the last ball pick (not a handoff) of every chance of game 184439 whose first event after the pick is a shot or a shooting foul and that has an engaged / clear label (b14), with the end of its window.
frames_184439_picks.pkl: the tracking frames of the steps of every pick's window (court_data.window_frames) and the WIN frames before each step (for the velocities), in the format of b10."""

import os, sys, json, pickle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src import config, skc_data
from src.court_data import GAME, WIN, game_picks, window_frames
if __name__ == '__main__':
    picks = game_picks(); need = set()
    for g in picks:
        for f in window_frames(g['frame'], g['end']): need.update(range(f - WIN, f + 1))
    out = skc_data.tracking_frames(GAME, need)
    os.makedirs(config.DATA, exist_ok=True)
    json.dump(picks, open(os.path.join(config.DATA, 'game_picks.json'), 'w'))
    pickle.dump(out, open(os.path.join(config.DATA, f'frames_{GAME}_picks.pkl'), 'wb'))
    print(f'game_picks.json: {len(picks)} picks, {sum(len(g["defenders"]) > 0 for g in picks)} with defenders; frames_{GAME}_picks.pkl: {len(out)} frames')

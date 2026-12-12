"""How accurate is the tracking? SkillCorner's own error bound
Used for: pass_model, how far a defender's tracked position can be from where he really is when his interception chance is simulated.
tracking_error.json: average SkillCorner `predError` (ft) of detected players and of extrapolated players, over every player position in the 10 games.
predError is the provider's 90% bound: "In 90% of cases the tracking is within predError feet of ground truth" (docs/data_dictionary/tracking_data.md of SkillCorner/opendata-basketball).
Used by pass_model as the error of a detected / extrapolated defender in the pass model. Writes cache/data/tracking_error.json."""

import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src import config, skc_data
from src.court_data import GAMES

# Averages SkillCorner's own error bound (predError) over all detected and all extrapolated positions of the 10 games. Used for: tracking_error.json.
def run():
    tot = {1: [0.0, 0], 0: [0.0, 0]}
    for g in GAMES:
        for line in skc_data.tracking_lines(g):
            r = json.loads(line)
            for p in r['homePlayers'] + r['awayPlayers']:
                t = tot[int(p['isDetected'])]; t[0] += p['predError']; t[1] += 1
        print(g, {k: round(v[0] / v[1], 3) for k, v in tot.items()}, flush=True)
    out = dict(err_detected=tot[1][0] / tot[1][1], err_extrapolated=tot[0][0] / tot[0][1], n_detected=tot[1][1], n_extrapolated=tot[0][1])
    os.makedirs(config.DATA, exist_ok=True); json.dump(out, open(os.path.join(config.DATA, 'tracking_error.json'), 'w'), indent=1); print('tracking_error.json:', out)
if __name__ == '__main__': run()

"""How far the results of the game run can be trusted: the sampling noise of the player results and the effect of the model settings.
1. Bootstrap: the helper situations of every player (result files of the game run) are resampled with replacement BOOTSTRAP_DRAWS times; the 95% interval of his excess threat % and exposure is printed and written to results/game/player_intervals.csv. The difference between the two players of PAIR is bootstrapped the same way.
2. Settings: the shown possession (results/regret_<id>.json, written by the notebook's Part 1) against the same pick in the game run (results/game): excess threat and its share of the actual cost.
Situations are resampled as if independent of each other (helpers of the same pick are not)."""

import os, sys, glob, json, csv; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import collections
from src import config
from src.court_data import GAME, SHOWN_PICK, game_data
import numpy as np

MIN_SITUATIONS = 5      # same as scripts/make_player_plot.py: players with fewer helper situations are left out
BOOTSTRAP_DRAWS = 5000  # resamples per player (assumption: enough for the percentiles below to settle)
BOOTSTRAP_SEED = 0      # seed of the resampling, so that the intervals are the same on every run
INTERVAL = (2.5, 97.5)  # percentiles of the 95% interval
PAIR = ('Abromaitis', 'Tavares')    # the two players whose difference in excess threat % is bootstrapped (the contrast discussed in the README)

# Reads the result files of the game run: for every helper the list of his situations as (sum w·c_actual, sum w·c_best, sum w). Used for: the bootstrap.
def read_situations():
    per = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(config.RESULTS_GAME, 'regret_*.json'))):
        d = json.load(open(f)); w, ca, cb = (np.array(d[k]) for k in ('wt', 'ca', 'cb')); per[d['helper']].append((np.sum(w * ca), np.sum(w * cb), np.sum(w)))
    return {h: np.array(v) for h, v in per.items()}

# Excess threat % and exposure of every resample: a (draws, situations) array of resampled situation numbers goes in. Used for: the intervals and the pair difference.
def excess_exposure(s, idx):
    a = s[idx]; ca, cb, w = a[:, :, 0].sum(1), a[:, :, 1].sum(1), a[:, :, 2].sum(1)
    return (ca - cb) / ca, ca / w

# The bootstrap of every player with at least MIN_SITUATIONS situations and of the PAIR difference; prints the table and writes player_intervals.csv. Used for: part 1 of the script.
def bootstrap(per, name):
    rng = np.random.default_rng(BOOTSTRAP_SEED); rows = []; boots = {}
    for h, s in per.items():
        if len(s) < MIN_SITUATIONS: continue
        idx = rng.integers(0, len(s), (BOOTSTRAP_DRAWS, len(s))); ex, ep = excess_exposure(s, idx); boots[name[h]] = ex
        e0, p0 = excess_exposure(s, np.arange(len(s))[None])
        rows.append(dict(player=name[h], situations=len(s), excess=e0[0], excess_low=np.percentile(ex, INTERVAL[0]), excess_high=np.percentile(ex, INTERVAL[1]),
                         exposure=p0[0], exposure_low=np.percentile(ep, INTERVAL[0]), exposure_high=np.percentile(ep, INTERVAL[1])))
    rows.sort(key=lambda r: -r['excess']); med = np.median([r['excess'] for r in rows])
    print('%-14s %4s  %-26s %-26s' % ('player', 'n', 'excess threat % [95%]', 'exposure per s [95%]'))
    for r in rows: print('%-14s %4d  %5.1f  [%5.1f, %5.1f]       %.2f  [%.2f, %.2f]' % (r['player'], r['situations'], 100 * r['excess'], 100 * r['excess_low'], 100 * r['excess_high'], r['exposure'], r['exposure_low'], r['exposure_high']))
    print('median excess threat %%: %.1f; interval excludes it: %s' % (100 * med, ', '.join(r['player'] for r in rows if r['excess_low'] > med or r['excess_high'] < med) or 'nobody'))
    a, b = (boots[p] for p in PAIR); d = a - b      # the two players are resampled independently of each other (their situations are different result files)
    print('%s minus %s: %.1f points [%.1f, %.1f]; %s is higher in %.0f%% of the resamples' % (PAIR[0], PAIR[1], 100 * d.mean(), 100 * np.percentile(d, INTERVAL[0]), 100 * np.percentile(d, INTERVAL[1]), PAIR[0], 100 * (d > 0).mean()))
    with open(os.path.join(config.RESULTS_GAME, 'player_intervals.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)

# The excess threat of the shown possession's helpers under the shown settings (results/regret_<id>.json) and under the game settings (the same pick in results/game). Used for: part 2 of the script.
def settings(name):
    print('\nSettings, %s: excess threat in threat-seconds (share of the actual cost)' % SHOWN_PICK)
    shown = {int(os.path.basename(f)[7:-5]): json.load(open(f)) for f in glob.glob(os.path.join(config.RESULTS, 'regret_[0-9]*.json'))}
    if not shown: print('no results/regret_<id>.json: run Part 1 of walkthrough.ipynb first'); return
    print('%-14s %-28s %-28s' % ('helper', 'shown possession settings', 'game settings'))
    for h, s in shown.items():
        g = json.load(open(os.path.join(config.RESULTS_GAME, 'regret_%s_%d.json' % (SHOWN_PICK, h)))) if os.path.exists(os.path.join(config.RESULTS_GAME, 'regret_%s_%d.json' % (SHOWN_PICK, h))) else None
        f = lambda d: '%.3f (%.0f%%)' % (d['Cact'] - d['Cbest'], 100 * (d['Cact'] - d['Cbest']) / d['Cact'])
        print('%-14s %-28s %-28s' % (name.get(h, h), f(s), f(g) if g else 'not in the game run'))

if __name__ == '__main__':
    per = read_situations()
    if not per: sys.exit('no results in %s: run scripts/run_game.py first' % config.RESULTS_GAME)
    gd = game_data(GAME); name = {p['playerId']: p['lastName'] for t in (gd['homeTeam'], gd['awayTeam']) for p in t['players']}
    bootstrap(per, name); settings(name)

"""Excess threat against exposure, one bubble per player of the game run.
For every player with at least MIN_SITUATIONS helper situations (one result file = one pick he helped in), summed over his situations:
 - exposure = sum of w c_actual / sum of w: the average threat in his area per second (w = time weight of a step, c_actual = the threat in his area with him where he was).
 - excess threat % = sum of w (c_actual - c_best) / sum of w c_actual: the share of the threat he faced that the best path would have removed (the excess threat of the run divided by its actual cost).
The dashed lines are the medians of the players shown; the bubble area is the number of his helper situations."""

import os, sys, glob, json, csv; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import collections
from src import config
from src.court_data import GAME, game_data
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

MIN_SITUATIONS = 5      # players with fewer helper situations are left out: too few to read a player from
BUBBLE = 9              # bubble area (points^2) per helper situation
HOME_COLOUR, AWAY_COLOUR = '#2a7fba', '#e67e22'      # blue = home team, orange = away team

files = sorted(glob.glob(os.path.join(config.RESULTS_GAME, 'regret_*.json')))
if not files: sys.exit('no results in %s: run scripts/run_game.py first' % config.RESULTS_GAME)
gd = game_data(GAME); teams = [gd['homeTeam'], gd['awayTeam']]
name = {p['playerId']: p['lastName'] for t in teams for p in t['players']}; team_of = {p['playerId']: t['teamId'] for t in teams for p in t['players']}
colour = {gd['homeTeam']['teamId']: HOME_COLOUR, gd['awayTeam']['teamId']: AWAY_COLOUR}
short = lambda t: t['teamName'].replace('Lenovo ', '')      # the sponsor word is left out of the legend
tot = collections.defaultdict(lambda: np.zeros(4))          # per helper: sum w ca, sum w cb, sum w, number of situations
for f in files:
    d = json.load(open(f)); w, ca, cb = (np.array(d[k]) for k in ('wt', 'ca', 'cb')); tot[d['helper']] += (np.sum(w * ca), np.sum(w * cb), np.sum(w), 1)
P = [dict(player=name[h], team=team_of[h], situations=int(v[3]), exposure=v[0] / v[2], excess=(v[0] - v[1]) / v[0]) for h, v in tot.items() if v[3] >= MIN_SITUATIONS]
with open(os.path.join(config.RESULTS_GAME, 'player_exposure_excess.csv'), 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(P[0])); wr.writeheader(); wr.writerows(sorted(P, key=lambda p: -p['excess']))
mx, my = np.median([p['exposure'] for p in P]), np.median([p['excess'] for p in P])
fig, a = plt.subplots(figsize=(10.5, 7.4)); a.axvline(mx, c='#777', lw=1, ls='--', zorder=1); a.axhline(my, c='#777', lw=1, ls='--', zorder=1)
for p in P:
    a.scatter(p['exposure'], p['excess'], s=BUBBLE * p['situations'], color=colour[p['team']], alpha=.85, edgecolors='white', linewidths=.6, zorder=3)
    a.annotate(p['player'], (p['exposure'], p['excess']), xytext=(6, 5), textcoords='offset points', fontsize=8.5, color='#333')
a.margins(x=.1, y=.12)
for x, y, ha, va, t in [(.012, .985, 'left', 'top', 'Low Exposure, High Excess Threat Share\nPoor help on easy situations'), (.988, .985, 'right', 'top', 'High Exposure, High Excess Threat Share\nBreaks under pressure'),
                        (.012, .015, 'left', 'bottom', 'Low Exposure, Low Excess Threat Share\nRarely exposed and manages well'), (.988, .015, 'right', 'bottom', 'High Exposure, Low Excess Threat Share\nHolds up under pressure')]:
    a.text(x, y, t, transform=a.transAxes, ha=ha, va=va, fontsize=9, color='#555', linespacing=1.4)
a.set_xlabel("Exposure\nAverage threat in player's area per second (Σ w·ca / ΣW)", fontsize=10)
a.set_ylabel('Excess Threat %\nShare of the threat faced that could be decreased (Σ w (ca − cb) / Σ w·ca)', fontsize=10)
a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); a.spines[['top', 'right']].set_visible(False); a.grid(alpha=.2)
a.legend([Line2D([], [], color='#777', lw=1, ls='--'), Line2D([], [], marker='o', ls='', color='#aaa', ms=9), Line2D([], [], marker='o', ls='', color=HOME_COLOUR, ms=9), Line2D([], [], marker='o', ls='', color=AWAY_COLOUR, ms=9)],
         ['Dashed Lines = Medians', 'Bubble Size = Number of helper situations', 'Blue = ' + short(gd['homeTeam']), 'Orange = ' + short(gd['awayTeam'])], loc='center left', bbox_to_anchor=(1.01, .5), frameon=False, fontsize=9, labelspacing=1.1)
fig.suptitle('Excess Threat vs Threat Exposure', fontsize=15, weight='bold', x=.02, ha='left', y=.985)
fig.text(.02, .925, 'How demanding the situations are against efficiency, players with at least %d helper situations' % MIN_SITUATIONS, fontsize=10, color='#555', ha='left')
plt.tight_layout(rect=(0, 0, 1, .92)); os.makedirs(config.FIGURES, exist_ok=True); plt.savefig(os.path.join(config.FIGURES, 'excess_threat_vs_exposure.png'), dpi=140)
print(len(P), 'players with at least', MIN_SITUATIONS, 'helper situations; medians: exposure %.3f, excess threat %.1f%%' % (mx, 100 * my))

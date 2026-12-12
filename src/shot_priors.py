"""Shot priors: player attempt counts per shot family, region classifier and zone lookup, from season aggregates and the 10 games."""

"""Shot priors: what do we know about a player and a spot before the tracking says anything?

The tracking shows where players stand, but not what kind of shooter each one is. That comes from the season aggregates tables.
For every player it gives the number of attempts per shot family (threes off the catch, threes off the dribble, mid-range, paint, restricted area), with the rows of players who appear under several ids merged and the 'total' row used for those who changed teams.
The attempts answer two questions: does he take this kind of shot at all, and how much should we trust his own numbers or lean on the league's (the blend is in threat_model and drive_tendencies).
We fit a beta-binomial to the players' makes and attempts, which measures how much shooting percentages spread around the league average and so how strongly a player with few attempts is pulled toward it.

The aggregates are given per court region, and the model works with coordinates. `zone_of` turns any (x, y) spot into the zone and region of SkillCorner's own definition with the nearest-neighbour map (b05).

Last, `RESET_VALUE`: when a drive ends in a pass out, or the lane is blocked, the play does not stop with nothing. It continues, so we value it at the league average of points per half-court chance (transition excluded) over the 10 games."""

from src import config
from src import skc_data
import numpy as np, pickle, os
from scipy.optimize import minimize
from scipy.special import betaln
from src.court_data import GAMES, REGION2ZONE, events

KNN = pickle.load(open(os.path.join(config.DATA, 'region_knn.pkl'), 'rb'))

# ---------------- aggregates: per-player rows ----------------
SH = skc_data.load_csv('aggregates/acb_shotsaggregates_20252026.csv'); AL = skc_data.load_csv('player_id_aliases.csv')
CANON = dict(zip(AL.player_id, AL.canonical_player_id))

# A player's season row, merging his aliases and using the 'total' row if he changed teams. Used for: attempts.
def player_rows(df, pid):
    """one row per player-season: the 'total' row if the player changed teams, else the single team row; aliases merged by summing counts."""
    ids = [pid] + [a for a, c in CANON.items() if c == CANON.get(pid, pid) and a != pid]
    sub = df[df.player_id.isin(ids)]
    if sub.empty: return None
    tot = sub[sub.team_name == 'total']
    use = tot if len(tot) else sub[sub.team_name != 'total']
    return use.select_dtypes('number').sum() if len(use) > 1 else use.iloc[0]

FAM = {
    'od3': ('od_three_attempts', 'od_three_mades'), 'cns3': ('cns_three_attempts', 'cns_three_mades'),
    'mid': ('zone_mid_range_attempts', 'zone_mid_range_mades'), 'paint': ('zone_paint_non_ra_attempts', 'zone_paint_non_ra_mades'),
    'ra': ('zone_restricted_area_attempts', 'zone_restricted_area_mades')}

# Fits how much players' shooting percentages spread around the league average (beta-binomial). Used for: shrinking players with few attempts toward the league.
def _bb_mle(n, m):
    """beta-binomial MLE for a family -> (alpha, beta)"""
    # How badly a given spread explains the players' makes and attempts. Used for: the optimiser in _bb_mle.
    def nll(lp):
        a, b = np.exp(lp); return -np.sum(betaln(m + a, n - m + b) - betaln(a, b))
    p0 = m.sum() / n.sum(); k0 = 60   # starting value of the optimiser (alpha + beta) only; the fit is the same from any start
    r = minimize(nll, np.log([p0 * k0, (1 - p0) * k0]), method='Nelder-Mead'); return np.exp(r.x)

# A player's season attempts in a shot family (0 if he is not in the data). Used for: telling whether he takes a shot and how much to trust his numbers.
def attempts(pid, fam):
    """season attempts of a player in a shot family (0 if he is not in the aggregates)"""
    r = player_rows(SH, pid)
    return 0.0 if r is None else float(r[FAM[fam][0]])

# ---------------- geometry helpers ----------------
# The court zone and region of any spot, from the nearest-neighbour map of b05. Used for: looking up shot values and attempts at a spot.
def zone_of(xy):
    reg = KNN.predict([[xy[0], xy[1]]])[0]; return REGION2ZONE[reg], reg

# reset value for bail-out passes: league points per half-court chance
_ch = []
for g in GAMES:
    _ch += [c['ptsScored'] for c in events(g)['chances'] if c.get('transition') is False and c['ptsScored'] is not None]
RESET_VALUE = float(np.mean(_ch))

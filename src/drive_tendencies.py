"""Drive model: where drives start, how they finish (layup, floater, pull-up) and how often, blended with each player's own tendencies."""

"""The drive model: when does a ball handler drive, and how does the drive finish?

A drive is only a threat if he is likely to start it and if it ends in something of value. Drives from the games (b08) are sorted by what they become: a layup or dunk at the rim, a floater or pull-up a little farther out, or a drive that started even farther away.
For each of the three, a smoothed distribution of the distances from the hoop is built (a Gaussian kernel density, mirrored at the hoop). At each distance the one with the highest density wins, and the distances where the winner changes are the zone edges.
Near an edge the answer is not clear, so the zones blend into each other with logistic weights whose width comes from how wide that unclear stretch is.

How likely a drive is. A handler does not drive from every spot. The rate is the number of drives started at a distance per second the handler held the ball there (b08), smoothed, relative to its busiest distance. `rate_mult` gives this 0 to 1 factor,
and the threat model uses it to discount a drive that starts far from where drives usually start.

How it ends. For each player we take the share of his drives that end in his own shot (the rest are passes or turnovers). A few drives say little, so his share is blended with the league's (a beta-binomial blend, with the strength K_S fitted from how much players differ)."""

from src import config
from src import skc_data
import os
import numpy as np, pandas as pd
from scipy.stats import gaussian_kde
from src import shot_priors as M
from src.court_data import HOOP

H = HOOP
_t = pd.read_pickle(os.path.join(config.DATA, 'drive_shot_types.pkl')); _t = _t[_t.end.isin(['shotNearBasket', 'pullup']) & _t.stype.notna()].copy()
_t['cls'] = _t.stype.map({'layup': 'layup', 'dunk': 'layup', 'dribblePullUp': 'pullup', 'floater': 'floater'}); _t['de'] = np.hypot(_t.ex - H[0], _t.ey - H[1]); _t['ds'] = np.hypot(_t.sx - H[0], _t.sy - H[1])
R_FLOATER = float(_t[_t.cls == 'floater'].de.median())                      # typical end distance of a floater

# Drive zones from count-weighted Gaussian kernel densities of three roles over the drives that end in a shot:
# layup/dunk end distance, pull-up/floater end distance, drive start distance. Each distance gets the role with the highest density; the edges are where the winner changes.
# A distance is ambiguous where the winner holds less than AMBIG_SHARE of the total density (60%: chosen). The blend widths are the ambiguous band around each edge divided by 4.394
# (= 2 ln 9, the 10%-90% span of a logistic curve of scale 1), so each logistic weight rises from 10% to 90% across its band.
AMBIG_SHARE = 0.6
GMAX = 48.0                                    # computation grid range in ft: covers the half court (farthest corner 47.8 ft from the hoop); grid steps 0.05 ft here, 0.25 ft for the drive-start rate
_G0 = np.arange(0.0, GMAX + 1e-9, 0.05)
_roles = [_t[_t.cls == 'layup'].de.values, _t[_t.cls.isin(['pullup', 'floater'])].de.values, _t.ds.values]
_F = np.array([gaussian_kde(np.concatenate([x, -x]))(_G0) * 2 * len(x) for x in _roles]); _win = _F.argmax(0); _amb = (_F / _F.sum(0)).max(0) < AMBIG_SHARE

# The distance at which one drive role (layup, pull-up or floater, drive start) takes over from the next. Used for: the drive zone edges.
def _edge(k):                                                            # edge between role k and role k + 1: midpoint of the last grid point of k and the first of k + 1
    i = int(np.where(_win[:-1] != _win[1:])[0][k]); return float(0.5 * (_G0[i] + _G0[i + 1])), i

# The stretch of distances around an edge where two roles overlap. Used for: how smoothly the zones blend into each other.
def _band(i):                                                            # contiguous ambiguous run that contains grid point i
    lo = hi = i
    while lo > 0 and _amb[lo - 1]: lo -= 1
    while hi < len(_G0) - 1 and _amb[hi + 1]: hi += 1
    return float(_G0[lo]), float(_G0[hi])
(R_LAY, _iL), (R_START, _iS) = _edge(0), _edge(1)
BAND_LAY, BAND_START = _band(_iL), _band(_iS)
W_LAY, W_START = (BAND_LAY[1] - BAND_LAY[0]) / 4.394, (BAND_START[1] - BAND_START[0]) / 4.394   # logistic scales of the zone blend
_dr = skc_data.load_csv('aggregates/acb_drivesaggregates_20252026.csv'); _tot = _dr[_dr.team_name == 'total']; DRP = pd.concat([_dr[~_dr.player_id.isin(_tot.player_id) & (_dr.team_name != 'total')], _tot]).set_index('player_id')
DRP['n_shot'] = DRP.end_type_pullup_count + DRP.end_type_shot_near_basket_count
_y = DRP[DRP.total_drives >= 10]; a2, b2 = M._bb_mle(_y.total_drives.values.astype(float), _y.n_shot.values.astype(float)); K_S = float(a2 + b2); S0 = float(DRP.n_shot.sum() / DRP.total_drives.sum())   # P(drive ends in his own shot)

# A player's row in the season drives table, or None if he has none. Used for: shot_share.
def _row(pid): return DRP.loc[pid] if pid in DRP.index else None

# The share of a player's drives that end in his own shot, blended toward the league share when he has few drives. Used for: threat_model, to split a drive between his own finish and a pass.
def shot_share(pid):
    r = _row(pid); n = float(r.total_drives) if r is not None else 0.0; m = float(r.n_shot) if r is not None else 0.0
    return (m + K_S * S0) / (n + K_S), n
# ---- drive-start rate by distance (exposure and drives from build_data/b08): drives started per second of ball handling, kernel-smoothed, relative to its peak ----
_e = pd.read_pickle(os.path.join(config.DATA, 'drive_rate_exposure.pkl')); _d = pd.read_pickle(os.path.join(config.DATA, 'drive_rate_drives.pkl')); _e['dist'] = np.hypot(_e.x - H[0], _e.y - H[1]); _d['dist'] = np.hypot(_d.sx - H[0], _d.sy - H[1]); _e = _e[_e.x < 0]
# Kernel bandwidth of the drive-start rate: Scott's rule on the drive-start distances, BW = sd(distance) * n^(-1/5)  (Gaussian kernel, n = number of drives; the factor used by scipy's gaussian_kde).
# Each exposure sample is worth dt seconds (b08: STEP frames / FPS).
_G = np.arange(0.0, GMAX + 1e-9, 0.25); BW = float(_d.dist.std() * len(_d) ** -0.2)

# Smooths values over a distance grid with a Gaussian kernel. Used for: the drive-start rate.
def _sm(x, w): return np.array([(w * np.exp(-0.5 * ((x - g) / BW) ** 2)).sum() for g in _G])
_num = _sm(_d.dist.values, np.ones(len(_d))); _den = _sm(_e.dist.values, _e.dt.values); _rate = _num / _den       # drives per handler-second
_ok = _G >= R_START; _peak = float(_rate[_ok].max())

# How likely a drive start at distance d is compared with its busiest distance (0 to 1). Used for: discounting a drive value far from where drives usually start.
def rate_mult(d): return float(min(1.0, np.interp(d, _G, _rate) / _peak))
if __name__ == '__main__':
    print('drive-start rate multiplier (1 at the peak): ' + ', '.join('%d ft %.2f' % (x, rate_mult(x)) for x in (16, 18, 20, 22, 24, 28, 32, 36, 38, 40, 44)))
    print('zones: layup <', round(R_LAY, 3), '| pull-up/floater to', round(R_START, 3), '| bands', BAND_LAY, BAND_START, '| blend widths %.3f %.3f' % (W_LAY, W_START), '| typical floater end distance %.1f' % R_FLOATER); print('league: P(drive ends in his own shot) %.3f, K_S %.0f' % (S0, K_S))

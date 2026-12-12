"""Physical model: how fast a defender covers ground. A saturating speed curve fitted to the standing-start gains measured in the 10 games, with braking when he is moving away, at median effort."""

from src import config
import functools
import numpy as np, json, os
from scipy.optimize import least_squares

P = json.load(open(os.path.join(config.DATA, 'phys10.json')))

# Fits the top speed V and the time constant tau of the speed curve to the median standing-start gains.
def fit_curve(gain):
    t = np.array(P['t'])
    return tuple(least_squares(lambda x: x[0] * (1 - np.exp(-t / x[1])) - gain, [gain.max(), np.median(t)]).x)
@functools.lru_cache(maxsize=None)

# The median-effort movement of a defender: V, tau and braking. Used for: everything about how fast a helper or a closing defender can move.
def profile():
    """median-effort movement: speed curve fitted to the median standing-start gains, braking = median braking"""
    V, tau = fit_curve(np.array(P['gain_median'])); return dict(V=V, tau=tau, brake=P['brake_decel'])

# How far a player gets toward a spot in a given time, given his speed toward or away from it. Used for: time_to_reach, the reachable cells and the closeouts.
def dist_covered(tau_s, u0, pr):
    """signed distance toward target in tau_s seconds after the reaction"""
    t = np.maximum(np.asarray(tau_s, float), 0.0); V, tau, b = pr['V'], pr['tau'], pr['brake']; u0 = np.asarray(u0, float)
    tb = np.where(u0 < 0, -u0 / b, 0.0); xb = np.where(u0 < 0, u0 * np.minimum(t, tb) + .5 * b * np.minimum(t, tb) ** 2, 0.0)
    r = np.maximum(t - tb, 0.0); s0 = np.where(u0 < 0, 0.0, np.minimum(u0, V))
    return xb + V * r - (V - s0) * tau * (1 - np.exp(-r / tau))

# How many seconds a player needs to get to a spot, from his position and velocity. Used for: who is responsible for whom and the shaded areas in the GIFs.
def time_to_reach(p, v, g, pr):
    """seconds a player at p with velocity v needs to cover the straight run to the spot(s) g (shape (2,) or (n, 2)); bisection on dist_covered"""
    r = np.asarray(g, float) - p; d = np.maximum(np.hypot(r[..., 0], r[..., 1]), 1e-9); u0 = (r[..., 0] * v[0] + r[..., 1] * v[1]) / d
    lo, hi = np.zeros_like(d), np.full_like(d, 8.0)                        # computation settings: bracket (s) and number of halvings
    for _ in range(30):
        mid = (lo + hi) / 2; ok = dist_covered(mid, u0, pr) >= d; hi = np.where(ok, mid, hi); lo = np.where(ok, lo, mid)
    return hi
SHOT_FLOOR = 2.0   # ft: assumed closest distance between defender and shooter after a closeout

# How far a defender still is from the shooter when the shot is taken, never below a floor. Used for: frozen, the closeout in the shot value.
def distance_at_shot(d0, u0, T_total, pr, rho):
    u0 = np.asarray(u0, float); return np.maximum(d0 - (np.minimum(u0, pr['V']) * rho + dist_covered(np.maximum(T_total - rho, 0), u0, pr)), SHOT_FLOOR)

"""The option evaluator: what is a shot worth at this spot, and what are the passes to each teammate?

A player stands at a spot, and the first thing to settle is whether a shot from there is a three or a two. Near the line the tracking cannot tell, so the spot is read both ways, weighted by P(three) from the distance to the line (b12).
Each reading is placed in a court zone and region (b05), and in the shooter's own shot family (a rim finish, mid-range, a three off the catch or off the dribble). If the player never takes that kind of shot, it is worth 0 to him.
If the spot's own zone is the wrong kind (a two that lies in a three zone), the zones one or two feet to either side of the line are used instead.

The value of a shot is its expected points: 3 x P(three) x the make chance of the three + 2 x P(two) x the make chance of the two. The make chance comes from the re-created ShotQuality model (shot_quality, trained on the defenders' positions at real shots, b07)
for the shooter's distance, angle and the distance of the closest defender.

`evaluate` does the passing side. For every teammate of the ball handler it runs the pass model: where he catches the ball, how long the ball flies and the chance that a defender gets a hand on it.
The defenders' tracking error is taken from SkillCorner's own error estimates (b13), a larger one for a defender whose position was filled in by the system than for one the cameras saw."""

import json, os
import numpy as np
from src import config
from scipy.special import expit
from src.court_data import HOOP, snapshot_n, arc_sd, ARC_DX, angle, THREE_ZONES
from src.shot_priors import attempts, zone_of
from src.shot_quality import sq_p
from src.pass_model import mc as pass_mc, flight, ERR_DET, ERR_EXT

P3 = json.load(open(os.path.join(config.DATA, 'p3_logistic.json')))   # P(shot is a three | shooter's signed distance to the line at the plant): logistic fitted in build_data/b12_p3_logistic.py
P3_SHIFT, P3_SCALE = P3['shift'], P3['scale']

# ---------- shooting ----------
# The direction pointing straight out of the three-point line at a spot. Used for: variants, to look a foot or two to either side of the line.
def arc_normal(xy):
    dx = xy[0] - HOOP[0]
    if dx < ARC_DX: return np.array([0.0, np.sign(xy[1]) or 1.0])
    v = xy - HOOP; return v / np.linalg.norm(v)

# The chance that a jump shot from this distance to the line is a three (the curve from b12). Used for: weighting the two and the three version of a spot.
def p3_of_sd(sd): return 0.0 if sd < P3['band_ft'][0] else 1.0 if sd > P3['band_ft'][1] else float(expit((sd + P3_SHIFT) / P3_SCALE))

# Reads a spot as a three and as a two, with the chance of each. Used for: shot_value.
def variants(xy, force=None):
    """force = 'three' / 'two': value the spot as a pure three / pure two (the option list weights the two itself)"""
    p3 = p3_of_sd(arc_sd(xy)); n = arc_normal(xy); z0, r0 = zone_of(xy)
    # Finds the zone of a nearby spot that counts as a three (or a two). Used for: variants, when the spot's own zone is the other kind.
    def pick(want3):
        if (z0 in THREE_ZONES) == want3: return z0, r0
        for k in (1.0, 2.0):
            z, r = zone_of(xy + n * k * (1 if want3 else -1))
            if (z in THREE_ZONES) == want3: return z, r
        return ('top3', 'middle three') if want3 else ('mid', 'middle two')
    out = {}
    if p3 > 0: out['three'] = pick(True)
    if p3 < 1: out['two'] = pick(False)
    if force == 'three':
        out.setdefault('three', ('top3', 'middle three')); return 1.0, {'three': out['three']}
    if force == 'two':
        out.setdefault('two', ('mid', 'middle two')); return 0.0, {'two': out['two']}
    return p3, out

# The zone, region and the player's attempt count in the matching shot family for one reading of a spot. Used for: shot_value.
def _variant(pid, typ, zone, region):
    """Zone, region and the player's attempt count n in the matching shot family (n > 0: he takes this shot)."""
    fam = {'ra': 'ra', 'paint': 'paint', 'mid': 'mid'}.get(zone, 'od3' if typ == 'od' else 'cns3')
    n = attempts(pid, fam)
    return dict(zone=zone, region=region, is3=zone in THREE_ZONES, fam=fam, n=float(n))

# Puts a spot, its two and three readings and the player's attempts in one package. Used for: sq_value.
def shot_value(sn, pid, typ, xy_override=None, force=None):
    """Shot variants at the spot (three / two, weighted by P(three)) and the player's attempt counts; the value itself is sq_value."""
    xy = sn['off'][pid]['xy'] if xy_override is None else np.asarray(xy_override)
    p3, zs = variants(xy, force); V = {k: _variant(pid, typ, z, r) for k, (z, r) in zs.items()}
    w3 = p3 if 'three' in V else 0.0; w2 = (1 - p3) if 'two' in V else 0.0; s = w3 + w2; w3, w2 = w3 / s, w2 / s
    return dict(xy=xy, p3=float(w3), V=V)

# Expected points of a shot at a spot, valued with the re-created ShotQuality. Used for: threat_model, the value of every shot option.
def sq_value(sv, typ, d1, defs=None):
    """Expected points of the shot, valued with the re-created SkillCorner shotQuality at defender distance d1."""
    xy = sv['xy']; dist = float(np.linalg.norm(xy - HOOP)); ang = angle(xy); od = 1 if typ == 'od' else 0
    V = sv['V']; w3 = sv['p3'] if 'three' in V else 0.0; w2 = (1 - sv['p3']) if 'two' in V else 0.0
    q3 = sq_p(dist, ang, 1, od, d1, xy, defs) if 'three' in V else 0.0; q2 = sq_p(dist, ang, 0, od, d1, xy, defs) if 'two' in V else 0.0
    u3 = q3 if ('three' in V and V['three']['n'] > 0) else 0.0; u2 = q2 if ('two' in V and V['two']['n'] > 0) else 0.0
    return float(3 * w3 * u3 + 2 * w2 * u2)

# For every teammate of the ball handler: the chance the pass completes, where he catches it and how long it flies. Used for: threat_frame.
def evaluate(f, side, flip, handler, fr, only=None):
    """P(pass completes), catch spot and flight time of a pass from the ball handler to every teammate at frame f (only: player ids to evaluate, default every teammate)"""
    sn = snapshot_n(fr, f, side, flip); hxy = sn['off'][handler]['xy']
    _det = dict(zip(fr[f]['pid'], fr[f]['det'])); derr = [ERR_DET if _det.get(q, 1) else ERR_EXT for q in sn['def'].keys()]
    defs = [(o['xy'], o['v']) for o in sn['def'].values()]; pas = {}
    for pid, o in sn['off'].items():
        if pid == handler or (only is not None and pid not in only): continue
        rc, T = flight(hxy, o['xy'], o['v']); pas[pid] = dict(p_complete=float(pass_mc(hxy, o['xy'], o['v'], defs, derr)['p']), catch_xy=rc.tolist(), T=float(T))
    return dict(passes=pas)

"""The pass model: if the ball goes to a teammate, where does he catch it, when, and can a defender get a hand on it?

A pass starts with the receiver somewhere on the court, moving. While the ball is in the air he keeps running, so he catches it a little farther along (the catch spot, from the share of his velocity he keeps, b04).
How long the ball flies depends on the distance it has to travel (b02). Then comes the question the model really answers: can any defender reach the ball on the way?

The tracking gives one position per player, but a pass is not a line between two points. The passer can make small adjustments to both the pass release location (extending his arms, over the head pass) and to the pass location (passing to a teammate's extended arm instead of their chest).
So, the passer can release from slightly different spots, and the receiver can be led to catch a little to either side.
So the model tries several of each: the ball leaves from points on rings of radius 0 to 3 ft around the passer and arrives at points on rings of radius 0 to 3 ft around the catch spot,
which gives a 4 x 4 matrix of release ring x catch ring cells. In each cell it simulates the flight many times (Monte Carlo): the ball speed, the defenders' reach and the error of their tracked position are drawn at random,
and each draw says whether a defender gets a hand on the ball. The passer picks the best combination of release and catch through a soft-max over the 16 cells, which gives the chance that the pass completes.

The 16 cells then have to become one number. Taking the average would assume that the passer picks a release and a catch at random, but a passer looks for the lane that is open. Taking only the best cell would assume that he always finds the perfect one,
and it would let one lucky cell of a simulation decide the pass. So the model uses a soft-max: a weighted average of the 16 cells in which the weights grow quickly with the cell's chance of completing (the cells with the best chances count the most, the others almost nothing).
The result is close to the best cell but a little less extreme, and it gives the chance that the pass completes. A pass can never be worth less than a floor of 0.2, so that a single simulated block cannot set the threat to zero (only 58 of 3,124 thrown passes in the data were incomplete).

A passer also does not release the ball at the instant the play starts. He first gathers it. We assume a shorter time for a short pass and longer time for a long one. This wind-up gives the defenders that much more time to reach the pass,
and it delays the receiver's shot by the same time. It grows smoothly with the pass distance."""

import json, os, numpy as np
from src import config, physical_model as CM2
# ---------------- where the ball arrives and when ----------------
CP = json.load(open(os.path.join(config.DATA, 'catch_params.json'))); ALPHA = CP['alpha']       # the receiver keeps this share of his velocity during the pass (build_data/b04: least squares on tracked catch spots)
BF = json.load(open(os.path.join(config.DATA, 'ball_flight.json'))); FA, FB = BF['flight_a'], BF['flight_b']   # build_data/b02: duration = FA + FB x distance, OLS on completed passes
TE = json.load(open(os.path.join(config.DATA, 'tracking_error.json'))); ERR_DET, ERR_EXT = TE['err_detected'], TE['err_extrapolated']   # average predError (ft) of detected / extrapolated positions (build_data/b13); predError is SkillCorner's 90% bound on the tracking error

# Where a receiver catches a pass and how long the ball flies. Used for: the pass model and the timing of the receiver's shot.
def flight(p0, r0, rv):
    """catch spot rc of a receiver at r0 with velocity rv for a pass from p0, and the flight time T (the flight time depends on the catch spot: two iterations)"""
    T = FA + FB * np.linalg.norm(r0 - p0)
    for _ in range(2):
        rc = r0 + ALPHA * rv * T; T = FA + FB * np.linalg.norm(rc - p0)
    return rc, T

# ---------------- parameters of the Monte Carlo ----------------
N_DRAWS, SEED = 20, 7   # computation settings: Monte Carlo draws per pass and the random seed (a fixed seed makes every run give the same numbers)
PARAMS = dict(
    vb_med=BF['vb_med'], vb_sig=BF['vb_sig'],   # ball speed, lognormal: median and robust log-sd of event distance / duration over 3,025 completed passes (build_data/b02: 50.9 ft/s, 0.269; includes frame-timing noise)
    rc_sd=CP['err'],                     # catch-spot error of the receiver model (ft): mean error of the predicted catch spot on the linked catch-and-shoot shots (build_data/b04)
    arm_mu=3.5, arm_sd=0.25,             # horizontal reach: half a ~7 ft wingspan; the sd smooths the cut-off between defenders (assumption: no wingspan data in the open data)
    hand_mu=8.6, hand_sd=0.4,            # vertical hand reach, standing; the sd smooths the cut-off (assumption)
)
PEAK_D, PEAK_Z = BF['peak_d'], BF['peak_z']      # ball peak height by pass length: median per distance group of completed passes' tracked ball height (build_data/b02)
U = np.linspace(0.06, 1.0, 24); Z0 = BF['z0']   # median tracked ball height at release (b02)

# ---------------- the passer's wind-up ----------------
WMIN, WMAX = 0.1, 0.6      # assumed wind-up (s) for short and for long passes
D_SHORT, D_LONG = 4.0, 30.0  # assumed pass distances (ft) where the wind-up is WMIN and WMAX
# The passer's wind-up time, growing smoothly with the pass distance. Used for: mc4 (the defenders get that much more time to reach the pass) and threat_model.decide (the receiver's shot comes that much later).
def wu(D): x = min(max((D - D_SHORT) / (D_LONG - D_SHORT), 0.0), 1.0); return WMIN + (WMAX - WMIN) * (3 * x * x - 2 * x ** 3)

# ---------------- can a defender get a hand on the pass? ----------------
PROFILE = CM2.profile()
# Assumptions: a defender next to the passer only blocks passes on his own side (full reach beyond DREL = 1.5 ft from the passer, full reach along the lane from SDIR = 4 ft out);
# the passer may release from, and the catch may be led to, any of the rings of radius 0-3 ft (averaged as a 4 x 4 matrix of cells).
SDIR = 4.0; DREL = 1.5
RADII = (0, 1, 2, 3)
NRING, NRING_C = 8, 4   # points on each release ring / catch ring
if config.PROFILE == 'game': N_DRAWS, NRING, NRING_C = (config.GAME_SETTINGS[k] for k in ('N_DRAWS', 'NRING', 'NRING_C'))      # the cheaper settings of the game run (config.GAME_SETTINGS)
R90 = float(np.sqrt(-2 * np.log(0.1)))   # a 2-D normal with per-axis sd s has 90% of its draws within R90 * s; predError is the 90% bound on the tracking error (SkillCorner data dictionary), so sd = predError / R90

# Height of the ball at the fractions `along` of its flight over a pass of the given length: a parabola from the release height Z0 over the peak (at the midpoint of the flight: 4u(1-u) = 1 at u = 0.5). Used for: mc4 and the interception in the walkthrough picture of the pass model.
def ball_height(length, along):
    peak = np.interp(length, PEAK_D, PEAK_Z)
    return Z0 + 4 * (np.atleast_1d(peak) - Z0)[:, None] * along[None, :] * (1 - along[None, :])

# A defender's horizontal reach at a spot of the pass: his arm, kept in full beyond DREL from the passer and fading out near him (on the side away from the pass), and fading in along the lane from the passer out to SDIR. side: 0-1 share of his position that lies toward the pass; d_passer: his distance to the passer; lane_dist: distance of the spot from the passer. Used for: mc4 and the interception in the walkthrough picture of the pass model.
def arm_reach(arm, side, d_passer, lane_dist):
    w = 1 - (1 - side) * np.clip(d_passer / DREL, 0, 1); g = np.clip(lane_dist / SDIR, 0, 1)
    return arm * (1 - (1 - w) * (1 - g))

# Can a defender get a hand on the ball at a spot of its flight? He must cover the distance to it (less his arm reach) before the ball gets there (plus the passer's wind-up), and the ball must be low enough for his hand. Used for: mc4 and the interception in the walkthrough picture of the pass model.
def hand_on_ball(dist, toward, arm_eff, t_ball, wind_up, height, hand):
    reach = CM2.dist_covered(np.maximum(t_ball + wind_up, 0), toward, PROFILE) >= np.maximum(dist - arm_eff, 0)
    return reach & (height <= hand)

# Evenly spaced points on a circle of radius r. Used for: the release and catch spots in mc4.
def _ring(r, n): return [r * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, n, endpoint=False)]

# Monte Carlo of a pass: in each draw, can any defender reach the ball? Returns a 4 x 4 table of release and catch spots. Used for: mc.
def mc4(p0, r0, rv, defs, errs):
    N = N_DRAWS; WIND = wu(float(np.linalg.norm(r0 - p0))); rng = np.random.default_rng(SEED); J = len(defs); P0 = np.array([d[0] for d in defs]); V0 = np.array([d[1] for d in defs]); E = np.array(errs)
    vb = PARAMS['vb_med'] * np.exp(PARAMS['vb_sig'] * rng.standard_normal(N)); D0 = np.linalg.norm(r0 - p0)
    rc = r0[None, :] + ALPHA * rv[None, :] * (D0 / vb)[:, None] + PARAMS['rc_sd'] * rng.standard_normal((N, 2))
    pos = P0[None, :, :] + (E / R90)[None, :, None] * rng.standard_normal((N, J, 2))
    arm = PARAMS['arm_mu'] + PARAMS['arm_sd'] * rng.standard_normal((N, J)); hand = PARAMS['hand_mu'] + PARAMS['hand_sd'] * rng.standard_normal((N, J))
    rel = [np.zeros(2)]; rel_idx = {0: [0]}; end = [np.zeros(2)]; end_idx = {0: [0]}
    for R in RADII:
        if R > 0: rel_idx[R] = [0] + list(range(len(rel), len(rel) + NRING)); rel += _ring(R, NRING); end_idx[R] = [0] + list(range(len(end), len(end) + NRING_C)); end += _ring(R, NRING_C)
    ANY = {}; NH = {}
    need_rel = sorted({i for R in RADII for i in rel_idx[R]}); need_end = sorted({j for R in RADII for j in end_idx[R]})
    for i in need_rel:
        s0 = p0 + rel[i]; relv = pos - s0[None, None, :]; drel = np.linalg.norm(relv, axis=2)
        for j in need_end:
            e = rc + end[j][None, :]; vec_pass = e - s0[None, :]; Dk = np.linalg.norm(vec_pass, axis=1)
            pts = s0[None, None, :] + vec_pass[:, None, :] * U[None, :, None]; tb = U[None, :] * Dk[:, None] / vb[:, None]
            h = ball_height(Dk, U)
            vec = pts[:, None, :, :] - pos[:, :, None, :]; dist = np.linalg.norm(vec, axis=3); unit = vec / np.maximum(dist[..., None], 1e-9)
            u = np.einsum('njkc,njc->njk', unit, np.broadcast_to(V0[None], (N, J, 2)))
            dirv = vec_pass / np.maximum(Dk[:, None], 1e-9); c = np.clip(np.einsum('njc,nc->nj', relv, dirv) / np.maximum(drel, 1e-9), 0, 1)
            arm_eff = arm_reach(arm[:, :, None], c[:, :, None], drel[:, :, None], (U[None, :] * Dk[:, None])[:, None, :])     # his reach at each spot of the flight (c: share of his position toward the pass, drel: his distance to the passer)
            hit = hand_on_ball(dist, u, arm_eff, tb[:, None, :], WIND, h[:, None, :], hand[:, :, None]); ANY[i, j] = hit.any(axis=2); NH[i, j] = hit.sum(axis=(1, 2))
    cells = {}
    for R in RADII:
        for Rc in RADII:
            pairs = [(i, j) for i in rel_idx[R] for j in end_idx[Rc]]; nh = np.stack([NH[p] for p in pairs], 0); ch = nh.argmin(0)
            anyj = np.stack([ANY[p] for p in pairs], 0)[ch, np.arange(N)]                                                  # N, J: who stops the throw in the chosen candidate
            cells[(R, Rc)] = float(1 - anyj.any(axis=1).mean())
    return dict(p=float(np.mean(list(cells.values()))), cells=cells)

# ---------------- P(pass completes) ----------------
# Soft-max with a small tau approximates the best cell (the defence has to cover every release/catch combination);
# the floor stops a single simulated block from setting the threat to zero
TAU, FLOOR = 0.1, 0.2
# Turns the 16 release and catch combinations into one completion chance with a soft-max and a floor. Used for: mc.
def wp(cells):
    v = np.array(list(cells.values())); w = np.exp((v - v.max()) / TAU); return max(float((w * v).sum() / w.sum()), FLOOR)
# Runs the pass Monte Carlo (the ball leaves the passer's hands after his wind-up, so defenders have that much more time) and adds the completion chance. Used for: the pass of every teammate in option_evaluator.evaluate.
def mc(p0, r0, rv, defs, errs):
    r = mc4(p0, r0, rv, defs, errs); r['p'] = wp(r['cells']); return r

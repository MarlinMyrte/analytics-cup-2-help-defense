"""The threat model: how dangerous is an offensive player at this moment?

Threat = P(he gets the ball) x ShotQuality value of the shot he would take

What he would do with the ball depends on where he is. Close to the basket his options are a finish at the rim or a floater. Farther out they are a shot at the spot (a three or a mid-range shot) or a drive toward the basket.
The distance from the hoop decides how much each zone counts, and the zones blend into each other with logistic weights (the edges come from the drives of the 10 games, drive_tendencies). A jump shot is split into a three and a two by P(three) from the distance to the line (b12).
How often he picks each option comes from his own season, but a few attempts say little, so his counts are blended with the league's: a Dirichlet-multinomial for the mix of options and a beta-binomial for the yes/no rates (a drive ends in a pass, a rim finish comes from a cut).
A drive can end in his own shot, in a pass (worth the league-average reset value) or in nothing (0).
A player whose rim finishes mostly come without a drive is assumed to reach the basket by cutting: no drive cost, only the lane test.

A finish at the rim depends on who is in the way. If nobody stands in the 3.5 ft corridor from him to the hoop, he gets his open value; if a defender does, his average value (14% open / 86% contested, b11);
if that defender stands farther from the hoop than the player's own shooting range (d80, b09) we assume he is effectively blocking him from driving and he does not count as a blocker and the finish and drive options get the reset value.

The value of a shot depends on the defense at the moment the ball arrives. The defender who would be closest to the receiver runs at him (a closeout at median effort).
The value itself is the ShotQuality value of the shot (option_evaluator.sq_value)."""

from src import config
from src import skc_data
from src import option_evaluator as E
import json, os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from src.possession_setup import FLIP, NM, SIDE, fr
from src.pass_model import ALPHA, wu

from src import physical_model as CM2, shot_priors as M, drive_tendencies as DN
from src.court_data import MIN_ATTEMPTS, HALF_LEN, HALF_WID, HOOP

PR50 = CM2.profile()   # median-effort movement of every defender
# REACH 3.5 ft (half a ~7 ft wingspan, the same reach as the pass model), FIN_R 3.5 ft and MID_SHIFT 1.5 ft (the two-point spot of a player outside the line lies this far inside it): assumption.
# BRAKE: braking of the defenders who are not the first to reach the receiver = the median-effort braking of the movement curve (physical_model, from phys10.json).
REACH, FIN_R, MID_SHIFT = 3.5, 3.5, 1.5; BRAKE = PR50['brake']

_sh = skc_data.load_csv('aggregates/acb_shotsaggregates_20252026.csv'); _dr = skc_data.load_csv('aggregates/acb_drivesaggregates_20252026.csv')

# One row per player from a season table, using the 'total' row for players who changed teams. Used for: the season aggregates.
def _one(df): t = df[df.team_name == 'total']; return pd.concat([df[~df.player_id.isin(t.player_id)], t]).set_index('player_id')
_SH, _DR = _one(_sh), _one(_dr)
_B = pd.read_csv(os.path.join(config.DATA, 'aggregates_d80.csv')).set_index('player_id')

# A player's d80 (shooting range) and his attempts, or None if he has too few. Used for: the comfort band in decide.
def d80_of(pid):
    """d80 from the season aggregates (zone shares + average distance); None if the player has 10 attempts or fewer"""
    return (float(_B.d80[pid]), int(_B.attempts[pid])) if pid in _B.index else (None, 0)

# Where the defenders stand when the ball arrives: the first to arrive runs at the receiver, the others brake. Used for: valuing the receiver's shot.
def frozen(defs, rc, T, pr, rho, lag):
    """defender positions at T + 0.5 s: the first to arrive runs at the receiver (closeout physics); the others brake from their current velocity."""
    Tf = T + lag; rem = []; 
    for p, v in defs:
        d0 = float(np.linalg.norm(rc - p)); u0 = float(np.dot(v, (rc - p) / max(d0, 1e-9))); rem.append(float(CM2.distance_at_shot(d0, u0, Tf, pr, rho)))
    k = int(np.argmin(rem)); out = []
    for j, (p, v) in enumerate(defs):
        if j == k: u = (rc - p) / max(np.linalg.norm(rc - p), 1e-9); out.append(rc - u * rem[j])
        else:
            sp = float(np.linalg.norm(v)); t = min(Tf, sp / BRAKE); out.append(p + (v / max(sp, 1e-9)) * (sp * t - BRAKE * t * t / 2))
    return out

# Value of a shot at a spot given the nearest defender. Used for: decide.
def values(sn, pid, typ, xy, d1, P=None, force=None): return E.sq_value(E.shot_value(sn, pid, typ, xy, force), typ, d1, P)
LAG_SHOT = json.load(open(os.path.join(config.DATA, 'catch_params.json')))['lag_shot']   # seconds from catch to release of a shot off the pass: median of the linked catch-and-shoot jumpers in the 10 games (build_data/b04_catch_params.py)
# ---- option model. Four options (three at the spot, mid-range at the spot, floater, rim finish); how often he picks each = his own season counts, blended smoothly toward the league (Dirichlet-multinomial, concentration fitted);
# drives end in his own shot (his rate, blended), in a pass (valued at the league-average reset value) or elsewhere (0); a player whose rim finishes mostly come without a drive reaches the basket by cutting: no drive cost, only the lane test.
from scipy.special import gammaln
from scipy.optimize import minimize_scalar

# Season counts per player for every option (rim, floater, mid-range, threes, drive endings). Used for: the option weights.
def _cnt_table():
    s = _SH.copy(); cols = ['cst_layup_attempts', 'cst_dunk_attempts', 'cst_hook_attempts', 'cst_tip_attempts', 'cst_floater_attempts', 'zone_mid_range_attempts', 'cns_three_attempts', 'od_three_attempts', 'cns_attempts', 'od_attempts', 'attempts']
    s = s[cols].fillna(0.0); d = _DR[['total_drives', 'end_type_kickout_count', 'end_type_interior_pass_count', 'end_type_shot_near_basket_count']].fillna(0.0)
    T = s.join(d, how='outer').fillna(0.0)
    T['rim'] = T.cst_layup_attempts + T.cst_dunk_attempts + T.cst_hook_attempts + T.cst_tip_attempts; T['fl'] = T.cst_floater_attempts; T['midz'] = T.zone_mid_range_attempts
    a = T.attempts.clip(lower=1); T['mid_cns'] = T.midz * T.cns_attempts / a; T['mid_od'] = T.midz * T.od_attempts / a
    T['cut_rim'] = (T.rim - T.end_type_shot_near_basket_count).clip(lower=0); T['pass_end'] = T.end_type_kickout_count + T.end_type_interior_pass_count
    T['start_h'] = 0.0; return T
_CT = _cnt_table()
K_RANGE = (0.5, 5000)

# How strongly to pull a player's option shares toward the league shares, fitted on all players. Used for: share.
def _dm_K(C):
    C = np.asarray(C, float); b = C.sum(0) / C.sum(); N = C.sum(1); keep = N >= MIN_ATTEMPTS; C, N = C[keep], N[keep]
    # How badly a given pull strength explains the players' option counts. Used for: the optimiser in _dm_K.
    def nll(lk):
        K = np.exp(lk); a = K * b; return -np.sum(gammaln(K) - gammaln(N + K) + (gammaln(C + a) - gammaln(a)).sum(1))
    return float(np.exp(minimize_scalar(nll, bounds=tuple(np.log(K_RANGE)), method='bounded').x)), b
_CT['th_all'] = _SH['three_attempts'].reindex(_CT.index).fillna(0.0)   # receivers count ALL threes and ALL mid-range attempts
_SETS = {'start_h': ['th_od', 'mid_od', 'drv_h'], 'start_r': ['th_all', 'midz', 'drv_r'], 'near': ['rim', 'fl', 'midz'], 'fin': ['rim', 'fl']}
_CT['th_od'] = _CT.od_three_attempts; _CT['th_cns'] = _CT.cns_three_attempts; _CT['drv_h'] = _CT.total_drives; _CT['drv_r'] = _CT.total_drives + _CT.cut_rim
_KB = {k: _dm_K(_CT[v].values) for k, v in _SETS.items()}

# A player's share of each option, blended toward the league when he has few attempts. Used for: decide.
def share(pid, which):
    """his season counts in this option set, blended toward the league shares (Dirichlet-multinomial); returns shares, n, K"""
    cols = _SETS[which]; K, b = _KB[which]; n = _CT.loc[pid, cols].values.astype(float) if pid in _CT.index else np.zeros(len(cols))
    return (n + K * b) / (n.sum() + K), float(n.sum()), K

# How strongly to pull a rate toward the league rate, and the league rate. Used for: p_cut_of and p_pass_of.
def _bb(num, den):
    m = _CT[den] >= MIN_ATTEMPTS; K = float(sum(M._bb_mle(_CT.loc[m, den].values, _CT.loc[m, num].values))); p0 = float(_CT[num].sum() / _CT[den].sum()); return K, p0
_KC, _PC0 = _bb('cut_rim', 'rim'); _KP, _PP0 = _bb('pass_end', 'total_drives')

# The share of a player's rim finishes that come off a cut, blended toward the league. Used for: the rim option in decide.
def p_cut_of(pid):
    r = _CT.loc[pid] if pid in _CT.index else None; n = float(r.cut_rim) if r is not None else 0.0; d = float(r.rim) if r is not None else 0.0; return (n + _KC * _PC0) / (d + _KC)

# The share of a player's drives that end in a pass, blended toward the league. Used for: splitting a drive between his own finish and a pass.
def p_pass_of(pid):
    r = _CT.loc[pid] if pid in _CT.index else None; n = float(r.pass_end) if r is not None else 0.0; d = float(r.total_drives) if r is not None else 0.0; return (n + _KP * _PP0) / (d + _KP)

# ---- rim-finish value = the player's own layup FG% (season aggregate, shrunk K=20 attempts toward the league) x 2, split into an OPEN and a CONTESTED value by the 4 ft end-state.
# Value of a finish at the rim, by who stands in the lane (a 3.5 ft wide corridor from the receiver to the hoop).
# Nobody in the lane: his open value. A defender in the lane: his average value (86% contested, 14% open, from b11).
# The blocker stands farther from the hoop than the player's d80: the lane counts as free of blockers, and the finish and drive options get the league-average reset value.
from scipy.special import expit as _xp, logit as _lg
from scipy.optimize import brentq as _bq

LOGIT_BRACKET = 6   # computation setting: the solver works on the logit scale, where +-6 is make rates of 0.25% to 99.75%; the solutions for the players lie between about -0.8 and 0.5, so any wider bracket gives the same answers
_LA = _SH.cst_layup_attempts.fillna(0); _LM = _SH.cst_layup_mades.fillna(0); _LL = float(_LM.sum() / _LA.sum()); _KF = 20.0; RF = json.load(open(os.path.join(config.DATA, 'rim_finish.json'))); _PO = RF['p_open']; _DL = _lg(RF['made_open']) - _lg(RF['made_contested'])   # _PO / _DL: share of rim finishes with nobody within 4 ft and the make-rate gap open vs contested, computed in build_data/b11_rim_finish.py from the drives that end within R_LAY of the hoop (4 ft radius = a choice, see that file)

# Expected points of a player's rim finish when it is contested and when it is open, from his own layup rate. Used for: the basket option in decide.
def fin_vals(pid):
    a = float(_LA.get(pid, 0.0)); m = float(_LM.get(pid, 0.0)); p = (m + _KF * _LL) / (a + _KF)
    x = _bq(lambda t: (1 - _PO) * _xp(t) + _PO * _xp(t + _DL) - p, -LOGIT_BRACKET, LOGIT_BRACKET); return 2 * p, 2 * float(_xp(x + _DL))

# Values what one player would do with the ball (shoot, drive, finish at the rim) as weighted expected points. Used for: threat_frame.
def decide(sn, pid, rc, T, holder, pr, rho):
    """Value (ShotQuality-weighted expected points) of the options of one player (see the block comment above). Holder: defense as it stands (T = 0), shot type 'od', no cutting; receiver: defense frozen at the ball's arrival (+0.8 s for a shot at the spot), shot type 'cns', may cut."""
    if not holder: T = T + wu(float(np.linalg.norm(np.array(sn['off'][pid]['xy']) - np.array(sn['ball'][:2]))))      # the ball reaches the receiver after the passer's wind-up (pass_model.wu) and the flight
    defs = [(o['xy'], o['v']) for o in sn['def'].values()]; rc = np.asarray(rc, float)
    sd = float(E.arc_sd(rc)); Lh = float(np.linalg.norm(HOOP - rc)); u = (HOOP - rc) / max(Lh, 1e-9)
    # Where the defenders stand relative to the lane between the receiver and the basket, at a given delay. Used for: the lane test.
    def geom(lag):
        P = frozen(defs, rc, T, pr, rho, lag); btw = []
        for j, p in enumerate(P):
            t = float((p - rc) @ u); perp = float(np.linalg.norm((p - rc) - t * u))
            if 0 < t < Lh and perp <= REACH: btw.append(float(np.linalg.norm(p - HOOP)))      # distance to the hoop of a defender in the lane
        return P, btw
    lag_shot = 0.0 if holder else LAG_SHOT; spot_typ = 'od' if holder else 'cns'
    P0, btw = geom(0.0); Ps = P0 if holder else geom(lag_shot)[0]
    # Distance from a spot to the closest defender. Used for: contest distance of a shot or finish.
    def dd(spot, P): return min(float(np.linalg.norm(p - spot)) for p in P)
    # The spot at distance r from the hoop on the line to the receiver (his own spot if he is closer). Used for: placing the drive start, end and finish.
    def at_r(r): return rc if Lh <= r else HOOP - u * r
    w_start = float(_xp((Lh - DN.R_START) / DN.W_START)); w_lay = float(_xp((DN.R_LAY - Lh) / DN.W_LAY)); w_pf = max(0.0, 1.0 - w_start - w_lay)
    if w_start + w_lay > 1: s_ = w_start + w_lay; w_start, w_lay = w_start / s_, w_lay / s_
    RESET = float(M.RESET_VALUE); d80 = d80_of(pid)[0]
    neutral = False
    if Lh > FIN_R and btw:      # lane test (the receiver's rule, for both): a defender within 3.5 ft of the line to the hoop; allowed only if he stands inside the player's d80 of the hoop
        neutral = not (d80 is not None and min(btw) <= d80)
    fm_, fo_ = fin_vals(pid)
    Vk = {'rim': fm_ if btw else fo_, 'fl': values(sn, pid, spot_typ, at_r(DN.R_FLOATER), dd(at_r(DN.R_FLOATER), P0), P0)}
    pc = 0.0 if holder else p_cut_of(pid); sh_ = DN.shot_share(pid)[0]; pas = min(p_pass_of(pid), 1.0 - sh_)
    rm_s = DN.rate_mult(Lh)
    # Value of one basket option in one drive zone, with the discounts for the start zone and for a blocked lane. Used for: the basket option in decide.
    def Bv(k, z):
        fv = RESET if neutral else Vk[k]
        if z == 'lay' or neutral: return fv
        rm = rm_s if z == 'start' else 1.0
        fd = fm_ if k == 'rim' else fv
        return pc * fv + (1 - pc) * (rm * (sh_ * fd + pas * RESET))
    fs = share(pid, 'fin')[0]; f_rim = float(fs[0] / (fs[0] + fs[1]))
    parts = []
    if w_lay > 0:
        a_ = share(pid, 'near')[0][:2]; a_ = a_ / a_.sum(); parts.append((w_lay, a_[0] * Bv('rim', 'lay') + a_[1] * Bv('fl', 'lay')))
    if w_pf > 0:
        a_ = share(pid, 'near')[0]; a_ = a_ / a_.sum(); Vspot = values(sn, pid, spot_typ, rc, dd(rc, Ps), Ps)
        parts.append((w_pf, a_[0] * Bv('rim', 'pf') + a_[1] * Bv('fl', 'pf') + a_[2] * Vspot))
    if w_start > 0:
        sv = share(pid, 'start_h' if holder else 'start_r')[0]
        # P(three) from the distance-to-line logistic splits his jump-shot share between 'three at the spot' and 'mid-range at the spot'; each is valued as a pure three / pure two
        p3_ = float(E.p3_of_sd(sd)); J_ = float(sv[0] + sv[1]); a_ = np.array([J_ * p3_, J_ * (1 - p3_), float(sv[2])]); a_ = a_ / a_.sum()
        three = values(sn, pid, spot_typ, rc, dd(rc, Ps), Ps, 'three') if a_[0] > 0 else 0.0
        mxy = rc + u * (sd + MID_SHIFT) if sd > 0 else rc       # two-point option of a player outside the line: valued on the line plus MID_SHIFT ft inside it
        mid = values(sn, pid, spot_typ, mxy, dd(mxy, Ps), Ps, 'two')
        basket = f_rim * Bv('rim', 'start') + (1 - f_rim) * Bv('fl', 'start')
        parts.append((w_start, a_[0] * three + a_[1] * mid + a_[2] * basket))
    return sum(w * v for w, v in parts) / sum(w for w, _ in parts)

# The threat of every offensive player at a frame: his chance of getting the ball times the value of his options. Used for: help_setup.threats.
def threat_frame(f, holder, only=None):
    """threat (P(he gets the ball) x value of his options) of every offensive player at frame f (only: names of the players wanted, default all; the threat of a player does not depend on the others)"""
    sn = E.snapshot_n(fr, f, SIDE, FLIP); out = {}
    want = None if only is None else {pid for pid in sn['off'] if NM[pid] in only}
    r = E.evaluate(f, SIDE, FLIP, holder, fr, want)
    for pid in sn['off']:
        if want is not None and pid not in want: continue
        if pid == holder: rc = sn['off'][pid]['xy']; T = 0.0; P = 1.0
        else:
            ps = r['passes'][pid]; rc = np.array(ps['catch_xy']); T = ps['T']; P = ps['p_complete']
            v_ = sn['off'][pid]['v']; rc = rc + ALPHA * np.asarray(v_, float) * LAG_SHOT; rc = np.array([min(max(rc[0], -HALF_LEN), 0.0), min(max(rc[1], -HALF_WID), HALF_WID)])   # the receiver keeps moving after the catch: the shot spot is the catch
        out[NM[pid]] = float(P) * decide(sn, pid, rc, T, pid == holder, PR50, 0.0)
    return out

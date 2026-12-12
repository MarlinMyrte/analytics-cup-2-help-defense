"""Loaders for tracking frames, events and game metadata, and the coordinate conventions (feet, hoop at (-40.75, 0), attack toward -x, 25 fps)."""

from src import config
from src import skc_data
import json, os, pickle, numpy as np

GAMES = [114086,114099,114169,114234,114243,178442,179612,184439,188630,191313]
HOOP = np.array([-40.75, 0.0])   # verified: reproduces every recorded shot distance exactly
FPS = 25.0
WIN = 8                # frames of tracking behind a frame used for a player's velocity
SHOT_WIN = 24          # frames kept before a shot's start frame: with the start frame 25 frames = 1 s
FT_PER_M = 1 / 0.3048  # unit conversion
HALF_LEN, HALF_WID = 14 * FT_PER_M, 7.5 * FT_PER_M   # half of the 28 x 15 m FIBA court (ft); the hoop at -40.75 ft is 1.575 m from the baseline
MIN_ATTEMPTS = 10      # minimum attempts for a player to be considered for a league-wide fit or get a d80
RIM_FT = 6.0           # shots closer than this to the hoop use the rim ShotQuality model
PUTBACK_FRAMES = 50    # a shot within this many frames of an offensive rebound, without a dribble, is a putback

# Loads one game's event tables (shots, passes, picks, drives, chances). Used for: every step that works from events.
def events(g): return skc_data.load_json(f'matches/{g}/{g}_dynamic_events.json')

# Loads one game's team and player lists. Used for: telling which side a team plays on and who is who.
def game_data(g): return skc_data.load_json(f'matches/{g}/{g}_game_data.json')
GAME, SHOWN_PICK = 184439, 'pick-184439-1-7'   # the possession analysed: game 184439, the pick (Q1, Campazzo and Tavares) whose chance holds the pass from Campazzo to Tavares
_PICK = next(x for x in events(GAME)['picks'] if x['id'] == SHOWN_PICK)
HANDLER, SCREENER = _PICK['ballhandlerId'], _PICK['screenerId']

# Finds the possession we analyse in the events: the pass, its chance, the shot, the pick and the defenders. Used for: possession_setup and b10.
def possession():
    """The possession analysed, read from the events: the pick SHOWN_PICK with its two defenders, its chance (offensive possession) with the chance's defenders, the first pass from the ball handler to the screener after the pick, and the screener's shot in that chance."""
    ev = events(GAME); k = _PICK
    c = next(x for x in ev['chances'] if x['id'] == k['chanceId'])
    p = min((x for x in ev['passes'] if x['chanceId'] == c['id'] and x['passerId'] == HANDLER and x['receiverId'] == SCREENER and x['startFrame'] >= k['frame']), key=lambda x: x['startFrame'])
    s = min((x for x in ev['shots'] if x['chanceId'] == c['id'] and x['shooterId'] == SCREENER), key=lambda x: x['startFrame'])
    return dict(pick_frame=k['frame'], pass_frame=p['startFrame'], shot_frame=s['startFrame'], start=c['startFrame'], end=c['endFrame'], period=c['period'], team=c['offTeamId'],
                pick=k['id'], handler_def=k['ballhandlerDefId'], screener_def=k['screenerDefId'], defenders=c['defPlayerIds'])

# Who may help after a pick: engaged = the defenders of the ball handler and of the screener are tied up, the others may help; clear = every defender except the ball handler's defender. Used for: possession_setup (shown possession and game picks).
def helper_rule(defenders, handler_def, screener_def, engaged):
    return [d for d in defenders if d not in ({handler_def, screener_def} if engaged else {handler_def})]

# The frames of a pick's window: one frame after the pick, then every STEP_S seconds, ending at the shot or the foul (a step that falls within half a step of the end is left out). Used for: possession_setup (game picks) and b15.
def window_frames(pick_frame, end):
    st = config.GAME_SETTINGS['STEP_S'] * FPS; start = pick_frame + 1
    steps = [start + int(round(st * i)) for i in range(int((end - start) // st) + 1)]
    return [f for f in steps if end - f >= st / 2] + [end]

# The frames of the shown possession's window: one frame after the pick, then every SHOWN_STEP_S seconds (rounded to a whole frame), ending at the shot (a step that falls within half a step of the end is left out). Used for: possession_setup (shown possession).
def shown_window_frames(pick_frame, end):
    st = config.SHOWN_STEP_S * FPS; start = pick_frame + 1
    steps = [int(round(start + st * i)) for i in range(int((end - start) // st) + 1)]
    return [f for f in steps if end - f >= st / 2] + [end]

# The picks of the game that go into the game run: the last ball pick (not a handoff) of every chance, if the first event after it is a shot or a shooting foul and the pick has an engaged / clear label. Used for: b15 and run_game.
def game_picks():
    ev = events(GAME); types = json.load(open(os.path.join(config.DATA, 'pick_types.json'))); chances = {c['id']: c for c in ev['chances']}; last = {}
    for p in sorted(ev['picks'], key=lambda x: x['frame']):
        if not p['handoffPick']: last[p['chanceId']] = p
    out = []
    for cid, p in last.items():
        after = [('shot', s['startFrame']) for s in ev['shots'] if s['chanceId'] == cid and s['startFrame'] >= p['frame']] + \
                [('shooting foul', f['frame']) for f in ev['fouls'] if f['chanceId'] == cid and f.get('shooting') and f['frame'] >= p['frame']] + \
                [('turnover', t['frame']) for t in ev['turnovers'] if t['chanceId'] == cid and t['frame'] >= p['frame']]
        if not after: continue
        kind, end = min(after, key=lambda x: x[1])
        if kind == 'turnover' or p['id'] not in types: continue
        out.append(dict(pick=p['id'], chance=cid, period=p['period'], frame=p['frame'], end=end, end_kind=kind, team=p['offTeamId'], handler=p['ballhandlerId'], screener=p['screenerId'],
                        handler_def=p['ballhandlerDefId'], screener_def=p['screenerDefId'], defenders=chances[cid]['defPlayerIds'], type=types[p['id']]))
    return sorted(out, key=lambda x: x['frame'])

# 0 if the team is the home team, 1 if it is the away team. Used for: picking the right player list in the tracking.
def side_of_team(gd, team_id):   # 0 = home, 1 = away
    return 0 if gd['homeTeam']['teamId'] == team_id else 1

# A player's position at a frame, or None if he is not tracked there. Used for: vel and anything that needs a position.
def pos(fr, f, pid):
    d = fr.get(f)
    if d is None: return None
    k = np.where(d['pid'] == pid)[0]
    return d['xy'][k[0]] if len(k) else None

# A player's velocity from his last few frames. Used for: snapshot, so every player has a speed and direction.
def vel(fr, f, pid, win=WIN):
    """Past-only velocity (ft/s): least-squares slope of the last `win`+1 frames up to f."""
    ts, xs = [], []
    for g in range(f - win, f + 1):
        p = pos(fr, g, pid)
        if p is not None: ts.append((g - f) / FPS); xs.append(p)
    if len(ts) < 4: return np.zeros(2)
    ts = np.array(ts); xs = np.array(xs); tm = ts.mean()
    den = ((ts - tm) ** 2).sum()
    return ((ts - tm)[:, None] * (xs - xs.mean(0))).sum(0) / den

# Positions and velocities of all ten players at a frame, split into offence and defence. Used for: snapshot_n.
def snapshot(fr, f, off_side, win=WIN):
    """positions + past-only velocities of the 5 offensive and 5 defensive players at frame f."""
    d = fr[f]; out = {'off': {}, 'def': {}, 'ball': d['ball'], 'clock': d['clock'], 'shotClock': d['shotClock']}
    for pid, t, xy in zip(d['pid'], d['team'], d['xy']):
        key = 'off' if t == off_side else 'def'
        out[key][int(pid)] = dict(xy=xy.copy(), v=vel(fr, f, int(pid), win))
    return out

_ORIENT = {}

# Whether the raw tracking is mirrored for this game, period and side (from orient.json). Used for: snapshot_n and every step that needs the attack direction.
def flip_for(g, period, off_side):
    """1 if raw tracking must be rotated 180deg so the offense attacks toward negative x (event convention)."""
    if not _ORIENT: _ORIENT.update(json.load(open(os.path.join(config.DATA, 'orient.json'))))
    return _ORIENT[f'{g}|{period}|{off_side}']

# A snapshot turned so that the offence always attacks toward negative x. Used for: every model call and most build steps.
def snapshot_n(fr, f, off_side, flip, win=WIN):
    """snapshot() but positions/velocities rotated into the event (attacking-left) convention."""
    sn = snapshot(fr, f, off_side, win)
    if flip:
        for key in ('off', 'def'):
            for pid, d in sn[key].items(): d['xy'] = -d['xy']; d['v'] = -d['v']
        if sn['ball'] is not None: sn['ball'] = (-sn['ball'][0], -sn['ball'][1], sn['ball'][2])
    return sn

# three-point line: arc radius and corner-line distance from the centre line (ft); the arc meets the corner line ARC_DX ft from the hoop along the court
ARC_R, CORNER_Y = 22.15, 21.65
ARC_DX = float((ARC_R ** 2 - CORNER_Y ** 2) ** 0.5)

# How far a spot is from the three-point line, positive beyond it. Used for: deciding whether a shot is a two or a three.
def arc_sd(xy):
    """signed distance (ft) from xy to the three-point line, + beyond it"""
    dx = xy[0] - HOOP[0]
    return abs(xy[1]) - CORNER_Y if dx < ARC_DX else float(np.hypot(dx, xy[1])) - ARC_R

# The angle of a spot off the line through the basket. Used for: the ShotQuality models.
def angle(xy):
    """angle (degrees) of a spot off the basket axis"""
    return float(np.degrees(np.arctan2(abs(xy[1]), xy[0] - HOOP[0])))

# Picks the shots of a game that can train the ShotQuality re-creation (located, with a value and a defender distance, no heaves, tips or putbacks). Used for: b07 and shot_quality.
def training_shots(ev):
    """shots of one game that train the ShotQuality re-creation: located, with a ShotQuality value and a defender distance, not a heave or tip-in, not a putback"""
    orb = {r['nextChanceId']: r for r in ev['rebounds'] if r.get('fgReb') and not r.get('defensive') and r.get('nextChanceId')}
    for s in ev['shots']:
        if s.get('shotQuality') is None or not s['location'] or s['closestDefDist'] is None or s['complexShotType'] in (None, 'heave', 'tip'): continue
        r = orb.get(s['chanceId'])
        if r is not None and r['teamId'] == s['offTeamId'] and 0 <= s['startFrame'] - r['frame'] <= PUTBACK_FRAMES and (s['dribblesBefore'] or 0) == 0: continue
        yield s

# Court zones: SkillCorner region -> zone, and which zones are three-point zones
REGION2ZONE = {'ra': 'ra', 'key': 'paint', 'middle two': 'mid', 'left wing two': 'mid', 'right wing two': 'mid',
               'left corner two': 'mid', 'right corner two': 'mid', 'left corner three': 'corner3', 'right corner three': 'corner3',
               'left wing three': 'wing3', 'right wing three': 'wing3', 'middle three': 'top3', 'far': 'far', 'backcourt': 'far'}
THREE_ZONES = {'corner3', 'wing3', 'top3', 'far'}

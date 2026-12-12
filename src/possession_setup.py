"""The possession analysed. When profile 'shown': the Campazzo-Tavares possession of game 184439 (Q1, Campazzo-Tavares pick and roll). When profile 'game' (HELPDEF_PROFILE=game, PICK_ID=<pick id>): one pick of the game from build_data/b15.
Tracking frames, team side and orientation, players, the steps of the window, the type of the pick, the helpers."""

import pickle, os, json
from src import config
from src.court_data import GAME, HANDLER as SHOWN_HANDLER, SCREENER as SHOWN_SCREENER, flip_for, game_data, possession, side_of_team, helper_rule, window_frames, shown_window_frames, events

gd = game_data(GAME)
_PL = [p for t in (gd['homeTeam'], gd['awayTeam']) for p in t['players']]; _SURNAMES = [p['lastName'] for p in _PL]
NM = {p['playerId']: p['lastName'] if _SURNAMES.count(p['lastName']) == 1 else p['firstName'][:1] + '. ' + p['lastName'] for p in _PL}

if config.PROFILE == 'game':
    PICK_ID = os.environ['PICK_ID']
    GP = next(g for g in json.load(open(os.path.join(config.DATA, 'game_picks.json'))) if g['pick'] == PICK_ID)
    HANDLER, SCREENER = GP['handler'], GP['screener']
    PASS_FRAME = SHOT_FRAME = None; REF_FRAME = GP['frame']
    fr = pickle.load(open(os.path.join(config.DATA, f'frames_{GAME}_picks.pkl'), 'rb')); SIDE = side_of_team(gd, GP['team']); FLIP = flip_for(GAME, GP['period'], SIDE)
    _TOUCHES = sorted((t['startFrame'], t['endFrame'], t['playerId']) for t in events(GAME)['touches'] if t['chanceId'] == GP['chance'])
    # Who holds the ball at frame f, read from the touches of the chance: the player whose touch is on; between two touches (the pass is in the air) the receiver; after the last touch, the last player. Used for: help_setup.threats, to know who is passing at each step.
    def ball_handler(f):
        for _s, _e, p in _TOUCHES:
            if f < _e: return p
        return _TOUCHES[-1][2]
    WINDOW_FRAMES = window_frames(GP['frame'], GP['end'])      # the steps from the pick to the shot or the shooting foul
    PICK_TYPE = GP['type']; DEFENDERS, HANDLER_DEF, SCREENER_DEF = GP['defenders'], GP['handler_def'], GP['screener_def']
else:
    PICK_ID = None; HANDLER, SCREENER = SHOWN_HANDLER, SHOWN_SCREENER
    POSS = possession(); PASS_FRAME, SHOT_FRAME = POSS['pass_frame'], POSS['shot_frame']; REF_FRAME = PASS_FRAME
    fr = pickle.load(open(os.path.join(config.DATA, f'frames_{GAME}_poss1.pkl'), 'rb')); SIDE = side_of_team(gd, POSS['team']); FLIP = flip_for(GAME, POSS['period'], SIDE)
    # Who has the ball at a frame: Campazzo until the pass, then Tavares. Used for: help_setup.threats.
    def ball_handler(f): return HANDLER if f < PASS_FRAME else SCREENER      # Campazzo has the ball until his pass to Tavares, who is the ball handler after it
    WINDOW_FRAMES = shown_window_frames(POSS['pick_frame'], SHOT_FRAME)      # the steps from the pick to the shot
    PICK_TYPE = json.load(open(os.path.join(config.DATA, 'pick_types.json')))[POSS['pick']]
    DEFENDERS, HANDLER_DEF, SCREENER_DEF = POSS['defenders'], POSS['handler_def'], POSS['screener_def']

ENGAGED = PICK_TYPE == 'engaged'

# Helpers (player ids): engaged pick = the defenders of the ball handler and of the screener are tied up in the pick, the other defenders may help;
# clear pick = every defender except the ball handler's defender may help. Responsibility cells: the ball handler is left out when the pick is engaged and part of them when it is clear.
HELPERS = helper_rule(DEFENDERS, HANDLER_DEF, SCREENER_DEF, ENGAGED)
NOT_IN_CELLS = (HANDLER,) if ENGAGED else ()

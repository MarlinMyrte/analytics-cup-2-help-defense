"""Which way is each team attacking?
Used for: every step that needs a team's attack direction (court_data.flip_for), so that all coordinates point toward the same basket: b04, b07, b08, b11, b12 and the model.
orient.json: for every (game, period, team side) whether raw tracking coordinates must be rotated by 180 degrees so that the offence attacks toward negative x
(the convention of the event locations). Determined by comparing the event location of every shot with the tracking position of the shooter at the shot's start frame."""

import os, sys, json, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src import config, skc_data
from src.court_data import GAMES, side_of_team

def build():
    out = {}
    for g in GAMES:
        ev = skc_data.load_json(f'matches/{g}/{g}_dynamic_events.json'); gd = skc_data.load_json(f'matches/{g}/{g}_game_data.json')
        want = collections.defaultdict(list)
        for s in ev['shots']:
            if s['location'] and s['startFrame'] is not None: want[s['startFrame']].append((s['shooterId'], side_of_team(gd, s['offTeamId']), s['period'], s['location'][0]))
        votes = collections.defaultdict(list); lo, hi = min(want), max(want)
        for line in skc_data.tracking_lines(g):
            r = json.loads(line); i = r['frameIdx']
            if i < lo: continue
            if i > hi: break
            if i not in want: continue
            pl = {0: r['homePlayers'], 1: r['awayPlayers']}
            for pid, side, per, ex in want[i]:
                me = [p for p in pl[side] if p['playerId'] == pid]
                if me and abs(ex) > 10: votes[(g, per, side)].append(int((me[0]['xyz'][0] > 0) != (ex > 0)))
        for (g_, per, side), v in votes.items(): out[f'{g_}|{per}|{side}'] = int(round(sum(v) / len(v)))
        print(g, len(votes), flush=True)
    return out
if __name__ == '__main__':
    o = build(); os.makedirs(config.DATA, exist_ok=True); json.dump(o, open(os.path.join(config.DATA, 'orient.json'), 'w')); print('orient.json:', len(o), 'entries')

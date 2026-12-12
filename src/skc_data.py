"""Access to the SkillCorner open basketball data."""

import functools, gzip, io, json, urllib.request
import numpy as np, pandas as pd
REPO = 'SkillCorner/opendata-basketball'; BRANCH = 'main'

# The web address of a file in the SkillCorner repository (tracking files come from Git LFS). Used for: open_binary.
def _url(rel):
    host = 'media.githubusercontent.com/media' if rel.endswith('.jsonl.gz') else 'raw.githubusercontent.com'
    return f'https://{host}/{REPO}/{BRANCH}/data/{rel}'

# Opens a file from GitHub as a stream. Used for: _read and tracking_lines.
def open_binary(rel):
    """file-like object (binary) for a path relative to data/, e.g. 'matches/184439/184439_game_data.json'"""
    return urllib.request.urlopen(urllib.request.Request(_url(rel), headers={'User-Agent': 'helpdef'}))
@functools.lru_cache(maxsize=None)

# Downloads a file once per run and keeps its bytes. Used for: load_json and load_csv.
def _read(rel):
    """the bytes of a file, downloaded once per run (the parsed result is built afresh for every caller, so callers can modify it)"""
    with open_binary(rel) as f: return f.read()

# A JSON file of the dataset as Python data. Used for: events and game data.
def load_json(rel): return json.loads(_read(rel).decode('utf-8'))

# A CSV file of the dataset (the season aggregates) as a table. Used for: player tendencies.
def load_csv(rel): return pd.read_csv(io.BytesIO(_read(rel)))

# The frames of a game's tracking file one by one, unpacked while streaming. Used for: every build step that reads tracking.
def tracking_lines(game):
    """iterate over the lines (str) of a game's tracking file, one frame per line, decompressed on the fly"""
    f = open_binary(f'matches/{game}/{game}_tracking_data.jsonl.gz')
    with gzip.open(f, 'rt') as fh:
        for line in fh: yield line

# The tracking frames of a game whose index is in `need`: {frameIdx: dict(pid, team (0 home / 1 away), xy, spd, det, pe (tracking error), ball, clock, shotClock)}. Used for: the frames files of build_data b03, b10 and b15.
def tracking_frames(game, need):
    lo, hi = min(need), max(need); out = {}
    for line in tracking_lines(game):
        r = json.loads(line); i = r['frameIdx']
        if i < lo: continue
        if i > hi: break
        if i not in need: continue
        pl = [(p, 0) for p in r['homePlayers']] + [(p, 1) for p in r['awayPlayers']]
        if not pl: continue
        b = r['ball']
        out[i] = dict(pid=np.array([p['playerId'] for p, t in pl]), team=np.array([t for p, t in pl]), xy=np.array([[p['xyz'][0], p['xyz'][1]] for p, t in pl]), spd=np.array([p['speed'] for p, t in pl]),
                      det=np.array([p['isDetected'] for p, t in pl]), pe=np.array([p['predError'] for p, t in pl]), ball=(b['xyz'][0], b['xyz'][1], b['xyz'][2]) if b else None, clock=r['gameClock'], shotClock=r['shotClock'])
    return out

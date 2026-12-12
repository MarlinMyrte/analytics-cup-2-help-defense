"""Which court region is this spot in?
Used for: shot_priors, to turn a potential spot on the court that hasn't been mapped into the SkillCorner region whose aggregated season shot counts describe the player.
region_knn.pkl: nearest-neighbour map (x, y) -> SkillCorner court region, trained on every located event of the 10 games that carries a single region label
(shots, drives, picks, dribbles, passer and receiver of each pass), backcourt points left out; distance weighted."""

import os, sys, pickle
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src import config, skc_data
from src.court_data import GAMES
from sklearn.neighbors import KNeighborsClassifier
K_NEIGHBOURS = 15
# Gathers every located event of the 10 games with its court region and trains a nearest-neighbour map from a spot to its region. Used for: shot_priors.zone_of, which names the zone of any spot on the court.
def build():
    pts = {}
    for g in GAMES:
        ev = skc_data.load_json(f'matches/{g}/{g}_dynamic_events.json')
        for typ, a, b in [('shots', 'location', 'region'), ('drives', 'location', 'region'), ('picks', 'location', 'region'), ('dribbles', 'location', 'region'), ('passes', 'passerLoc', 'passerRegion'), ('passes', 'receiverLoc', 'receiverRegion')]:
            for e in ev[typ]:
                if e.get(a) and isinstance(e.get(b), str) and e[b] != 'backcourt': pts[(e[a][0], e[a][1])] = e[b]
    X = np.array(list(pts.keys())); y = np.array(list(pts.values()))
    return KNeighborsClassifier(n_neighbors=K_NEIGHBOURS, weights='distance').fit(X, y)
if __name__ == '__main__':
    k = build(); pickle.dump(k, open(os.path.join(config.DATA, 'region_knn.pkl'), 'wb')); print('region_knn.pkl:', len(k._fit_X), 'training points')

"""Paths. CACHE = derived files; DATA, WORK, PRICES are its sub-folders."""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.environ.get('HELPDEF_CACHE', os.path.join(ROOT, 'cache'))
DATA = os.path.join(CACHE, 'data')          # derived data files (build_data/b01 ... b14)
WORK = os.path.join(CACHE, 'work')          # tracking frames kept by build_data/b03 (intermediate)
PRICES = os.path.join(CACHE, 'price_cache')  # priced moves of the excess threat search (scripts/run_regret.py)
RESULTS = os.path.join(ROOT, 'results'); FIGURES = os.path.join(ROOT, 'figures')
RESULTS_GAME = os.path.join(RESULTS, 'game')   # one result file per pick and helper of the full game

# PROFILE 'shown' = the analysed possession with the settings of the model. 'game' = every qualifying pick of the game, with the cheaper settings below; set HELPDEF_PROFILE=game.
PROFILE = os.environ.get('HELPDEF_PROFILE', 'shown')
GAME_SETTINGS = dict(
    STEP_S=0.5,    # seconds between the steps of a pick's window (the shown possession: about 0.3 s)
    GRID_FT=6.0,   # grid spacing of the path search (the shown possession: 5 ft)
    N_DRAWS=10,    # Monte Carlo draws per pass (the shown possession: 20)
    NRING=4, NRING_C=4)   # points on each release ring and catch ring of the pass model (the shown possession: 8 and 4)
SHOWN_STEP_S = 0.3   # seconds between the steps of the shown possession's window (assumed; the game run uses GAME_SETTINGS['STEP_S'])
AREA_ONLY = PROFILE == 'game'   # game runs price only the offensive players in the helper's area: the cost is the sum of their threats, so the others are not needed (the values are the same)

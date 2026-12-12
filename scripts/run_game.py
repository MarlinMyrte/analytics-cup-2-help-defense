"""Runs the help-defense excess threat for every pick of the game (build_data/b15 picks) and every helper of each pick, with the game settings (config.GAME_SETTINGS, area-only pricing).
One process per (pick, helper) = scripts/run_regret.py with HELPDEF_PROFILE=game; the result is results/game/regret_<pick>_<helper>.json. A run whose result file exists is skipped, so an interrupted run continues where it stopped."""

import os, sys, json, subprocess
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
from src import config
from src.court_data import helper_rule

# One helper's run of one pick. Used for: the worker pool below.
def run(job):
    pick, helper = job; out = os.path.join(config.RESULTS_GAME, 'regret_%s_%d.json' % (pick, helper))
    if os.path.exists(out): return job, 'exists'
    env = dict(os.environ, HELPDEF_PROFILE='game', PICK_ID=pick, HELPER_ID=str(helper), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    r = subprocess.run([sys.executable, '-I', os.path.join(HERE, 'run_regret.py')], env=env, capture_output=True, text=True)
    os.makedirs(os.path.join(config.RESULTS_GAME, 'logs'), exist_ok=True); open(os.path.join(config.RESULTS_GAME, 'logs', '%s_%d.log' % (pick, helper)), 'w').write(r.stdout + r.stderr)
    return job, 'ok' if r.returncode == 0 else 'failed'
if __name__ == '__main__':
    picks = json.load(open(os.path.join(config.DATA, 'game_picks.json')))
    if len(sys.argv) > 2: picks = picks[int(sys.argv[1]):int(sys.argv[2])]
    jobs = [(g['pick'], h) for g in picks for h in helper_rule(g['defenders'], g['handler_def'], g['screener_def'], g['type'] == 'engaged')]
    print(len(picks), 'picks,', len(jobs), 'helper runs', flush=True)
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        for i, (job, state) in enumerate(ex.map(run, jobs), 1): print(i, '/', len(jobs), job, state, flush=True)

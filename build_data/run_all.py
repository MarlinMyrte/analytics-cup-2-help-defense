"""Rebuilds every derived data file from the SkillCorner open data. Output goes to HELPDEF_CACHE (default ./cache).
python build_data/run_all.py (about 5 minutes)"""

import os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ['b01_orient', 'b02_ball_flight', 'b03_frames_and_shots', 'b04_catch_params', 'b05_region_knn', 'b06_phys10', 'b07_shot_snaps', 'b08_drives', 'b09_d80', 'b10_possession_frames', 'b11_rim_finish', 'b12_p3_logistic', 'b13_tracking_error', 'b14_pick_types', 'b15_game_pick_frames']

if __name__ == '__main__':
    for s in STEPS:
        t = time.time(); print(f'--- {s}', flush=True); r = subprocess.run([sys.executable, os.path.join(HERE, s + '.py')])
        if r.returncode: sys.exit(f'{s} failed')
        print(f'    {time.time() - t:.0f} s', flush=True)
    print('done')

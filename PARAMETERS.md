# Code files and parameters

Every Python file in the submission, what it does, and every number it uses with how that number is created.

**Origin codes**
- **D**: computed from the open data inside this repo on every run (the script that does it is named).
- **G**: chosen by a grid over the data (the script and the grid are named).
- **A**: assumption (d80 share 0.8 and 10-attempt minimum, defender floor 2.0 ft, SDIR 4 ft, DREL 1.5 ft, release/catch rings 0–3 ft, reach 3.5 ft, hand height 8.6 ft, soft-max tau 0.1, P(pass) floor 0.2, b06 start and braking definitions, passer wind-up 0.1–0.6 s, pin threshold 0.15) or a choice (K = 20 shrinkage, 4 ft open/contested radius, 14 % / 86 % mix, shot-quality model settings).
- **C**: court geometry, units or a definition (no data behind it, none needed).
- **P**: a procedure setting (kernel width, solver iterations, grid spacing, time budget).

---

## 1. Files

**build_data** (`run_all.py` runs them in this order; each streams the raw data from GitHub into memory and writes a file into the cache)
| File | Output | Purpose |
|---|---|---|
| `b01_orient` | `orient.json` | attack direction per team and half |
| `b02_ball_flight` | `ball_flight.json` | flight-time line, ball speed, ball-height table |
| `b03_frames_and_shots` | `frames_<game>.pkl` (intermediate), `shots_feat.pkl` | tracking windows around shots, passes and drives; shot features |
| `b04_catch_params` | `catch_params.json` | catch-spot factor, catch-to-release lag |
| `b05_region_knn` | `region_knn.pkl` | court-region classifier |
| `b06_phys10` | `phys10.json` | movement curve (speed, braking) |
| `b07_shot_snaps` | `shot_snaps.pkl` | defender positions at every shot (ShotQuality training rows) |
| `b08_drives` | `drive_rate_exposure.pkl`, `drive_rate_drives.pkl`, `drive_shot_types.pkl` | drive-start exposure and drives (drive-start rate); links drives to their shots |
| `b09_d80` | per-player d80 | distance within which 80 % of his attempts fall |
| `b10_possession_frames` | `frames_184439_poss1.pkl` | frames of the shown possession |
| `b11_rim_finish` | `rim_finish.json` | open share and make rates of rim finishes |
| `b12_p3_logistic` | `p3_logistic.json` | P(three) logistic of the distance to the line |
| `b13_tracking_error` | `tracking_error.json` | mean predError of detected / extrapolated positions |
| `b14_pick_types` | `pick_types.json` | engaged or clear label of every pick (screener ties up the defenders or leaves at once) |
| `b15_game_pick_frames` | `game_picks.json`, `frames_184439_picks.pkl` | the picks of game 184439 that go into the game run, and their tracking frames |

**src**
| File | Purpose |
|---|---|
| `config` | paths (`HELPDEF_CACHE`) |
| `skc_data` | reads the raw SkillCorner files and cuts out the tracking frames of a game (`tracking_frames`) |
| `court_data` | game list, hoop, frame loading, velocity estimate |
| `physical_model` | speed curve and braking of a defender |
| `pass_model` | catch spot and flight time of a pass, passer wind-up, Monte Carlo of the ball flight and every defender's chance to get a hand on it, soft-max over release/catch cells -> P(pass completes) |
| `shot_quality` | ShotQuality re-creation (jump shots, rim shots) |
| `shot_priors` | player attempt counts per shot family, region classifier |
| `drive_tendencies` | drive zones, start rate, finish type shares |
| `option_evaluator` | value of a shot option, pass evaluation |
| `possession_setup` | the shown possession: ids, names, frames, pick type, helpers (player ids) and who is left out of the areas of responsibility |
| `threat_model` | threat = P(gets the ball) x ShotQuality value |
| `help_setup` | threat per player and frame |

**scripts**: `run_regret.py` (best path and excess threat of one helper; `HELPER_ID=<player id>`; with `HELPDEF_PROFILE=game` and `PICK_ID=<pick id>` one helper of one pick of the game), `run_game.py` (every helper of every pick of the game, resumable; 272 results in `results/game`), `make_player_plot.py` (excess threat against exposure, one bubble per player), `check_stability.py` (bootstrap intervals of the players and the effect of the model settings), `make_gifs.py` (`HELPER_ID=<player id>`). Results and figures are named by player id: `results/regret_<id>.json`, `figures/path_<id>.gif`.

**walkthrough.ipynb, part 1** (steps 0 to 8): the analysis step by step, one cell per step, calling the code above. It builds the derived files, runs `scripts/run_regret.py` for every helper in `possession_setup.HELPERS` and shows the values of those runs; it reads no stored result and holds no model code and no numbers of its own. All cells take about 15 minutes.

**walkthrough.ipynb, part 2** (steps 9 to 11): the same model over every qualifying pick of game 184439: the sample, the game run (`scripts/run_game.py`, hours, resumable) and the chart of excess threat against exposure (`scripts/make_player_plot.py`). It calls the code above and holds no model code and no numbers of its own.

## 2. Parameters by file

### build_data

**b01_orient**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| shot with \|x\| > 10 ft | 10 ft | shots near the middle are ambiguous, left out of the vote | P |
| vote | share of shots whose tracking x and event x disagree in sign, rounded | rotation flag per (game, period, team side) | D |

**b02_ball_flight**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| flight line | 0.0231 + 0.0196·D s | pass duration from distance | D (OLS, 3,025 passes) |
| ball speed median | 50.9 ft/s = 1 / 0.0196 | Monte Carlo ball speed | D |
| ball speed log-sd | 0.269 | spread (robust, IQR / 1.349, the IQR of a normal distribution computed with `scipy.stats.norm`) | D |
| peak height table | 6 knots at distance-group medians (cuts at quantiles 0, .2, .4, .6, .8, .9, 1) | ball arc height | D, cuts P |
| release height Z0 | 5.1 ft | median ball height at release | D |

**b03_frames_and_shots**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| SHOT_WIN | 24 frames before the start frame (25 frames = 1 s with it) | tracking kept before every shot (`court_data.SHOT_WIN`) | P |
| passes | WIN = 8 frames before the start frame; the frame each completed pass ends | frames for velocity and the catch spot | D |
| MIN_TRACKED | 20 of the 25 frames up to the shot | drops shots with a tracking gap (3 shots: 11–14 of 25 tracked; every kept shot has 21+, so any value from 15 to 21 keeps the same shots) | P |
| closing speed | nearest defender's speed toward the shooter at the start frame | contest feature | D |

**b04_catch_params**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| sample | catch-and-shoot, off-move, shake-and-raise; no dribbles; catch-to-release ≤ 1.5 s (SkillCorner's definition of a catch-and-shoot, data dictionary `shots.md`); after a completed non-inbound pass: 359 shots | shots for the fits below | C (definition) |
| catch-spot factor α | 0.8075 | share of his velocity the receiver keeps during the pass | D (least squares, all 359 shots) |
| catch-spot error | 0.88 ft mean (2.37 ft if he stood still) | check of α | D |
| catch-to-release lag `lag_shot` | 0.80 s | delay between catch and shot | D (median, 359 shots) |

**b05_region_knn**: k = 15 neighbours, distance weighted | assigns SkillCorner region from (x, y) | P (D for training points)

**b06_phys10**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| STAND_FT_S | 3 ft/s | a player is standing at or below this speed | A |
| SPRINT_FT_S | 12 ft/s | a standing start must reach this speed; braking starts from it | A |
| WINDOW_S | 2 s | time allowed to reach the sprint speed, or to come to a stop | A |
| ONSET_WAIT_S | 1 s | longest a player stays at or below 3 ft/s after the first frame before the run begins | A |
| SMOOTH | 3 frames | running mean of the speed series | A |
| GAIN_T | 0.24, 0.48, 0.76, 1.0, 1.48, 2.0 s | times after the start at which the speed gain is read | A |
| BRAKE_WIN_S | 0.48 s | window of the braking drop | A |
| SPACING_S | 2.4 s | minimum time between two events of one player | A |
| frame counts | WINDOW_S, ONSET_WAIT_S, GAIN_T, BRAKE_WIN_S, SPACING_S × FPS | computed from the settings above | D |
| gains, braking | median over the starts and braking events found in the 10 games | speed-curve data (6,065 starts) and braking (5,857 events, median 10.65 ft/s²) | D |

**b07_shot_snaps**: the shots of `court_data.training_shots` (putbacks and `heave`/`tip` left out) | ShotQuality training rows | C.

**b08_drives**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| sampling step | every 5 frames (0.2 s) up to the drive start | exposure for the drive-start rate | P |
| SHOT_MATCH_S | 0.8 s (20 frames): a shot belongs to a drive if it has the same shooter and starts within this time of the drive end; the closest in time is taken | links drives to shots | P (342 of 405 drives with a shot-type end are matched; the median gap is 0 frames, 99% of the matches are exactly 0, the largest is +10 frames; the one shot 102 frames before a drive end lies outside the window).

**b09_d80**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| D_SHARE | 0.8 | d80 is the distance within which 80 % of his attempts fall | A (definition) |
| MIN_ATTEMPTS | 10 (`court_data`) | players with 10 attempts or fewer get no d80; also the minimum count of a player in the league-wide K fits of `threat_model` (at least 10) | A |
| zone distance ranges | RA 0–4, paint 4–16, mid 16–22.15, corner 3 21.65–23, above-break 3 22.15–30, far 30–60 ft | spreads each zone's attempts over distance | C |
| exponential tilt λ per player | solved (brentq) so the mean equals his average attempt distance; where the zone shares cannot reach it, the closest fit: all attempts of each zone at its far or near end | shape inside each zone | D |

**b10_possession_frames**: all frames of the chance (offensive possession) in game 184439 that contains the first pass from Campazzo to Tavares, from its first to its last frame (`court_data.possession()`, read from the events) | the shown possession | D.

**b11_rim_finish**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| drive finish zone | end ≤ R_LAY from the hoop | rim finish sample (184 drives) | D (zone edge, see drive_tendencies) |
| open radius | 4 ft, any defender, any direction | open finish definition | A (choice; 3 ft: 38 % open and no make gap, 5 ft: 6 % open) |
| open share | 14.1 % (26 of 184) | share of finishes open | D |
| make rates | 50.0 % open (13 of 26), 37.3 % contested (59 of 158) | gap used in the rim value | D |

**b12_p3_logistic**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| jump shots | every shot type except layup, dunk, hook, tip, heave, lob, floater | fit sample (705 shots with a tracked shooter) | D |
| plant frame | 8 frames before the shot's start frame | where the shooter's distance to the line is read | P |
| band | −4 … +3 ft from the line | fit sample (419 shots); outside it P(three) is 0 or 1 | P |
| shift, scale | 1.27 ft, 0.66 | logistic, maximum likelihood | D |

**b13_tracking_error**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| sample | every player position of the 10 games, split by `isDetected` | mean `predError` | D |

**b14_pick_types**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| WINDOW | 50 frames (2 s) | the part after the pick in which the six distances are measured | A |
| STEP | 5 frames (0.2 s) | every 5th frame is sampled, 11 moments per window | A |
| MIN_MOMENTS | 8 of 11 | a pick needs at least this many moments with all four players (handler, screener, both defenders) tracked, otherwise it is left out | A |
| DWELL_RADIUS | 8 ft | the screener counts as near the ball handler within this distance (dwell = seconds near) | A |
| NEAR_RADIUS | 10 ft | a defender counts as near the ball handler within this distance | A |
| FEATURES | 6 distances | dwell, screener's distance from the handler at the end of the window, mean number of defenders near the handler, closest approach of the screener's defender to the handler, share of moments in which the screener's defender is nearer the handler than his own man, farthest distance of the handler's defender from the handler | A |
| feature scaling | z-score, equal weight | every feature counts the same | A |
| N_GROUPS | 2 | engaged and clear | A |
| STARTS, ITERATIONS, SEED | 30, 50, 0 | k-means settings; they only decide which solution is found | P |
| naming rule | larger mean dwell | the group with the larger mean dwell is called engaged | A |
| fit population | all picks of the 10 games | one k-means over 1,519 picks (919 engaged, 600 clear) | A |

Output: `pick_types.json` and the number of picks per type. `possession_setup` uses the type of the possession's pick (`pick_types.json`, built by `build_data/b14_pick_types.py`) for the helper rule: engaged = three helpers (both defenders of the pick excluded) and the ball handler is not in the responsibility cells; clear = four helpers (only the ball handler's defender excluded) and the ball handler is in the responsibility cells | A.

### src

**config**: `HELPDEF_CACHE` path (default `./cache`) with the sub-folders `DATA` (derived data files), `WORK` (tracking frames), `PRICES` (excess threat price cache) | C.

**court_data**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| GAMES | 10 match ids | the open data set | C |
| GAME, SHOWN_PICK | 184439, `pick-184439-1-7` | the possession analysed (Campazzo and Tavares pick and roll, Q1); the ball handler, the screener, the chance, the first pass after the pick and the screener's shot are read from the events (`court_data.possession`) | C |
| HOOP | (−40.75, 0) ft | hoop position; reproduces every recorded shot distance | D (checked) |
| FPS | 25 | tracking rate | C |
| velocity window `WIN` | 8 frames (past-only, least-squares slope, ≥ 4 points) | velocity estimate | P |
| `RIM_FT` | 6 ft | shots closer to the hoop use the rim ShotQuality model | P |
| `PUTBACK_FRAMES` | 50 frames | a shot within 50 frames of an offensive rebound, without a dribble, is a putback and is left out of the ShotQuality training rows | P |

**physical_model**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| curve V, τ | fit by least squares to the gains; V ≈ 12.85 ft/s, τ ≈ 1.03 s (median) | speed after a standing start | D (`scipy.optimize.least_squares`; the start value is the largest gain and the median time, any start gives the same fit) |
| braking | 10.65 ft/s² median | slowing down when moving away | D |
| floor 2.0 ft, ρ 0.3 s in `distance_at_shot` defaults | minimum defender-shooter distance after the closeout | A (floor) |

**pass_model: where the ball arrives and when**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| ALPHA | 0.8075 | catch-spot factor, read from `catch_params.json` | D |
| FA, FB | 0.0231, 0.0196 | flight time = FA + FB·D, read from `ball_flight.json` | D |
| ERR_DET, ERR_EXT | 0.883 ft, 4.755 ft (read from `tracking_error.json`) | tracking error (90% bound) of detected / extrapolated defenders | D (`b13_tracking_error`: mean `predError` over 6.66 M detected and 1.64 M extrapolated positions in the 10 games; SkillCorner defines `predError` as the distance within which 90% of tracked positions fall) |

**pass_model: parameters of the Monte Carlo**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| vb_med, vb_sig | 50.9 ft/s, 0.269 | ball speed draw | D |
| rc_sd | 0.880 ft | catch-spot noise of the receiver model | D (`err` in `catch_params.json`, b04) |
| arm_mu, arm_sd | 3.5 ft, 0.25 ft | horizontal reach of each defender in each throw | A |
| hand_mu, hand_sd | 8.6 ft, 0.4 ft | vertical hand reach of each defender in each throw | A |
| PEAK_D/PEAK_Z, Z0 | b02 | ball arc | D |
| U | 24 points 0.06–1.0 | lane sampling of the Monte Carlo | P |

**pass_model: can a defender get a hand on the pass?**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| RADII | 0, 1, 2, 3 ft | passer release spot and catch spot candidates | A |
| NRING, NRING_C | 8, 4 | candidate points per release / catch ring | computation setting (16 / 8 points moves most pass probabilities by < 0.005, one defended-lane pass by 0.09) |
| SDIR | 4.0 ft | distance over which the directional reach fades along the lane | A |
| DREL | 1.5 ft | distance from the passer where the reach is full | A |
| WIND | wind-up(D) s | the ball leaves the passer's hands this long after the pass starts, so each defender has that much more time | A |
| `R90` | sqrt(−2 ln 0.1) = 2.146 | converts the 90 % bound on the 2-D tracking error into a per-axis sd | C (SkillCorner defines `predError` as the 90 % bound) |
| height arc | Z0 + 4·(peak − Z0)·u(1−u) | parabola between release height and peak | C |
| N_DRAWS, SEED | 20 draws per pass, seed 7 (`pass_model`) | Monte Carlo of every pass; used by `run_regret` and `make_gifs` | P |
| defender speed | median profile of `physical_model` | | D |

**pass_model: P(pass completes)**: TAU 0.1, FLOOR 0.2 | soft-max over the 16 ring cells; floor | A.

**pass_model: the passer's wind-up** (`wu`): 0.1 s at ≤ 4 ft to 0.6 s at ≥ 30 ft with a smooth-step | the delay before the ball leaves his hands; added to the defenders' time in the Monte Carlo and to the receiver's time to shoot in `threat_model.decide` | A.

**option_evaluator**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| P3_SHIFT, P3_SCALE | 1.27 ft, 0.66 (read from `p3_logistic.json`) | P(shot is a three) vs distance to the line | D (logistic fit in `b12_p3_logistic` on the 419 of 705 jump shots whose plant position is within −4…+3 ft) |
| band −4 / +3 ft | P(three) = 0 below −4, 1 above +3 (stored as `band_ft` in `p3_logistic.json`) | outside the fit band | P |
| ARC_R, CORNER_Y, ARC_DX | 22.15, 21.65, 4.68 ft (in `court_data`) | three-point line geometry | C (22.15 and 21.65 = 6.75 and 6.60 m; ARC_DX = √(ARC_R² − CORNER_Y²)) |
| zone nudge 1.0 / 2.0 ft | moves the spot across the line to find a 2- or 3-point cell | picks the zone name in `variants` (also read by `sq` through `V`) | P (keep, document) |

**threat_model**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| `PR50` | median movement profile | movement of every defender (no reaction time) | D |
| BRAKE | `PR50['brake']` | braking of the defenders who are not first to the catch spot | D |
| REACH, FIN_R | 3.5 ft, 3.5 ft | corridor half-width of the lane test; finish-spot distance from the rim | A |
| ALPHA | 0.8075 | receiver keeps moving after the catch: shot spot = catch spot + ALPHA × velocity × lag | D (`catch_params.json`) |
| LAG_SHOT | 0.80 s | catch-to-release lag | D (`catch_params.json`) |
| `frozen`: defender floor 2.0 ft | minimum distance after the closeout | A |
| court clamp x ∈ [−HALF_LEN, 0], \|y\| ≤ HALF_WID | keeps the shot spot inside the attacking half court (`court_data`) | C |
| w_start, w_lay | logistic zone weights around R_START / R_LAY with widths `DN.W_START`, `DN.W_LAY` | D |
| `MID_SHIFT` 1.5 ft (spot: `sd + MID_SHIFT`) | two-point option of a player outside the line is valued on the line plus 1.5 ft inside | A |
| `_KF` 20 | layup FG% shrinkage toward the league | A |
| `_PO`, `_DL` | open share, open-vs-contested log-odds gap of rim finishes | D (`rim_finish.json`) |
| K for option shares | Dirichlet-multinomial MLE over players with ≥ MIN_ATTEMPTS; `K_RANGE` 0.5–5000 is the search interval (log scale) | D (K), P (range) |
| K for cut / pass share | beta-binomial MLE over players with rim attempts, respectively drives, ≥ MIN_ATTEMPTS; the optimiser start (alpha + beta = 60, `shot_priors`) does not affect the fit | D (K), P (start) |
| `LOGIT_BRACKET` 6 | search bracket of the rim-finish solver on the logit scale (make rates 0.25%–99.75%); the solutions lie between about −0.8 and 0.5, so a wider bracket gives the same answers | P |
| p_cut, p_pass | shrunk toward the league | D |
| d80 exemption in the lane test | a blocker counts only if he stands inside the player's d80 of the hoop | D |

**shot_priors**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| `RESET_VALUE` | mean points of half-court chances | value of a pass that restarts the offence | D |
| region classifier | `region_knn.pkl` | court region of a spot | D |

**drive_tendencies**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| R_LAY, R_START | 8.325, 15.925 ft | layup / pull-up-or-floater / drive-start edges | D (mirrored, count-weighted kernel densities of layup end, pull-up/floater end and drive start over the 341 drives that end in a shot; edge = where the highest density changes) |
| AMBIG_SHARE | 0.6 | a distance is ambiguous where the winning role holds under 60% of the density | A |
| W_LAY, W_START | 0.398, 0.580 | logistic widths of the zone blend = ambiguous band (7.55–9.30 ft, 14.55–17.10 ft) ÷ 4.394 | D (given AMBIG_SHARE) |
| R_FLOATER | median floater end distance | | D |
| K_S, S0 | beta-binomial K, league share of drives that end in his own shot | | D |
| dt = 0.2 s per exposure sample | = STEP / FPS = 5 / 25, written by `b08_drives.py` as column `dt` | D |
| GMAX 48 ft, grid steps 0.05 ft (zone densities) and 0.25 ft (drive-start rate) | computation grids; 48 ft covers the half court (farthest corner 47.8 ft from the hoop) | P |
| STEP 5 frames | sampling step of the handler exposure in `b08_drives.py` | P |
| BW | sd(drive-start distance) × n^(−1/5) = 1.43 ft (Scott's rule on the 659 drive starts; `drive_tendencies.py`) | D |

**court_data (zones)**: REGION2ZONE (SkillCorner region -> zone), THREE_ZONES | definitions | C.

**shot_quality (base / jump / rim)**: HistGradientBoosting depth 3, learning rate 0.06, 250 iterations, min leaf 15, monotone in defender distance, outputs clipped to the lowest and highest ShotQuality value in the training shots (`SQ_MIN`, `SQ_MAX`, computed in `shot_quality_jump`) | A (chosen, not tuned; skill by leave-one-game-out R²: jump 0.45, rim 0.40); rim model below 6 ft | A (choice) | A.

**possession_setup** (helpers)
| Name | Value | What it does | Origin |
|---|---|---|---|
| HELPERS | player ids | engaged pick: the possession's defenders except the ball handler's and the screener's defenders; clear pick: except the ball handler's defender. | A |
| NOT_IN_CELLS | ball handler's id when the pick is engaged, none when it is clear | offensive players that belong to nobody's area of responsibility | A |
| NM | player id → surname (with the first initial when two players share it), from `game_data` | labels and the key of a player's threat | D |

**help_setup**: threat of each player = P(gets the ball) × ShotQuality value at the median-effort closeout | A. `DOVR` replaces one defender's position (velocity zero), `DVEL` then sets that defender's velocity; both are used by `run_regret` and `make_gifs`.

**b15_game_pick_frames**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| sample | the last ball pick of every chance of game 184439, if the first event after it is a shot or a shooting foul | one pick per chance, so each shot attempt is counted once; a turnover or no event after the pick leaves the chance out | A |
| handoffs | picks with `handoffPick` = 1 are not candidates | a handoff-pick is a combination of a handoff and a pick, not a pure on-ball screen | A |
| pick type | picks without an engaged / clear label (b14) are left out | the helper rule needs the type | D |
| window | one frame after the pick to the frame of the shot or the shooting foul | the part of the play in which help can matter | A |
| frames kept | every step of the window and the `WIN` frames before it | velocities at each step | D |
Output: `game_picks.json` (84 picks: 63 engaged, 21 clear; 81 end in a shot, 3 in a shooting foul) and `frames_184439_picks.pkl` (format of `frames_184439_poss1.pkl`).

### scripts

**Game profile** (`HELPDEF_PROFILE=game`, settings in `config.GAME_SETTINGS`; the shown possession keeps its own values)
| Parameter | Game value | Shown possession | What it does | Origin |
|---|---|---|---|---|
| STEP_S | 0.5 s | `SHOWN_STEP_S` 0.3 s | spacing of the steps of a window: one frame after the pick, then every 0.5 s (12.5 frames, rounded); a regular step within half a step of the end is left out and the last step is the shot or foul frame (`court_data.window_frames`; the shown possession: `court_data.shown_window_frames`, steps of 0.3 s = 7.5 frames, each rounded to a whole frame) | A (cost) |
| GRID_FT | 6 ft | 5 ft | grid of the path search | A (cost) |
| N_DRAWS | 10 | 20 | Monte Carlo draws per pass | A (cost) |
| NRING, NRING_C | 4, 4 | 8, 4 | points on the release ring and on the catch ring of the pass model | A (cost) |
| area-only pricing | on | off | at a step only the offensive players in the helper's cell are priced, and a step with nobody in the cell is not priced (cost 0): the cost of a step is the sum of the threats in the cell, and the threat of a player does not depend on the other players' threats, so the values equal those of full pricing at the same settings | D |
| ball handler | the player whose touch is on at the frame; between touches the next touch's player; after the last touch the last player (`possession_setup.ball_handler`) | who holds the ball at each step | D |

**make_player_plot** (excess threat % = the excess threat of a run as a share of its actual cost)
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| MIN_SITUATIONS | 5 | a player with fewer helper situations (result files of the game run) is not drawn | A |
| exposure | Σ w·c_actual / Σ w over the player's situations | the average threat in his area per second, how demanding his situations are | C |
| excess threat % | Σ w (c_actual − c_best) / Σ w·c_actual | the share of the threat he faced that the best path would have removed; situations without excess threat count with zero | C |
| quadrant lines | medians of the players shown | split the players into a low and a high half on each axis | A |
| bubble area | 9 points² per helper situation | size only | A |
| colours | blue = home team, orange = away team | the team of the player | A |

**run_regret**
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| `WINDOW_FRAMES` (`possession_setup`) | `shown_window_frames(pick frame, shot frame)`: from the frame after the pick every `SHOWN_STEP_S` (0.3 s), then the shot frame | window from the pick to the shot | C (definition of the possession) |
| `PASS_FRAME`, `SHOT_FRAME` | 2630, 2662 | start frames of the first Campazzo-to-Tavares pass and of Tavares' shot in that chance, read from the events | D |
| SP | 5 ft (game profile: 6 ft) | grid of the path search | P |
| VCAP | `PR50['V']` ≈ 12.85 ft/s | speed cap of the best path | D |
| THR | 0.15 threat-s | pin threshold | A |
| arena | x from the baseline (−HALF_LEN) to the half-court line (0), \|y\| ≤ HALF_WID | search area: the attacking half of the 28 × 15 m FIBA court (`court_data`) | C |
| grid radius | ⌈VCAP × window ÷ SP⌉ | farthest he can run in the window | D |
| move length | any number of earlier steps | moves in the DP | |
| DP rounds | until the route consists only of priced moves | | |
| time bracket, halvings | 8 s, 30 | `physical_model.time_to_reach`: time a helper needs to reach a spot; one solver for responsibility (`run_regret`) and for the GIF's players and shaded cells | P |
| responsibility | Voronoi partition of the court among the helpers, with the time to reach a spot (`time_to_reach`) as distance: each player belongs to the helper who reaches him first | | D |

**check_stability** (`scripts/check_stability.py`: how far the results of the game run can be trusted; it reads the result files only and runs in seconds)
| Parameter | Value | What it does | Origin |
|---|---|---|---|
| MIN_SITUATIONS | 5 | same as `make_player_plot`: a player with fewer helper situations is left out | A |
| BOOTSTRAP_DRAWS | 5000 | resamples of each player's situations (with replacement); the situations are treated as independent of each other, although helpers of the same pick are not | A |
| BOOTSTRAP_SEED | 0 | seed of the resampling, so that the intervals are the same on every run | A |
| INTERVAL | 2.5 and 97.5 percentiles | the 95% interval of excess threat % and of exposure | A |
| PAIR | Abromaitis, Tavares | the two players whose difference in excess threat % is resampled (each player on his own, independently) | A |
| settings comparison | shown possession (`results/regret_<id>.json`) against the same pick in `results/game` | excess threat and its share of the actual cost under the two sets of model settings | C |

**make_gifs**: colours, sizes; the helper is `HELPER_ID` (the first helper of the pick by default); the shaded area is the spots he reaches first on his actual path, with the other helpers as tracked (time to reach from `CM2.profile()`), drawn on a `AREA_COLS` × `AREA_ROWS` = 190 × 100 grid with transparency `AREA_ALPHA` 0.22 | P (display only); the court is drawn by `court_plot.draw_court` from `HALF_LEN`, `HALF_WID`, the three-point line and FIBA markings (lane 5.8 × 4.9 m, free-throw circle 2.0 m radius, rim 0.75 ft, backboard 2.55 ft behind the rim centre and 6 ft wide, 2 ft of floor around the lines) | P; `GIF_STEP` 2 frames between the GIF's pictures, `GIF_DURATION_MS` 250 ms each picture stays on screen, `THREAT_MAX` 1.9 the threat at which a circle's colour and size stop growing and where the colour bar ends (a display scale, not a model value) | P. The GIF's title, subtitle, legend and colour bar are built from the data (teams, players, period, clock, frame, shot frame, threats).

**Epsilon 1e-9**: floating-point guard used throughout (division by a distance of zero, "same spot" tests, the end of a grid, the clip of a probability before a logarithm). Structural: it is not a model parameter and does not change any result.

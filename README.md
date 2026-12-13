# [Title to be decided]
**Measuring help defense on the pick-and-roll**

Defense is notoriously hard to measure in basketball, mainly because it is about things that didn't happen: the pass that was never thrown, the layup that never became available. Most attempts so far have focused on the whole team or on the player defending the ball.

This project is an attempt to shed light on **help defense**. A model was built to measure how effective the help was on pick-and-roll actions, around one question: how much more dangerous was the offense made by where the helper was, compared with the best that could realistically have been done?

## How it works

The provided data (tracking, Dynamic Events and season aggregates) was used to build four sub-models. What could have happened is simulated by them and fed into the main model.

### Physical model: where can a defender get to?

Player movements such as speed, acceleration and braking were measured from the tracking data and fitted by least squares. At typical effort, the curve determines who can be reached, which routes are possible and how far a defender can close out.

### Player tendency model: what would this attacker do?

From each player's season, estimates are made of which options tend to be chosen (three, mid-range, drive, floater, finish at the rim) and how drives tend to end. Those tendencies are blended with the league average through **Bayesian priors**, so that a handful of attempts is not given too much weight.

### Pass model: can the ball get to him?

For every possible pass, the ball's flight is played out in a **Monte Carlo simulation**, with a deflection attempted by each defender. Ball speed and arc come from real passes. A soft-max over several release points and targets gives the chance that the pass completes.

### Shot quality model: what is that shot worth?

A **gradient-boosting re-creation of SkillCorner's shot quality** score. The spot and the defensive pressure are taken into account, so that shots which were never taken can also be priced.

### The main model

A **threat** is assigned to each attacker: the chance that the ball is received, times the value of what would be done with it. Three questions are then answered:

1. **Who can help?** **K-means clustering** separates screens that tie up two defenders from those where the screener hardly takes part; this decides who counts as a helper.
2. **Who is each helper responsible for?** The attackers who can be reached first, drawn as a **time-to-reach Voronoi map**. A helper's cost is the sum of the threats in his area.
3. **What was the best option?** Over 12 steps of about 0.3 s, each reachable spot is priced by moving only the helper there; **dynamic programming** finds the cheapest route.

The gap between real and best routes is the helper's **excess threat**, in threat-seconds.

## Results: the Campazzo possession

Real Madrid against Tenerife: a pick-and-roll is run by Campazzo and Tavares, and a shot at the rim is taken by Tavares.

![Actual and best path of the three helpers](figures/paths.gif)

*Abromaitis, Giedraitis and Mills: each helper's real route (solid line) against his best route (dashed line, same colour), with each attacker's threat.*

Abromaitis starts near Okeke. Ground is given up toward the basket early in the action, and Okeke is left as a live outlet. Had the position been held, the threat in the area would have stayed around 0.2 instead of 0.6 to 0.9. Later, on the better route, the rolling Tavares is met sooner. Once the ball is held by Tavares inside, the two routes cost the same: the chance to help had already passed.

An excess threat of 0.835 threat-seconds was recorded for Abromaitis, 22% of the threat allowed. A smaller correction was needed from Mills (0.494, 14%), while Giedraitis was essentially where he needed to be (0.045, 7%).

## The whole game

The model can be extended to a full game so that we can measure the players' behaviour as help defenders. A coarser search is used for this run as it's computationally heavy.

![Excess threat against threat exposure, one bubble per helper](figures/excess_threat_vs_exposure.png)

*One bubble per player with at least five helper situations: how much threat was in the player's area per second (across) and the share of it that could have been avoided (up). Dashed lines are the medians.*

- **Top left:** poor help on easy situations.
- **Top right:** breaks under pressure.
- **Bottom left:** rarely exposed and manages well.
- **Bottom right:** holds up under pressure.

## Why it matters

**For coaches,** "you were late" is turned into a moment, a spot on the floor and a size of mistake. Film review is narrowed, and across enough games it could be shown who leaves shooters early or arrives late to the roller.

**For SkillCorner,** a candidate help-defense metric is offered, built from its own data. Shot quality is extended from the shot taken to the shots that were available.

This should be read as a first step. Players cannot be rated from one game, no reaction by the offense to the alternative route is modelled, results are not graded against a team's game plan, jump shots are valued by spot and pressure rather than by shooter, and some inputs, such as arm reach, are assumed.

## How to run

```bash
git clone https://github.com/MarlinMyrte/analytics-cup-2-help-defense.git
cd analytics-cup-2-help-defense
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyter
jupyter notebook walkthrough.ipynb
```

Run all cells, with Jupyter started in the repository folder. Step 0 builds the derived data in `cache/` (about 5 minutes, first run only), Part 1 reproduces the possession (about 15 minutes on two cores) and Part 2 draws the scatterplot from `results/game`; set `USE_STORED_RESULTS = False` in step 11 to rerun the full game (about two hours). Results come from Python 3.13, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.1, Matplotlib 3.11.2, Pillow 13.0.0.

See `DECISIONS.md` and `PARAMETERS.md`. MIT license.

## References

- SkillCorner Open Data, Basketball: https://github.com/SkillCorner/opendata-basketball

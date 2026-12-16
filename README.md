## Introduction
Defense is notoriously hard to measure in basketball, mainly because it is about things that didn't happen: the pass that was never thrown, the layup that never became available. Most attempts so far have focused on the whole team or on the player defending the ball.

This project is an attempt to shed light on help defense. A model was built to measure how effective the help was especially on Pick & Roll actions, around one question: how much more dangerous was the offense made by where the helper was, compared with the best that could have been done?

## Methodology

The provided data was used to build four sub-models that try to model Basketball. What could have happened is simulated by them and fed into the main model.

### Physical model: where can a defender get to?

Player movements such as speed, acceleration and braking were measured from the tracking data and fitted by least squares. The curve determines who can be reached, which routes are possible and how far a defender can close out at typical effort. A time-to-reach Voronoi map is created to define the helpers' area of responsibility. 

### Player tendency model: what would this attacker do?

From each player's season, estimates are made of which options tend to be chosen (three, mid-range, drive, floater, rim finish) and how drives tend to end. Those tendencies are blended with the league average through Bayesian priors, so that a handful of attempts is not given too much weight.

### Pass model: can the ball get to him?

For every possible pass, the ball's flight is played out in a Monte Carlo simulation, with a deflection attempted by each defender. Ball speed and arc come from real passes. A soft-max over several release points and targets gives the chance that the pass completes.

### Shot quality model: what is that shot worth?

A gradient-boosting re-creation of SkillCorner's shot quality score is fitted so that shots which were never taken can also be priced. Actual shot locations and the defensive pressure are taken into account.

### The main model

A threat is assigned to each attacker: the chance that the ball is received, times the value of what would be done with it. We then answer the question:

What was the best option? Over 12 steps of about 0.3 s, each reachable spot is priced by moving only the helper there; dynamic programming finds the best route.

The gap between real and best routes is the helper's Excess threat, in threat-seconds.

## Results: the Campazzo possession

We're demonstrating the model using a Pick & Roll run by Campazzo and Tavares in the Real Madrid against Tenerife game.

![Actual and best path of Abromaitis](figures/paths.gif)

*Abromaitis: his real route (solid line) against his best route (dashed line), the area he is responsible for on the real route (shaded), and each attacker's threat.*

Abromaitis starts near Okeke. Ground is given up toward the basket early in the action, and Okeke is left as a live outlet. Had the position been held, the threat in the area would have stayed around 0.2 instead of 0.6 to 0.9. Later, on the better route, the rolling Tavares is met sooner, right before Campazzo's pass. Once Tavares gets the ball, the two routes cost the same: the chance to help had already passed.

An excess threat of 0.835 threat-seconds was recorded for Abromaitis, 22% of the threat allowed and most of it comes from not moving earlier towards Tavares.

## The whole game

The model can be extended to a full game so that we can measure the players' behaviour as help defenders. A coarser search is used for this run as it's computationally heavy.

![Excess threat against threat exposure, one bubble per helper](figures/excess_threat_vs_exposure.png)

*One bubble per player with at least five helper situations: how much threat was in the player's area per second (across) and the share of it that could have been avoided (up). Dashed lines are the medians.*

- Abromaitis: He is exposed to heavy threat more than almost anyone, and he still gives away a lot of it
- Giedraitis & Shermadini: They rarely have much threat to cover, and what they give away is small
- Tavares: He covers as much threat as Abromaitis, yet he leaves very little on the table. His routes stay close to the best ones even in the hardest spots.

**How far to trust it.** A bootstrap over each player's situations shows wide 95% intervals: only Lyles clearly differs from the median, and Abromaitis is likely, not certainly, above Tavares. With the coarser game settings, Abromaitis' excess on the shown possession is 1.221 threat-seconds (28%) instead of 0.835 (22%): the sizes move, the order of the three helpers does not. The best path is judged in hindsight, and the offense does not react to it.

## Why it matters

**For coaches and teams,** "you were late" is turned into a moment, a spot on the floor and a size of mistake. Film review is narrowed, and across enough games it could be shown who leaves shooters early or arrives late to the roller.

**For analysts,** a candidate help-defense metric is offered, built from its own data. Shot quality is extended from the shot taken to the shots that were available.

## Conclusion

We built a model that finds what a help defender could have done better in Pick & Roll scenarios and how much his choices cost him. It adjusts for each player and for many ways a possession could play out. It is a first step towards an objective, explainable number for help defense and it should be read as such as it is limited by choices of a team's game plan and the reactive nature of the game which is not considered in hindsight.

## How to run
Requires Python 3.11 or newer.

```bash
git clone https://github.com/MarlinMyrte/analytics-cup-2-help-defense.git
cd analytics-cup-2-help-defense
pip install -r requirements.txt jupyter
jupyter notebook walkthrough.ipynb
```

Run walkthrough.ipynb with Jupyter started in the repository folder.
Measured computation time:
- Step 0: ~ 5 minutes
- Part 1: ~ 15 minutes (one possession)
- Part 2: ~ 2 hours (full game); set `USE_STORED_RESULTS = True` in step 11 to rerun from already computed data.

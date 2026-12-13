"""The pictures of walkthrough steps 3, 4 and 5: how fast a helper can reach a spot, the threats and passes at one moment, the release and catch spots of a pass with a possible interception, and the areas of responsibility. Every function takes what it draws, creates the figure and returns it; the notebook shows it with plt.show()."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.patches import Circle
from src import pass_model as PM, physical_model as CM2
from src.court_data import HALF_LEN, HALF_WID
from src.court_plot import draw_court

VIEW_RIGHT = -8.0                  # the court is drawn up to this x (ft): the part behind the arc is not needed
GRID_COLS, GRID_ROWS = 190, 100    # resolution of the maps over the attacking half court (display only)
OFFENCE, DEFENCE = '#e67e22', '#6b7a99'              # colours of the offensive and the defensive players
PASS_BLUE, CATCH_GREEN, STOP_RED = '#2a7fba', '#3a9d8f', '#d62728'   # passes and release spots, catch spots, the interception
AREA_COLOURS = ['#2a7fba', '#8e6bbf', '#3a9d8f']     # one colour per helper in the map of areas (at most three helpers)
SPEED_ARROW = .6                   # length of a velocity arrow: feet drawn per ft/s


# The spots of the attacking half court on a regular grid: X and Y as a grid, and the same spots as a list of (x, y). Used for: the time-to-reach map and the areas of responsibility.
def _court_grid():
    X, Y = np.meshgrid(np.linspace(-HALF_LEN, 0, GRID_COLS), np.linspace(-HALF_WID, HALF_WID, GRID_ROWS))
    return X, Y, np.c_[X.ravel(), Y.ravel()]


# Position and velocity of a player of a snapshot as arrays. Used for: every picture of a helper or a defender.
def _position_velocity(player):
    return np.array(player['xy'], float), np.array(player['v'], float)


# Writes a label next to a point, the offset in points. Used for: the names of the players in every picture.
def _label(ax, xy, text, offset, **style):
    ax.annotate(text, xy, xytext=offset, textcoords='offset points', **style)


# Draws the offensive players as circles with their names. Used for: the time-to-reach map.
def _draw_offence(ax, sn, names, fontsize, zorder):
    for pid, o in sn['off'].items():
        ax.plot(*o['xy'], 'o', c=OFFENCE, ms=9, zorder=zorder)
        _label(ax, o['xy'], names[pid], (6, 6), fontsize=fontsize)


# Draws the defenders as squares with their names. Used for: the two pictures of step 4.
def _draw_defence(ax, sn, names, zorder):
    for pid, o in sn['def'].items():
        ax.plot(*o['xy'], 's', c=DEFENCE, ms=9, zorder=zorder)
        _label(ax, o['xy'], names[pid], (6, -13), fontsize=8, color=DEFENCE)


# Step 3. Seconds a helper needs to reach every spot of the half court (contour lines every half second), with his velocity as an arrow. Used for: the picture of the physical model.
def plot_reach_time_map(sn, helper, names, profile):
    pos, vel = _position_velocity(sn['def'][helper])
    X, Y, spots = _court_grid()
    seconds = CM2.time_to_reach(pos, vel, spots, profile).reshape(X.shape)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    draw_court(ax, right=VIEW_RIGHT)
    filled = ax.contourf(X, Y, seconds, levels=np.arange(0, 3.01, .25), cmap='viridis_r', alpha=.75, zorder=1, extend='max')
    ax.contour(X, Y, seconds, levels=[.5, 1, 1.5, 2, 2.5], colors='k', linewidths=.6, zorder=2)
    fig.colorbar(filled, ax=ax, shrink=.7, label='seconds to reach the spot')
    _draw_offence(ax, sn, names, fontsize=8, zorder=4)
    ax.plot(*pos, 's', c='k', ms=10, zorder=5)
    _label(ax, pos, names[helper], (6, -12), fontsize=9, weight='bold')
    ax.arrow(pos[0], pos[1], vel[0] * SPEED_ARROW, vel[1] * SPEED_ARROW, width=.15, color='k', zorder=5)
    ax.set_title('How long %s needs to reach each spot (at the pass)' % names[helper])
    return fig


# Step 4. The threat of every offensive player (circle colour and size) and the chance that the ball handler's pass to each of them completes (arrow width). Used for: the picture of the threat model.
# threat: {name: threat}; passes: {player id: {'catch_xy': (x, y), 'p_complete': chance}} as returned by help_setup.E.evaluate(...)['passes'].
def plot_threat_and_passes(sn, handler, threat, passes, names):
    handler_xy = np.array(sn['off'][handler]['xy'], float)
    norm = plt.Normalize(0, max(threat.values()))
    fig, ax = plt.subplots(figsize=(8, 6.8))
    draw_court(ax, right=VIEW_RIGHT)
    _draw_defence(ax, sn, names, zorder=3)
    for v in passes.values():          # arrows from the ball handler to each catch spot
        catch, p = np.array(v['catch_xy'], float), v['p_complete']
        ax.annotate('', xy=catch, xytext=handler_xy, zorder=2, arrowprops=dict(arrowstyle='-|>', lw=1 + 7 * p, color=PASS_BLUE, alpha=.55, shrinkA=10, shrinkB=2))
        ax.plot(*catch, 'x', c=PASS_BLUE, ms=7, zorder=3)
        ax.annotate('%d%%' % round(100 * p), (handler_xy + catch) / 2, fontsize=8, color='#1b5a86', ha='center', va='bottom', zorder=6, bbox=dict(boxstyle='round,pad=.15', fc='white', ec='none', alpha=.8))
    for pid, o in sn['off'].items():   # circles at the offensive players; the ball handler has the thick outline
        t = threat[names[pid]]
        ax.scatter(*o['xy'], s=120 + 900 * t / norm.vmax, c=[cm.YlOrRd(norm(t))], edgecolors='k', linewidths=1.6 if pid == handler else .8, zorder=5)
        _label(ax, o['xy'], '%s  %.2f' % (names[pid], t), (9, -22) if pid == handler else (9, 9), fontsize=9, weight='bold', zorder=6)
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cm.YlOrRd), ax=ax, shrink=.65, label='threat')
    ax.set_title('Just before the pass: threat of each offensive player (circles)\nand the chance each pass from %s completes (arrows)' % names[handler], fontsize=11)
    return fig


# Points on rings around a centre: the centre itself, then n points on each ring radius. Used for: the candidate release spots and catch spots of a pass.
def _ring_points(centre, radii, n):
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [centre] + [centre + r * np.array([np.cos(a), np.sin(a)]) for r in radii[1:] for a in angles]


# Where on a straight pass each defender first gets a hand on the ball, for one typical throw (median ball speed, median reach, the defenders where the tracking puts them), by the rule of the pass model (pass_model.hand_on_ball). Returns {defender: (spot, seconds the defender has to get there, arm reach there)}. Used for: the interception in the picture of the pass model.
def _first_touches(p0, receiver_xy, catch, defenders):
    length = np.linalg.norm(catch - p0)
    along = PM.U                                                   # fractions of the way from the passer to the catch spot
    lane = p0 + (catch - p0) * along[:, None]
    t_ball = along * length / PM.PARAMS['vb_med']
    height = PM.ball_height(length, along)[0]
    wind_up = PM.wu(float(np.linalg.norm(receiver_xy - p0)))        # seconds the passer needs to release, from the distance to the receiver
    touches = {}
    for pid, (pos, vel) in defenders.items():
        to_lane = lane - pos
        dist = np.linalg.norm(to_lane, axis=1)
        toward = (to_lane / np.maximum(dist[:, None], 1e-9)) @ vel         # his speed toward each spot of the lane
        d_passer = np.linalg.norm(pos - p0)
        side = np.clip((pos - p0) @ ((catch - p0) / length) / max(d_passer, 1e-9), 0, 1)
        arm = PM.arm_reach(PM.PARAMS['arm_mu'], side, d_passer, along * length)
        hit = np.where(PM.hand_on_ball(dist, toward, arm, t_ball, wind_up, height, PM.PARAMS['hand_mu']))[0]
        if len(hit):
            touches[pid] = (lane[hit[0]], max(t_ball[hit[0]] + wind_up, 0), arm[hit[0]])
    return touches


# The outline of everywhere a defender can get a hand to within t seconds: how far he runs in each direction (his velocity makes it reach further ahead) plus his arm. Used for: the red area of the interception.
def _reach_outline(pos, vel, t, arm):
    angles = np.linspace(0, 2 * np.pi, 120)
    directions = np.c_[np.cos(angles), np.sin(angles)]
    reach = CM2.dist_covered(np.full(len(angles), t), directions @ vel, PM.PROFILE) + arm
    return pos + reach[:, None] * directions


# Step 4. A pass from one offensive player to another: the candidate release spots on rings around the passer (blue) and the candidate catch spots on rings around the receiver (green), the lanes between them, where the straight pass would be touched (red area: what the defender reaches by then), and on the right the chance that each release ring and catch ring combination completes. Used for: the picture of the pass model.
# fr: the tracking frames of the possession; frame: the moment of the pass; sn: its snapshot (court_data.snapshot_n); names: {player id: name}.
def plot_pass_rings(fr, frame, sn, passer, receiver, names):
    p0, _ = _position_velocity(sn['off'][passer])
    r0, rv = _position_velocity(sn['off'][receiver])
    defenders = {pid: _position_velocity(o) for pid, o in sn['def'].items()}
    detected = dict(zip(fr[frame]['pid'], fr[frame]['det']))
    errors = [PM.ERR_DET if detected.get(pid, 1) else PM.ERR_EXT for pid in defenders]   # tracking error of each defender (detected or extrapolated)
    catch, _ = PM.flight(p0, r0, rv)
    cells = PM.mc4(p0, r0, rv, list(defenders.values()), errors)['cells']   # chance that the pass completes, per release ring and catch ring
    touches = _first_touches(p0, r0, catch, defenders)
    releases = _ring_points(p0, PM.RADII, PM.NRING)
    catches = _ring_points(catch, PM.RADII, PM.NRING_C)

    fig, (ax, matrix_ax) = plt.subplots(1, 2, figsize=(14, 6.4), gridspec_kw=dict(width_ratios=[1.5, 1]))
    draw_court(ax, right=VIEW_RIGHT)
    for r in PM.RADII[1:]:
        ax.add_patch(Circle(p0, r, fill=False, ls='--', lw=.7, ec=PASS_BLUE, zorder=2))
        ax.add_patch(Circle(catch, r, fill=False, ls='--', lw=.7, ec=CATCH_GREEN, zorder=2))
    for start in releases:
        for end in catches:
            ax.plot(*zip(start, end), c=PASS_BLUE, lw=.4, alpha=.12, zorder=1)
    ax.plot(*zip(*releases), '.', c=PASS_BLUE, ms=4, zorder=3)
    ax.plot(*zip(*catches), '.', c=CATCH_GREEN, ms=4, zorder=3)
    ax.plot(*zip(p0, catch), c='#1b5a86', lw=2, zorder=4)
    for pid, (pos, vel) in defenders.items():
        ax.plot(*pos, 's', c=DEFENCE, ms=9, zorder=5)
        _label(ax, pos, names[pid], (6, -13), fontsize=8, color=DEFENCE)
        if pid in touches:
            spot, seconds, arm = touches[pid]
            outline = _reach_outline(pos, vel, seconds, arm)
            ax.fill(outline[:, 0], outline[:, 1], color=STOP_RED, alpha=.15, ec=STOP_RED, lw=1.2, zorder=4)
            ax.plot(*spot, 'o', c=STOP_RED, ms=6, zorder=6)
            _label(ax, spot, 'straight pass: %s gets a hand on it' % names[pid], (8, 8), fontsize=9, color=STOP_RED)
    for pid, o in sn['off'].items():
        ax.plot(*o['xy'], 'o', c=OFFENCE, ms=9, zorder=5)
        _label(ax, o['xy'], names[pid], (-48, -14) if pid == passer else (7, 7), fontsize=8)
    ax.plot(*catch, 'x', c='k', ms=8, zorder=6)
    xs = [p0[0], catch[0]] + [pos[0] for pos, _ in defenders.values()]
    ys = [p0[1], catch[1]] + [pos[1] for pos, _ in defenders.values()]
    ax.set_xlim(min(xs) - 7, max(xs) + 7)
    ax.set_ylim(max(ys) + 7, min(ys) - 7)
    ax.set_title('A pass from %s to %s: candidate release spots (blue) and catch spots (green)' % (names[passer], names[receiver]), fontsize=10)

    matrix = np.array([[cells[(release, catch_ring)] for catch_ring in PM.RADII] for release in PM.RADII])
    matrix_ax.imshow(matrix, vmin=0, vmax=1, cmap='RdYlGn')
    for i in range(len(PM.RADII)):
        for j in range(len(PM.RADII)):
            matrix_ax.text(j, i, '%.2f' % matrix[i, j], ha='center', va='center', fontsize=10)
    matrix_ax.set_xticks(range(len(PM.RADII)), PM.RADII)
    matrix_ax.set_yticks(range(len(PM.RADII)), PM.RADII)
    matrix_ax.set_xlabel('catch ring (ft)')
    matrix_ax.set_ylabel('release ring (ft)')
    matrix_ax.set_title('P(pass completed) per cell; soft-max: %.2f' % PM.wp(cells), fontsize=10)
    fig.tight_layout()
    return fig


# Step 5. The half court split into the areas of the helpers: every spot belongs to the helper who reaches it first. Offensive players take the colour of the helper who reaches them first (players in not_in_cells belong to nobody), the defenders tied up in the pick are grey. Used for: the picture of the responsibility.
def plot_responsibility_areas(sn, helpers, names, not_in_cells, profile):
    colour = dict(zip(helpers, AREA_COLOURS))
    state = {h: _position_velocity(sn['def'][h]) for h in helpers}     # position and velocity of each helper
    X, Y, spots = _court_grid()
    seconds = np.array([CM2.time_to_reach(*state[h], spots, profile) for h in helpers])   # seconds each helper needs to reach each spot
    owner = seconds.argmin(0).reshape(X.shape)
    fig, ax = plt.subplots(figsize=(8, 6.8))
    draw_court(ax, right=VIEW_RIGHT)
    ax.contourf(X, Y, owner, levels=np.arange(-.5, len(helpers), 1), colors=[colour[h] for h in helpers], alpha=.28, zorder=1)
    ax.contour(X, Y, owner, levels=np.arange(.5, len(helpers) - 1, 1), colors='k', linewidths=.8, zorder=2)
    for h, (pos, vel) in state.items():     # the helpers: a square in the colour of the area, with an arrow for the velocity
        ax.plot(*pos, 's', c=colour[h], ms=11, mec='k', zorder=5)
        ax.arrow(pos[0], pos[1], vel[0] * SPEED_ARROW, vel[1] * SPEED_ARROW, width=.15, color=colour[h], zorder=5)
        _label(ax, pos, names[h], (7, -14), fontsize=9, weight='bold', color=colour[h], zorder=6)
    for pid, o in sn['off'].items():
        xy = np.array(o['xy'], float)
        if pid in not_in_cells:
            ax.plot(*xy, 'o', mfc='none', mec='k', ms=10, zorder=5)
            label = '%s (not included)' % names[pid]
        else:
            time_to = {h: float(CM2.time_to_reach(*state[h], xy, profile)) for h in helpers}
            ax.plot(*xy, 'o', c=colour[min(time_to, key=time_to.get)], ms=10, mec='k', zorder=5)
            label = names[pid]
        _label(ax, xy, label, (7, 7), fontsize=8, zorder=6)
    for pid, o in sn['def'].items():        # the two defenders tied up in the pick are not helpers
        if pid not in helpers:
            ax.plot(*o['xy'], 's', c='#b9b6aa', ms=8, mec='k', zorder=4)
            _label(ax, o['xy'], names[pid], (6, -13), fontsize=7, color='#777')
    ax.set_title('Areas of responsibility: each spot belongs to the helper who reaches it first')
    return fig

"""Half-court drawing of the figures and GIFs (feet, the basket at HOOP, attacking toward -x), from the court geometry in court_data and FIBA court markings (m)."""

import numpy as np, matplotlib.patches as mp
from src.court_data import HOOP, HALF_LEN, HALF_WID, ARC_R, CORNER_Y, ARC_DX, FT_PER_M

LANE_LEN, LANE_WID, FT_CIRCLE_R = 5.8 * FT_PER_M, 4.9 * FT_PER_M, 2.0 * FT_PER_M   # lane (free-throw line to baseline, width) and free-throw circle radius, as drawn
RIM_R, BOARD_DX, BOARD_HALF = 0.75, 2.55, 3.0     # rim radius, distance of the backboard behind the rim centre, half width of the backboard (ft, as drawn)
PAD = 2.0                                         # ft of floor drawn around the lines

# Draws the attacking half court (lines, lane, circle, arc, hoop). Used for: every figure, GIF and notebook plot.
def draw_court(ax, line='#8d8b84', right=-4.0, z=2):
    """the attacking half court; right = right edge of the view (ft)"""
    ax.add_patch(mp.Rectangle((-HALF_LEN - PAD, -HALF_WID - PAD), HALF_LEN + 2 * PAD, 2 * (HALF_WID + PAD), fc='#f4f2ec', ec='none', zorder=0)); kw = dict(ec=line, fc='none', lw=.8, zorder=z)
    ax.add_patch(mp.Rectangle((-HALF_LEN, -HALF_WID), HALF_LEN, 2 * HALF_WID, **kw)); ax.add_patch(mp.Rectangle((-HALF_LEN, -LANE_WID / 2), LANE_LEN, LANE_WID, **kw)); ax.add_patch(mp.Circle((-HALF_LEN + LANE_LEN, 0), FT_CIRCLE_R, **kw))
    th = np.linspace(-np.arcsin(CORNER_Y / ARC_R), np.arcsin(CORNER_Y / ARC_R), 60); ax.plot(HOOP[0] + ARC_R * np.cos(th), ARC_R * np.sin(th), c=line, lw=.8, zorder=z)
    for y in (-CORNER_Y, CORNER_Y): ax.plot([-HALF_LEN, HOOP[0] + ARC_DX], [y, y], c=line, lw=.8, zorder=z)
    ax.plot([HOOP[0] - BOARD_DX] * 2, [-BOARD_HALF, BOARD_HALF], c='#52514e', lw=1.2, zorder=z); ax.add_patch(mp.Circle((HOOP[0], 0), RIM_R, ec='#eb6834', fc='none', lw=1.2, zorder=z))
    ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-HALF_LEN - PAD, right); ax.set_ylim(HALF_WID + PAD, -HALF_WID - PAD)

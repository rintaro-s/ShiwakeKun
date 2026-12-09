"""Shared line-shaft timing for every stage simulation and the browser player.

One motor turns the line shaft; every moving part follows the shaft angle.
All stage simulations use the SAME global time t (seconds, t = 0 at start) and
these functions, so the recordings can be played back together in sync.

Conventions match the CAD (fusion/layout.py) and viewer/index.html:
  phi = 0      : lane eccentrics up, lifter eccentric down (moving comb at the bottom)
  lifter_dz    : moving comb height above its bottom position (0 .. STEP_H = 21 mm)
  rod_dy       : lane push-rod Y displacement (mm)
  lever_deg    : lane lever angle (deg, CCW +)
  disc_deg     : lane disc angle (deg, CCW +), advances 15 deg (one slot) per turn,
                 at rest while lever_deg falls (second half of the turn)
viewer/full.html mirrors these formulas in JavaScript.
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'fusion'))
import layout as LY  # noqa: E402

RPM = 30.0          # line shaft speed used by all stages
D2R = math.pi / 180.0


def phi(t, rpm=RPM):
    """shaft angle (deg, unbounded) at global time t"""
    return 180.0 + t * rpm * 6.0


def lifter_dz(t, rpm=RPM):
    a = phi(t, rpm) * D2R
    ey, ez = LY.CRANK_R * math.sin(a), -LY.CRANK_R * math.cos(a)
    pin = ez + math.sqrt(LY.ROD_L ** 2 - ey ** 2)
    return pin - (-LY.CRANK_R + LY.ROD_L)


def rod_dy(t, rpm=RPM):
    return -LY.ECC * math.sin(phi(t, rpm) * D2R)


def lever_deg(t, rpm=RPM):
    return math.asin(rod_dy(t, rpm) / LY.LEVER_R) / D2R


def disc_deg(t, rpm=RPM):
    """commanded disc angle (rigid ratchet; 5 deg lost motion then 15 deg feed)"""
    p = phi(t, rpm) - 180.0
    c = (p + 90.0) / 360.0
    n = math.floor(c)
    f = (c - n) * 360.0 - 90.0
    prog = 1.0
    if f < 90.0:
        lev = math.asin(LY.ECC * math.sin(f * D2R) / LY.LEVER_R) / D2R
        prog = min(1.0, max(0.0, (lev + 5.0) / 15.0))
    return 15.0 * (n + prog)


def disc_at_rest(t, rpm=RPM):
    p = phi(t, rpm) - 180.0
    c = (p + 90.0) / 360.0
    return (c - math.floor(c)) * 360.0 - 90.0 >= 90.0


if __name__ == '__main__':
    for t in [0, 0.5, 1.0, 1.5, 2.0]:
        print(f't={t:4.1f} phi={phi(t):6.1f} comb+{lifter_dz(t):5.2f} lever={lever_deg(t):6.2f} disc={disc_deg(t):6.2f} rest={disc_at_rest(t)}')

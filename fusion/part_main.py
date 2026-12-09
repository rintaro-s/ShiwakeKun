# Main unit: hopper (+ stand), stair lifter (legs, fixed comb, moving comb),
# lifter eccentric + strap on the line shaft.  Everything derives from layout.py.
import sorter_lib as L
from layout import *

T = 3.0
HX0, HX1 = LIFT_X0 - 10.0, LIFT_X1 + 30.0      # hopper outer X
HY0, HY1 = LIFT_Y0 - HOPPER_D, LIFT_Y0 - 1.0     # hopper outer Y
H_BOT = ZB - 10.0                                # hopper bin bottom
H_TOP = RAIL_Z0 + 10.0


def set_screw(body, x0, x1, ys, zs, r_out):
    """Radial M3 set screw (from the top) + nut slot into an 8 mm bore along X."""
    xm = (x0 + x1) / 2.0
    body = L.D(body, L.cyl((xm, ys, zs), (xm, ys, zs + r_out + 1), 1.6))
    zn = zs + 4.0 + (r_out - 4.0) / 2.0
    return L.D(body, L.box(xm - 1.4, ys - 3.0, zn - 1.5, xm + 1.4, ys + 3.0, zn + 1.5))


def hopper():
    outer = L.box(HX0, HY0, H_BOT, HX1, HY1, H_TOP)
    z_back = ZB + 80.0
    top_cav = L.prism([(HY0 + T, z_back), (HY1 + 1, ZB + 1), (HY1 + 1, H_TOP + 1), (HY0 + T, H_TOP + 1)],
                      'x', HX0 + T, HX1 - T)
    under = L.prism([(HY0 + T, H_BOT - 1), (HY1 - T, H_BOT - 1), (HY1 - T, ZB + 1 - 1.2 * T),
                     (HY0 + T, z_back - 1.2 * T)], 'x', HX0 + T, HX1 - T)
    body = L.D(outer, top_cav, under)
    wl = L.prism([(HX0 + T, HY1 - 40), (LIFT_X0 + CLEAR, HY1), (HX0 + T, HY1)], 'z', H_BOT, H_TOP)
    wr = L.prism([(HX1 - T, HY1 - 90), (HX1 - T, HY1), (LIFT_X1 - CLEAR, HY1)], 'z', H_BOT, H_TOP)
    body = L.D(L.U(body, wl, wr), under)
    for x in (LIFT_X0 - 3, LIFT_X1 + 3):
        for z in (ZB + 20, H_TOP - 15):
            body = L.D(body, L.cyl((x, HY1 - 15, z), (x, HY1 + 1, z), 1.7))
    for x in (HX0 + 8, HX1 - 8):
        for y in (HY0 + 8, HY1 - 8):
            body = L.D(body, L.cyl((x, y, H_BOT - 1), (x, y, H_BOT + 12), 1.4))
    return body


def hopper_stand():
    body = None
    for x in (HX0 + 8, HX1 - 8):
        for y in (HY0 + 8, HY1 - 8):
            post = L.box(x - 8, y - 8, 0, x + 8, y + 8, H_BOT)
            body = post if body is None else L.U(body, post)
    body = L.U(body, L.box(HX0, HY0, 0, HX1, HY1, 4),
               L.box(HX0, HY0, H_BOT - 4, HX1, HY0 + 16, H_BOT),
               L.box(HX0, HY1 - 16, H_BOT - 4, HX1, HY1, H_BOT),
               L.box(HX0, HY0, H_BOT * 0.5 - 3, HX0 + 16, HY1, H_BOT * 0.5 + 3),
               L.box(HX1 - 16, HY0, H_BOT * 0.5 - 3, HX1, HY1, H_BOT * 0.5 + 3))
    body = L.D(body, L.box(HX0 + 18, HY0 + 18, -1, HX1 - 18, HY1 - 18, 5))
    for x in (HX0 + 8, HX1 - 8):
        for y in (HY0 + 8, HY1 - 8):
            body = L.D(body, L.cyl((x, y, H_BOT - 12), (x, y, H_BOT + 1), 1.7))
    return body


def _fixed_full():
    y0, y1 = LIFT_Y0 - 1.0, LIFT_Y1
    top = RAIL_Z0 + 10.0
    body = L.U(L.box(LIFT_X0 - 6, y0, 0, LIFT_X0, y1, top),
               L.box(LIFT_X1, y0, 0, LIFT_X1 + 6, y1, top))
    for i in range(N_PAIRS):
        fy0 = LIFT_Y0 + (2 * i + 1) * PLATE_T + CLEAR
        fy1 = fy0 + PLATE_T - 2 * CLEAR
        ztop = ZB + (i + 1) * STEP_H
        if i < N_PAIRS - 1:
            pts = [(fy0, ZB - 8), (fy1, ZB - 8), (fy1, ztop), (fy0, ztop - LIP_TILT)]
        else:      # last plate tips screws forward onto the separator rail
            pts = [(fy0, ZB - 8), (fy1, ZB - 8), (fy1, ztop - 4.0), (fy0, ztop)]
        body = L.U(body, L.prism(pts, 'x', LIFT_X0 - 0.5, LIFT_X1 + 0.5))
    for xa, xb, y, z in hanger_holes():
        body = L.D(body, L.cyl((xa - 8, y, z), (xb + 8, y, z), 1.25))
    for x in (LIFT_X0 - 3, LIFT_X1 + 3):
        for z in (ZB + 20, H_TOP - 15):
            body = L.D(body, L.cyl((x, y0 - 1, z), (x, y0 + 14, z), 1.25))
    return body


def lifter_legs():
    y0, y1 = LIFT_Y0 - 1.0, LIFT_Y1
    body = L.D(_fixed_full(), L.box(-50, -400, LEG_SPLIT, 200, 100, 999))
    for x in (LIFT_X0 - 3, LIFT_X1 + 3):
        body = L.U(body, L.box(x - 12, y0, 0, x + 12, y0 + 14, 4), L.box(x - 12, y1 - 14, 0, x + 12, y1, 4))
    body = L.U(body, L.box(LIFT_X0 - 6, y0, 0, LIFT_X1 + 6, y0 + 6, 20),
               L.box(LIFT_X0 - 6, y1 - 6, 0, LIFT_X1 + 6, y1, 6))
    # line shaft: 608 bearing seated in a boss on the outside of each wall
    for xw, xo in ((LIFT_X0 - 6, -4.0), (LIFT_X1 + 6, 4.0)):
        xb = xw + xo
        body = L.U(body, L.cyl((xw - xo, YS, ZS), (xb, YS, ZS), 15))
        seat = xb - 7.2 if xo > 0 else xb + 7.2
        body = L.D(body, L.cyl((xb + xo, YS, ZS), (seat, YS, ZS), 11.05),
                   L.cyl((xw - 12, YS, ZS), (xw + 12, YS, ZS), 6.0))
    for x in (LIFT_X0 - 3, LIFT_X1 + 3):
        for y in (y0 + 7, y1 - 7):
            for dx in (-8, 8):
                body = L.D(body, L.cyl((x + dx, y, -1), (x + dx, y, 6), 2.2))
    return _split_joint(body, True)


def lifter_comb():
    body = L.D(_fixed_full(), L.box(-50, -400, -1, 200, 100, LEG_SPLIT))
    return _split_joint(body, False)


def _split_joint(body, is_leg):
    """Overlapping tongue on each wall + 2x M3 bolts across the split."""
    y0, y1 = LIFT_Y0 - 1.0, LIFT_Y1
    for xw0, xw1 in ((LIFT_X0 - 6, LIFT_X0), (LIFT_X1, LIFT_X1 + 6)):
        tongue = L.box(xw0 + 1.5, y0 + 10, LEG_SPLIT - 15, xw1 - 1.5, y1 - 10, LEG_SPLIT + 15)
        if is_leg:
            body = L.D(body, L.box(xw0 + 1.3, y0 + 9.8, LEG_SPLIT - 15.2, xw1 - 1.3, y1 - 9.8, LEG_SPLIT))
        else:
            body = L.U(body, L.D(tongue, L.box(-50, -400, LEG_SPLIT, 200, 100, 999)))
        outer = xw0 if xw0 < CRANK_X else xw1
        mid = (xw0 + xw1) / 2
        for y in (y0 + 25, y1 - 25):
            if is_leg:
                body = L.D(body, L.cyl((outer - (1 if outer == xw0 else -1), y, LEG_SPLIT - 7), (mid, y, LEG_SPLIT - 7), 1.7))
            else:
                body = L.D(body, L.cyl((xw0 + 1.4, y, LEG_SPLIT - 7), (xw1 - 1.4, y, LEG_SPLIT - 7), 1.25))
    return body


def lifter_moving():
    """Moving comb, drawn in the DOWN position."""
    body = None
    for i in range(N_PAIRS):
        my0 = LIFT_Y0 + 2 * i * PLATE_T + CLEAR
        my1 = my0 + PLATE_T - 2 * CLEAR
        ztop = ZB + i * STEP_H
        p = L.prism([(my0, BAR_Z), (my1, BAR_Z), (my1, ztop), (my0, ztop - LIP_TILT)],
                    'x', LIFT_X0 + CLEAR, LIFT_X1 - CLEAR)
        body = p if body is None else L.U(body, p)
    bar = L.box(LIFT_X0 + 8, LIFT_Y0 + CLEAR, BAR_Z, LIFT_X1 - 8, LIFT_Y1 - PLATE_T - CLEAR, BAR_Z + 12)
    tab = L.box(CRANK_X - 14, YS - 6, PIN_Z - 8, CRANK_X - 7, YS + 6, BAR_Z + 2)
    body = L.U(body, bar, tab)
    return L.D(body, L.cyl((CRANK_X - 15, YS, PIN_Z), (CRANK_X - 6, YS, PIN_Z), 1.7))


STRAP_R0, STRAP_R1 = 17.25, 21.0


def crank_and_rod():
    """Lifter eccentric (throw CRANK_R) on the line shaft + strap / con-rod up to
    the comb pin.  The shaft runs through the eccentric, so nothing crosses it.
    Drawn with the comb DOWN (eccentric centre straight below the shaft)."""
    xa, xb = CRANK_X - 6.5, CRANK_X + 0.5
    ez = ZS - CRANK_R
    ecc = L.U(L.cyl((xa, YS, ez), (xb, YS, ez), STRAP_R0 - 0.25),
              L.cyl((xb, YS, ZS), (xb + 6, YS, ZS), 8))
    ecc = L.D(ecc, L.cyl((xa - 1, YS, ZS), (xb + 7, YS, ZS), 4.1))
    ecc = set_screw(ecc, xb, xb + 6, YS, ZS, 8)
    s0, s1 = xa + 0.4, xb - 0.4
    rod = L.U(L.cyl((s0, YS, ez), (s1, YS, ez), STRAP_R1),
              L.box(s0, YS - 4, ez + STRAP_R0, s1, YS + 4, PIN_Z),
              L.cyl((s0, YS, PIN_Z), (s1, YS, PIN_Z), 5.5))
    rod = L.D(rod, L.cyl((s0 - 1, YS, ez), (s1 + 1, YS, ez), STRAP_R0),
              L.cyl((s0 - 1, YS, PIN_Z), (s1 + 1, YS, PIN_Z), 1.7))
    return ecc, rod


def build():
    c = L.component('01_MainUnit')
    L.add(c, hopper(), 'Hopper', L.GREY)
    L.add(c, hopper_stand(), 'HopperStand', L.DARK)
    L.add(c, lifter_legs(), 'LifterLegs', L.DARK)
    L.add(c, lifter_comb(), 'LifterFixedComb', L.DARK)
    L.add(c, lifter_moving(), 'LifterMovingComb', L.GREEN)
    crank, rod = crank_and_rod()
    L.add(c, crank, 'LifterEccentric', L.RED)
    L.add(c, rod, 'LifterStrap', L.RED)
    return c

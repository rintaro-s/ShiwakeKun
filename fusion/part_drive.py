# One-motor drive: gearmotor -> 30T/12T spur stage -> 8 mm line shaft along X.
# The shaft carries the lifter crank (part_main) and one eccentric per lane.
# Each eccentric runs in a scotch-yoke frame; the frame and its push rod slide
# along Y and swing the lane's ratchet lever (one disc slot per shaft turn).
import math
import sorter_lib as L
from layout import *
from part_main import set_screw

YOKE_IN_Y = ECC_R + 0.2
YOKE_IN_Z0 = ZS - ECC - ECC_R - 0.6
YOKE_IN_Z1 = ZS + ECC + ECC_R + 0.6
YOKE_W = 4.0
ROD_HW = 4.0
ROD_HOOK = 40.0            # band hook on the rod, +Y of the lever pin
ECC_X = 3.8                # eccentric half thickness


def xcyl(x0, x1, y, z, r, r1=None):
    return L.cyl((x0, y, z), (x1, y, z), r, r1)


def zcyl(x, y, z0, z1, r):
    return L.cyl((x, y, z0), (x, y, z1), r)


def gear_profile(n, m, pa=20.0, steps=6, backlash=0.15, phase=0.0):
    rp = m * n / 2.0
    rb = rp * math.cos(math.radians(pa))
    ra = rp + m
    rf = rp - 1.25 * m
    inv = math.tan(math.radians(pa)) - math.radians(pa)
    half = math.pi / (2 * n) + inv - backlash / (2 * rp)    # half tooth angle at the base circle

    def inv_pt(r):
        r = max(r, rb)
        t = math.sqrt((r / rb) ** 2 - 1.0)
        a = t - math.atan(t)                 # involute polar angle
        return r, a

    pts = []
    for i in range(n):
        c = 2 * math.pi * i / n + math.radians(phase)
        r0 = max(rf, rb)
        flank = [inv_pt(r0 + (ra - r0) * k / steps) for k in range(steps + 1)]
        right = [(r, c - half + a) for r, a in flank]
        left = [(r, c + half - a) for r, a in reversed(flank)]
        seq = []
        if rf < rb:
            seq.append((rf, c - half))
        seq += right + left
        if rf < rb:
            seq.append((rf, c + half))
        pts += [(r * math.cos(a), r * math.sin(a)) for r, a in seq]
    return pts


def gear_x(n, x0, x1, y, z, phase=0.0):
    """Spur gear with axis along X at (y, z), faces at x0, x1."""
    prof = gear_profile(n, GEAR_M, phase=phase)
    g = L.prism([(py + y, pz + z) for py, pz in prof], 'x', x0, x1)
    return g


# ------------------------------------------------------------- shaft parts --
def line_shaft():
    return xcyl(SHAFT_X0, SHAFT_X1, YS, ZS, 4.0)


def pillow_block(x):
    body = L.U(L.box(x - 8, YS - 18, 0, x + 8, YS + 18, 5),
               L.box(x - 8, YS - 15, 0, x + 8, YS + 15, ZS),
               xcyl(x - 8, x + 8, YS, ZS, 15.0))
    body = L.D(body, xcyl(x - 9, x + 3.5, YS, ZS, 11.05), xcyl(x - 9, x + 9, YS, ZS, 6.0))
    for y in (YS - 13, YS + 13):
        body = L.D(body, zcyl(x, y, -1, 6, 2.25))
    return body


def eccentric(x, phase_deg=90.0):
    """Eccentric disc (centre ECC off the shaft) + set-screw hub on the +X side."""
    a = math.radians(phase_deg)
    ey, ez = YS + ECC * math.cos(a), ZS + ECC * math.sin(a)
    h0 = x + ROD_HW + 0.6                    # hub clears the yoke frame
    body = L.U(xcyl(x - ECC_X, x + ECC_X, ey, ez, ECC_R),
               xcyl(x + ECC_X - 0.1, h0, YS, ZS, 5.5),
               xcyl(h0, h0 + 6.5, YS, ZS, 8.0))
    body = L.D(body, xcyl(x - ECC_X - 1, h0 + 8, YS, ZS, 4.1))
    return set_screw(body, h0, h0 + 6.5, YS, ZS, 8.0)


def yoke_rod(m):
    """Scotch-yoke frame around the eccentric + push rod to the lane lever
    (drawn at mid stroke).  Same part for M3/M5 (front) and M4/M6 (back)."""
    px = lane_pin_x(m)
    cy = LANE_POS[m][1]
    oy = YOKE_IN_Y + YOKE_W
    frame = L.D(L.box(px - ROD_HW, YS - oy, PUSH_Z0, px + ROD_HW, YS + oy, YOKE_IN_Z1 + YOKE_W),
                L.box(px - ROD_HW - 1, YS - YOKE_IN_Y, YOKE_IN_Z0, px + ROD_HW + 1, YS + YOKE_IN_Y, YOKE_IN_Z1))
    if cy > YS:
        y0, y1 = YS, cy + ROD_HOOK + 4
    else:
        y0, y1 = cy - 6, YS
    rod = L.box(px - ROD_HW, y0, PUSH_Z0, px + ROD_HW, y1, PUSH_Z1)
    pin = zcyl(px, cy, PUSH_Z1 - 0.5, LEVER_Z1 - 0.2, 2.5)
    hy = cy + ROD_HOOK
    hook = L.U(zcyl(px, hy, PUSH_Z1 - 0.5, LEVER_Z1 + 2.5, 2.0), zcyl(px, hy, LEVER_Z1 + 1.0, LEVER_Z1 + 2.5, 3.0))
    return L.U(frame, rod, pin, hook)


def yoke_guide(m):
    """Floor + side rails carrying the yoke frame / rod between shaft and lane."""
    px = lane_pin_x(m)
    cy = LANE_POS[m][1]
    if cy > YS:
        y0, y1 = YS - 24, cy - 85.0
    else:
        y0, y1 = cy + 85.0, YS + 24
    body = L.box(px - 13, y0, 0, px + 13, y1, PUSH_Z0 - 0.2)
    for x0 in (px - ROD_HW - 0.3 - 3.0, px + ROD_HW + 0.3):
        body = L.U(body, L.box(x0, y0, 0, x0 + 3.0, y1, PUSH_Z1 - 0.3))
    for x in (px - 10.0, px + 10.0):
        for y in (y0 + 6, y1 - 6):
            body = L.D(body, zcyl(x, y, -1, 6, 2.25))
    return body


# ------------------------------------------------------------- motor end ----
GB_Y, GB_Z = MOTOR_Y, MOTOR_Z + MOTOR_SHAFT_OFFSET      # gearbox axis (above the shaft)


def motor_mount():
    xp0, xp1 = MOTOR_PLATE_X
    y0, y1 = YS - 30, GB_Y + 24
    ztop = GB_Z + 23
    body = L.U(L.box(xp0, y0, 0, xp1, y1, ztop),
               L.box(xp0 - 22, y0, 0, xp1 + 20, y1, 5),
               L.prism([(xp0 - 18, 5), (xp0, 5), (xp0, 40)], 'y', y0, y0 + 5),
               L.prism([(xp0 - 18, 5), (xp0, 5), (xp0, 40)], 'y', y1 - 5, y1))
    body = L.D(body, xcyl(xp0 - 1, xp1 + 1, MOTOR_Y, MOTOR_Z, 6.5))
    for i in range(6):
        a = math.radians(30 + 60 * i)
        y, z = GB_Y + MOTOR_PCD / 2 * math.cos(a), GB_Z + MOTOR_PCD / 2 * math.sin(a)
        body = L.D(body, xcyl(xp0 - 1, xp1 + 1, y, z, 1.7))
    for x in (xp0 - 12, xp1 + 12):
        for y in (y0 + 8, y1 - 8):
            body = L.D(body, zcyl(x, y, -1, 6, 2.25))
    return body


def motor_dummy():
    xp0 = MOTOR_PLATE_X[0]
    body = L.U(xcyl(xp0 - 26, xp0, GB_Y, GB_Z, MOTOR_D / 2),
               xcyl(xp0 - 60, xp0 - 26, GB_Y, GB_Z, 17.5),
               xcyl(xp0, xp0 + 5, MOTOR_Y, MOTOR_Z, 6.0),
               xcyl(xp0 + 5, GEAR_X0 + 8.5, MOTOR_Y, MOTOR_Z, 3.0))
    return body


def shaft_gear():
    x0 = GEAR_X0
    body = L.U(gear_x(GEAR_Z_SHAFT, x0, x0 + 8, YS, ZS), xcyl(x0 + 8, x0 + 14, YS, ZS, 8.0))
    body = L.D(body, xcyl(x0 - 1, x0 + 15, YS, ZS, 4.1))
    return set_screw(body, x0 + 8, x0 + 14, YS, ZS, 8.0)


def motor_gear():
    x0 = GEAR_X0
    body = L.U(gear_x(GEAR_Z_MOTOR, x0, x0 + 8, MOTOR_Y, MOTOR_Z, 180.0 / GEAR_Z_MOTOR),
               xcyl(x0 + 8, x0 + 13, MOTOR_Y, MOTOR_Z, 7.0))
    hole = L.D(xcyl(x0 - 1, x0 + 14, MOTOR_Y, MOTOR_Z, 3.1),
               L.box(x0 - 2, MOTOR_Y - 4, MOTOR_Z + 2.5 - 0.1, x0 + 15, MOTOR_Y + 4, MOTOR_Z + 4))
    body = L.D(body, hole)
    xm = x0 + 10.5
    return L.D(body, L.cyl((xm, MOTOR_Y, MOTOR_Z), (xm, MOTOR_Y, MOTOR_Z + 8), 1.6))


def drive_parts():
    out = {
        'LineShaft_8mm (buy)': (line_shaft(), L.GREY),
        'ShaftGear30T': (shaft_gear(), L.ORANGE),
        'MotorGear12T': (motor_gear(), L.ORANGE),
        'MotorMount': (motor_mount(), L.DARK),
        'GearMotor37 (buy)': (motor_dummy(), L.GREY),
    }
    for i, x in enumerate(PILLOW_X):
        out['PillowBlock_%d' % (i + 1)] = (pillow_block(x), L.DARK)
    for m in LANE_ORDER:
        out['Eccentric_' + m] = (eccentric(lane_pin_x(m), 90.0), L.ORANGE)
        out['YokeRod_' + m] = (yoke_rod(m), L.GREEN)
        out['YokeGuide_' + m] = (yoke_guide(m), L.DARK)
    return out


def build():
    c = L.component('04_Drive')
    for n, (b, col) in drive_parts().items():
        L.add(c, b, n, col)
    return c

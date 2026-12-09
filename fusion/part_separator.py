# Separator rail (sorts by head diameter) + chutes to the 4 lanes + M2 / reject
# cups hanging under the rail.  Rail is built in its own frame (s along the rail,
# top of lips at z = 0) then tilted by RAIL_SLOPE_DEG and lifted to RAIL_Z0.
import math
import sorter_lib as L
from layout import *

COS = math.cos(math.radians(RAIL_SLOPE_DEG))
V_HALF = 12.0          # V groove half width at the top
V_DEPTH = 6.0          # shallow V: head sits ~5 mm below the lip
RB = -16.0             # rail body bottom (rail frame)
SPLIT_X = section('M4')[1]      # rail printed in two halves, joint at M3/M4


def s_of(x):
    return x / COS


def _to_world(body):
    L.rot(body, (0, 1, 0), RAIL_SLOPE_DEG, (0, 0, 0))
    return L.mv(body, 0, 0, RAIL_Z0)


def rail_half(x0, x1):
    s0, s1 = s_of(x0), s_of(x1)
    h = RAIL_HALF_W
    body = L.U(L.box(s0, -h, RB, s1, h, 0),
               L.box(s0, h - 3, 0, s1, h, 16))                 # front fence
    if x0 == 0:
        body = L.U(body, L.box(s0, -h, 0, s0 + 3, h, 16))       # start wall
    if x1 >= RAIL_X_END:
        body = L.U(body, L.box(s1 - 3, -h, 0, s1, h, 16))       # end wall
    vg = L.prism([(-V_HALF, 0.01), (V_HALF, 0.01), (0, -V_DEPTH)], 'x', s0 - 1, s1 + 1)
    body = L.D(body, vg)
    for name, xa, xb, w in SEP_SECTIONS:
        if xb <= x0 or xa >= x1:
            continue
        sa, sb = s_of(max(xa, x0)), s_of(min(xb, x1))
        if x1 >= RAIL_X_END and xb >= RAIL_X_END:
            sb -= 3
        body = L.D(body, L.box(sa - (0.01 if xa < x0 else 0), -w / 2, RB - 1, sb, w / 2, 1))
    # joint flanges (clear of the hanging zone |y| < 6)
    for sj, sgn in ((s0, +1), (s1, -1)):
        if abs(sj - s_of(SPLIT_X)) > 0.1:
            continue
        for ya, yb in ((-h, -6), (6, h)):
            fl = L.box(sj if sgn > 0 else sj - 5, ya, RB - 18, sj + 5 if sgn > 0 else sj, yb, RB)
            fl = L.D(fl, L.cyl((sj - 6, (ya + yb) / 2, RB - 9), (sj + 6, (ya + yb) / 2, RB - 9), 1.7))
            body = L.U(body, fl)
    # M3 tapping holes in the rear face for chute / tube brackets
    for name, xa, xb, w in SEP_SECTIONS:
        if name == 'entry' or xb <= x0 or xa >= x1:
            continue
        for x in (xa + 10, xb - 10):
            s = s_of(x)
            body = L.D(body, L.cyl((s, -h - 1, -9), (s, -h + 7, -9), 1.25))
            if w < 12:
                body = L.D(body, L.cyl((s, h + 1, -9), (s, h - 7, -9), 1.25))
    for xa, xb in ((LIFT_X0 - 12, LIFT_X0 - 6), (LIFT_X1 + 6, LIFT_X1 + 12)):
        sx = s_of((xa + xb) / 2)
        if s0 <= sx <= s1 or (x0 == 0 and sx < s0):
            body = L.D(body, L.cyl((max(sx, s0 + 2), -10, RB - 1), (max(sx, s0 + 2), -10, RB + 9), 1.25))
    return _to_world(body)


def entry_hangers():
    """Two plates bolted to the outside of the lifter comb side walls; an arm
    reaches under the rail (behind the hanging zone) and carries it."""
    out = []
    for xa, xb in ((LIFT_X0 - 12, LIFT_X0 - 6), (LIFT_X1 + 6, LIFT_X1 + 12)):
        top = rail_z(xb) - 18.0
        p = L.box(xa, -34, top - 45, xb, -RAIL_HALF_W, top)
        arm = L.box(xa, -34, top - 8, xb, -6, top)
        p = L.U(p, arm)
        p = L.D(p, L.cyl(((xa + xb) / 2, -10, top - 9), ((xa + xb) / 2, -10, top + 1), 1.7))
        out.append(p)
    for xa, xb, y, z in hanger_holes():
        for i in range(2):
            out[i] = L.D(out[i], L.cyl((xa - 1, y, z), (xb + 1, y, z), 1.7))
    return out


CHUTE_W = 40.0          # inner width of a chute
CHUTE_T = 2.0
COLL_Y = 19.0          # collector box reaches |y| = COLL_Y on the lane side


def _frame(d):
    n = math.sqrt(sum(c * c for c in d))
    l = [c / n for c in d]
    w = [-l[1], l[0], 0.0]
    nw = math.hypot(w[0], w[1])
    w = [w[0] / nw, w[1] / nw, 0.0]
    u = [l[1] * w[2] - l[2] * w[1], l[2] * w[0] - l[0] * w[2], l[0] * w[1] - l[1] * w[0]]
    if u[2] < 0:
        w = [-c for c in w]
        u = [-c for c in u]
    return n, l, w, u


def _channel(p0, p1, closed_start=False):
    """Open-top U channel whose floor top runs p0 -> p1 (open at p1)."""
    d = [b - a for a, b in zip(p0, p1)]
    n, l, w, u = _frame(d)
    t, W, H = CHUTE_T, CHUTE_W, 22.0
    mid = [(a + b) / 2 for a, b in zip(p0, p1)]
    oc = [mid[i] + u[i] * ((H + t) / 2 - t) for i in range(3)]
    outer = L.obox(oc[0], oc[1], oc[2], n, W + 2 * t, H + t, l, w)
    sh = t if closed_start else -2.0
    ic = [mid[i] + u[i] * (H / 2 + 0.5) + l[i] * (sh / 2 + 2.0) for i in range(3)]
    inner = L.obox(ic[0], ic[1], ic[2], n - sh + 4.0, W, H + 1.0, l, w)
    return L.D(outer, inner), (l, w, u)


def floor_z(p0, u, x, y):
    return p0[2] - (u[0] * (x - p0[0]) + u[1] * (y - p0[1])) / u[2]


def chute_points(m):
    xs, xe = section(m)[1], section(m)[2]
    xc = (xs + xe) / 2
    side = 1.0 if LANE_POS[m][1] > 0 else -1.0
    zh = rail_z(xe) - HANG_CLEAR              # floor may not rise above this at |y| < 8
    qa = (xc, -side * 8.0, zh)
    qb = (xc, side * COLL_Y, zh - (COLL_Y + 8.0))          # 45 deg collector floor
    hx, hy = lane_xy(m, 0.0, CHUTE_END_R)
    pe = (hx, hy, CHUTE_END_Z + CHUTE_T + 0.5)
    return xs, xe, xc, side, qa, qb, pe


def chute(m):
    """Collector box under the section (45 deg floor) + straight U channel down
    to the lane hopper.  Bolts to the rail face at the top and rests on the
    crown's hopper flange (2x M3) at the bottom."""
    xs, xe, xc, side, qa, qb, pe = chute_points(m)
    t = CHUTE_T
    x0, x1 = xc - CHUTE_W / 2 - t, xc + CHUTE_W / 2 + t
    ye = -side * (8.0 + 6.0)
    # collector: floor plate along y, side walls, closed upper end wall
    za = qa[2] + 6.0
    fl = L.prism([(ye, za), (qb[1] + side * 1.0, qb[2] - side * 0.0 - 1.0),
                  (qb[1] + side * 1.0, qb[2] - 1.0 - t * 1.41), (ye, za - t * 1.41)], 'x', x0, x1)
    walls = []
    for xa, xb in ((x0, x0 + t), (x1 - t, x1)):
        walls.append(L.prism([(ye, za - 3), (qb[1] + side * 1.0, qb[2] - 4), (qb[1] + side * 1.0, qb[2] + 22),
                              (ye, za + 22)], 'x', xa, xb))
    end = L.box(x0, min(ye, ye - side * t), za - 3, x1, max(ye, ye - side * t), za + 22)
    coll = L.U(fl, end, *walls)
    # channel from the collector outlet to the hopper
    ch, (l, w, u) = _channel((qb[0], qb[1], qb[2]), pe)
    body = L.U(coll, ch)
    # rail tab on the rail face at the upper end (y = ye side)
    yf0 = -side * RAIL_HALF_W
    yf1 = yf0 - side * 3.0
    xa, xb = xs + 1.5, xe - 1.5
    tab = L.prism([(xa, za - 2), (xb, za - 2), (xb, rail_z(xb) - 3), (xa, rail_z(xa) - 3)],
                  'y', min(yf0, yf1), max(yf0, yf1))
    body = L.U(body, tab)
    for x in (xs + 10, xe - 10):
        xw = x - 9.0 * math.sin(math.radians(RAIL_SLOPE_DEG))
        zw = rail_z(x) - 9.0 * math.cos(math.radians(RAIL_SLOPE_DEG))
        body = L.D(body, L.cyl((xw, yf1 - side * 1, zw), (xw, yf0 + side * 1, zw), 1.7))
    # feet onto the crown's hopper wall (2x M3 from inside the channel)
    for sg in (-1, 1):
        fx, fy = lane_xy(m, sg * CHUTE_FOOT[0], CHUTE_FOOT[1])
        zf = floor_z(pe, u, fx, fy)
        body = L.U(body, L.cyl((fx, fy, CHUTE_END_Z), (fx, fy, zf - 0.5), 4.0))
        body = L.D(body, L.cyl((fx, fy, CHUTE_END_Z - 1), (fx, fy, zf + 1), 1.7))
    return body


def chute_clearance(m, grow=1.0):
    """Solid envelope of the chute channel (world), cut out of the lane crown."""
    xs, xe, xc, side, qa, qb, pe = chute_points(m)
    n, l, w, u = _frame([b - a for a, b in zip(qb, pe)])
    t, H = CHUTE_T, 22.0
    mid = [(a + b) / 2 for a, b in zip(qb, pe)]
    oc = [mid[i] + u[i] * ((H + t) / 2 - t) for i in range(3)]
    return L.obox(oc[0], oc[1], oc[2], n + 2 * grow, CHUTE_W + 2 * t + 2 * grow, H + t + 2 * grow, l, w)


def chute_angle(m):
    xs, xe, xc, side, qa, qb, pe = chute_points(m)
    h = math.hypot(pe[0] - qb[0], pe[1] - qb[1])
    return math.degrees(math.atan2(qb[2] - pe[2], h))


def cup_holder(name):
    """Rear plate on the rail + ledge; the cup slides in from the front."""
    xs, xe = section(name)[1], section(name)[2]
    xa, xb = xs + (4.0 if name == 'reject' else 1.0), xe - 1.0
    zc1 = rail_z(xe) - HANG_CLEAR - 1.0
    zc0 = zc1 - 50.0
    y0 = -RAIL_HALF_W - 3.0
    plate = L.prism([(xa, zc0 - 3), (xb, zc0 - 3), (xb, rail_z(xb) - 3), (xa, rail_z(xa) - 3)],
                    'y', y0, -RAIL_HALF_W)
    xl0, xl1 = (xa, max(xe + 15.0, xs + 42.0)) if name == 'reject' else (xa, xe - 1.0)
    ledge = L.box(min(xa, xl0), y0, zc0 - 3, xl1, 18.0, zc0)
    rails = L.U(L.box(min(xa, xl0), y0, zc0, min(xa, xl0) + 2.5, 18.0, zc0 + 8),
                L.box(xl1 - 2.5, y0, zc0, xl1, 18.0, zc0 + 8))
    body = L.U(plate, ledge, rails)
    for x in (xs + 10, xe - 10):
        xw = x - 9.0 * math.sin(math.radians(RAIL_SLOPE_DEG))
        zw = rail_z(x) - 9.0 * math.cos(math.radians(RAIL_SLOPE_DEG))
        body = L.D(body, L.cyl((xw, y0 - 1, zw), (xw, -RAIL_HALF_W + 1, zw), 1.7))
    return body


def cup(name):
    xs, xe = section(name)[1], section(name)[2]
    x0 = xs + (4.0 if name == 'reject' else 1.0)
    xl1 = max(xe + 15.0, xs + 42.0) if name == 'reject' else xe - 1.0
    xa = x0 + 2.8
    xb = xl1 - 2.8
    zc1 = rail_z(xe) - HANG_CLEAR - 1.0
    zc0 = zc1 - 50.0
    body = L.D(L.box(xa, -RAIL_HALF_W + 0.3, zc0 + 0.3, xb, 17.0, zc1),
               L.box(xa + 1.6, -RAIL_HALF_W + 1.9, zc0 + 1.9, xb - 1.6, 15.4, zc1 + 1))
    xm = (xa + xb) / 2
    grip = L.box(xm - 8, 17.0, zc1 - 15, xm + 8, 24.0, zc1 - 5)
    return L.U(body, grip)


def build():
    c = L.component('02_Separator')
    L.add(c, rail_half(0.0, SPLIT_X), 'SepRail_A', L.BLUE)
    L.add(c, rail_half(SPLIT_X, RAIL_X_END), 'SepRail_B', L.BLUE)
    for i, h in enumerate(entry_hangers()):
        L.add(c, h, 'RailHanger_%s' % 'LR'[i], L.DARK)
    for m in LANE_ORDER:
        L.add(c, chute(m), 'Chute_%s' % m, L.GREY)
    for n in ('M2', 'reject'):
        L.add(c, cup_holder(n), 'CupHolder_%s' % n, L.DARK)
        L.add(c, cup(n), 'Cup_%s' % n, L.ORANGE if n == 'M2' else L.RED)
    return c

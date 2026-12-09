# Length-sorting lane (one per M size).  A slotted disc carries screws hanging by
# the head.  A stationary stepped floor lifts every screw whose tip reaches it;
# a slanted fence above the disc catches only lifted heads and pushes them out
# of the open slot end, so they drop into the bin under that station.
# Lane-frame parts are built around the origin with theta = 0 on +X, then
# rotated by lane_phi and moved to the lane centre.
import math
import sorter_lib as L
from layout import *


# ---------------------------------------------------------------- helpers ----
def pol(r, deg):
    a = math.radians(deg)
    return (r * math.cos(a), r * math.sin(a))


def arc(r, a0, a1, step=2.0):
    n = max(1, int(math.ceil(abs(a1 - a0) / step)))
    return [pol(r, a0 + (a1 - a0) * i / n) for i in range(n + 1)]


def sector(r0, r1, a0, a1, z0, z1, step=2.0):
    pts = arc(r1, a0, a1, step) + arc(r0, a1, a0, step) if r0 > 0 else [(0.0, 0.0)] + arc(r1, a0, a1, step)
    return L.prism(pts, 'z', z0, z1)


def ring(r0, r1, z0, z1):
    b = L.cyl((0, 0, z0), (0, 0, z1), r1)
    return L.D(b, L.cyl((0, 0, z0 - 1), (0, 0, z1 + 1), r0)) if r0 > 0 else b


def zcyl(x, y, z0, z1, r):
    return L.cyl((x, y, z0), (x, y, z1), r)


def place(body, m, lane_frame=True):
    cx, cy = LANE_POS[m]
    if lane_frame:
        body = L.rot(body, (0, 0, 1), lane_phi(m), (0, 0, 0))
    return L.mv(body, cx, cy, 0)


def csk_down(body, x, y, ztop, depth):
    """M3 countersunk hole, head at ztop."""
    body = L.D(body, zcyl(x, y, ztop - depth - 1, ztop + 1, 1.7))
    return L.D(body, L.cyl((x, y, ztop - 1.8), (x, y, ztop + 0.01), 1.7, 3.3))


def spiral_wall(k, r0, r1, z0, z1, t=FENCE_T, n=10):
    """Fence blade along the log spiral of fence k, leading face on the spiral."""
    inner, outer = [], []
    for i in range(n + 1):
        r = r0 + (r1 - r0) * i / n
        a = fence_theta(k, r)
        inner.append(pol(r, a))
        # offset the back face by t along the travel direction
        outer.append(pol(r, a + math.degrees(t / r)))
    return L.prism(inner + outer[::-1], 'z', z0, z1)


# ------------------------------------------------------------------ bowl -----
def bowl():
    """Shelf + stepped floor ring (lane frame).  Same STL for every lane."""
    body = ring(17.0, SHELF_R1, SHELF_BOT, SHELF_TOP)
    for th in POST_THETA:
        body = L.U(body, sector(SHELF_R1 - 4, POST_R + 7, th - 5, th + 5, SHELF_BOT, SHELF_TOP, 1.0))
    # floor ring, built from wedge steps (ramps in 0.5 deg steps)
    pts = floor_depth_knots()
    wedges = []
    for (a0, d0), (a1, d1) in zip(pts[:-1], pts[1:]):
        if abs(d1 - d0) < 1e-6:
            wedges.append((a0, a1, d0))
            continue
        n = max(1, int(math.ceil((a1 - a0) / (0.5 if d1 < d0 else 2.0))))
        for i in range(n):
            s0, s1 = a0 + (a1 - a0) * i / n, a0 + (a1 - a0) * (i + 1) / n
            dd = d0 + (d1 - d0) * (i + 0.5) / n if d1 < d0 else max(d0, d1)
            wedges.append((s0, s1, dd))
    for a0, a1, d in wedges:
        body = L.U(body, sector(FLOOR_R0, FLOOR_R1, a0, a1 + 0.02, SHELF_TOP - 0.5, ZD - d, 1.0))
    # 12 countersunk M3 (every 30 deg; three line up with the base posts)
    for i in range(12):
        x, y = pol(70.0, i * 30.0)
        body = csk_down(body, x, y, SHELF_TOP, SHELF_TOP - SHELF_BOT)
    # crown post screws (from below, into the post)
    for th in POST_THETA:
        x, y = pol(POST_R, th)
        body = L.D(body, zcyl(x, y, SHELF_BOT - 1, SHELF_TOP + 1, 1.7))
    return body


# ------------------------------------------------------------------ bins -----
def tray(k0, k1):
    """Removable bin tray for bins k0..k1-1 (lane frame); slides out radially."""
    e = bin_edges()
    a0, a1 = e[k0], e[k1]
    zb = SHELF_TOP + 0.3
    out = sector(BIN_R0, BIN_R1, a0 + 0.3, a1 - 0.3, zb, BIN_TOP, 1.0)
    cav = None
    for k in range(k0, k1):
        # inner wall stays 3 mm under the lowest floor of the bin's span
        dmax = max(floor_depth(a) for a in [e[k] + i * (e[k + 1] - e[k]) / 20 for i in range(21)])
        zin = min(ZD - dmax - 3.0, BIN_TOP)
        c = sector(BIN_R0 + 1.6, BIN_R1 - 1.6, e[k] + 0.3 + (1.6 if k == k0 else 0.6),
                   e[k + 1] - 0.3 - (1.6 if k == k1 - 1 else 0.6), zb + 1.6, BIN_TOP + 1, 1.0)
        lip = sector(BIN_R0 - 1, BIN_R0 + 1.7, e[k] + 0.3 + (1.6 if k == k0 else 0.6),
                     e[k + 1] - 0.3 - (1.6 if k == k1 - 1 else 0.6), zin, BIN_TOP + 1, 1.0)
        c = L.U(c, lip)
        cav = c if cav is None else L.U(cav, c)
    body = L.D(out, cav)
    # pull handle on the outer wall
    mid = (a0 + a1) / 2
    hx, hy = pol(BIN_R1, mid)
    handle = L.obox(hx, hy, BIN_TOP - 12, 8, 30, 10, (math.cos(math.radians(mid)), math.sin(math.radians(mid)), 0),
                    (-math.sin(math.radians(mid)), math.cos(math.radians(mid)), 0))
    hole = L.obox(hx + 3 * math.cos(math.radians(mid)), hy + 3 * math.sin(math.radians(mid)), BIN_TOP - 12, 4, 22, 12,
                  (math.cos(math.radians(mid)), math.sin(math.radians(mid)), 0),
                  (-math.sin(math.radians(mid)), math.cos(math.radians(mid)), 0))
    return L.D(L.U(body, handle), hole)


# ------------------------------------------------------------------ disc -----
def disc(m):
    """Slotted disc (lane specific: slot width).  N_SLOTS slots open at the rim."""
    z0 = FLANGE_Z1
    rise = (SLOT_R0 - FLANGE_R) * math.tan(math.radians(CONE_DEG))
    body = L.U(L.cyl((0, 0, z0), (0, 0, ZD), R_DISC),
               L.cyl((0, 0, ZD - 0.01), (0, 0, ZD + rise), SLOT_R0, FLANGE_R),
               L.cyl((0, 0, ZD), (0, 0, ZD + rise), FLANGE_R))
    w, wt = SLOT_W[m], SLOT_TOP_W[m]
    ch = (wt - w) / 2.0
    cut = L.U(L.box(SLOT_R0, -w / 2, z0 - 1, R_DISC + 2, w / 2, ZD + 1),
              L.cyl((SLOT_R0, 0, z0 - 1), (SLOT_R0, 0, ZD + rise), w / 2),
              L.prism([(-wt / 2, ZD + 0.02), (wt / 2, ZD + 0.02), (w / 2, ZD - ch), (-w / 2, ZD - ch)],
                      'x', SLOT_R0, R_DISC + 2))
    for i in range(N_SLOTS):
        body = L.D(body, L.rot(L.TB.copy(cut), (0, 0, 1), i * 360.0 / N_SLOTS + 7.5, (0, 0, 0)))
    # mounting: 3x M3 countersunk into the rotor flange, recess for the axle nut
    for i in range(3):
        x, y = pol(19.0, 60.0 + i * 120.0)
        body = csk_down(body, x, y, ZD + rise, rise + DISC_T)
    body = L.D(body, L.cyl((0, 0, z0 - 1), (0, 0, z0 + 5.5), 8.5))
    return body


# ----------------------------------------------------------------- rotor -----
def ratchet_profile(r_root, r_tip, n=N_SLOTS):
    pts = []
    pitch = 360.0 / n
    for i in range(n):
        a = i * pitch
        pts.append(pol(r_root, a - 0.01))
        for j in range(0, 5):
            pts.append(pol(r_tip - (r_tip - r_root) * j / 5.0, a + pitch * j / 5.0))
    return pts


def rotor():
    """Ratchet + tube + flange; two 608 bearings on a fixed M8 axle."""
    body = L.prism(ratchet_profile(RATCHET_R_ROOT, RATCHET_R_TIP), 'z', RATCHET_Z0, RATCHET_Z1)
    body = L.U(body, L.cyl((0, 0, RATCHET_Z1 - 0.5), (0, 0, FLANGE_Z0), ROTOR_R),
               L.cyl((0, 0, FLANGE_Z0), (0, 0, FLANGE_Z1), FLANGE_R),
               L.cyl((0, 0, FLANGE_Z0 - 6), (0, 0, FLANGE_Z0 + 0.01), ROTOR_R, FLANGE_R - 2))
    body = L.D(body, L.cyl((0, 0, RATCHET_Z0 - 1), (0, 0, FLANGE_Z1 + 1), 5.0),
               L.cyl((0, 0, RATCHET_Z0 - 1), (0, 0, RATCHET_Z0 + 7), 11.05),
               L.cyl((0, 0, FLANGE_Z1 - 7), (0, 0, FLANGE_Z1 + 1), 11.05))
    for i in range(3):
        x, y = pol(19.0, 60.0 + i * 120.0)
        body = L.D(body, zcyl(x, y, FLANGE_Z1 - 9, FLANGE_Z1 + 1, 1.25))
    return body


# ---------------------------------------------------- lever and pawls -------
NOSE_R0 = RATCHET_R_ROOT + 0.7
PAWL_POST = pol(33.0, 40.0)
LEVER_HOOK = (34.0, -6.5)              # rubber band hook (band runs to the push rod)


def pawl_geometry(z0, z1):
    """Flexure pawl at world angle 0 (rotate for other positions): post, 1 mm beam
    pulling the nose CCW, nose face on the radial line y = 0."""
    px, py = PAWL_POST
    bx0 = RATCHET_R_TIP + 1.2
    nose = L.prism([(NOSE_R0, 0.0), (bx0 + 1.0, 0.0), (bx0 + 1.0, -4.5), (RATCHET_R_TIP - 0.3, -4.5)],
                   'z', z0, z1)
    beam = L.prism([(bx0, -1.0), (bx0 + 1.0, -1.0), (px + 0.5, py), (px - 0.5, py)], 'z', z0, z1)
    post = zcyl(px, py, z0, z1, 3.0)
    return L.U(nose, beam, post), post


def lever():
    """Swings +-SWING about the axle boss.  Drive pin of the push rod rests on the
    -Y end of the long slot; a rubber band (hooks) keeps it there, so a jam just
    stretches the band.  Integral flexure pawl drives the ratchet CCW."""
    z0, z1 = LEVER_Z0, LEVER_Z1
    body = L.U(L.cyl((0, 0, z0), (0, 0, z1), 16.0),
               L.prism([(10, -10), (37, -10), (37, 18), (28, 28), (18, 26), (10, 12)], 'z', z0, z1))
    body = L.D(body, L.cyl((0, 0, z0 - 1), (0, 0, z1 + 1), BOSS_R + 0.3))
    sl = 2 * ECC + 7.0
    body = L.D(body, L.box(LEVER_R - 3.1, -2.6, z0 - 1, LEVER_R + 3.1, -2.6 + sl, z1 + 1))
    p, post = pawl_geometry(RATCHET_Z0 + 0.4, RATCHET_Z1 - 0.4)
    body = L.U(body, p, zcyl(PAWL_POST[0], PAWL_POST[1], z1 - 0.5, RATCHET_Z0 + 0.5, 3.0))
    body = L.U(body, zcyl(LEVER_HOOK[0], LEVER_HOOK[1], z1 - 0.5, z1 + 6, 2.0), zcyl(LEVER_HOOK[0], LEVER_HOOK[1], z1 + 4.5, z1 + 6, 3.0))
    return body


def lane_base():
    """Table plate (world aligned, same for every lane): axle boss, anti-back
    pawl, push rod rails, three posts for the bowl."""
    body = L.cyl((0, 0, 0), (0, 0, BASE_T), 86.0)
    body = L.U(body, L.cyl((0, 0, BASE_T - 0.5), (0, 0, LEVER_Z0 - 0.3), BOSS_R + 3.0),
               L.cyl((0, 0, BASE_T - 0.5), (0, 0, LEVER_Z1 + 0.2), BOSS_R),
               L.cyl((0, 0, LEVER_Z1 + 0.1), (0, 0, RATCHET_Z0), 6.0))
    # M8 axle: bolt head in a hex pocket from below
    body = L.D(body, L.cyl((0, 0, -1), (0, 0, RATCHET_Z0 + 1), 4.1),
               L.prism([pol(7.5, 30 + 60 * i) for i in range(6)], 'z', -1, 5.5))
    # anti-back pawl (pawl geometry turned 180 deg) on its post
    p, post = pawl_geometry(RATCHET_Z0 + 0.4, RATCHET_Z1 - 0.4)
    p = L.U(p, zcyl(PAWL_POST[0], PAWL_POST[1], BASE_T - 0.5, RATCHET_Z0 + 0.5, 4.0))
    body = L.U(body, L.rot(p, (0, 0, 1), 180.0, (0, 0, 0)))
    # push rod rails (full length; front lanes use -Y, back lanes +Y)
    for x0 in (LEVER_R - 4.3 - 3.0, LEVER_R + 4.3):
        body = L.U(body, L.box(x0, -84, BASE_T - 0.5, x0 + 3.0, 84, PUSH_Z1 - 0.3))
    # bowl posts at world 90 / 180 / 270, r 70 (tapped M3)
    for a in (90.0, 180.0, 270.0):
        x, y = pol(70.0, a)
        body = L.U(body, zcyl(x, y, BASE_T - 0.5, SHELF_BOT, 6.0))
        body = L.D(body, zcyl(x, y, SHELF_BOT - 12, SHELF_BOT + 1, 1.25))
    # table screws
    for a in (45.0, 135.0, 225.0, 315.0):
        x, y = pol(78.0, a)
        body = L.D(body, zcyl(x, y, -1, BASE_T + 1, 2.25))
    return body


# ----------------------------------------------------------------- crown -----
def crown(m):
    """Fences, wiper and hopper walls hanging from a C-ring on two posts
    (lane frame, lane specific: fence heights follow the head height)."""
    hh = HEAD_H[m]
    z_top = CROWN_Z0 + CROWN_T
    rise = (SLOT_R0 - FLANGE_R) * math.tan(math.radians(CONE_DEG))
    body = sector(CROWN_R0, CROWN_R1, HOPPER_HALF, 360.0 - HOPPER_HALF, CROWN_Z0, z_top, 2.0)
    for k in range(len(THRESH)):
        body = L.U(body, spiral_wall(k, FENCE_R0, FENCE_R1, ZD + hh + FENCE_GAP, CROWN_Z0 + 0.5))
    # final sweeper: catches every head still in a slot
    body = L.U(body, spiral_wall(len(THRESH), SWEEP_R0, FENCE_R1, ZD + SWEEP_GAP + 0.4, CROWN_Z0 + 0.5, 3.0))
    # hopper: entry wall (-H), exit wiper (+H), inner and outer arcs
    hz = ZD + hh + WIPER_GAP
    walls = [
        sector(24.0, 54.0, -HOPPER_HALF - 3.0, -HOPPER_HALF, ZD + rise + 1.0, z_top),
        sector(SLOT_R0 - 3, 54.0, -HOPPER_HALF - 3.0, -HOPPER_HALF, ZD + SWEEP_GAP, z_top),
        sector(24.0, 54.0, HOPPER_HALF, HOPPER_HALF + 3.0, max(hz, ZD + rise + 1.0), z_top),
        sector(24.0, 27.0, -HOPPER_HALF - 3.0, HOPPER_HALF + 3.0, ZD + rise + 1.0, z_top, 2.0),
        sector(R_DISC + 1.0, 56.0, -HOPPER_HALF - 3.0, HOPPER_HALF + 3.0, ZD - 3.0, CHUTE_END_Z, 2.0),
        sector(24.0, 62.0, HOPPER_HALF - 1, HOPPER_HALF + 8.0, CROWN_Z0, z_top, 2.0),
        sector(24.0, 62.0, -HOPPER_HALF - 8.0, -HOPPER_HALF + 1, CROWN_Z0, z_top, 2.0),
    ]
    body = L.U(body, *walls)
    # clearance for this lane's chute (world envelope -> lane frame)
    import part_separator
    cx, cy = LANE_POS[m]
    clr = L.mv(part_separator.chute_clearance(m), -cx, -cy, 0)
    body = L.D(body, L.rot(clr, (0, 0, 1), -lane_phi(m), (0, 0, 0)))
    for sg in (-1, 1):       # tapped holes for the chute feet
        x, y = pol(CHUTE_FOOT[1], sg * CHUTE_FOOT[0])
        body = L.D(body, zcyl(x, y, CHUTE_END_Z - 10, CHUTE_END_Z + 1, 1.25))
    # posts down to the bowl shelf
    for th in POST_THETA:
        x, y = pol(POST_R, th)
        post = L.U(L.obox(x, y, (SHELF_TOP + z_top) / 2, 10, 10, z_top - SHELF_TOP,
                          (math.cos(math.radians(th)), math.sin(math.radians(th)), 0),
                          (-math.sin(math.radians(th)), math.cos(math.radians(th)), 0)),
                   sector(CROWN_R1 - 4, POST_R + 5, th - 3.5, th + 3.5, CROWN_Z0, z_top, 1.0))
        post = L.D(post, zcyl(x, y, SHELF_TOP - 1, SHELF_TOP + 12, 1.25))
        body = L.U(body, post)
    return body


# ----------------------------------------------------------------- build -----
def lane_parts(m):
    """{name: (world body, colour)} for lane m."""
    out = {
        'LaneBase': (place(lane_base(), m, False), L.DARK),
        'Lever': (place(lever(), m, False), L.ORANGE),
        'Rotor': (place(rotor(), m, False), L.BLUE),
        'Bowl': (place(bowl(), m), L.GREY),
        'Disc_' + m: (place(disc(m), m), L.GREEN),
        'Crown_' + m: (place(crown(m), m), L.RED),
        'TrayA': (place(tray(0, 5), m), L.BLUE),
        'TrayB': (place(tray(5, 10), m), L.BLUE),
    }
    return out


def build(lanes=None):
    comps = {}
    for m in (lanes or LANE_ORDER):
        c = L.component('03_Lane_' + m)
        for n, (b, col) in lane_parts(m).items():
            L.add(c, b, n, col)
        comps[m] = c
    return comps

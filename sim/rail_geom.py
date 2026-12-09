"""Static geometry of stage B (separator rail, chutes, cups) as convex pieces.

Reproduces fusion/part_separator.py (rail_half, entry_hangers, chute, cup_holder,
cup) with the numbers in fusion/layout.py.  Every piece is a convex point set in
CAD world millimetres; MuJoCo turns each into a convex-hull mesh geom.  Concave
CAD bodies are split into convex parts (boolean unions of convex parts are exact).

Rail frame (as in part_separator.py): s along the rail, y across, zr up from the
top of the lips; the rail is rotated by slope_deg about +Y and lifted to RAIL_Z0.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'fusion'))
import layout as LY  # noqa: E402

V_HALF = 12.0           # V groove half width at the top
V_DEPTH = 6.0
RB = -16.0              # rail body bottom (rail frame)
SPLIT_X = LY.section('M4')[1]
CHUTE_W = 40.0
CHUTE_T = 2.0
CHUTE_H = 22.0
COLL_Y = 19.0
SCREW_DIMS = {m: (LY.HEAD_D[m], LY.HEAD_H[m], LY.SHANK_D[m]) for m in LY.HEAD_D}
SCREW_DIMS['X'] = (13.0, 6.0, 8.0)      # oversize / non-standard screw
EXPECT = {'M2': 'M2cup', 'M3': 'M3', 'M4': 'M4', 'M5': 'M5', 'M6': 'M6', 'X': 'reject'}


def clip(poly, a, b, c):
    """keep the part of convex polygon poly [(u,v)] with a*u + b*v <= c"""
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        fp, fq = a * p[0] + b * p[1] - c, a * q[0] + b * q[1] - c
        if fp <= 0:
            out.append(p)
        if (fp < 0 < fq) or (fq < 0 < fp):
            t = fp / (fp - fq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def _frame(d):
    """same as part_separator._frame: length, along, horizontal across, up"""
    d = np.asarray(d, float)
    n = np.linalg.norm(d)
    l = d / n
    w = np.array([-l[1], l[0], 0.0])
    w /= np.linalg.norm(w)
    u = np.cross(l, w)
    if u[2] < 0:
        w, u = -w, -u
    return n, l, w, u


class Geometry:
    def __init__(self, slope_deg=LY.RAIL_SLOPE_DEG, z0=LY.RAIL_Z0, notch=False, step_shift=0.0, widths=None):
        """notch / step_shift / widths: CAD-fix demos (defaults = current CAD).
        step_shift: move every slot-width step downstream by this much (mm) relative to
        the collectors / cups (which stay at the CAD SEP_SECTIONS).  widths: slot widths."""
        self.slots = []
        for k, (name, xa, xb, w) in enumerate(LY.SEP_SECTIONS):
            xa2 = xa + step_shift if k > 0 else xa
            xb2 = xb + step_shift if k < len(LY.SEP_SECTIONS) - 1 else xb
            self.slots.append((name, xa2, xb2, widths[k] if widths else w))
        self.slope = slope_deg
        self.z0 = z0
        self.cos = math.cos(math.radians(slope_deg))
        self.sin = math.sin(math.radians(slope_deg))
        self.tan = self.sin / self.cos
        self.notch = notch
        self.pieces = []            # (group, (N,3) array mm)
        self.chutes = {}            # m -> dict with qb, pe, frame ...
        self.cups = {}              # name -> inner box
        self._build()

    # ---------------------------------------------------------------- helpers
    def rail_z(self, x):
        return self.z0 - x * self.tan

    def s_of(self, x):
        return x / self.cos

    def r2w(self, s, y, zr):
        return (s * self.cos + zr * self.sin, y, self.z0 - s * self.sin + zr * self.cos)

    def w2r(self, p):
        """world (..,3) mm -> rail frame (s, y, zr)"""
        p = np.asarray(p, float)
        x, y, z = p[..., 0], p[..., 1], p[..., 2] - self.z0
        return np.stack([x * self.cos - z * self.sin, y, x * self.sin + z * self.cos], -1)

    def add(self, group, pts):
        self.pieces.append((group, np.asarray(pts, float)))

    def box(self, group, x0, y0, z0, x1, y1, z1):
        xa, xb = sorted((x0, x1))
        ya, yb = sorted((y0, y1))
        za, zb = sorted((z0, z1))
        self.add(group, [(x, y, z) for x in (xa, xb) for y in (ya, yb) for z in (za, zb)])

    def rail_box(self, group, s0, y0, z0, s1, y1, z1):
        self.add(group, [self.r2w(s, y, z) for s in (s0, s1) for y in (y0, y1) for z in (z0, z1)])

    def rail_prism(self, group, poly_yz, s0, s1):
        self.add(group, [self.r2w(s, y, z) for s in (s0, s1) for y, z in poly_yz])

    def prism_x(self, group, poly_yz, x0, x1):
        if len(poly_yz) >= 3:
            self.add(group, [(x, y, z) for x in (x0, x1) for y, z in poly_yz])

    def prism_y(self, group, poly_xz, y0, y1):
        self.add(group, [(x, y, z) for y in (y0, y1) for x, z in poly_xz])

    def obox(self, group, c, dims, l, w):
        u = np.cross(l, w)
        c = np.asarray(c, float)
        pts = [c + l * a * dims[0] / 2 + w * b * dims[1] / 2 + u * e * dims[2] / 2
               for a in (-1, 1) for b in (-1, 1) for e in (-1, 1)]
        self.add(group, pts)

    def zcyl(self, group, x, y, z0, z1, r, n=12):
        pts = []
        for k in range(n):
            a = 2 * math.pi * (k + 0.5) / n
            for z in (z0, z1):
                pts.append((x + r * math.cos(a), y + r * math.sin(a), z))
        self.add(group, pts)

    # ---------------------------------------------------------------- parts
    def _rail_half(self, x0, x1):
        s0, s1 = self.s_of(x0), self.s_of(x1)
        h = LY.RAIL_HALF_W
        g = 'rail'
        self.rail_box(g, s0, h - 3, 0, s1, h, 16)                    # front fence
        if x0 == 0:
            self.rail_box(g, s0, -h, 0, s0 + 3, h, 16)               # start wall
        if x1 >= LY.RAIL_X_END:
            self.rail_box(g, s1 - 3, -h, 0, s1, h, 16)               # end wall

        def halves(w, sa, sb):
            # rail body minus V groove minus slot: two convex halves (y < -w/2, y > w/2)
            zv = -V_DEPTH + (w / 2) * V_DEPTH / V_HALF
            right = [(w / 2, RB), (h, RB), (h, 0.0), (V_HALF, 0.0), (w / 2, zv)]
            self.rail_prism(g, right, sa, sb)
            self.rail_prism(g, [(-y, z) for y, z in right], sa, sb)

        s_cov = s0
        for name, xa, xb, w in self.slots:
            if xb <= x0 or xa >= x1:
                continue
            sa, sb = self.s_of(max(xa, x0)), self.s_of(min(xb, x1))
            if x1 >= LY.RAIL_X_END and xb >= LY.RAIL_X_END:
                sb -= 3
            halves(w, sa, sb)
            s_cov = sb
        if s_cov < s1 - 1e-6:
            halves(0.0, s_cov, s1)                                   # un-slotted end under the end wall
        # joint flanges at the M3/M4 split (clear of the hanging zone |y| < 6)
        for sj, sgn in ((s0, +1), (s1, -1)):
            if abs(sj - self.s_of(SPLIT_X)) > 0.1:
                continue
            for ya, yb in ((-h, -6), (6, h)):
                self.rail_box(g, sj if sgn > 0 else sj - 5, ya, RB - 18, sj + 5 if sgn > 0 else sj, yb, RB)

    def _entry_hangers(self):
        for xa, xb in ((LY.LIFT_X0 - 12, LY.LIFT_X0 - 6), (LY.LIFT_X1 + 6, LY.LIFT_X1 + 12)):
            top = self.rail_z(xb) - 18.0
            self.box('hanger', xa, -34, top - 45, xb, -LY.RAIL_HALF_W, top)
            self.box('hanger', xa, -34, top - 8, xb, -6, top)

    def chute_points(self, m):
        xs, xe = LY.section(m)[1], LY.section(m)[2]
        xc = (xs + xe) / 2
        side = 1.0 if LY.LANE_POS[m][1] > 0 else -1.0
        zh = self.rail_z(xe) - LY.HANG_CLEAR
        qa = (xc, -side * 8.0, zh)
        qb = (xc, side * COLL_Y, zh - (COLL_Y + 8.0))
        hx, hy = LY.lane_xy(m, 0.0, LY.CHUTE_END_R)
        pe = (hx, hy, LY.CHUTE_END_Z + CHUTE_T + 0.5)
        return xs, xe, xc, side, qa, qb, pe

    def _chute(self, m):
        g = 'chute_' + m
        xs, xe, xc, side, qa, qb, pe = self.chute_points(m)
        t = CHUTE_T
        x0, x1 = xc - CHUTE_W / 2 - t, xc + CHUTE_W / 2 + t
        ye = -side * (8.0 + 6.0)
        zh = qa[2]
        za = zh + 6.0
        yq = qb[1] + side * 1.0
        # collector floor (45 deg down towards the lane side)
        self.prism_x(g, [(ye, za), (yq, qb[2] - 1.0), (yq, qb[2] - 1.0 - t * 1.41), (ye, za - t * 1.41)], x0, x1)
        # collector end walls (perpendicular to the rail)
        wall = [(ye, za - 3), (yq, qb[2] - 4), (yq, qb[2] + 22), (ye, za + 22)]
        for xa, xb in ((x0, x0 + t), (x1 - t, x1)):
            if not self.notch:
                self.prism_x(g, wall, xa, xb)
            else:
                # CAD-fix demo: drop the wall top below the hanging zone for |y| < NOTCH_Y
                ny = NOTCH_Y
                self.prism_x(g, clip(wall, 1, 0, -ny), xa, xb)
                self.prism_x(g, clip(wall, -1, 0, -ny), xa, xb)
                mid = clip(clip(wall, 1, 0, ny), -1, 0, ny)
                self.prism_x(g, clip(mid, 0, 1, zh_notch(zh)), xa, xb)
        # closed upper end wall
        self.box(g, x0, min(ye, ye - side * t), za - 3, x1, max(ye, ye - side * t), za + 22)
        # U channel from the collector outlet to the hopper (floor + two side walls)
        n, l, w, u = _frame(np.subtract(pe, qb))
        mid = (np.asarray(qb) + np.asarray(pe)) / 2
        self.obox(g, mid - u * t / 2, (n, CHUTE_W + 2 * t, t), l, w)
        for sg in (-1, 1):
            self.obox(g, mid + w * sg * (CHUTE_W + t) / 2 + u * (CHUTE_H - t) / 2, (n, t, CHUTE_H + t), l, w)
        # rail tab
        yf0 = -side * LY.RAIL_HALF_W
        yf1 = yf0 - side * 3.0
        xa, xb = xs + 1.5, xe - 1.5
        self.prism_y(g, [(xa, za - 2), (xb, za - 2), (xb, self.rail_z(xb) - 3), (xa, self.rail_z(xa) - 3)],
                     min(yf0, yf1), max(yf0, yf1))
        # feet on the crown's hopper wall
        for sg in (-1, 1):
            fx, fy = LY.lane_xy(m, sg * LY.CHUTE_FOOT[0], LY.CHUTE_FOOT[1])
            zf = pe[2] - (u[0] * (fx - pe[0]) + u[1] * (fy - pe[1])) / u[2]
            self.zcyl(g, fx, fy, LY.CHUTE_END_Z, zf - 0.5, 4.0)
        # horizontal along-chute direction (exit test)
        lh = np.array([l[0], l[1], 0.0])
        lh /= np.linalg.norm(lh)
        self.chutes[m] = dict(x0=x0, x1=x1, xs=xs, xe=xe, side=side, ye=ye, za=za, zh=zh,
                              qb=np.array(qb), pe=np.array(pe), l=l, w=w, u=u, n=n, lh=lh,
                              angle=math.degrees(math.atan2(qb[2] - pe[2], math.hypot(pe[0] - qb[0], pe[1] - qb[1]))))

    def _cup_holder(self, name):
        g = 'holder_' + name
        xs, xe = LY.section(name)[1], LY.section(name)[2]
        xa, xb = xs + (4.0 if name == 'reject' else 1.0), xe - 1.0
        zc1 = self.rail_z(xe) - LY.HANG_CLEAR - 1.0
        zc0 = zc1 - 50.0
        y0 = -LY.RAIL_HALF_W - 3.0
        self.prism_y(g, [(xa, zc0 - 3), (xb, zc0 - 3), (xb, self.rail_z(xb) - 3), (xa, self.rail_z(xa) - 3)],
                     y0, -LY.RAIL_HALF_W)
        xl0, xl1 = (xa, max(xe + 15.0, xs + 42.0)) if name == 'reject' else (xa, xe - 1.0)
        self.box(g, min(xa, xl0), y0, zc0 - 3, xl1, 18.0, zc0)
        self.box(g, min(xa, xl0), y0, zc0, min(xa, xl0) + 2.5, 18.0, zc0 + 8)
        self.box(g, xl1 - 2.5, y0, zc0, xl1, 18.0, zc0 + 8)

    def _cup(self, name):
        g = 'cup_' + name
        xs, xe = LY.section(name)[1], LY.section(name)[2]
        x0 = xs + (4.0 if name == 'reject' else 1.0)
        xl1 = max(xe + 15.0, xs + 42.0) if name == 'reject' else xe - 1.0
        xa, xb = x0 + 2.8, xl1 - 2.8
        zc1 = self.rail_z(xe) - LY.HANG_CLEAR - 1.0
        zc0 = zc1 - 50.0
        ya, yb = -LY.RAIL_HALF_W + 0.3, 17.0
        k = 1.6
        self.box(g, xa, ya, zc0 + 0.3, xb, yb, zc0 + 0.3 + k)          # bottom
        self.box(g, xa, ya, zc0 + 0.3, xa + k, yb, zc1)                 # end walls
        self.box(g, xb - k, ya, zc0 + 0.3, xb, yb, zc1)
        self.box(g, xa, ya, zc0 + 0.3, xb, ya + k, zc1)                 # side walls
        self.box(g, xa, yb - k, zc0 + 0.3, xb, yb, zc1)
        xm = (xa + xb) / 2
        self.box(g, xm - 8, 17.0, zc1 - 15, xm + 8, 24.0, zc1 - 5)     # grip
        self.cups[name] = dict(x0=xa + k, x1=xb - k, y0=ya + k, y1=yb - k, z0=zc0 + 0.3 + k, z1=zc1,
                               ox0=xa, ox1=xb)

    def _build(self):
        self._rail_half(0.0, SPLIT_X)
        self._rail_half(SPLIT_X, LY.RAIL_X_END)
        self._entry_hangers()
        for m in LY.LANE_ORDER:
            self._chute(m)
        for n in ('M2', 'reject'):
            self._cup_holder(n)
            self._cup(n)

    # ---------------------------------------------------------------- queries
    def section_at(self, x):
        """slot section (as cut in the rail) at world x"""
        for name, xa, xb, w in self.slots:
            if xa <= x < xb:
                return name
        return 'before' if x < 0 else 'after'


NOTCH_Y = 6.0


def zh_notch(zh):
    return zh - 3.0


if __name__ == '__main__':
    G = Geometry()
    print(len(G.pieces), 'pieces')
    for m, c in G.chutes.items():
        print(m, 'chute angle %.1f deg, length %.0f mm, collector x %.1f..%.1f, zh %.1f' % (c['angle'], c['n'], c['x0'], c['x1'], c['zh']))

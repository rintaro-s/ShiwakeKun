"""CAD-derived collision geometry for one length-sorting lane (used by lane_sim.py).

Everything here is in the LANE FRAME, millimetres:
  origin = lane centre LANE_POS[m] (x, y), theta = 0 on +X = hopper centre,
  positive theta = direction of disc travel (CCW from above), z = CAD world z.
CAD world = lane frame rotated by +LANE_PHI[m] about z, then shifted by LANE_POS[m].

Numbers follow fusion/layout.py and fusion/part_lane.py (disc(), crown(), bowl())
and fusion/part_separator.py (chute_points()).  Every piece is convex (MuJoCo
collides meshes through their convex hull), so curved / stepped parts are split.
"""
import math
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FUSION = os.path.join(HERE, '..', 'fusion')
if FUSION not in sys.path:
    sys.path.insert(0, FUSION)
import layout as LY  # noqa: E402

MM = 1e-3
D2R = math.pi / 180.0
RISE = (LY.SLOT_R0 - LY.FLANGE_R) * math.tan(LY.CONE_DEG * D2R)   # cone height at the hub
CHUTE_TIP_LEN = 40.0      # length of the chute end modelled in the lane (mm)

# DIN912 dimensions; 'X' = non-standard screw of the recording format
X_DIMS = (13.0, 8.0, 8.0)


def screw_dims(m, entry=None):
    """(head_d, head_h, shank_d) mm; chain entries may carry their own values"""
    if entry and all(k in entry for k in ('head_d', 'head_h', 'shank_d')):
        return float(entry['head_d']), float(entry['head_h']), float(entry['shank_d'])
    if m in LY.HEAD_D:
        return LY.HEAD_D[m], LY.HEAD_H[m], LY.SHANK_D[m]
    return X_DIMS


def u(a):
    return np.array([math.cos(a * D2R), math.sin(a * D2R)])


def n_(a):
    return np.array([-math.sin(a * D2R), math.cos(a * D2R)])


def cone_z(r):
    """disc top surface height (mm) at radius r: flat at ZD outside SLOT_R0, cone up to the flange"""
    if r >= LY.SLOT_R0:
        return LY.ZD
    return LY.ZD + (LY.SLOT_R0 - max(r, LY.FLANGE_R)) * math.tan(LY.CONE_DEG * D2R)


# ------------------------------------------------------------ frames ----------
def _rotz(a_deg):
    c, s = math.cos(a_deg * D2R), math.sin(a_deg * D2R)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qz(a_deg):
    return np.array([math.cos(a_deg * D2R / 2), 0, 0, math.sin(a_deg * D2R / 2)])


def mat_to_quat(R):
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


class LaneFrame:
    """lane frame <-> CAD world (mm)"""

    def __init__(self, m):
        self.m = m
        self.phi = LY.LANE_PHI[m]
        self.c = np.array([LY.LANE_POS[m][0], LY.LANE_POS[m][1], 0.0])
        self.R = _rotz(self.phi)           # lane -> world
        self.q = qz(self.phi)
        self.qi = qz(-self.phi)

    def p_world(self, p):
        return self.R @ np.asarray(p, float) + self.c

    def p_lane(self, p):
        return self.R.T @ (np.asarray(p, float) - self.c)

    def v_world(self, v):
        return self.R @ np.asarray(v, float)

    def v_lane(self, v):
        return self.R.T @ np.asarray(v, float)

    def q_world(self, q):
        return qmul(self.q, q)

    def q_lane(self, q):
        return qmul(self.qi, q)

    def tris_world(self, tris_mm):
        return np.asarray(tris_mm) @ self.R.T + self.c


def _import_part_separator():
    """part_separator imports the Fusion API (adsk) at module level; stub it to reuse chute_points()"""
    try:
        import part_separator
        return part_separator
    except ImportError:
        pass

    class _Any:
        def __getattr__(self, k):
            return _Any()

        def __call__(self, *a, **k):
            return _Any()

    saved = {k: sys.modules.get(k) for k in ('adsk', 'adsk.core', 'adsk.fusion')}
    pkg = types.ModuleType('adsk')
    pkg.core, pkg.fusion = _Any(), _Any()
    sys.modules.update({'adsk': pkg, 'adsk.core': pkg.core, 'adsk.fusion': pkg.fusion})
    try:
        import part_separator
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return part_separator


def chute_world(m):
    """chute channel of lane m in CAD world: floor-top line qb -> pe and its frame (l, w, u)"""
    PS = _import_part_separator()
    xs, xe, xc, side, qa, qb, pe = PS.chute_points(m)
    n, l, w, uu = PS._frame([b - a for a, b in zip(qb, pe)])
    return dict(qb=np.array(qb), pe=np.array(pe), l=np.array(l), w=np.array(w), u=np.array(uu), length=n,
                width=PS.CHUTE_W, t=PS.CHUTE_T, H=22.0, angle=PS.chute_angle(m))


def chute_lane(m):
    """same, in the lane frame"""
    F = LaneFrame(m)
    c = chute_world(m)
    out = dict(c)
    out['qb'], out['pe'] = F.p_lane(c['qb']), F.p_lane(c['pe'])
    for k in ('l', 'w', 'u'):
        out[k] = F.v_lane(c[k])
    return out


# ------------------------------------------------------------ builder ---------
class Geo:
    """Collects convex pieces as MuJoCo geoms (metres), grouped for collision masks and recording."""

    def __init__(self):
        self.assets = []
        self.geoms = {}           # group -> [(xml, label)]
        self.k = 0

    def _add(self, group, g, label=''):
        self.geoms.setdefault(group, []).append((g, label or group))

    def hull(self, pts, group, rgba, label=''):
        mesh = 'm%d' % self.k
        self.k += 1
        self.assets.append('<mesh name="%s" vertex="%s"/>' % (mesh, ' '.join('%.6f' % (q * MM) for p in pts for q in p)))
        self._add(group, '<geom type="mesh" mesh="%s" rgba="%s"/>' % (mesh, rgba), label)

    def prism(self, poly, z0, z1, group, rgba, label=''):
        self.hull([(x, y, z) for z in (z0, z1) for x, y in poly], group, rgba, label)

    def box(self, centre, R, half, group, rgba, label=''):
        """oriented box: centre (mm), R columns = box axes, half sizes (mm)"""
        q = mat_to_quat(R)
        self._add(group, '<geom type="box" pos="%.6f %.6f %.6f" quat="%.6f %.6f %.6f %.6f" size="%.6f %.6f %.6f" rgba="%s"/>' % (
            *(np.asarray(centre) * MM), *q, *(np.asarray(half) * MM), rgba), label)

    def sector(self, r0, r1, a0, a1, z0, z1, group, rgba, step=3.0, label=''):
        n = max(1, int(math.ceil((a1 - a0) / step)))
        for i in range(n):
            s0, s1 = a0 + (a1 - a0) * i / n, a0 + (a1 - a0) * (i + 1) / n
            poly = [tuple(r0 * u(s0)), tuple(r1 * u(s0)), tuple(r1 * u(s1)), tuple(r0 * u(s1))]
            self.prism(poly, z0, z1, group, rgba, label)

    def ramp(self, r0, r1, a0, a1, zb, z0, z1, group, rgba):
        """smooth ramp: top rises linearly from z0 at a0 to z1 at a1"""
        n = max(1, int(math.ceil((a1 - a0) / 2.0)))
        for i in range(n):
            s0, s1 = a0 + (a1 - a0) * i / n, a0 + (a1 - a0) * (i + 1) / n
            t0, t1 = z0 + (z1 - z0) * i / n, z0 + (z1 - z0) * (i + 1) / n
            pts = []
            for r in (r0, r1):
                for s, zt in ((s0, t0), (s1, t1)):
                    x, y = r * u(s)
                    pts += [(x, y, zb), (x, y, zt)]
            self.hull(pts, group, rgba)


FLOOR_RGBA = '0.75 0.75 0.72 1'
FENCE_RGBA = '0.85 0.25 0.2 1'
WALL_RGBA = '0.6 0.6 0.62 1'
CHUTE_RGBA = '0.55 0.55 0.58 1'
DISC_RGBA = '0.35 0.7 0.4 1'


def add_floor(X, smooth=True):
    """stationary stepped floor ring (same wedges as part_lane.bowl); smooth ramps by default"""
    pts = LY.floor_depth_knots()
    for (a0, d0), (a1, d1) in zip(pts[:-1], pts[1:]):
        if abs(d1 - d0) < 1e-6:
            X.sector(LY.FLOOR_R0, LY.FLOOR_R1, a0, a1 + 0.02, LY.SHELF_TOP, LY.ZD - d0, 'floor', FLOOR_RGBA)
            continue
        if d1 < d0 and smooth:
            X.ramp(LY.FLOOR_R0, LY.FLOOR_R1, a0, a1 + 0.02, LY.SHELF_TOP, LY.ZD - d0, LY.ZD - d1, 'floor', FLOOR_RGBA)
            continue
        nn = max(1, int(math.ceil((a1 - a0) / (0.5 if d1 < d0 else 2.0))))
        for i in range(nn):
            s0, s1 = a0 + (a1 - a0) * i / nn, a0 + (a1 - a0) * (i + 1) / nn
            dd = d0 + (d1 - d0) * (i + 0.5) / nn if d1 < d0 else max(d0, d1)
            X.sector(LY.FLOOR_R0, LY.FLOOR_R1, s0, s1 + 0.02, LY.SHELF_TOP, LY.ZD - dd, 'floor', FLOOR_RGBA)


def add_fences(X, m):
    """spiral fences + final sweeper (crown), leading face on the spiral"""
    hh = LY.HEAD_H[m]
    ztop = LY.CROWN_Z0
    walls = [(k, LY.FENCE_R0, LY.ZD + hh + LY.FENCE_GAP, LY.FENCE_T) for k in range(len(LY.THRESH))]
    walls.append((len(LY.THRESH), LY.SWEEP_R0, LY.ZD + LY.SWEEP_GAP + 0.4, 3.0))
    for k, r0, zb, t in walls:
        sp = [(r, LY.fence_theta(k, r)) for r in np.linspace(r0, LY.FENCE_R1, 14)]
        for (ra, ta), (rb, tb) in zip(sp[:-1], sp[1:]):
            pa, pb = ra * u(ta), rb * u(tb)
            d = (pb - pa) / np.linalg.norm(pb - pa)
            nrm = np.array([-d[1], d[0]]) * t / 2
            poly = [tuple(pa), tuple(pb), tuple(pb + nrm), tuple(pa + nrm)]
            X.prism(poly, zb, ztop, 'crown', FENCE_RGBA, label='sweeper' if k == len(LY.THRESH) else 'fence%d' % k)


def add_hopper(X, m, chute=True):
    """hopper walls of part_lane.crown(): entry wall (-H), exit wiper (+H), inner / outer arcs,
    plus the last CHUTE_TIP_LEN mm of the chute channel (part_separator.chute)"""
    H = LY.HOPPER_HALF
    hh = LY.HEAD_H[m]
    z_top = LY.CROWN_Z0 + LY.CROWN_T
    hz = LY.ZD + hh + LY.WIPER_GAP
    zc = LY.ZD + RISE + 1.0
    r_in = LY.SLOT_R0 - 3
    X.sector(24.0, r_in, -H - 3.0, -H, zc, z_top, 'hopper', WALL_RGBA, label='entry')
    X.sector(r_in, 54.0, -H - 3.0, -H, LY.ZD + LY.SWEEP_GAP, z_top, 'hopper', WALL_RGBA, label='entry')
    X.sector(24.0, 54.0, H, H + 3.0, max(hz, zc), z_top, 'hopper', WALL_RGBA, label='wiper')
    X.sector(24.0, 27.0, -H - 3.0, H + 3.0, zc, z_top, 'hopper', WALL_RGBA, step=6.0, label='inner')
    X.sector(LY.R_DISC + 1.0, 56.0, -H - 3.0, H + 3.0, LY.ZD - 3.0, LY.CHUTE_END_Z, 'hopper', WALL_RGBA,
             step=6.0, label='outer')
    if not chute:
        return
    c = chute_lane(m)
    l, w, uu, pe = c['l'], c['w'], c['u'], c['pe']
    R = np.column_stack([l, w, uu])
    t, W, Hc, Lc = c['t'], c['width'], c['H'], CHUTE_TIP_LEN
    X.box(pe - l * Lc / 2 - uu * t / 2, R, (Lc / 2, W / 2 + t, t / 2), 'hopper', CHUTE_RGBA, label='chute')
    for sg in (-1, 1):
        X.box(pe - l * Lc / 2 + sg * w * (W / 2 + t / 2) + uu * (Hc - t) / 2, R, (Lc / 2, t / 2, (Hc + t) / 2),
              'hopper', CHUTE_RGBA, label='chute')


def add_disc(X, m, lip_deg=0.0):
    """slotted disc (part_lane.disc): 24 slots open at the rim with a top chamfer, the inner slot
    end (round in CAD) approximated flat at SLOT_R0 - w/2, cone rising from SLOT_R0 to the
    flange radius, flat hub inside.  Three convex pieces per 15 deg pitch + the hub."""
    w, wt = LY.SLOT_W[m], LY.SLOT_TOP_W[m]
    ch = (wt - w) / 2.0
    z0 = LY.ZD - LY.DISC_T
    rn = LY.SLOT_R0 - w / 2.0
    R = LY.R_DISC
    rise_lip = (R - LY.SLOT_R0) * math.tan(lip_deg * D2R)    # optional slot lip slope (experiment)
    for i in range(LY.N_SLOTS):
        a, b = i * 15.0 + 7.5, (i + 1) * 15.0 + 7.5

        def edge(s, off, side):
            return s * u(a) + off * n_(a) if side == 0 else s * u(b) - off * n_(b)

        # flat tooth between slots a and b, chamfered top edges
        pts = []
        for side in (0, 1):
            for s_in in (LY.SLOT_R0, math.sqrt(R * R - (w / 2) ** 2)):
                zt = LY.ZD + (rise_lip if s_in > LY.SLOT_R0 else 0.0)
                for off, z in ((w / 2, z0), (w / 2, zt - ch), (wt / 2, zt)):
                    p = edge(s_in, off, side)
                    if s_in > LY.SLOT_R0:      # outer end on the rim circle
                        p = p / np.linalg.norm(p) * R
                    pts.append((p[0], p[1], z))
        for f in (0.25, 0.5, 0.75):             # rim arc
            c = R * u(a + (b - a) * f)
            pts += [(c[0], c[1], z0), (c[0], c[1], LY.ZD + rise_lip)]
        X.hull(pts, 'disc', DISC_RGBA, 'disc')
        # notch zone (rn .. SLOT_R0) between the slot ends, cone top
        pts = []
        for side in (0, 1):
            for s in (rn, LY.SLOT_R0):
                p = edge(s, w / 2, side)
                pts += [(p[0], p[1], z0), (p[0], p[1], cone_z(np.linalg.norm(p)))]
        X.hull(pts, 'disc', DISC_RGBA, 'disc')
        # cone sector FLANGE_R .. rn
        pts = []
        for f in (0.0, 0.5, 1.0):
            for r in (LY.FLANGE_R, rn):
                p = r * u(a + 15.0 * f)
                pts += [(p[0], p[1], z0), (p[0], p[1], cone_z(r))]
        X.hull(pts, 'disc', DISC_RGBA, 'disc')
    X._add('disc', '<geom type="cylinder" size="%.6f %.6f" pos="0 0 %.6f" rgba="%s"/>' % (
        LY.FLANGE_R * MM, (LY.DISC_T + RISE) / 2 * MM, (z0 + (LY.DISC_T + RISE) / 2) * MM, DISC_RGBA), 'disc')


def cam_ribbon_tris(r0=43.0, r1=49.0, thick=3.0, pad_h=2.0, step=1.0):
    """triangles (mm, lane frame) of the stationary cam under the pads (pads mode, display only):
    its top follows the floor profile minus the pad thickness"""
    th = np.arange(-LY.HOPPER_HALF, 360.0 - LY.HOPPER_HALF + 1e-9, step)
    top = np.array([LY.ZD - LY.floor_depth(t) - pad_h for t in th])
    tris = []
    for i in range(len(th) - 1):
        a0, a1 = th[i], th[i + 1]
        za, zb = top[i], top[i + 1]
        p = [r0 * u(a0), r1 * u(a0), r1 * u(a1), r0 * u(a1)]
        T = [(p[0][0], p[0][1], za), (p[1][0], p[1][1], za), (p[2][0], p[2][1], zb), (p[3][0], p[3][1], zb)]
        B = [(x, y, z - thick) for x, y, z in T]
        quads = [(T[0], T[1], T[2], T[3]), (B[3], B[2], B[1], B[0]), (T[1], B[1], B[2], T[2]), (T[3], B[3], B[0], T[0])]
        for q in quads:
            tris += [q[0], q[1], q[2], q[0], q[2], q[3]]
    return np.array(tris, float)

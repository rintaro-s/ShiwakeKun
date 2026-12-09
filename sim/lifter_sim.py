"""Stage A of the whole-machine physics chain (MuJoCo): hopper -> stair lifter -> rail entry.

Geometry follows fusion/layout.py + fusion/part_main.py (hopper(), _fixed_full(),
lifter_moving()) and the entry end of part_separator.rail_half():
  * hopper: sloped floor (34 deg, down towards the lifter), back / side walls and
    the two funnel wedges that narrow the outlet to the comb width
  * fixed comb: N_PAIRS plates (PLATE_T thick, CLEAR each side), tops at
    ZB + (i+1)*STEP_H with the LIP_TILT slope, last plate tipped towards the rail,
    side walls
  * moving comb: N_PAIRS plates, ONE kinematic body on a slide joint whose height
    follows shaft.lifter_dz(t) exactly (heavy body, gravity compensated, position
    and velocity re-imposed every few ms)
  * separator rail entry section (V groove + 3 mm slot, start wall, front fence)
Screws are free bodies (head cylinder + shank capsule, steel).  N mixed screws are
dropped into the hopper at t = 0.  A screw is handed to stage B (rail_sim) when it
has completely left the top plate (its whole axis is past y = LIFT_Y1) above the
rail: it is written to sim/chain/lifter_out.json and parked.  Screws that leave the
machine anywhere else are counted as lost.

Coordinates in the simulation are SI metres, CAD world (x along the rail, y depth,
z up).  Recording / chain files use CAD world millimetres.

usage:
  python lifter_sim.py                          # CAD geometry, 60 screws, 120 s
  python lifter_sim.py --n 60 --seed 1 --duration 120
  python lifter_sim.py --fwd-fix                # CAD-change variant (see --help)
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(ROOT, 'fusion'))
sys.path.insert(0, HERE)
import layout as LY  # noqa: E402
import shaft  # noqa: E402
from simrec import Recorder  # noqa: E402

MM = 1e-3

# ---- screw population ---------------------------------------------------------------
MIX = [('M2', 0.06), ('M3', 0.26), ('M4', 0.23), ('M5', 0.21), ('M6', 0.20), ('X', 0.04)]
LENGTHS = [6, 8, 10, 12, 16, 20, 25, 30, 35, 40, 45, 50]
X_SIZE = {'head_d': 13.0, 'head_h': 6.0, 'shank_d': 8.0, 'L': 20.0}


def screw_dims(m):
    if m == 'X':
        return X_SIZE['head_d'], X_SIZE['head_h'], X_SIZE['shank_d']
    return LY.HEAD_D[m], LY.HEAD_H[m], LY.SHANK_D[m]


def make_population(n, rng):
    """largest-remainder counts for the mix, shuffled; random lengths"""
    raw = [(m, p * n) for m, p in MIX]
    cnt = {m: int(math.floor(v)) for m, v in raw}
    rest = n - sum(cnt.values())
    for m, v in sorted(raw, key=lambda mv: -(mv[1] - math.floor(mv[1])))[:rest]:
        cnt[m] += 1
    ms = [m for m, _ in MIX for _ in range(cnt[m])]
    rng.shuffle(ms)
    out = []
    for gid, m in enumerate(ms):
        if m == 'X':
            L = X_SIZE['L']
        else:
            L = float(rng.choice([v for v in LENGTHS if m != 'M2' or v <= 20]))
        hd, hh, sd = screw_dims(m)
        out.append({'gid': gid, 'm': m, 'L': L, 'head_d': hd, 'head_h': hh, 'shank_d': sd})
    return out


# ---- geometry (mm in, metres out) --------------------------------------------------
C_HOP, C_FIX, C_COMB, C_RAIL = '0.78 0.78 0.78 1', '0.30 0.30 0.32 1', '0.16 0.67 0.27 1', '0.16 0.35 0.82 1'


class Geo:
    """collects convex geoms per group: 'hopper', 'fixed', 'rail' (world) and 'comb' (comb frame)"""

    def __init__(self):
        self.assets = []
        self.groups = {'hopper': [], 'fixed': [], 'rail': [], 'comb': []}
        self.k = 0

    def _name(self, group):
        self.k += 1
        return '%s_%d' % (group, self.k)

    def hull(self, group, pts, rgba):
        n = self._name(group)
        self.assets.append('<mesh name="%s" vertex="%s"/>' % (n, ' '.join('%.7f' % (c * MM) for p in pts for c in p)))
        self.groups[group].append('<geom name="%s" type="mesh" mesh="%s" rgba="%s"/>' % (n, n, rgba))

    def box(self, group, x0, y0, z0, x1, y1, z1, rgba):
        n = self._name(group)
        c = [(x0 + x1) / 2 * MM, (y0 + y1) / 2 * MM, (z0 + z1) / 2 * MM]
        s = [abs(x1 - x0) / 2 * MM, abs(y1 - y0) / 2 * MM, abs(z1 - z0) / 2 * MM]
        self.groups[group].append('<geom name="%s" type="box" pos="%.7f %.7f %.7f" size="%.7f %.7f %.7f" rgba="%s"/>'
                                  % (n, c[0], c[1], c[2], s[0], s[1], s[2], rgba))

    def prism_x(self, group, poly_yz, x0, x1, rgba):
        self.hull(group, [(x, y, z) for x in (x0, x1) for (y, z) in poly_yz], rgba)

    def prism_z(self, group, poly_xy, z0, z1, rgba):
        self.hull(group, [(x, y, z) for z in (z0, z1) for (x, y) in poly_xy], rgba)


def plate_top(y0, y1, zt, tilt):
    """(y,z) of the top edge corners.  tilt > 0: CAD (low edge at -Y, i.e. towards the
    hopper), tilt < 0: mirrored (low edge at +Y, towards the rail).  zt = high edge."""
    if tilt >= 0:
        return (y0, zt - tilt), (y1, zt)
    return (y0, zt), (y1, zt + tilt)


def build_geometry(args):
    G = Geo()
    T = 3.0
    HX0, HX1 = LY.LIFT_X0 - 10.0, LY.LIFT_X1 + 30.0
    HY0, HY1 = LY.LIFT_Y0 - LY.HOPPER_D, LY.LIFT_Y0 - 1.0
    H_BOT, H_TOP = LY.ZB - 10.0, LY.RAIL_Z0 + 10.0
    # ---- hopper (part_main.hopper): floor line (HY0+T, ZB+80) -> (HY1+1, ZB+1)
    ya, za, yb, zb = HY0 + T, LY.ZB + 80.0, HY1 + 1.0, LY.ZB + 1.0
    zf = lambda y: za + (zb - za) * (y - ya) / (yb - ya)  # noqa: E731
    G.prism_x('hopper', [(HY0, zf(HY0)), (HY1, zf(HY1)), (HY1, H_BOT), (HY0, H_BOT)], HX0, HX1, C_HOP)
    G.box('hopper', HX0, HY0, H_BOT, HX1, HY0 + T, H_TOP, C_HOP)                       # back wall
    G.box('hopper', HX0, HY0, H_BOT, HX0 + T, HY1, H_TOP, C_HOP)                       # side walls
    G.box('hopper', HX1 - T, HY0, H_BOT, HX1, HY1, H_TOP, C_HOP)
    G.prism_z('hopper', [(HX0 + T, HY1 - 40), (LY.LIFT_X0 + LY.CLEAR, HY1), (HX0 + T, HY1)], H_BOT, H_TOP, C_HOP)
    G.prism_z('hopper', [(HX1 - T, HY1 - 90), (HX1 - T, HY1), (LY.LIFT_X1 - LY.CLEAR, HY1)], H_BOT, H_TOP, C_HOP)
    # ---- fixed comb (part_main._fixed_full): side walls + plates
    y0w, y1w, top = LY.LIFT_Y0 - 1.0, LY.LIFT_Y1, LY.RAIL_Z0 + 10.0
    G.box('fixed', LY.LIFT_X0 - 6, y0w, LY.ZB - 8, LY.LIFT_X0, y1w, top, C_FIX)
    G.box('fixed', LY.LIFT_X1, y0w, LY.ZB - 8, LY.LIFT_X1 + 6, y1w, top, C_FIX)
    depth = LY.STEP_H + 14.0 + abs(args.drop)
    for i in range(LY.N_PAIRS):
        fy0 = LY.LIFT_Y0 + (2 * i + 1) * LY.PLATE_T + LY.CLEAR
        fy1 = fy0 + LY.PLATE_T - 2 * LY.CLEAR
        ztop = LY.ZB + (i + 1) * LY.STEP_H
        if i < LY.N_PAIRS - 1:
            (pa, pb) = plate_top(fy0, fy1, ztop, args.tilt)
        else:          # last plate tips screws forward onto the separator rail
            pa, pb = (fy0, ztop), (fy1, ztop - 4.0)
        zbot = ztop - depth
        G.prism_x('fixed', [(fy0, zbot), (fy1, zbot), pb, pa], LY.LIFT_X0 - 0.5, LY.LIFT_X1 + 0.5, C_FIX)
    # ---- moving comb (part_main.lifter_moving), comb frame = world with the comb down
    for i in range(LY.N_PAIRS):
        my0 = LY.LIFT_Y0 + 2 * i * LY.PLATE_T + LY.CLEAR
        my1 = my0 + LY.PLATE_T - 2 * LY.CLEAR
        ztop = LY.ZB + i * LY.STEP_H - args.drop
        pa, pb = plate_top(my0, my1, ztop, args.tilt)
        zbot = ztop - depth
        G.prism_x('comb', [(my0, zbot), (my1, zbot), pb, pa], LY.LIFT_X0 + LY.CLEAR, LY.LIFT_X1 - LY.CLEAR, C_COMB)
    # ---- separator rail, entry section (part_separator.rail_half(0, ..)), rail frame
    #      (s along the rail, lips at z = 0) rotated by RAIL_SLOPE_DEG about +Y, lifted to RAIL_Z0
    ca, sa = math.cos(math.radians(LY.RAIL_SLOPE_DEG)), math.sin(math.radians(LY.RAIL_SLOPE_DEG))

    def rw(s, y, z):
        return (s * ca + z * sa, y, -s * sa + z * ca + LY.RAIL_Z0)

    h, w, RB = LY.RAIL_HALF_W, LY.section('entry')[3] / 2.0, -16.0
    vh, vd = 12.0, 6.0
    s1 = (LY.section('entry')[2] + 10.0) / ca
    vz = lambda yy: -vd + vd * abs(yy) / vh  # noqa: E731
    # V groove (half width 12 at the lips, 6 deep) with the 3 mm slot; front fence y 11..14 up to +16
    left = [(-h, RB), (-w, RB), (-w, vz(w)), (-vh, 0.0), (-h, 0.0)]
    right = [(w, RB), (h - 3.0, RB), (h - 3.0, vz(h - 3.0)), (w, vz(w))]
    fence = [(h - 3.0, RB), (h, RB), (h, 16.0), (h - 3.0, 16.0)]
    for poly in (left, right, fence):
        G.hull('rail', [rw(s, y, z) for s in (0.0, s1) for (y, z) in poly], C_RAIL)
    G.hull('rail', [rw(s, y, z) for s in (0.0, 3.0) for y in (-h, h) for z in (vz(0) - 0.0, 16.0)], C_RAIL)  # start wall
    return G


# ---- screws ---------------------------------------------------------------------------
def screw_xml(s, park):
    hd, hh, sd, L = s['head_d'], s['head_h'], s['shank_d'], s['L']
    r = sd / 2.0
    i = s['gid']
    return ('<body name="s%d" pos="%.4f %.4f %.4f"><freejoint/>'
            '<geom name="s%dh" type="cylinder" size="%.6f %.6f" pos="0 0 %.6f" density="7850" rgba="0.22 0.22 0.26 1"/>'
            '<geom name="s%dk" type="capsule" size="%.6f" fromto="0 0 0 0 0 %.6f" density="7850" rgba="0.62 0.62 0.66 1"/>'
            '</body>') % (i, park[0], park[1], park[2], i, hd / 2 * MM, hh / 2 * MM, hh / 2 * MM, i, r * MM, -(L - r) * MM)


def quat_to_zaxis(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=1)


def quat_rotate(q, v):
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R @ v


def random_quat(rng):
    u1, u2, u3 = rng.random(), rng.random(), rng.random()
    return np.array([math.sqrt(1 - u1) * math.sin(2 * math.pi * u2), math.sqrt(1 - u1) * math.cos(2 * math.pi * u2),
                     math.sqrt(u1) * math.sin(2 * math.pi * u3), math.sqrt(u1) * math.cos(2 * math.pi * u3)])


def seg_dist(p1, q1, p2, q2):
    """closest distance between segments p1q1 and p2q2"""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    c, b = d1 @ r, d1 @ d2
    den = a * e - b * b
    s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-12 else 0.0
    t = (b * s + f) / e
    if t < 0:
        t, s = 0.0, np.clip(-c / a, 0, 1)
    elif t > 1:
        t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return np.linalg.norm(p1 + d1 * s - (p2 + d2 * t))


def initial_poses(screws, rng):
    """collision-free random poses inside the hopper volume, above the floor (mm)"""
    HX0, HX1 = LY.LIFT_X0 - 10.0 + 3.0, LY.LIFT_X1 + 30.0 - 3.0
    HY0, HY1 = LY.LIFT_Y0 - LY.HOPPER_D + 3.0, LY.LIFT_Y0 - 1.0
    ya, za, yb, zb = HY0, LY.ZB + 80.0, HY1 + 1.0, LY.ZB + 1.0
    zf = lambda y: za + (zb - za) * (y - ya) / (yb - ya)  # noqa: E731
    # funnel wedges: interior side of the lines (x,y) P -> Q, as (point, inward unit normal)
    planes = []
    for P, Q, inside in (((LY.LIFT_X0 - 7.0, HY1 - 40), (LY.LIFT_X0 + LY.CLEAR, HY1), (40.0, -200.0)),
                         ((LY.LIFT_X1 + 27.0, HY1 - 90), (LY.LIFT_X1 - LY.CLEAR, HY1), (40.0, -200.0))):
        P, Q, I = np.array(P), np.array(Q), np.array(inside)
        n = np.array([-(Q - P)[1], (Q - P)[0]])
        n /= np.linalg.norm(n)
        if (I - P) @ n < 0:
            n = -n
        planes.append((P, n))
    placed = []
    for s in screws:
        rad = s['head_d'] / 2 + 0.8
        for attempt in range(20000):
            q = random_quat(rng)
            ax = quat_rotate(q, np.array([0.0, 0.0, 1.0]))
            p = np.array([rng.uniform(HX0, HX1), rng.uniform(HY0 + 3, HY1 - 4), rng.uniform(230.0, 420.0 + attempt * 0.02)])
            a, b = p + ax * s['head_h'], p - ax * s['L']
            lo, hi = np.minimum(a, b) - rad, np.maximum(a, b) + rad
            if lo[0] < HX0 or hi[0] > HX1 or lo[1] < HY0 or hi[1] > HY1 - 2:
                continue
            if min(a[2] - zf(a[1]), b[2] - zf(b[1])) < rad + 3:
                continue
            if any((e[:2] - P) @ n < rad + 1 for P, n in planes for e in (a, b)):
                continue
            if any(seg_dist(a, b, a2, b2) < rad + r2 for a2, b2, r2 in placed):
                continue
            placed.append((a, b, rad))
            s['init'] = (p, q)
            break
        else:
            raise RuntimeError('could not place screw %d' % s['gid'])


# ---- model ----------------------------------------------------------------------------
def build_model(args, screws):
    G = build_geometry(args)
    dt = args.dt_drop if args.t_drop > 0 else args.dt
    park = [(2.0 + 0.05 * s['gid'], 0.0, -1.0) for s in screws]
    stat = ''.join(g.replace('<geom ', '<geom contype="1" conaffinity="0" ')
                   for grp in ('hopper', 'fixed', 'rail') for g in G.groups[grp])
    comb = ''.join(g.replace('<geom ', '<geom contype="2" conaffinity="0" ') for g in G.groups['comb'])
    flags = '<flag multiccd="%s"%s%s/>' % ('enable' if args.multiccd else 'disable', ' island="enable"' if args.island else '',
                                         ' nativeccd="enable"' if args.nativeccd else '')
    xml = f'''<mujoco model="lifter">
  <option timestep="{dt}" gravity="0 0 -9.81" integrator="implicitfast" solver="{args.solver}" cone="{args.cone}" impratio="{args.impratio}"
          iterations="{args.iters}" ls_iterations="{max(6, args.iters // 2)}" tolerance="{args.tol}">{flags}</option>
  <size memory="{args.memory}M"/>
  <default><geom friction="{args.mu} 0.005 0.0001" condim="{args.condim}" solref="{2.5 * dt} 1" solimp="0.97 0.995 0.0002"
                  contype="4" conaffinity="7"/></default>
  <asset>{''.join(G.assets)}</asset>
  <worldbody>
    {stat}
    <body name="comb" pos="0 0 0" gravcomp="1">
      <joint name="lift" type="slide" axis="0 0 1"/>
      <inertial pos="{(LY.LIFT_X0 + LY.LIFT_X1) / 2 * MM} {(LY.LIFT_Y0 + LY.LIFT_Y1) / 2 * MM} {LY.ZB * MM}" mass="200" diaginertia="1 1 1"/>
      {comb}
    </body>
    {''.join(screw_xml(s, park[s['gid']]) for s in screws)}
  </worldbody>
</mujoco>'''
    model = mujoco.MjModel.from_xml_string(xml)
    return model, G


def comb_dz(t, args):
    """comb height offset (m) relative to its modelled (down) position"""
    return shaft.lifter_dz(t) * args.stroke / (2.0 * LY.CRANK_R) * MM


# ---- main -----------------------------------------------------------------------------
def probe_population():
    """one screw lying along X on each fixed plate F0..F7 (the hopper stays empty)"""
    kinds = [('M3', 20), ('M4', 25), ('M5', 16), ('M6', 30), ('M2', 12), ('M3', 40), ('M4', 10), ('M5', 35)]
    out = []
    for i in range(LY.N_PAIRS - 1):
        m, L = kinds[i % len(kinds)]
        hd, hh, sd = screw_dims(m)
        fy0 = LY.LIFT_Y0 + (2 * i + 1) * LY.PLATE_T + LY.CLEAR
        ytop = fy0 + LY.PLATE_T / 2 - LY.CLEAR
        x0 = (LY.LIFT_X0 + LY.LIFT_X1) / 2 + (L - hh) / 2
        p = np.array([x0, ytop, LY.ZB + (i + 1) * LY.STEP_H + hd / 2 + 0.5])
        q = np.array([math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0])     # head towards +X
        out.append({'gid': i, 'm': m, 'L': float(L), 'head_d': hd, 'head_h': hh, 'shank_d': sd, 'init': (p, q)})
    return out


def run(args):
    rng = random.Random(args.seed)
    if args.probe:
        screws = probe_population()
    else:
        screws = make_population(args.n, rng)
        initial_poses(screws, rng)
    model, G = build_model(args, screws)
    data = mujoco.MjData(model)
    N = len(screws)
    comb_b = model.body('comb').id
    cq = model.jnt_qposadr[model.joint('lift').id]
    cv = model.jnt_dofadr[model.joint('lift').id]
    bid = np.array([model.body('s%d' % i).id for i in range(N)])
    qadr = np.array([model.jnt_qposadr[model.body_jntadr[b]] for b in bid])
    vadr = np.array([model.jnt_dofadr[model.body_jntadr[b]] for b in bid])
    qpos_idx = qadr[:, None] + np.arange(7)[None, :]
    qvel_idx = vadr[:, None] + np.arange(6)[None, :]
    gids = [[model.geom('s%dh' % i).id, model.geom('s%dk' % i).id] for i in range(N)]
    Ls = np.array([s['L'] for s in screws]) * MM
    HHs = np.array([s['head_h'] for s in screws]) * MM
    mass = np.array([model.body_subtreemass[b] for b in bid])
    for s in screws:
        p, q = s['init']
        a = qadr[s['gid']]
        data.qpos[a:a + 3] = p * MM
        data.qpos[a + 3:a + 7] = q
    data.qpos[cq] = comb_dz(0.0, args)
    mujoco.mj_forward(model, data)

    # recorder
    rec = Recorder('lifter', fps=args.fps)
    grp_ids = {g: [i for i in range(model.ngeom) if (model.geom(i).name or '').startswith(g + '_')]
               for g in ('hopper', 'fixed', 'rail', 'comb')}
    rec.add_body_from_geoms(model, 'hopper', grp_ids['hopper'], moving=False, rgba=[0.78, 0.78, 0.78, 1])
    rec.add_body_from_geoms(model, 'lifter_fixed', grp_ids['fixed'], moving=False, rgba=[0.3, 0.3, 0.32, 1])
    rec.add_body_from_geoms(model, 'rail_entry', grp_ids['rail'], moving=False, rgba=[0.16, 0.35, 0.82, 1])
    rec.add_body_from_geoms(model, 'comb', grp_ids['comb'], moving=True, body_id=comb_b, rgba=[0.16, 0.67, 0.27, 1])
    for s in screws:
        rec.add_screw(s['gid'], s['m'], s['L'], s['head_d'], s['head_h'], s['shank_d'])

    state = np.zeros(N, int)          # 0 active, 1 handed to the rail, 2 lost
    t_out = np.full(N, np.nan)
    maxp = np.full(N, -1)             # furthest plate index reached (0 = M0, 1 = F0, ... 17 = F8)
    out = []
    lost = []
    phase_main = args.t_drop <= 0

    def set_dt(dt_):
        model.opt.timestep = dt_
        model.geom_solref[:, 0] = 2.5 * dt_          # stiff contacts: time constant 2.5 dt
        return dt_, max(1, int(round(args.chunk / dt_)))
    dt, k = set_dt(model.opt.timestep)
    n_blow = 0
    ymin_hand = LY.LIFT_Y1 * MM
    wall0 = time.time()
    next_print = args.print_every
    comb_fmax = 0.0
    log = []
    track = []                        # (t, location per screw): plate index, -1 hopper, 98 rail, 99 lost

    def park(i):
        for g in gids[i]:
            model.geom_contype[g] = 0
            model.geom_conaffinity[g] = 0
        model.body_gravcomp[bid[i]] = 1.0
        a = qadr[i]
        data.qpos[a:a + 3] = [2.0 + 0.05 * i, 0.5, -1.0]
        data.qpos[a + 3:a + 7] = [1, 0, 0, 0]
        data.qvel[vadr[i]:vadr[i] + 6] = 0

    while data.time < args.duration - 1e-9:
        t = data.time
        if not phase_main and t >= args.t_drop - 1e-9:
            dt, k = set_dt(args.dt)
            phase_main = True
        # kinematic comb: exact position now, mean velocity over the coming chunk
        data.qpos[cq] = comb_dz(t, args)
        data.qvel[cv] = (comb_dz(t + k * dt, args) - comb_dz(t, args)) / (k * dt)
        mujoco.mj_step(model, data, nstep=k)
        t = data.time
        act = np.nonzero(state == 0)[0]
        if len(act):
            q = data.qpos[qpos_idx[act]]
            p, quat = q[:, :3], q[:, 3:7]
            ax = quat_to_zaxis(quat)
            head = p + ax * HHs[act, None]
            tip = p - ax * Ls[act, None]
            ymin = np.minimum(np.minimum(head[:, 1], tip[:, 1]), p[:, 1])
            com = (head + tip) / 2
            # plate index along the staircase
            pi = np.floor((com[:, 1] / MM - LY.LIFT_Y0) / LY.PLATE_T).astype(int)
            inlift = (com[:, 1] / MM > LY.LIFT_Y0 - 1) & (com[:, 2] / MM > LY.ZB - 12)
            pi = np.where(inlift, np.clip(pi, 0, 2 * LY.N_PAIRS - 1), -1)
            maxp[act] = np.maximum(maxp[act], pi)
            hand = (ymin > ymin_hand) & (p[:, 2] > (LY.RAIL_Z0 - 80.0) * MM)
            # numerical blow-up guard: nothing in this machine moves faster than ~2 m/s (free fall)
            vmax = np.abs(data.qvel[qvel_idx[act][:, :3]]).max(axis=1)
            blow = vmax > 4.0
            out_box = ((p[:, 2] < (LY.ZB - 60.0) * MM) | (p[:, 0] < -0.04) | (p[:, 0] > 0.15) |
                       (p[:, 1] < -0.30) | (p[:, 1] > 0.05))
            for j in np.nonzero(hand | out_box | blow)[0]:
                i = act[j]
                if blow[j]:
                    state[i] = 3
                    n_blow += 1
                    print(f'  WARNING t={t:.3f}: screw {i} ({screws[i]["m"]}x{screws[i]["L"]:g}) exceeded 4 m/s at '
                          f'{np.round(p[j] / MM, 1).tolist()} -> numerical blow-up, removed', flush=True)
                    rec.event(t, i, 'removed', 'blowup')
                elif hand[j]:
                    v = data.qvel[qvel_idx[i]]
                    s = screws[i]
                    wq = quat[j]
                    out.append({'gid': int(i), 'm': s['m'], 'L': s['L'], 't': round(t, 4),
                                'pos': [round(float(c) / MM, 3) for c in p[j]],
                                'vel': [round(float(c) / MM, 2) for c in v[:3]],
                                'quat': [round(float(c), 6) for c in wq],
                                'angvel': [round(float(c), 4) for c in quat_rotate(wq, v[3:6])],
                                'head_d': s['head_d'], 'head_h': s['head_h'], 'shank_d': s['shank_d']})
                    state[i] = 1
                    rec.event(t, i, 'rail_entry', s['m'])
                else:
                    state[i] = 2
                    lost.append((int(i), round(t, 3), [round(float(c) / MM, 1) for c in p[j]]))
                    rec.event(t, i, 'lost', screws[i]['m'])
                t_out[i] = t
                park(i)
        # frame
        if t + 1e-9 >= len(rec.frames) / rec.fps:
            act = np.nonzero(state == 0)[0]
            q = data.qpos[qpos_idx[act]]
            rec.maybe_frame(data, t, {int(i): (q[j, :3] / MM, q[j, 3:7]) for j, i in enumerate(act)})
        if args.diag and int(t / 0.1) != int((t - k * dt) / 0.1):
            f6 = np.zeros(6)
            fz = 0.0
            for c in range(data.ncon):
                con = data.contact[c]
                if model.geom_bodyid[con.geom1] == comb_b or model.geom_bodyid[con.geom2] == comb_b:
                    mujoco.mj_contactForce(model, data, c, f6)
                    fz += abs(f6[0])
            comb_fmax = max(comb_fmax, fz)
        if int(t / 0.25) != int((t - k * dt) / 0.25):
            loc = np.where(state == 1, 98, np.where(state >= 2, 99, -1))
            act = np.nonzero(state == 0)[0]
            loc[act] = _where(data, qpos_idx[act], Ls[act], HHs[act])
            track.append((round(t, 2), loc.copy()))
        if args.trace and int(t / args.trace) != int((t - k * dt) / args.trace):
            act = np.nonzero(state == 0)[0]
            q = data.qpos[qpos_idx[act]]
            ax = quat_to_zaxis(q[:, 3:7])
            com = q[:, :3] + ax * (HHs[act] - Ls[act])[:, None] / 2
            sel = np.nonzero(com[:, 1] / MM > LY.LIFT_Y0 - 3)[0]
            print(f'  t={t:6.2f} comb+{data.qpos[cq] / MM:5.1f}: ' + '  '.join(
                f'{screws[act[j]]["m"]}x{screws[act[j]]["L"]:g}#{act[j]} {plate_name(int(np.floor((com[j, 1] / MM - LY.LIFT_Y0) / LY.PLATE_T)))} '
                f'y{com[j, 1] / MM:.0f} z{com[j, 2] / MM:.0f} ax{np.degrees(np.arccos(min(1, abs(ax[j, 0])))):.0f}'
                for j in sel), flush=True)
        if t >= next_print - 1e-9:
            next_print += args.print_every
            act = np.nonzero(state == 0)[0]
            cur = _where(data, qpos_idx[act], Ls[act], HHs[act])
            hist = np.bincount(cur + 1, minlength=2 * LY.N_PAIRS + 1)
            el = time.time() - wall0
            line = (f't={t:6.1f}s  rail {int((state == 1).sum()):3d}  lost {int((state == 2).sum()):2d}  '
                    f'hopper {hist[0]:2d}  plates[M0 F0 M1 F1 ..] {" ".join(str(c) for c in hist[1:])}  '
                    f'ncon {data.ncon}  speed {t / el:.2f}x')
            print(line, flush=True)
            log.append(line)
    wall = time.time() - wall0

    # ---- outputs
    act = np.nonzero(state == 0)[0]
    cur = _where(data, qpos_idx[act], Ls[act], HHs[act]) if len(act) else np.zeros(0, int)
    chain_path = args.chain or os.path.join(HERE, 'chain', 'lifter_out.json')
    rec_path = args.record or os.path.join(ROOT, 'viewer', 'simdata', 'lifter.json')
    if not args.no_write:
        os.makedirs(os.path.dirname(chain_path), exist_ok=True)
        with open(chain_path, 'w') as f:
            json.dump(out, f, indent=None, separators=(',', ':'))
        os.makedirs(os.path.dirname(rec_path), exist_ok=True)
        rec.save(rec_path, extra={'duration': round(float(data.time), 3), 'params': _params(args),
                                  'summary': {'rail': int((state == 1).sum()), 'lost': int((state == 2).sum()),
                                              'blowup': int((state == 3).sum()),
                                              'remaining': int(len(act))}})
    summary(args, screws, state, t_out, maxp, act, cur, lost, data.time, wall, comb_fmax, chain_path, rec_path)
    if args.probe:
        cols, seen = [], set()
        for tt, loc in track:
            h = round(tt * 2) / 2
            if abs(tt - h) < 0.03 and h not in seen:
                seen.add(h)
                cols.append((h, loc))
        print('probe: location every 0.5 s (comb at the top at t = 0, 2, 4 ..; at the bottom at t = 1, 3, ..)')
        print('  t:      ' + ' '.join('%5.1f' % h for h, _ in cols))
        for i, s in enumerate(screws):
            print(f'  {s["m"]}x{s["L"]:<3g} ' + ' '.join('%5s' % ('rail' if loc[i] == 98 else 'lost' if loc[i] == 99 else plate_name(loc[i]))
                                                   for _, loc in cols))
    return out


def _where(data, qidx, Ls, HHs):
    """current location: -1 hopper, 0..17 plate index (M0, F0, M1, F1, ...)"""
    if len(qidx) == 0:
        return np.zeros(0, int)
    q = data.qpos[qidx]
    ax = quat_to_zaxis(q[:, 3:7])
    com = q[:, :3] + ax * (HHs - Ls)[:, None] / 2
    pi = np.floor((com[:, 1] / MM - LY.LIFT_Y0) / LY.PLATE_T).astype(int)
    return np.where(com[:, 1] / MM > LY.LIFT_Y0 - 1, np.clip(pi, 0, 2 * LY.N_PAIRS - 1), -1)


def _params(args):
    return {k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool))}


def plate_name(p):
    if p < 0:
        return 'hopper'
    return ('M%d' if p % 2 == 0 else 'F%d') % (p // 2)


def summary(args, screws, state, t_out, maxp, act, cur, lost, t_end, wall, comb_fmax, chain_path, rec_path):
    N = len(screws)
    n_rail = int((state == 1).sum())
    print()
    print(f'=== lifter_sim: {N} screws, seed {args.seed}, {t_end:.1f} s sim in {wall:.0f} s wall '
          f'({t_end / max(wall, 1e-9):.2f}x real time; {args.solver}, dt {args.dt_drop:g} until t={args.t_drop:g} s then {args.dt:g})')
    print(f'geometry: tilt {args.tilt:+.2f} mm ({"CAD: low edge towards hopper" if args.tilt >= 0 else "mirrored: low edge towards rail"}), '
          f'stroke {args.stroke:.2f} mm, moving plates lowered {args.drop:.2f} mm, mu {args.mu}')
    if n_rail:
        ts = np.sort(t_out[state == 1])
        rate_all = n_rail / t_end * 60.0
        rate_ss = (n_rail - 1) / max(ts[-1] - ts[0], 1e-9) * 60.0 if n_rail > 1 else float('nan')
        print(f'reached rail: {n_rail}/{N}   first at {ts[0]:.1f} s, last at {ts[-1]:.1f} s   '
              f'rate {rate_all:.1f}/min over the run, {rate_ss:.1f}/min between first and last')
    else:
        print(f'reached rail: 0/{N}')
    if (state == 3).any():
        print(f'NUMERICAL BLOW-UPS (removed, not physical): {int((state == 3).sum())}')
    print(f'lost: {int((state == 2).sum())}   still in machine: {len(act)} '
          f'(hopper {int((cur < 0).sum())}, on lifter plates {int((cur >= 0).sum())})')
    if len(act):
        hist = {}
        for p in cur:
            hist[plate_name(p)] = hist.get(plate_name(p), 0) + 1
        print('  where now: ' + ', '.join(f'{k} {v}' for k, v in sorted(hist.items(), key=lambda kv: (kv[0] != 'hopper', kv[0][1:], kv[0][0]))))
    mh = {}
    for p in maxp:
        mh[int(p)] = mh.get(int(p), 0) + 1
    print('furthest plate ever reached (per screw): ' + ', '.join(f'{plate_name(p)}:{mh[p]}' for p in sorted(mh)))
    print(f'{"M":>3} {"n":>3} {"rail":>5} {"lost":>5} {"left":>5}  rail by length')
    for m, _ in MIX:
        idx = [s['gid'] for s in screws if s['m'] == m]
        if not idx:
            continue
        r = [screws[i]['L'] for i in idx if state[i] == 1]
        print(f'{m:>3} {len(idx):>3} {len(r):>5} {sum(state[i] == 2 for i in idx):>5} {sum(state[i] == 0 for i in idx):>5}  '
              + ' '.join('%g' % L for L in sorted(r)))
    if args.diag:
        print(f'max total normal force on the moving comb: {comb_fmax:.2f} N')
    if lost:
        print('lost: ' + '; '.join(f'gid {g} at t={t}s pos {p}' for g, t, p in lost[:10]))
    if not args.no_write:
        print('wrote', os.path.relpath(chain_path, ROOT), 'and', os.path.relpath(rec_path, ROOT))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n', type=int, default=60, help='number of screws dropped into the hopper')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--duration', type=float, default=120.0, help='global time to simulate (s)')
    ap.add_argument('--mu', type=float, default=0.35, help='friction coefficient (steel on PLA / steel)')
    ap.add_argument('--dt', type=float, default=1e-3, help='time step after the initial drop')
    ap.add_argument('--dt-drop', type=float, default=5e-4, help='time step while the screws fall into the hopper')
    ap.add_argument('--t-drop', type=float, default=1.0, help='length of the drop phase (s); 0: use --dt throughout')
    ap.add_argument('--chunk', type=float, default=0.005, help='sim time per mj_step(nstep=k) call (comb update, checks)')
    ap.add_argument('--tilt', type=float, default=LY.LIP_TILT,
                    help='plate top slope across the plate (mm). >0: CAD (low edge towards the hopper), '
                         '<0: mirrored (low edge towards the rail)')
    ap.add_argument('--stroke', type=float, default=2 * LY.CRANK_R,
                    help='comb stroke (mm); != 2*CRANK_R scales shaft.lifter_dz (= a CAD change of CRANK_R)')
    ap.add_argument('--drop', type=float, default=0.0, help='lower all moving plates by this much (mm, CAD change)')
    ap.add_argument('--fwd-fix', action='store_true',
                    help='CAD-change variant: mirrored tilt, stroke = STEP_H + 2*(tilt + 0.5), plates lowered tilt + 0.5')
    ap.add_argument('--margin', type=float, default=0.5, help='overtravel margin per transfer for --fwd-fix (mm)')
    ap.add_argument('--solver', default='Newton', choices=['Newton', 'PGS', 'CG'])
    ap.add_argument('--multiccd', type=int, default=1)
    ap.add_argument('--cone', default='pyramidal')
    ap.add_argument('--impratio', type=float, default=1.0)
    ap.add_argument('--condim', type=int, default=3)
    ap.add_argument('--iters', type=int, default=30)
    ap.add_argument('--tol', type=float, default=1e-6)
    ap.add_argument('--memory', type=int, default=64)
    ap.add_argument('--island', type=int, default=1)
    ap.add_argument('--nativeccd', type=int, default=1)
    ap.add_argument('--fps', type=float, default=30.0)
    ap.add_argument('--print-every', type=float, default=10.0)
    ap.add_argument('--probe', action='store_true',
                    help='diagnostic: empty hopper, one screw lying along X on each fixed plate F0..F7; prints where they go')
    ap.add_argument('--trace', type=float, default=0.0, help='print screws on the lifter every TRACE seconds')
    ap.add_argument('--diag', action='store_true', help='also measure the contact force on the comb')
    ap.add_argument('--chain', help='chain output path (default sim/chain/lifter_out.json)')
    ap.add_argument('--record', help='recording path (default viewer/simdata/lifter.json)')
    ap.add_argument('--no-write', action='store_true')
    args = ap.parse_args(argv)
    if args.fwd_fix:
        t = abs(args.tilt)
        args.tilt = -t
        args.drop = t + args.margin
        args.stroke = LY.STEP_H + 2 * (t + args.margin)
    return run(args)


if __name__ == '__main__':
    main()

"""Stage B physics: rail entry -> diameter separator rail -> chutes -> lane hoppers / cups.

Static MuJoCo model of fusion/part_separator.py (geometry in rail_geom.py, numbers
from fusion/layout.py).  DIN912 screws (head cylinder + chamfered shank, steel)
arrive at the rail entry at the times / poses given by stage A
(sim/chain/lifter_out.json), slide down the 15 deg V-groove rail, drop their
shank into the first slot wider than the shank, hang by the head and fall
through the first slot wider than the head into a collector + chute (M3..M6) or
a cup (M2, reject).  Nothing moves except the screws; the global time t is the
same as in every other stage (sim/shaft.py).

Output:
  sim/chain/rail_out.json   one entry per screw leaving a chute end (dest M3..M6)
                            or entering a cup (dest M2cup / reject)
  viewer/simdata/rail.json  screwsim-v2 recording (sim/simrec.py)

usage:
  python rail_sim.py --synthetic 60            # writes + uses sim/chain/rail_synth_in.json
  python rail_sim.py --in chain/lifter_out.json
  options: --mu 0.2 --dt 5e-4 --notch (CAD fix demo) --keep-stuck --no-record
"""
import argparse
import json
import math
import os
import random
import sys
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rail_geom as RG  # noqa: E402
from rail_geom import LY, SCREW_DIMS, EXPECT  # noqa: E402
import simrec  # noqa: E402

MM = 1e-3
STD_L = [6, 8, 10, 12, 16, 20, 25, 30, 35, 40, 45, 50]
MIX = [('M2', 6), ('M3', 26), ('M4', 23), ('M5', 21), ('M6', 20), ('X', 4)]
DISPLAY = [  # recorder bodies: (name, geometry groups, rgba)
    ('rail', ['rail'], (40 / 255, 90 / 255, 210 / 255, 1)),
    ('chutes', ['chute_M3', 'chute_M4', 'chute_M5', 'chute_M6'], (200 / 255, 200 / 255, 200 / 255, 1)),
    ('holders', ['hanger', 'holder_M2', 'holder_reject'], (60 / 255, 60 / 255, 60 / 255, 1)),
    ('cup_M2', ['cup_M2'], (240 / 255, 140 / 255, 30 / 255, 1)),
    ('cup_reject', ['cup_reject'], (220 / 255, 40 / 255, 40 / 255, 1)),
]


# ------------------------------------------------------------------ math helpers
def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def q_axis(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.r_[math.cos(ang / 2), axis * math.sin(ang / 2)]


def q_z_to(v):
    """quaternion rotating local +Z onto direction v"""
    v = np.asarray(v, float) / np.linalg.norm(v)
    z = np.array([0, 0, 1.0])
    c = float(z @ v)
    if c < -0.999999:
        return np.array([0, 1.0, 0, 0])
    ax = np.cross(z, v)
    q = np.r_[1 + c, ax]
    return q / np.linalg.norm(q)


def qmat(q):
    return simrec._quat_mat(q)


def seg_dist(p0, p1, q0, q1):
    """distance between segments p0-p1 and q0-q1"""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    c, b = d1 @ r, d1 @ d2
    den = a * e - b * b
    s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-12 else 0.0
    t = (b * s + f) / e if e > 1e-12 else 0.0
    if t < 0:
        t, s = 0.0, np.clip(-c / a, 0, 1)
    elif t > 1:
        t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return float(np.linalg.norm(p0 + d1 * s - q0 - d2 * t))


# ------------------------------------------------------------------ input
def synthetic_input(n, geo, seed=1, period=1.5, t0=2.0):
    """screws lying in the V-groove just past the start wall, axis along the rail"""
    rng = random.Random(seed)
    names, weights = zip(*MIX)
    d_rail = np.array([geo.cos, 0.0, -geo.sin])            # downhill along the rail (world)
    out = []
    for i in range(n):
        m = rng.choices(names, weights)[0]
        L = 20.0 if m == 'X' else float(rng.choice(STD_L))
        hd, hh, sd = SCREW_DIMS[m]
        head_down = rng.random() < 0.5                      # head towards +x (downhill)?
        s_min = 4.5 + rng.uniform(0.0, 5.0)                  # rear end of the screw (start wall at s < 3)
        s_org = s_min + (L if head_down else hh)
        zr = -RG.V_DEPTH + (hd / 2) / math.cos(math.atan2(RG.V_DEPTH, RG.V_HALF)) + 1.0
        y = rng.uniform(-0.5, 0.5)
        pos = np.array(geo.r2w(s_org, y, zr))
        axis = d_rail if head_down else -d_rail
        q = qmul(q_z_to(axis), q_axis((0, 0, 1), rng.uniform(0, 2 * math.pi)))
        q = qmul(q_axis((0, 0, 1), math.radians(rng.uniform(-3, 3))), q)     # small yaw
        q = qmul(q_axis((0, 1, 0), math.radians(rng.uniform(-2, 2))), q)     # small pitch
        v = d_rail * rng.uniform(0.0, 30.0) + np.array([0, rng.uniform(-5, 5), 0])
        t = t0 + i * period + rng.uniform(-0.3, 0.3)
        out.append({'gid': i, 'm': m, 'L': L, 't': round(t, 4), 'pos': [round(float(c), 3) for c in pos],
                    'vel': [round(float(c), 2) for c in v], 'quat': [round(float(c), 6) for c in q]})
    return out


def default_quat(e, geo, rng):
    """input without orientation: lying along the rail, random head direction"""
    d_rail = np.array([geo.cos, 0.0, -geo.sin])
    axis = d_rail if rng.random() < 0.5 else -d_rail
    return qmul(q_z_to(axis), q_axis((0, 0, 1), rng.uniform(0, 2 * math.pi)))


# ------------------------------------------------------------------ model
def shank_mesh(name, d, L, c=0.5, n=16):
    r = (d - 0.1) / 2
    v = []
    for k in range(n):
        a = 2 * math.pi * k / n
        v += [(r * math.cos(a), r * math.sin(a), 0), (r * math.cos(a), r * math.sin(a), -L + c),
              ((r - c) * math.cos(a), (r - c) * math.sin(a), -L)]
    return '<mesh name="%s" vertex="%s"/>' % (name, ' '.join('%.6f' % (q * MM) for p in v for q in p))


def build_xml(geo, screws, args):
    assets, statics = [], []
    for k, (g, P) in enumerate(geo.pieces):
        assets.append('<mesh name="p%d" vertex="%s"/>' % (k, ' '.join('%.6f' % (q * MM) for q in P.ravel())))
        statics.append('<geom name="p%d" type="mesh" mesh="p%d" contype="1" conaffinity="0" group="1"/>' % (k, k))
    shanks = {}
    bodies = []
    for i, s in enumerate(screws):
        hd, hh, sd = SCREW_DIMS[s['m']]
        key = 'sh_%s_%g' % (s['m'], s['L'])
        if key not in shanks:
            shanks[key] = shank_mesh(key, sd, s['L'])
        park = (3.0 + 0.05 * (i % 40), 3.0 + 0.05 * (i // 40), -2.0)
        bodies.append(
            '<body name="s%d" pos="%.3f %.3f %.3f" gravcomp="1"><freejoint/>'
            '<geom type="cylinder" size="%.5f %.5f" pos="0 0 %.5f" density="7850" contype="0" conaffinity="0" rgba="0.2 0.2 0.25 1"/>'
            '<geom type="mesh" mesh="%s" density="7850" contype="0" conaffinity="0" rgba="0.6 0.6 0.65 1"/>'
            '</body>' % (i, park[0], park[1], park[2], hd / 2 * MM, hh / 2 * MM, hh / 2 * MM, key))
    dt = args.dt
    return f'''<mujoco model="rail">
  <compiler angle="degree"/>
  <option timestep="{dt}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="3">
    <flag multiccd="enable"/>
  </option>
  <default><geom friction="{args.mu} 0.005 0.0001" condim="3" solref="{2.5 * dt} 1" solimp="0.97 0.995 0.0002"/></default>
  <asset>{''.join(assets)}{''.join(shanks.values())}</asset>
  <worldbody>
    {''.join(statics)}
    {''.join(bodies)}
  </worldbody>
</mujoco>'''


# ------------------------------------------------------------------ simulation
class RailSim:
    def __init__(self, screws, args):
        self.args = args
        self.geo = RG.Geometry(slope_deg=args.slope, z0=args.z0, notch=args.notch,
                               step_shift=args.step_shift, widths=args.widths)
        self.S = screws
        n = len(screws)
        t_build = time.time()
        self.model = mujoco.MjModel.from_xml_string(build_xml(self.geo, screws, args))
        self.data = mujoco.MjData(self.model)
        self.t_build = time.time() - t_build
        M = self.model
        self.bid = np.array([M.body('s%d' % i).id for i in range(n)], int)
        self.qadr = np.array([M.jnt_qposadr[M.body_jntadr[b]] for b in self.bid], int)
        self.vadr = np.array([M.jnt_dofadr[M.body_jntadr[b]] for b in self.bid], int)
        self.geoms = [[g for g in range(M.ngeom) if M.geom_bodyid[g] == b] for b in self.bid]
        self.geom_owner = {g: i for i, gs in enumerate(self.geoms) for g in gs}
        self.park = [M.body_pos[b].copy() for b in self.bid]
        self.hh = np.array([SCREW_DIMS[s['m']][1] for s in screws])
        self.state = ['wait'] * n
        self.res = [None] * n
        self.info = [dict(route=None, drop_x=None, best_z=1e9, t_best=0.0, nudge=0) for _ in range(n)]
        self.sid = [None] * n
        self.active = []
        self.out = []
        self.rec = simrec.Recorder('rail', fps=args.fps) if args.record else None
        if self.rec:
            for name, groups, rgba in DISPLAY:
                tris = [simrec.geom_triangles(M, g) for g in range(M.ngeom)
                        if M.geom_bodyid[g] == 0 and self.geo.pieces[int(M.geom(g).name[1:])][0] in groups]
                self.rec.add_body_tris(name, np.vstack(tris) / MM, moving=False, rgba=rgba)
        self.events = []
        self.pose0 = [None] * n
        self.rng = random.Random(args.seed)

    # -------------------------------------------------------------- screw on/off
    def _collide(self, i, on):
        M = self.model
        for g in self.geoms[i]:
            M.geom_contype[g] = 4 if on else 0
            M.geom_conaffinity[g] = 7 if on else 0
        M.body_contype[self.bid[i]] = 4 if on else 0
        M.body_conaffinity[self.bid[i]] = 7 if on else 0
        M.body_gravcomp[self.bid[i]] = 0.0 if on else 1.0

    def _event(self, i, kind, label=''):
        t = self.data.time
        self.events.append((round(t, 3), self.S[i]['gid'], kind, label))
        if self.rec is not None and self.sid[i] is not None:
            self.rec.event(t, self.sid[i], kind, label)
        if self.args.trace:
            print(f'  t={t:7.2f} gid={self.S[i]["gid"]:3d} {self.S[i]["m"]}x{self.S[i]["L"]:g}: {kind} {label}')

    def _capsule(self, pos_mm, R, i):
        hd, hh, sd = SCREW_DIMS[self.S[i]['m']]
        ax = R[:, 2]
        return pos_mm - ax * self.S[i]['L'], pos_mm + ax * hh, hd / 2

    def blocked(self, i):
        """is the arrival pose of screw i occupied by a screw already on the rail?"""
        s = self.S[i]
        if self.pose0[i] is None:
            q = np.asarray(s.get('quat') or default_quat(s, self.geo, self.rng), float)
            self.pose0[i] = q / np.linalg.norm(q)
        a0, a1, ra = self._capsule(np.asarray(s['pos'], float), qmat(self.pose0[i]), i)
        d = self.data
        for j in self.active:
            b = self.bid[j]
            b0, b1, rb = self._capsule(d.xpos[b] / MM, d.xmat[b].reshape(3, 3), j)
            if seg_dist(a0, a1, b0, b1) < ra + rb + 0.5:
                return True
        return False

    def spawn(self, i, rng):
        s, d = self.S[i], self.data
        qa, va = self.qadr[i], self.vadr[i]
        q = self.pose0[i]
        d.qpos[qa:qa + 3] = np.asarray(s['pos'], float) * MM
        d.qpos[qa + 3:qa + 7] = q
        d.qvel[va:va + 3] = np.asarray(s.get('vel', [0, 0, 0]), float) * MM
        w = np.asarray(s.get('angvel', [0, 0, 0]), float)            # world frame rad/s
        d.qvel[va + 3:va + 6] = qmat(q).T @ w
        self._collide(i, True)
        # never start inside the rail or another screw: lift in 0.5 mm steps (counted)
        for k in range(40):
            mujoco.mj_fwdPosition(self.model, d)
            pen = 0.0
            for c in d.contact[:d.ncon]:
                if self.geom_owner.get(c.geom1) == i or self.geom_owner.get(c.geom2) == i:
                    pen = min(pen, c.dist)
            if pen > -0.2 * MM:
                break
            d.qpos[qa + 2] += 0.5 * MM
            self.info[i]['nudge'] += 1
        self.state[i] = 'active'
        self.active.append(i)
        self.info[i].update(t_spawn=d.time, best_z=1e9, t_best=d.time, wait=d.time - s['t'])
        if self.rec is not None:
            hd, hh, sd = SCREW_DIMS[s['m']]
            self.sid[i] = self.rec.add_screw(s['gid'], s['m'], s['L'], hd, hh, sd)
        lab = []
        if self.info[i]['nudge']:
            lab.append('nudged %.1fmm' % (0.5 * self.info[i]['nudge']))
        if self.info[i]['wait'] > 0.05:
            lab.append('entry blocked %.1fs' % self.info[i]['wait'])
        self._event(i, 'spawn', ' '.join(lab))

    def finish(self, i, dest, kind):
        d = self.data
        qa, va = self.qadr[i], self.vadr[i]
        s = self.S[i]
        q = d.qpos[qa + 3:qa + 7].copy()
        R = qmat(q)
        entry = {'gid': s['gid'], 'm': s['m'], 'L': s['L'], 't': round(float(d.time), 4),
                 'pos': [round(float(v) / MM, 3) for v in d.qpos[qa:qa + 3]],
                 'vel': [round(float(v) / MM, 2) for v in d.qvel[va:va + 3]],
                 'dest': dest, 'quat': [round(float(v), 6) for v in q],
                 'angvel': [round(float(v), 3) for v in R @ d.qvel[va + 3:va + 6]]}
        self.res[i] = dict(kind=kind, dest=dest, t=d.time, transit=d.time - self.info[i]['t_spawn'],
                           pos=entry['pos'], route=self.info[i]['route'], drop_x=self.info[i]['drop_x'])
        if kind in ('chute', 'cup'):
            self.out.append(entry)
            ok = dest == EXPECT[s['m']]
            self._event(i, 'exit' if kind == 'chute' else 'cup', dest + ('' if ok else ' MISROUTE'))
        else:
            self._event(i, kind, dest)
        self.state[i] = 'done'
        self.active.remove(i)
        self._collide(i, False)
        d.qpos[qa:qa + 3] = self.park[i]
        d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
        d.qvel[va:va + 6] = 0

    # -------------------------------------------------------------- per chunk checks
    def where(self, p):
        """coarse location name of a point (mm)"""
        g = self.geo
        x, y, z = p
        s, yr, zr = g.w2r(p)
        if abs(y) < LY.RAIL_HALF_W + 1 and zr > RG.RB - 3 and -5 < x < LY.RAIL_X_END + 5:
            return 'rail:' + g.section_at(x)
        for m, c in g.chutes.items():
            if c['x0'] <= x <= c['x1'] and min(c['ye'], c['qb'][1]) - 3 <= y <= max(c['ye'], c['qb'][1]) + 3 and z < c['za'] + 25:
                return 'collector_' + m
            rel = np.asarray(p) - c['qb']
            b = rel @ c['l']
            if -2 <= b <= c['n'] + 2 and abs(rel @ c['w']) < 23 and -3 < rel @ c['u'] < 25:
                return 'chute_' + m
        for n, c in g.cups.items():
            if c['ox0'] - 3 <= x <= c['ox1'] + 3 and -20 < y < 25 and c['z0'] - 6 < z < c['z1'] + 12:
                return 'cup_' + n
        return 'elsewhere'

    def check(self):
        if not self.active:
            return
        d, g = self.data, self.geo
        act = list(self.active)
        B = self.bid[act]
        com = d.xipos[B] / MM
        org = d.xpos[B] / MM
        zax = d.xmat[B][:, [2, 5, 8]]
        head = org + zax * (self.hh[act, None] / 2)
        head_r = g.w2r(head)
        t = d.time
        for k, i in enumerate(act):
            inf = self.info[i]
            p = com[k]
            if inf['drop_x'] is None and head_r[k, 2] < RG.RB - 2 and abs(head[k, 1]) < 10:
                inf['drop_x'] = float(head[k, 0])
                self._event(i, 'drop', '%s slot x=%.1f' % (g.section_at(head[k, 0]), head[k, 0]))
            if inf['route'] is None and inf['drop_x'] is not None:
                w = self.where(p)
                if w.startswith(('collector_', 'chute_', 'cup_')):
                    inf['route'] = w
            done = False
            for m, c in g.chutes.items():
                rel = p - c['pe']
                if rel @ c['lh'] > 0 and abs(rel @ c['w']) < RG.CHUTE_W / 2 + 6 and -60 < rel[2] < 40:
                    self.finish(i, m, 'chute')
                    done = True
                    break
            if done:
                continue
            for n, c in g.cups.items():
                if c['x0'] <= p[0] <= c['x1'] and c['y0'] <= p[1] <= c['y1'] and p[2] < c['z1']:
                    self.finish(i, 'M2cup' if n == 'M2' else 'reject', 'cup')
                    done = True
                    break
            if done:
                continue
            if p[2] < LY.CHUTE_END_Z - 15 or abs(p[1]) > 400 or not (-150 < p[0] < 550):
                self.finish(i, self.where(p), 'lost')
                continue
            if p[2] < inf['best_z'] - 1.0:
                inf['best_z'], inf['t_best'] = p[2], t
            elif t - inf['t_best'] > self.args.stuck_time and not inf.get('stuck'):
                if self.args.keep_stuck:
                    # jam stays in the world as an obstacle; keep watching it (it may get knocked free)
                    inf['stuck'] = self.where(p)
                    self._event(i, 'stuck', inf['stuck'])
                else:
                    self.finish(i, self.where(p), 'stuck')

    def frame(self):
        if self.rec is None:
            return
        d = self.data
        poses = {}
        for i in self.active:
            b = self.bid[i]
            poses[self.sid[i]] = (d.xpos[b] / MM, d.xquat[b])
        self.rec.maybe_frame(d, d.time, poses)

    # -------------------------------------------------------------- main loop
    def run(self):
        a, d, M = self.args, self.data, self.model
        rng = self.rng
        order = sorted(range(len(self.S)), key=lambda i: self.S[i]['t'])
        k = 0
        nstep = max(1, int(round(a.check_dt / a.dt)))
        t_last = max(s['t'] for s in self.S) if self.S else 0.0
        t_end = min(a.tmax, t_last + a.tail) if a.tmax > 0 else t_last + a.tail
        wall0 = time.time()
        sim_phys = 0.0
        while d.time < t_end:
            if not self.active and k < len(order) and self.S[order[k]]['t'] > d.time:
                # nothing on the rail: jump to the next arrival (empty frames for the player)
                nxt = self.S[order[k]]['t']
                if self.rec is not None:
                    while len(self.rec.frames) / self.rec.fps < nxt:
                        self.rec.maybe_frame(d, len(self.rec.frames) / self.rec.fps, {})
                d.time = nxt
            # arrivals: wait (on the lifter's top step) while the entry is occupied
            while k < len(order) and self.S[order[k]]['t'] <= d.time + 0.5 * a.check_dt:
                if self.blocked(order[k]):
                    break
                self.spawn(order[k], rng)
                k += 1
            if not self.active and k >= len(order):
                break
            t0 = d.time
            mujoco.mj_step(M, d, nstep=nstep)
            sim_phys += d.time - t0
            self.check()
            self.frame()
            if a.progress and int(d.time / 10) != int(t0 / 10):
                w = time.time() - wall0
                print(f'  t={d.time:6.1f}s  active={len(self.active)}  done={len(self.out)}  wall={w:.0f}s  '
                      f'speed={sim_phys / max(w, 1e-9):.2f}x', flush=True)
        for i in list(self.active):
            st = self.info[i].get('stuck')
            self.finish(i, st or self.where(d.xipos[self.bid[i]] / MM), 'stuck' if st else 'timeout')
        self.wall = time.time() - wall0
        self.sim_phys = sim_phys
        self.t_final = d.time

    # -------------------------------------------------------------- report
    def summary(self):
        S, a = self.S, self.args
        n = len(S)
        print(f'\nstage B rail  screws={n}  mu={a.mu}  dt={a.dt}  slope={a.slope}  z0={a.z0}  notch={a.notch}  '
              f'step_shift={a.step_shift}  widths={a.widths}  keep_stuck={a.keep_stuck}')
        print(f'sim t={self.t_final:.1f}s  physics {self.sim_phys:.1f}s in {self.wall:.1f}s wall  '
              f'-> {self.sim_phys / max(self.wall, 1e-9):.2f}x real time  (build {self.t_build:.1f}s)')
        dests = ['M2cup', 'M3', 'M4', 'M5', 'M6', 'reject', 'stuck', 'lost', 'timeout', 'blocked']
        print('\n  M    n  expect   ' + ' '.join('%6s' % x for x in dests) + '   ok')
        tot_ok = 0
        for m, _ in MIX:
            idx = [i for i in range(n) if S[i]['m'] == m]
            if not idx:
                continue
            cnt = {x: 0 for x in dests}
            ok = 0
            for i in idx:
                r = self.res[i]
                key = r['dest'] if r and r['kind'] in ('chute', 'cup') else (r['kind'] if r else 'blocked')
                cnt[key] = cnt.get(key, 0) + 1
                ok += bool(r and r['kind'] in ('chute', 'cup') and r['dest'] == EXPECT[m])
            tot_ok += ok
            print(f'  {m:3s} {len(idx):3d}  {EXPECT[m]:7s}  ' + ' '.join('%6d' % cnt[x] for x in dests) +
                  f'  {ok:3d}/{len(idx)}')
        mis = [i for i in range(n) if self.res[i] and self.res[i]['kind'] in ('chute', 'cup') and self.res[i]['dest'] != EXPECT[S[i]['m']]]
        stuck = [i for i in range(n) if self.res[i] and self.res[i]['kind'] == 'stuck']
        lost = [i for i in range(n) if self.res[i] and self.res[i]['kind'] in ('lost', 'timeout')]
        print(f'\ncorrect {tot_ok}/{n}   misrouted {len(mis)}   stuck {len(stuck)}   lost/timeout {len(lost)}')
        tr = [self.res[i]['transit'] for i in range(n) if self.res[i] and self.res[i]['kind'] in ('chute', 'cup')]
        if tr:
            print(f'transit time (spawn -> chute end / cup): mean {np.mean(tr):.2f}s  median {np.median(tr):.2f}s  max {np.max(tr):.2f}s')
            byd = {}
            for i in range(n):
                r = self.res[i]
                if r and r['kind'] in ('chute', 'cup'):
                    byd.setdefault(r['dest'], []).append(r['transit'])
            print('  by dest: ' + '  '.join(f'{k} {np.mean(v):.2f}s' for k, v in sorted(byd.items())))
        for title, lst in (('misrouted', mis), ('stuck', stuck), ('lost', lost)):
            if not lst:
                continue
            print(f'{title}:')
            hist = {}
            for i in lst:
                r = self.res[i]
                hist.setdefault((S[i]['m'], r['dest']), []).append(i)
            for (m, dst), ii in sorted(hist.items()):
                ex = '; '.join(f'gid{S[j]["gid"]} L{S[j]["L"]:g} drop@{self.res[j]["drop_x"] and round(self.res[j]["drop_x"], 1)} '
                               f'route={self.res[j]["route"]} pos={[round(v) for v in self.res[j]["pos"]]}' for j in ii[:4])
                print(f'  {m} -> {dst}: {len(ii)}   {ex}')
        waits = [x['wait'] for x in self.info if x.get('wait', 0) > 0.05]
        never = sum(1 for st in self.state if st == 'wait')
        if waits or never:
            print(f'entry blocked by a screw still at the entry: {len(waits)} arrivals waited '
                  f'(mean {np.mean(waits) if waits else 0:.1f}s, max {max(waits) if waits else 0:.1f}s), '
                  f'{never} never got onto the rail')
        nud = sum(1 for x in self.info if x['nudge'])
        if nud:
            print(f'spawn de-penetration: {nud} screws lifted (max {max(x["nudge"] for x in self.info) * 0.5:.1f} mm)')
        return dict(n=n, correct=tot_ok, misrouted=len(mis), stuck=len(stuck), lost=len(lost), blocked=never,
                    mean_transit=float(np.mean(tr)) if tr else None,
                    speed=self.sim_phys / max(self.wall, 1e-9))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--in', dest='inp', default=os.path.join(HERE, 'chain', 'lifter_out.json'))
    ap.add_argument('--synthetic', type=int, default=0, help='write + use N synthetic arrivals')
    ap.add_argument('--synth-out', default=os.path.join(HERE, 'chain', 'rail_synth_in.json'))
    ap.add_argument('--period', type=float, default=1.5, help='synthetic arrival period (s)')
    ap.add_argument('--out', default=os.path.join(HERE, 'chain', 'rail_out.json'))
    ap.add_argument('--record', default=os.path.join(HERE, '..', 'viewer', 'simdata', 'rail.json'))
    ap.add_argument('--no-record', dest='record', action='store_const', const=None)
    ap.add_argument('--fps', type=float, default=30.0)
    ap.add_argument('--mu', type=float, default=0.2, help='screw-PLA / screw-screw friction')
    ap.add_argument('--dt', type=float, default=5e-4)
    ap.add_argument('--check-dt', type=float, default=0.005, help='python bookkeeping interval (s)')
    ap.add_argument('--slope', type=float, default=LY.RAIL_SLOPE_DEG, help='what-if rail slope (deg)')
    ap.add_argument('--z0', type=float, default=LY.RAIL_Z0, help='what-if rail height at x=0 (mm)')
    ap.add_argument('--notch', action='store_true', help='CAD-fix demo: notch collector end walls below the hanging zone')
    ap.add_argument('--step-shift', type=float, default=0.0,
                    help='CAD-fix demo: move the slot-width steps downstream of the collector walls (mm)')
    ap.add_argument('--widths', type=lambda v: [float(x) for x in v.split(',')], default=None,
                    help='CAD what-if: slot widths entry,M2,M3,M4,M5,M6,reject (mm)')
    ap.add_argument('--stuck-time', type=float, default=10.0)
    ap.add_argument('--keep-stuck', action='store_true', help='leave stuck screws in place (default: removed)')
    ap.add_argument('--tail', type=float, default=30.0, help='run this long after the last arrival')
    ap.add_argument('--tmax', type=float, default=0.0)
    ap.add_argument('--limit', type=int, default=0, help='use only the first N input screws')
    ap.add_argument('--only', default='', help='comma list of M sizes to keep (debug)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--trace', action='store_true')
    ap.add_argument('--progress', action='store_true')
    ap.add_argument('--no-out', action='store_true', help='do not write the chain file')
    a = ap.parse_args()

    if a.synthetic:
        geo = RG.Geometry(slope_deg=a.slope, z0=a.z0)
        screws = synthetic_input(a.synthetic, geo, seed=a.seed, period=a.period)
        os.makedirs(os.path.dirname(a.synth_out), exist_ok=True)
        with open(a.synth_out, 'w') as f:
            json.dump(screws, f, indent=0)
        print('synthetic input ->', os.path.relpath(a.synth_out, HERE), len(screws), 'screws')
    else:
        if not os.path.exists(a.inp):
            sys.exit(f'input {a.inp} not found (stage A not run yet?) - use --synthetic N')
        with open(a.inp) as f:
            screws = json.load(f)
        print('input', a.inp, len(screws), 'screws')
    if a.only:
        keep = set(a.only.split(','))
        screws = [s for s in screws if s['m'] in keep]
    if a.limit:
        screws = sorted(screws, key=lambda s: s['t'])[:a.limit]
    for s in screws:
        if s['m'] not in SCREW_DIMS:
            sys.exit('unknown screw size %r' % s['m'])
    sim = RailSim(screws, a)
    for m, c in sim.geo.chutes.items():
        print(f'  chute {m}: {c["angle"]:.1f} deg, {c["n"]:.0f} mm, collector x {c["x0"]:.1f}..{c["x1"]:.1f}')
    sim.run()
    summ = sim.summary()
    if not a.no_out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, 'w') as f:
            json.dump(sorted(sim.out, key=lambda e: e['t']), f, indent=0)
        print('chain ->', os.path.relpath(a.out, HERE), len(sim.out), 'screws')
    if sim.rec is not None:
        sim.rec.save(a.record, extra={'summary': summ, 'params': {
            'mu': a.mu, 'dt': a.dt, 'slope': a.slope, 'z0': a.z0, 'notch': a.notch, 'step_shift': a.step_shift,
            'widths': a.widths, 'keep_stuck': a.keep_stuck, 'input': 'synthetic' if a.synthetic else a.inp}})
        print('recording ->', os.path.relpath(a.record, HERE), len(sim.rec.frames), 'frames',
              '%.1f MB' % (os.path.getsize(a.record) / 1e6))


if __name__ == '__main__':
    main()

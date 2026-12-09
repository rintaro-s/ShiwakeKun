"""Physics check of one length-sorting lane (MuJoCo), stage C of the machine simulation.

Geometry comes from fusion/layout.py + part_lane.py (see lane_geom.py): disc with
N_SLOTS open slots and a cone towards the hub (hinge, driven by the shaft ratchet
profile shaft.disc_deg(t) through a torque limit = rubber band), spiral fences and
the final sweeper, the hopper walls (entry wall, exit wiper, inner / outer arcs) and
the end of the chute.  Screws: DIN912 = head cylinder + shank with a chamfered tip.

Floor under the disc (where the screw tips rest and get lifted):
  default (standalone)  stationary stepped floor ring of the CAD (part_lane.bowl).  FAILS for
                        L >= ~20 mm: ramps push the tip sideways, the shank wedges, disc jams.
  --pads                one pad per slot riding with the disc, height set by a stationary cam
                        with the same profile -> tips are lifted straight up.  Default for
                        --chain / --synthetic-feed (use --floor to force the floor ring).

Feeding:
  standalone (default)  one screw per shaft turn is put straight into the slot resting in the
                        hopper (--lane/--each/--lengths/--seed).
  --chain FILE          stage-B output (sim/chain/rail_out.json): every entry with dest == lane
                        leaves the chute end at its t / pos / vel (CAD world) and has to find a
                        slot by itself in the hopper (real hopper physics).
  --synthetic-feed N    like --chain with N synthetic arrivals of this lane's size (written to
                        sim/chain/lane_synth_<lane>.json) while stage B is not available.

Disc drive: command = shaft.disc_deg(t) on a ratchet: if the disc is blocked by more than
5 deg (pawl lost motion) at the start of a stroke, the pawl engages one tooth later and the
step is lost (no catch-up afterwards); the anti-back pawl keeps the disc from turning back.

Output: per-screw result table, hopper statistics, jam diagnosis (which screw against which
part), optional recordings: --record (v1, viewer/sim.html, lane frame) and --record-v2
(screwsim-v2 via simrec.Recorder, CAD world coordinates).

usage:
  python lane_sim.py --lane M3 --each 2 --pads --mu 0.35
  python lane_sim.py --lane M3 --synthetic-feed 20 --record-v2 ../viewer/simdata/lane_M3.json
  python lane_sim.py --lane M3 --chain chain/rail_out.json --record-v2 ../viewer/simdata/lane_M3.json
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
import lane_geom as G  # noqa: E402
import lane_feed  # noqa: E402
import shaft  # noqa: E402
from lane_geom import LY, MM, D2R, u  # noqa: E402

CT_STATIC, CT_DISC, CT_SCREW = 1, 2, 4
SCREW_AFF = 7
CHECK_DT = 0.01            # screw state classification period (s)
CTRL_DT = 1e-3             # control (disc / pads command) period (s)


def expected_bin(L):
    for k, t in enumerate(LY.THRESH):
        if L - (t - LY.LIFT_TRIG) > LY.FENCE_GAP:
            return k
    return len(LY.THRESH)


def shank_mesh(i, L, sd, c=0.5, n=16):
    r = (sd - 0.1) / 2
    v = []
    for k in range(n):
        a = 2 * math.pi * k / n
        v += [(r * math.cos(a), r * math.sin(a), 0), (r * math.cos(a), r * math.sin(a), -L + c),
              ((r - c) * math.cos(a), (r - c) * math.sin(a), -L)]
    return '<mesh name="sh%d" vertex="%s"/>' % (i, ' '.join('%.6f' % (q * MM) for p in v for q in p))


def screw_xml(i, dims, L, prim=False):
    """screw body; starts parked (gravity compensated, no collisions) until it is spawned"""
    hd, hh, sd = dims
    if prim:
        shank = '<geom type="cylinder" size="%.5f %.5f" pos="0 0 %.5f" density="7850" rgba="0.6 0.6 0.65 1" contype="0" conaffinity="0"/>' % (
            (sd - 0.1) / 2 * MM, L / 2 * MM, -L / 2 * MM)
    else:
        shank = '<geom type="mesh" mesh="sh%d" density="7850" rgba="0.6 0.6 0.65 1" contype="0" conaffinity="0"/>' % i
    return ('<body name="s%d" pos="%.3f 0 0" gravcomp="1"><freejoint/>'
            '<geom type="cylinder" size="%.5f %.5f" pos="0 0 %.5f" density="7850" rgba="0.2 0.2 0.25 1" contype="0" conaffinity="0"/>'
            '%s</body>') % (i, 1.0 + 0.03 * i, hd / 2 * MM, hh / 2 * MM, hh / 2 * MM, shank)


def build(m, screws, args):
    X = G.Geo()
    if not args.pads:
        G.add_floor(X, smooth=not args.stairs)
    G.add_fences(X, m)
    G.add_hopper(X, m, chute=True)
    G.add_disc(X, m, args.lip)
    if args.fence_mu is not None:      # experiment: low-friction fence faces (e.g. PTFE tape)
        X.geoms['crown'] = [(g.replace('<geom ', f'<geom friction="{args.fence_mu} 0.005 0.0001" '), lab) for g, lab in X.geoms['crown']]
    static = [(g, lab) for grp in ('floor', 'crown', 'hopper') for g, lab in X.geoms.get(grp, [])]
    disc = X.geoms['disc']
    labels = {'static': [lab for _, lab in static], 'groups': [grp for grp in ('floor', 'crown', 'hopper') for _ in X.geoms.get(grp, [])]}
    pads, pad_act = '', ''
    if args.pads:
        # one pad per slot, riding with the disc; a stationary cam (= the stepped floor profile)
        # sets its height, so the screw tip is lifted straight up, no sliding.
        z_lo = LY.ZD - LY.HOPPER_FLOOR_DEPTH
        for i in range(LY.N_SLOTS):
            a = (i * 15.0 + 7.5) * D2R
            c = 46.0 * MM
            pads += (f'<body name="pad{i}" pos="{c * math.cos(a):.5f} {c * math.sin(a):.5f} {(z_lo - 1.0) * MM:.5f}" euler="0 0 {i * 15.0 + 7.5}">'
                     f'<joint name="pj{i}" type="slide" axis="0 0 1" range="0 0.06" damping="{args.pad_damp}" armature="{args.pad_arm}"/>'
                     f'<geom type="box" size="{5.5 * MM} {2.6 * MM} {1.0 * MM}" contype="{CT_DISC}" conaffinity="0" density="1270" rgba="0.9 0.6 0.1 1"/></body>')
            pad_act += f'<position joint="pj{i}" kp="{args.pad_kp}" kv="{args.pad_kv}"/>'
    sol = max(args.solref_k * args.dt, 2.0 * args.dt)
    xml = f'''<mujoco model="lane">
  <compiler angle="degree"/>
  <option timestep="{args.dt}" gravity="0 0 -9.81" integrator="implicitfast" cone="{args.cone}" impratio="3" tolerance="{args.tol}"><flag multiccd="enable"/></option>
  <default><geom friction="{args.mu} 0.005 0.0001" condim="{args.condim}" solref="{sol} 1" solimp="0.97 0.995 0.0002"/></default>
  <asset>{''.join(X.assets)}{''.join(shank_mesh(i, s['L'], s['dims'][2]) for i, s in enumerate(screws))}</asset>
  <worldbody>
    <light pos="0 0 1" dir="0 0 -1"/>
    <body name="static">{''.join(g.replace('<geom ', f'<geom contype="{CT_STATIC}" conaffinity="0" ') for g, _ in static)}</body>
    <body name="disc">
      <joint name="hinge" type="hinge" axis="0 0 1" damping="0.01" armature="1e-4"/>
      {''.join(g.replace('<geom ', f'<geom contype="{CT_DISC}" conaffinity="0" density="1270" ') for g, _ in disc)}
      {pads}
    </body>
    {''.join(screw_xml(i, s['dims'], s['L'], args.shank_prim) for i, s in enumerate(screws))}
  </worldbody>
  <actuator><position joint="hinge" kp="{args.kp}" kv="0.02" forcelimited="true" forcerange="-{args.tmax} {args.tmax}"/>{pad_act}</actuator>
</mujoco>'''
    model = mujoco.MjModel.from_xml_string(xml)
    return model, labels


def dump_geoms(model):
    """v1 recording: static / disc / pad geometry (mm, lane frame); screws are drawn parametrically"""
    out = []
    for g in range(model.ngeom):
        b = model.geom_bodyid[g]
        bn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or 'world'
        if bn.startswith('s') and bn[1:].isdigit():
            continue
        e = {'body': bn, 'type': int(model.geom_type[g]), 'pos': [round(v / MM, 3) for v in model.geom_pos[g]],
             'quat': [round(v, 5) for v in model.geom_quat[g]], 'size': [round(v / MM, 3) for v in model.geom_size[g]],
             'rgba': [round(v, 3) for v in model.geom_rgba[g]]}
        if bn.startswith('pad'):
            e['bpos'] = [round(v / MM, 3) for v in model.body_pos[b]]
            e['bquat'] = [round(v, 5) for v in model.body_quat[b]]
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[g]
            va, vn = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            fa, fn = model.mesh_faceadr[mid], model.mesh_facenum[mid]
            e['v'] = [round(float(x) / MM, 3) for x in model.mesh_vert[va:va + vn].ravel()]
            e['f'] = [int(x) for x in model.mesh_face[fa:fa + fn].ravel()]
        out.append(e)
    return out


class PadCam:
    """pad heights from the stationary cam (= floor profile), vectorised"""

    def __init__(self):
        k = LY.floor_depth_knots()
        self.a = np.array([p[0] for p in k])
        self.d = np.array([p[1] for p in k])
        self.off = np.arange(LY.N_SLOTS) * 15.0 + 7.5

    def ctrl(self, disc_deg):
        th = (disc_deg + self.off) % 360.0
        th = np.where(th > LY.HOPPER_DROP, th - 360.0, th)
        return (LY.HOPPER_FLOOR_DEPTH - np.interp(th, self.a, self.d)) * MM


class Ratchet:
    """disc command = shaft.disc_deg(t) on a ratchet with lost steps (see module doc)"""

    def __init__(self, rpm):
        self.rpm = rpm
        self.off = 0.0
        self.hold = -1e9
        self.was_rest = True
        self.lost = []          # (t, steps)

    def cmd(self, t, disc_now):
        """-> (command deg, stroke started now, steps lost at this stroke start)"""
        raw = shaft.disc_deg(t, self.rpm)
        rest = shaft.disc_at_rest(t, self.rpm)
        start, n = self.was_rest and not rest, 0
        if start:                                 # stroke starts: which tooth does the pawl find?
            lag = raw + self.off - disc_now
            n = int(math.floor((lag + 10.0) / 15.0)) if lag > 5.0 else 0
            if n > 0:
                self.off -= 15.0 * n
                self.lost.append((t, n))
            self.hold = disc_now                  # anti-back pawl
        self.was_rest = rest
        return max(raw + self.off, self.hold), start, n


def lane_angle(x, y):
    """lane angle in [-29.5, 330.5) deg"""
    th = math.degrees(math.atan2(y, x))
    return th + 360.0 if th < -29.5 else th


def run(args):
    m = args.lane
    if args.slot_w:                    # experiments with CAD dimensions
        LY.SLOT_W[m] = args.slot_w
    if args.disc_t:
        LY.DISC_T = args.disc_t
    rng = random.Random(args.seed)
    feed_mode = bool(args.chain or args.synthetic_feed)
    if args.pads is None:
        args.pads = feed_mode
    F = G.LaneFrame(m)
    # ---------------------------------------------------------------- screws
    if feed_mode:
        if args.synthetic_feed:
            ent = lane_feed.synthetic_feed(m, args.synthetic_feed, seed=args.seed, mu=args.mu)
            path = os.path.join(HERE, 'chain', f'lane_synth_{m}.json')
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, 'w') as f:
                json.dump(ent, f, indent=0)
            print('synthetic feed ->', path)
        else:
            ent = lane_feed.load_chain(args.chain, m)
        screws = lane_feed.to_lane(m, ent, seed=args.seed)
        if not screws:
            print(f'no screws for lane {m} in {args.chain}')
            return 0, 0
    else:
        lengths = [L for L in args.lengths for _ in range(args.each)]
        rng.shuffle(lengths)
        screws = [{'gid': i, 'm': m, 'L': float(L), 't': None, 'dims': G.screw_dims(m)} for i, L in enumerate(lengths)]
    nS = len(screws)
    model, labels = build(m, screws, args)
    data = mujoco.MjData(model)
    hinge_q = model.jnt_qposadr[model.joint('hinge').id]
    pad_j = [model.joint('pj%d' % i).id for i in range(LY.N_SLOTS)] if args.pads else []
    pad_q = [model.jnt_qposadr[j] for j in pad_j]
    sb = [model.body('s%d' % i).id for i in range(nS)]
    qadr = [model.jnt_qposadr[model.body_jntadr[b]] for b in sb]
    vadr = [model.jnt_dofadr[model.body_jntadr[b]] for b in sb]
    sgeoms = [list(range(model.body_geomadr[b], model.body_geomadr[b] + model.body_geomnum[b])) for b in sb]
    static_b = model.body('static').id
    static_g0 = model.body_geomadr[static_b]
    geom_owner = {}
    for i, gs in enumerate(sgeoms):
        for g in gs:
            geom_owner[g] = i
    cam = PadCam() if args.pads else None
    ratchet = Ratchet(args.rpm)
    w_slot = LY.SLOT_W[m]
    r_notch = LY.SLOT_R0 - w_slot / 2

    def activate(i, on):
        b = sb[i]
        model.body_gravcomp[b] = 0.0 if on else 1.0
        model.body_contype[b] = CT_SCREW if on else 0
        model.body_conaffinity[b] = SCREW_AFF if on else 0
        for g in sgeoms[i]:
            model.geom_contype[g] = CT_SCREW if on else 0
            model.geom_conaffinity[g] = SCREW_AFF if on else 0
        if not on:            # park far away, frozen
            data.qpos[qadr[i]:qadr[i] + 3] = [1.0 + 0.03 * i, 0.3, 0.0]
            data.qpos[qadr[i] + 3:qadr[i] + 7] = [1, 0, 0, 0]
            data.qvel[vadr[i]:vadr[i] + 6] = 0

    # ---------------------------------------------------------------- state
    state = ['park'] * nS          # park -> free / slot -> done
    fed = [None] * nS              # time the screw passed the wiper in a slot
    slot_of = [None] * nS
    result = [None] * nS
    events = []                    # (t, i, kind, label)
    queue = list(range(nS))
    edges = LY.bin_edges()
    arrivals = sorted(range(nS), key=lambda i: screws[i]['t']) if feed_mode else []
    if feed_mode:
        t_end = screws[arrivals[-1]]['t'] + args.drain
    else:
        t_end = (nS + 30) * 60.0 / args.rpm
    if args.tend:
        t_end = min(t_end, args.tend)
    sub = max(1, int(round(CTRL_DT / args.dt)))
    nchk = max(1, int(round(CHECK_DT / CTRL_DT)))
    last_rest_cycle = -1
    max_err = 0.0
    jam_strokes = 0
    jams = []
    # initial disc angle / pads at t = 0
    data.qpos[hinge_q] = shaft.disc_deg(0.0, args.rpm) * D2R
    ratchet.hold = shaft.disc_deg(0.0, args.rpm)
    if args.pads:
        for k, q in enumerate(cam.ctrl(shaft.disc_deg(0.0, args.rpm))):
            data.qpos[pad_q[k]] = q
    mujoco.mj_forward(model, data)

    # ---------------------------------------------------------------- recorders
    rec1 = None
    if args.record:
        rec1 = {'lane': m, 'mu': args.mu, 'pads': bool(args.pads), 'rpm': args.rpm,
                'head_d': LY.HEAD_D[m], 'head_h': LY.HEAD_H[m], 'shank_d': LY.SHANK_D[m],
                'lengths': [s['L'] for s in screws], 'expect': [expected_bin(s['L']) for s in screws],
                'bin_names': LY.BIN_NAMES, 'bin_edges': edges, 'zd': LY.ZD,
                'geoms': dump_geoms(model), 'frames': [], 'events': []}
    rec2 = None
    if args.record_v2:
        rec2 = make_v2(model, labels, screws, F, args)

    def screw_pose_world(i):
        q = data.qpos[qadr[i]:qadr[i] + 7]
        return F.p_world(q[:3] / MM), F.q_world(q[3:7])

    def contact_report(top=3):
        """largest contact forces between screws and stationary parts / disc"""
        agg = {}
        f6 = np.zeros(6)
        for c in range(data.ncon):
            con = data.contact[c]
            g1, g2 = con.geom1, con.geom2
            i = geom_owner.get(g1, geom_owner.get(g2))
            if i is None:
                continue
            other = g2 if g1 in geom_owner else g1
            if other in geom_owner:
                lab = 's%d' % geom_owner[other]
            elif model.geom_bodyid[other] == static_b:
                lab = labels['static'][other - static_g0]
            else:
                bn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[other]) or ''
                lab = 'pad' if bn.startswith('pad') else 'disc'
            mujoco.mj_contactForce(model, data, c, f6)
            agg[(i, lab)] = agg.get((i, lab), 0.0) + abs(f6[0])
        return sorted(agg.items(), key=lambda kv: -kv[1])[:top]

    def finish(i, res):
        result[i] = res
        state[i] = 'done'
        lab = LY.BIN_NAMES[res[1]] if res[0] in ('bin', 'spill') and 0 <= res[1] < len(LY.BIN_NAMES) else ''
        events.append((data.time, i, res[0], lab))
        activate(i, False)

    if args.profile:
        mujoco.set_mjcb_time(time.perf_counter)
    prof = np.zeros(4)            # samples, ncon, nefc, solver iterations
    t0 = time.time()
    step_count = 0
    nxt = 0
    while data.time < t_end:
        t = data.time
        disc_now = data.qpos[hinge_q] / D2R
        cmd, started, nlost = ratchet.cmd(t, disc_now)
        data.ctrl[0] = cmd * D2R
        if started:
            jam_strokes = jam_strokes + 1 if nlost else 0
        if nlost:
            who = contact_report()
            jams.append((t, nlost, disc_now, who))
            events.append((t, who[0][0][0] if who else -1, 'jam', who[0][0][1] if who else ''))
            if args.trace or len(jams) <= 3:
                print(f'  t={t:6.2f} disc blocked at {disc_now:.1f} deg, lost {nlost} step(s); contacts: '
                      + ', '.join(f's{i}(L{screws[i]["L"]:.0f})-{lab} {f:.2f}N' for (i, lab), f in who))
        if args.jam_stop and jam_strokes >= args.jam_stop:
            print(f'  disc jammed for {jam_strokes} strokes: stop at t={t:.1f}')
            break
        # ---- feed
        if feed_mode:
            while nxt < nS and screws[arrivals[nxt]]['t'] <= t:
                i = arrivals[nxt]
                nxt += 1
                s = screws[i]
                activate(i, True)
                data.qpos[qadr[i]:qadr[i] + 3] = s['pos'] * MM
                data.qpos[qadr[i] + 3:qadr[i] + 7] = s['quat']
                data.qvel[vadr[i]:vadr[i] + 3] = s['vel'] * MM
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, np.asarray(s['quat'], float))
                data.qvel[vadr[i] + 3:vadr[i] + 6] = R.reshape(3, 3).T @ s['angvel']
                state[i] = 'free'
                events.append((t, i, 'arrive', ''))
        else:
            cyc = int(math.floor(t * args.rpm / 60.0 + 0.25))
            if shaft.disc_at_rest(t, args.rpm) and cyc != last_rest_cycle and queue:
                last_rest_cycle = cyc
                j = round((7.5 - disc_now - 7.5) / 15.0)
                th = disc_now + 7.5 + 15.0 * j
                i = queue.pop(0)
                hd, hh, sd = screws[i]['dims']
                r = rng.uniform(LY.SLOT_R0 + sd / 2 + 0.2, LY.R_DISC - sd / 2 - 0.5)
                p = r * u(th)
                z_seat = max((min(r + hd, LY.R_DISC) - 40.0) * math.tan(args.lip * D2R), G.cone_z(r - hd / 2) - LY.ZD)
                activate(i, True)
                data.qpos[qadr[i]:qadr[i] + 3] = [p[0] * MM, p[1] * MM, (LY.ZD + z_seat + 0.3) * MM]
                data.qpos[qadr[i] + 3:qadr[i] + 7] = [1, 0, 0, 0]
                data.qvel[vadr[i]:vadr[i] + 6] = 0
                state[i] = 'free'
                events.append((t, i, 'arrive', ''))
        if args.pads:
            data.ctrl[1:1 + LY.N_SLOTS] = cam.ctrl(disc_now)
        mujoco.mj_step(model, data, nstep=sub)
        step_count += 1
        lag = (cmd - data.qpos[hinge_q] / D2R)
        max_err = max(max_err, lag)
        # ---- classify screws
        if step_count % nchk == 0:
            prof += (1, data.ncon, data.nefc, data.solver_niter[0])
            disc_now = data.qpos[hinge_q] / D2R
            for i in range(nS):
                if state[i] not in ('free', 'slot'):
                    continue
                q = data.qpos[qadr[i]:qadr[i] + 7]
                x, y, z = q[:3] / MM
                r = math.hypot(x, y)
                th = lane_angle(x, y)
                if z < LY.BIN_TOP - 8 and r > LY.FLOOR_R1:
                    if fed[i] is None:
                        finish(i, ('lost', -1, th) if th < 40.0 else ('spill', bin_of(th, edges), th))
                    else:
                        k = bin_of(th, edges)
                        finish(i, ('bin', k, th) if k >= 0 else ('lost', -1, th))
                    continue
                if z < LY.ZD - 80:
                    finish(i, ('lost', -1, th))
                    continue
                # in a slot?  axis near vertical and crossing the disc mid plane inside a slot
                qw, qx, qy, qz_ = q[3:7]
                ax = np.array([2 * (qx * qz_ + qw * qy), 2 * (qy * qz_ - qw * qx), 1 - 2 * (qx * qx + qy * qy)])
                ins = False
                if ax[2] > 0.82 and abs(z - LY.ZD) < 9.0:
                    s_ = (z - (LY.ZD - LY.DISC_T / 2)) / ax[2]
                    if 0 < s_ < screws[i]['L']:
                        px, py = x - ax[0] * s_, y - ax[1] * s_
                        rq = math.hypot(px, py)
                        thq = math.degrees(math.atan2(py, px))
                        rel = (thq - disc_now) % 15.0 - 7.5
                        if abs(rq * math.sin(rel * D2R)) < w_slot / 2 + 0.5 and r_notch - 0.5 < rq < LY.R_DISC + 0.5:
                            ins = True
                            slot_of[i] = int(round((thq - disc_now - 7.5) / 15.0)) % LY.N_SLOTS
                state[i] = 'slot' if ins else 'free'
                if ins and fed[i] is None and LY.HOPPER_HALF + 3.5 < th < 180:
                    fed[i] = data.time
                    events.append((data.time, i, 'fed', 'slot %d' % slot_of[i]))
                    same = [j for j in range(nS) if j != i and state[j] == 'slot' and fed[j] is not None
                            and slot_of[j] == slot_of[i]]
                    if same:
                        events.append((data.time, i, 'double', 's%d' % same[0]))
                if ins and fed[i] is not None and th > LY.FINAL_PLAT_END - 0.5:
                    finish(i, ('carried', -1, th))
                    continue
            if args.trace and int(data.time * 2) != int((data.time - CHECK_DT) * 2):
                for i in range(nS):
                    if state[i] in ('free', 'slot'):
                        x, y, z = data.qpos[qadr[i]:qadr[i] + 3] / MM
                        print(f'  t={data.time:6.2f} s{i} L={screws[i]["L"]:.0f} {state[i]:4s} r={math.hypot(x, y):5.1f} '
                              f'th={lane_angle(x, y):6.1f} z-ZD={z - LY.ZD:6.1f} disc={data.qpos[hinge_q] / D2R:6.1f} cmd={cmd:6.1f}')
        # ---- recording
        if rec1 is not None:
            if data.time >= len(rec1['frames']) / args.fps:
                fr = [round(data.time, 3), round(data.qpos[hinge_q] / D2R, 3)]
                fr.append([round(data.qpos[q] / MM, 2) for q in pad_q])
                sc = []
                for i in range(nS):
                    if state[i] in ('free', 'slot'):
                        q = data.qpos[qadr[i]:qadr[i] + 7]
                        sc.append([i] + [round(v / MM, 2) for v in q[:3]] + [round(v, 4) for v in q[3:7]])
                fr.append(sc)
                rec1['frames'].append(fr)
        if rec2 is not None:
            rec2.maybe_frame(data, data.time, {i: screw_pose_world(i) for i in range(nS) if state[i] in ('free', 'slot')})
        if all(s == 'done' for s in state) and (not feed_mode or nxt >= nS):
            break
    wall = time.time() - t0
    # ---------------------------------------------------------------- end state
    for i in range(nS):
        if state[i] in ('free', 'slot'):
            x, y, z = data.qpos[qadr[i]:qadr[i] + 3] / MM
            th = lane_angle(x, y)
            if fed[i] is None and -LY.HOPPER_HALF - 3 < th < LY.HOPPER_HALF + 3.5:
                result[i] = ('hopper', -1, th)
            else:
                result[i] = ('stuck', -1, th)
        elif state[i] == 'park':
            result[i] = ('not_arrived', -1, 0.0)
    report(m, args, screws, result, fed, events, jams, ratchet, max_err, data.time, wall, feed_mode)
    if args.profile:
        n = max(1, data.timer[mujoco.mjtTimer.mjTIMER_STEP].number)
        print(f'profile: mean ncon {prof[1] / prof[0]:.0f}  nefc {prof[2] / prof[0]:.0f}  solver iters {prof[3] / prof[0]:.1f}'
              f'  steps {n}  python {wall - data.timer[mujoco.mjtTimer.mjTIMER_STEP].duration:.1f}s')
        for k in range(len(mujoco.mjTIMERSTRING)):
            d = data.timer[k].duration
            if d > 0:
                print(f'  {mujoco.mjTIMERSTRING[k]:>14s} {d:7.2f}s  {d / n * 1e6:7.1f} us/step')
    if rec1 is not None:
        seen = set()
        for t, i, kind, lab in events:
            if kind in ('bin', 'lost', 'carried', 'spill') and i not in seen:
                seen.add(i)
                rec1['events'].append([round(t, 3), i, 'bin' if kind == 'bin' else kind, result[i][1]])
        rec1['result'] = [list(r) if r else None for r in result]
        with open(args.record, 'w') as f:
            json.dump(rec1, f, separators=(',', ':'), default=float)
        print('recorded', args.record, len(rec1['frames']), 'frames')
    if rec2 is not None:
        for t, i, kind, lab in events:
            if i >= 0:
                rec2.event(t, i, kind, lab)
        extra = {'lane': m, 'lane_pos': list(LY.LANE_POS[m]), 'lane_phi': LY.LANE_PHI[m], 'mu': args.mu,
                 'pads': bool(args.pads), 'rpm': args.rpm, 'bin_names': LY.BIN_NAMES, 'bin_edges': edges,
                 'results': [{'gid': s['gid'], 'L': s['L'], 'expect': expected_bin(s['L']), 'result': list(result[i]),
                              'fed': fed[i]} for i, s in enumerate(screws)],
                 'lost_steps': [[round(t, 3), n] for t, n in ratchet.lost]}
        rec2.save(args.record_v2, extra)
        print('recorded v2', args.record_v2, len(rec2.frames), 'frames', f'{os.path.getsize(args.record_v2) / 1e6:.1f} MB')
    ok = sum(1 for i, s in enumerate(screws) if result[i] and result[i][0] == 'bin' and result[i][1] == expected_bin(s['L']))
    return ok, nS


def bin_of(th, edges):
    return next((j for j in range(len(edges) - 1) if edges[j] <= th < edges[j + 1]), -1)


def make_v2(model, labels, screws, F, args):
    import simrec
    rec = simrec.Recorder('lane_' + args.lane, fps=args.fps)
    m = args.lane
    static_b = model.body('static').id
    g0 = model.body_geomadr[static_b]
    groups = {}
    for k, grp in enumerate(labels['groups']):
        groups.setdefault(grp, []).append(g0 + k)

    def tris(geoms):
        return np.vstack([simrec.geom_triangles(model, g) for g in geoms]) / MM if geoms else np.zeros((0, 3))
    if args.pads:
        rec.add_body_tris(f'lane_{m}_cam', F.tris_world(G.cam_ribbon_tris()), rgba=(0.75, 0.75, 0.72, 1), group='lane')
    elif groups.get('floor'):
        rec.add_body_tris(f'lane_{m}_floor', F.tris_world(tris(groups['floor'])), rgba=(0.75, 0.75, 0.72, 1), group='lane')
    rec.add_body_tris(f'lane_{m}_crown', F.tris_world(tris(groups['crown'])), rgba=(0.85, 0.25, 0.2, 1), group='lane')
    hop = [g for g in groups['hopper'] if labels['static'][g - g0] != 'chute']
    chu = [g for g in groups['hopper'] if labels['static'][g - g0] == 'chute']
    rec.add_body_tris(f'lane_{m}_hopper', F.tris_world(tris(hop)), rgba=(0.6, 0.6, 0.62, 0.6), group='lane')
    rec.add_body_tris(f'lane_{m}_chute_tip', F.tris_world(tris(chu)), rgba=(0.55, 0.55, 0.58, 0.6), group='chute')

    def pose_fn(b):
        def fn(data):
            return F.p_world(data.xpos[b] / MM), F.q_world(data.xquat[b])
        return fn
    db = model.body('disc').id
    dg = [g for g in range(model.ngeom) if model.geom_bodyid[g] == db]
    rec.add_body_tris(f'lane_{m}_disc', tris(dg), moving=True, rgba=(0.35, 0.7, 0.4, 1), group='lane', pose_fn=pose_fn(db))
    if args.pads:
        for i in range(LY.N_SLOTS):
            pb = model.body('pad%d' % i).id
            pg = [g for g in range(model.ngeom) if model.geom_bodyid[g] == pb]
            rec.add_body_tris(f'lane_{m}_pad{i}', tris(pg), moving=True, rgba=(0.9, 0.6, 0.1, 1), group='lane', pose_fn=pose_fn(pb))
    for s in screws:
        hd, hh, sd = s['dims']
        rec.add_screw(s['gid'], s['m'], s['L'], hd, hh, sd)
    return rec


def report(m, args, screws, result, fed, events, jams, ratchet, max_err, tsim, wall, feed_mode):
    nS = len(screws)
    ok = 0
    for i, s in enumerate(screws):
        r = result[i]
        ok += bool(r and r[0] == 'bin' and r[1] == expected_bin(s['L']))
    mode = 'pads' if args.pads else 'floor'
    print(f'lane {m}  {mode}  mu={args.mu}  rpm={args.rpm}  dt={args.dt}  screws={nS}  sim {tsim:.0f}s  wall {wall:.0f}s'
          f'  ({tsim / max(wall, 1e-9):.2f}x real time)')
    print(f'correct {ok}/{nS}   max disc lag {max_err:.1f} deg (torque limit {args.tmax} N*m)   lost steps {sum(n for _, n in ratchet.lost)}')
    if feed_mode:
        cnt = {}
        for r in result:
            cnt[r[0]] = cnt.get(r[0], 0) + 1
        nfed = sum(1 for f in fed if f is not None)
        dbl = sum(1 for e in events if e[2] == 'double')
        print(f'hopper: arrived {sum(1 for e in events if e[2] == "arrive")}, entered a slot {nfed}, '
              + ', '.join(f'{k} {v}' for k, v in sorted(cnt.items())) + f', double-loaded slots {dbl}')
        dly = [fed[i] - s['t'] for i, s in enumerate(screws) if fed[i] is not None]
        if dly:
            print(f'  time from chute to slot: median {sorted(dly)[len(dly) // 2]:.1f}s  max {max(dly):.1f}s')
    if jams:
        print(f'jams: {len(jams)} lost-step strokes; first at t={jams[0][0]:.1f}s, disc {jams[0][2]:.1f} deg')
        whos = {}
        for t, n, d, who in jams:
            if who:
                (i, lab), f = who[0]
                whos[(i, lab)] = whos.get((i, lab), 0) + 1
        for (i, lab), n in sorted(whos.items(), key=lambda kv: -kv[1])[:5]:
            print(f'  s{i} (L={screws[i]["L"]:.0f}) against {lab}: {n} strokes')
    byL = {}
    for i, s in enumerate(screws):
        byL.setdefault(s['L'], []).append(result[i])
    for L in sorted(byL):
        exp = expected_bin(L)

        def fmt(r):
            if r is None:
                return 'none'
            if r[0] == 'bin' and r[1] >= 0:
                return LY.BIN_NAMES[r[1]]
            if r[0] == 'spill' and r[1] >= 0:
                return 'spill:' + LY.BIN_NAMES[r[1]]
            return '%s@%.0f' % (r[0], r[2])
        print(f'  L={L:>4.0f}  expect {LY.BIN_NAMES[exp]:>6}  ->  ' + ', '.join(fmt(r) for r in byL[L]))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--lane', default='M3')
    ap.add_argument('--each', type=int, default=2, help='standalone: screws per length')
    ap.add_argument('--lengths', type=float, nargs='*', default=[6, 8, 10, 12, 16, 20, 25, 30, 35, 40, 45, 50])
    ap.add_argument('--mu', type=float, default=0.35)
    ap.add_argument('--rpm', type=float, default=30)
    ap.add_argument('--dt', type=float, default=5e-4, help='time step (s); 1e-4 = old default')
    ap.add_argument('--solref-k', type=float, default=2.5, help='contact time constant = k * dt')
    ap.add_argument('--cone', default='elliptic')
    ap.add_argument('--shank-prim', action='store_true', help='shank as a plain cylinder (no tip chamfer)')
    ap.add_argument('--condim', type=int, default=4)
    ap.add_argument('--tol', type=float, default=1e-8, help='solver tolerance')
    ap.add_argument('--kp', type=float, default=2.0)
    ap.add_argument('--tmax', type=float, default=0.1, help='disc torque limit (rubber band), N*m')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--trace', action='store_true')
    ap.add_argument('--profile', action='store_true', help='print MuJoCo timers / contact statistics')
    ap.add_argument('--record', help='v1 JSON recording (lane frame) for viewer/sim.html')
    ap.add_argument('--record-v2', help='screwsim-v2 recording (CAD world), e.g. ../viewer/simdata/lane_M3.json')
    ap.add_argument('--fps', type=float, default=30)
    ap.add_argument('--lip', type=float, default=0.0, help='slot lip slope towards the hub (deg); 5 breaks M3 pads')
    fl = ap.add_mutually_exclusive_group()
    fl.add_argument('--pads', dest='pads', action='store_true', default=None,
                    help='cam-driven pads riding with the disc (default with --chain / --synthetic-feed)')
    fl.add_argument('--floor', dest='pads', action='store_false', help='CAD stationary stepped floor (default standalone)')
    ap.add_argument('--stairs', action='store_true', help='floor mode: CAD-like 0.5 deg stair ramps')
    ap.add_argument('--pad-kp', type=float, default=400.0)
    ap.add_argument('--pad-kv', type=float, default=2.0)
    ap.add_argument('--pad-damp', type=float, default=0.5)
    ap.add_argument('--pad-arm', type=float, default=0.0)
    ap.add_argument('--fence-mu', type=float, default=None, help='experiment: friction of fences / sweeper')
    ap.add_argument('--slot-w', type=float, default=0.0, help='experiment: slot width (mm), CAD = shank + 0.6')
    ap.add_argument('--disc-t', type=float, default=0.0, help='experiment: disc thickness (mm), CAD = 5.5')
    ap.add_argument('--chain', help='chain input (rail_out.json format); entries with dest == lane are fed')
    ap.add_argument('--synthetic-feed', type=int, default=0, metavar='N', help='N synthetic arrivals at the chute end')
    ap.add_argument('--drain', type=float, default=60.0, help='feed modes: simulate this long after the last arrival (s)')
    ap.add_argument('--tend', type=float, default=0.0, help='stop at this sim time (s)')
    ap.add_argument('--jam-stop', type=int, default=10, help='stop after this many consecutive lost strokes (0 = never)')
    a = ap.parse_args()
    if a.pads is None and not (a.chain or a.synthetic_feed):
        a.pads = False
    run(a)

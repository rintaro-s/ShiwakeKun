"""Write stage recordings in the 'screwsim-v2' format (see RECORDING_FORMAT.md).

usage inside a stage simulation:

    rec = Recorder('lifter', fps=30)
    rec.add_body_from_geoms(model, 'lifter_static', geom_ids, moving=False, rgba=[.6,.6,.6,1])
    rec.add_body_from_geoms(model, 'comb', comb_geom_ids, moving=True, body_id=comb_body)
    sid = rec.add_screw(gid=17, m='M4', L=20)
    ...  every step:  rec.maybe_frame(model, data, t, {sid: qpos_adr, ...})
    rec.event(t, sid, 'rail_entry')
    rec.save('viewer/simdata/lifter.json')

All coordinates are CAD world millimetres.  If the simulation works in metres,
pass scale=1000 (the default assumes metres, as in lane_sim.py).
"""
import json
import mujoco
import numpy as np

FORMAT = 'screwsim-v2'


def _quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _unit_cyl(seg=20):
    t = []
    for i in range(seg):
        a0, a1 = 2 * np.pi * i / seg, 2 * np.pi * (i + 1) / seg
        c0, s0, c1, s1 = np.cos(a0), np.sin(a0), np.cos(a1), np.sin(a1)
        t += [(c0, s0, -1), (c1, s1, -1), (c1, s1, 1), (c0, s0, -1), (c1, s1, 1), (c0, s0, 1),
              (0, 0, 1), (c0, s0, 1), (c1, s1, 1), (0, 0, -1), (c1, s1, -1), (c0, s0, -1)]
    return np.array(t, float)


def _unit_box():
    v = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
    f = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    return v[np.array(f).ravel()]


def _unit_sphere(n=8):
    t = []
    for i in range(n):
        for j in range(2 * n):
            def p(a, b):
                return (np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a))
            a0, a1 = np.pi * i / n, np.pi * (i + 1) / n
            b0, b1 = np.pi * j / n, np.pi * (j + 1) / n
            t += [p(a0, b0), p(a1, b0), p(a1, b1), p(a0, b0), p(a1, b1), p(a0, b1)]
    return np.array(t)


def geom_triangles(model, g):
    """triangles (N*3, 3) of geom g in its BODY frame, model units"""
    typ = model.geom_type[g]
    s = model.geom_size[g]
    if typ == mujoco.mjtGeom.mjGEOM_MESH:
        mid = model.geom_dataid[g]
        va, vn = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        fa, fn = model.mesh_faceadr[mid], model.mesh_facenum[mid]
        v = model.mesh_vert[va:va + vn]
        tri = v[model.mesh_face[fa:fa + fn].ravel()]
    elif typ == mujoco.mjtGeom.mjGEOM_BOX:
        tri = _unit_box() * s[:3]
    elif typ == mujoco.mjtGeom.mjGEOM_CYLINDER:
        tri = _unit_cyl() * [s[0], s[0], s[1]]
    elif typ == mujoco.mjtGeom.mjGEOM_CAPSULE:
        cyl = _unit_cyl() * [s[0], s[0], s[1]]
        sp = _unit_sphere() * s[0]
        tri = np.vstack([cyl, sp + [0, 0, s[1]], sp - [0, 0, s[1]]])
    elif typ == mujoco.mjtGeom.mjGEOM_SPHERE:
        tri = _unit_sphere() * s[0]
    elif typ == mujoco.mjtGeom.mjGEOM_PLANE:
        return np.zeros((0, 3))
    else:
        return np.zeros((0, 3))
    R = _quat_mat(model.geom_quat[g])
    return tri @ R.T + model.geom_pos[g]


class Recorder:
    def __init__(self, stage, fps=30.0, scale=1000.0):
        self.stage, self.fps, self.scale = stage, fps, scale
        self.bodies, self.screws, self.frames, self.events = [], [], [], []
        self._moving = []      # (body_id or None, callable or None)

    # ---- geometry
    def add_body_tris(self, name, tris_mm, moving=False, rgba=(0.6, 0.6, 0.6, 1), group='', pose_fn=None, body_id=None):
        """tris_mm: (N*3,3) array in the body's local frame (mm).
        moving bodies need body_id (MuJoCo body, pose read from data.xpos/xquat) or pose_fn(data)->(pos_mm, quat)"""
        self.bodies.append({'name': name, 'moving': bool(moving), 'rgba': [round(float(c), 3) for c in rgba], 'group': group,
                            'tris': [round(float(v), 2) for v in np.asarray(tris_mm).ravel()]})
        if moving:
            self._moving.append((body_id, pose_fn))

    def add_body_from_geoms(self, model, name, geom_ids, moving=False, rgba=None, group='', body_id=None, pose_fn=None):
        """merge geoms into one rendered body.  Static: world frame.  Moving: frame of body_id."""
        parts = []
        for g in geom_ids:
            tri = geom_triangles(model, g)
            b = model.geom_bodyid[g]
            if not moving:      # bring to world using the body's world pose at the model's default configuration
                d = mujoco.MjData(model)
                mujoco.mj_forward(model, d)
                tri = tri @ d.xmat[b].reshape(3, 3).T + d.xpos[b]
            parts.append(tri)
        tris = np.vstack(parts) * self.scale if parts else np.zeros((0, 3))
        if rgba is None:
            rgba = model.geom_rgba[geom_ids[0]] if len(geom_ids) else (0.6, 0.6, 0.6, 1)
        self.add_body_tris(name, tris, moving, rgba, group, pose_fn, body_id)

    # ---- screws
    def add_screw(self, gid, m, L, head_d, head_h, shank_d):
        self.screws.append({'gid': gid, 'm': m, 'L': L, 'head_d': head_d, 'head_h': head_h, 'shank_d': shank_d})
        return len(self.screws) - 1

    # ---- frames
    def maybe_frame(self, data, t, screw_poses):
        """screw_poses: {sid: (pos_mm(3), quat(4))} for screws to draw now (hidden screws: leave out)"""
        if t + 1e-9 < len(self.frames) / self.fps:
            return
        mv = []
        for body_id, fn in self._moving:
            if fn is not None:
                p, q = fn(data)
            else:
                p, q = data.xpos[body_id] * self.scale, data.xquat[body_id]
            mv.append([round(float(v), 2) for v in p] + [round(float(v), 5) for v in q])
        sc = [[int(sid)] + [round(float(v), 2) for v in p] + [round(float(v), 4) for v in q] for sid, (p, q) in screw_poses.items()]
        self.frames.append([round(float(t), 3), mv, sc])

    def event(self, t, sid, kind, label=''):
        self.events.append([round(float(t), 3), int(sid), kind, label])

    def save(self, path, extra=None):
        out = {'format': FORMAT, 'stage': self.stage, 'fps': self.fps, 'bodies': self.bodies,
               'screws': self.screws, 'frames': self.frames, 'events': self.events}
        if extra:
            out.update(extra)
        with open(path, 'w') as f:
            json.dump(out, f, separators=(',', ':'), default=float)
        return path

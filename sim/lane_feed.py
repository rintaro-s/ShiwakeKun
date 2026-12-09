"""Screw arrivals for lane_sim.py: chain files (rail_out.json format) and a synthetic feed.

Chain entry (sim/RECORDING_FORMAT.md), CAD world mm / s:
  {"gid", "m", "L", "t", "pos": [x,y,z], "vel": [vx,vy,vz], "dest": "M3"}
optional (used when present): "quat": [w,x,y,z] screw orientation (screw local +Z = shank -> head),
"angvel": [wx,wy,wz] rad/s, "head_d"/"head_h"/"shank_d".
Without "quat" the screw is laid on the chute floor with a yaw drawn from its gid.
"""
import json
import math
import random

import numpy as np

import lane_geom as G
from lane_geom import LY

STD_LENGTHS = [6, 8, 10, 12, 16, 20, 25, 30, 35, 40, 45, 50]


def _quat_from_z(axis, roll=0.0):
    """quaternion turning local +Z onto 'axis' (world), with a roll about it"""
    z = np.asarray(axis, float)
    z = z / np.linalg.norm(z)
    ref = np.array([0, 0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0, 0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = math.cos(roll), math.sin(roll)
    x, y = c * x + s * y, -s * x + c * y
    return G.mat_to_quat(np.column_stack([x, y, z]))


def com_offset(L, head_d, head_h, shank_d):
    """distance of the centre of mass from the screw origin along +Z (head side positive)"""
    vh = head_d ** 2 * head_h
    vs = shank_d ** 2 * L
    return (vh * head_h / 2 - vs * L / 2) / (vh + vs)


def lying_pose(chute, L, dims, yaw, lateral, com_along=0.0):
    """screw lying on the chute floor (world): axis at 'yaw' in the floor plane (0 = head first down
    the chute), centre of mass 'com_along' mm before the floor end, 'lateral' mm across"""
    hd, hh, sd = dims
    l, w, uu, pe = chute['l'], chute['w'], chute['u'], chute['pe']
    axis = math.cos(yaw) * l + math.sin(yaw) * w
    c = com_offset(L, hd, hh, sd)
    com = pe - l * com_along + w * lateral + uu * (hd / 2 + 0.3)
    origin = com - axis * c
    return origin, _quat_from_z(axis)


def fits_chute(chute, L, dims, yaw, lateral):
    hd, hh, sd = dims
    half = chute['width'] / 2 - hd / 2 - 0.5
    c = com_offset(L, hd, hh, sd)
    ext = [math.sin(yaw) * (s - c) for s in (-L, hh)]       # lateral extent of tip / head end
    return all(abs(lateral + e) <= half for e in ext)


def exit_speed(chute, mu=0.35):
    """speed at the chute end for a screw sliding down its whole length from rest"""
    a = chute['angle'] * G.D2R
    acc = 9.81 * (math.sin(a) - mu * math.cos(a))
    return math.sqrt(max(0.05, 2 * acc * chute['length'] * G.MM))


def synthetic_feed(m, n, seed=1, t0=2.0, gap=(2.0, 4.0), lengths=None, mu=0.35):
    """n screws of size m, random standard lengths, one every gap[0]..gap[1] s, leaving the
    chute end of lane m lying on the chute floor, moving down the chute (world frame entries)"""
    rng = random.Random(seed)
    ch = G.chute_world(m)
    v0 = exit_speed(ch, mu)
    dims = G.screw_dims(m)
    out, t = [], t0
    for i in range(n):
        L = float(rng.choice(lengths or STD_LENGTHS))
        for _ in range(200):
            yaw = rng.uniform(-math.pi, math.pi)
            lat = rng.uniform(-ch['width'] / 2, ch['width'] / 2)
            if fits_chute(ch, L, dims, yaw, lat):
                break
        else:
            yaw, lat = 0.0, 0.0
        pos, q = lying_pose(ch, L, dims, yaw, lat)
        vel = ch['l'] * v0 * rng.uniform(0.8, 1.1) * 1000.0      # mm/s
        out.append({'gid': 10000 + i, 'm': m, 'L': L, 't': round(t, 3),
                    'pos': [round(float(v), 3) for v in pos], 'vel': [round(float(v), 1) for v in vel],
                    'quat': [round(float(v), 5) for v in q], 'dest': m, 'synthetic': True})
        t += rng.uniform(*gap)
    return out


def load_chain(path, m):
    """entries of a chain file for lane m (dest == m), sorted by time"""
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get('screws') or data.get('entries') or []
    ent = [e for e in data if e.get('dest') == m]
    ent.sort(key=lambda e: e['t'])
    return ent


def to_lane(m, entries, seed=1):
    """chain entries (world) -> spawn list in the lane frame (mm, mm/s, quat)"""
    F = G.LaneFrame(m)
    ch = None
    out = []
    for e in entries:
        dims = G.screw_dims(e.get('m', m), e)
        if 'quat' in e:
            qw = np.array(e['quat'], float)
        else:      # orientation not supplied: lying on the chute floor, yaw from the gid
            ch = ch or G.chute_world(m)
            rr = random.Random(seed * 100003 + int(e.get('gid', 0)))
            yaw = rr.uniform(-math.pi, math.pi)
            _, qw = lying_pose(ch, float(e['L']), dims, yaw, 0.0)
        out.append({'gid': int(e.get('gid', len(out))), 'm': e.get('m', m), 'L': float(e['L']), 't': float(e['t']),
                    'dims': dims, 'pos': F.p_lane(e['pos']), 'vel': F.v_lane(e.get('vel', [0, 0, 0])),
                    'quat': F.q_lane(qw), 'angvel': F.v_lane(e.get('angvel', [0, 0, 0])),
                    'synthetic': bool(e.get('synthetic'))})
    return out

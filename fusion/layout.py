# Global layout of the M x Length screw sorter v2 (mm).
# X = along the separator rail, Y = depth (+Y = front), Z = up.
# One motor turns one line shaft (along X) that drives the main stair lifter
# (crank) and four length-sorting lanes (eccentric -> link -> lever -> ratchet).
import math

# ---- target screws: DIN912 socket head cap screws ---------------------------
HEAD_D = {'M2': 3.8, 'M3': 5.5, 'M4': 7.0, 'M5': 8.5, 'M6': 10.0}
HEAD_H = {'M2': 2.0, 'M3': 3.0, 'M4': 4.0, 'M5': 5.0, 'M6': 6.0}
SHANK_D = {'M2': 2.0, 'M3': 3.0, 'M4': 4.0, 'M5': 5.0, 'M6': 6.0}
MAX_LEN = 50.0

# ---- separator rail (sorts by head diameter) ---------------------------------
RAIL_Z0 = 380.0                    # top of the rail lips at x = 0
RAIL_SLOPE_DEG = 15.0
SLOPE = math.tan(math.radians(RAIL_SLOPE_DEG))
RAIL_HALF_W = 14.0
HANG_CLEAR = 55.0                  # free space under the rail for hanging screws


def rail_z(x):
    return RAIL_Z0 - x * SLOPE


SEP_SECTIONS = [                   # (name, x_start, x_end, slot width)
    ('entry', 0.0, 80.0, 3.0),
    ('M2', 80.0, 122.0, 4.6),
    ('M3', 122.0, 167.0, 6.3),
    ('M4', 167.0, 212.0, 7.8),
    ('M5', 212.0, 257.0, 9.3),
    ('M6', 257.0, 302.0, 11.0),
    ('reject', 302.0, 327.0, 16.0),
]
RAIL_X_END = SEP_SECTIONS[-1][2]


def section(name):
    for s in SEP_SECTIONS:
        if s[0] == name:
            return s
    raise KeyError(name)


def section_cx(name):
    s = section(name)
    return (s[1] + s[2]) / 2.0


# ---- main stair lifter --------------------------------------------------------
LIFT_X0, LIFT_X1 = 8.0, 66.0
PLATE_T = 8.0
STEP_H = 21.0
N_PAIRS = 9
LIFT_Y1 = -RAIL_HALF_W
LIFT_Y0 = LIFT_Y1 - 2 * N_PAIRS * PLATE_T
ZB = RAIL_Z0 + 3.0 - N_PAIRS * STEP_H    # top of the lowest moving plate (down)
LIP_TILT = 2.1
CLEAR = 0.3
HOPPER_D = 120.0
LEG_SPLIT = 160.0

# ---- line shaft (8 mm rod or M8 threaded rod, 608 bearings) -------------------
YS, ZS = -35.0, 36.0
SHAFT_X0, SHAFT_X1 = -33.0, 430.0
CRANK_X = 37.0                     # lifter eccentric (x 30.5..37.5) + strap
CRANK_R = STEP_H / 2.0
BAR_Z = ZB - 45.0
PIN_Z = BAR_Z - 6.0                # comb pin height with the comb down
ROD_L = PIN_Z - ZS + CRANK_R       # con-rod length (crank pin at the bottom)
GEAR_M = 1.5
GEAR_Z_SHAFT, GEAR_Z_MOTOR = 30, 12          # 2.5 : 1 reduction
MOTOR_CD = GEAR_M * (GEAR_Z_SHAFT + GEAR_Z_MOTOR) / 2.0
MOTOR_Y, MOTOR_Z = YS + MOTOR_CD, ZS          # motor output shaft axis
GEAR_X0 = -32.0                    # gears x -32 .. -24
MOTOR_PLATE_X = (-38.0, -33.0)
MOTOR_D = 37.0                     # generic 37 mm gearmotor
MOTOR_SHAFT_OFFSET = 7.0           # output shaft offset from the motor axis (JGB37 type)
MOTOR_PCD = 31.0                   # 6 x M3 on this circle around the motor axis
PILLOW_X = [110.0, 262.0, 420.0]

# ---- lanes (length sorting: rotating slotted disc) -----------------------------
# Lane angle theta: 0 = hopper centre (towards the lane's rail section), positive
# = direction of travel (CCW seen from above).  world angle = lane_phi + theta.
LANE_POS = {'M3': (135.0, 100.0), 'M5': (315.0, 100.0),
            'M4': (185.0, -145.0), 'M6': (365.0, -145.0)}
# hopper direction, rounded to 30 deg so every lane uses the same bowl / base STL
LANE_PHI = {'M3': -90.0, 'M4': 90.0, 'M5': -120.0, 'M6': 120.0}
LANE_ORDER = ['M3', 'M4', 'M5', 'M6']


def lane_phi(m):
    return LANE_PHI[m]


def lane_xy(m, theta, r):
    x, y = LANE_POS[m]
    a = math.radians(lane_phi(m) + theta)
    return x + r * math.cos(a), y + r * math.sin(a)


ZD = 118.0                         # disc top (= head seat)
R_DISC = 50.0
DISC_T = 5.5
N_SLOTS = 24                       # = ratchet teeth: one slot per shaft turn
SLOT_R0 = 42.0                     # inner end of the slots (open at the rim)
CONE_DEG = 10.0                    # disc centre rises towards the hub
SLOT_W = {m: SHANK_D[m] + 0.6 for m in SHANK_D}
SLOT_TOP_W = {m: min(SHANK_D[m] + 2.0, HEAD_D[m] - 1.0) for m in SHANK_D}
FLOOR_R0, FLOOR_R1 = 38.0, 52.0
SHELF_BOT, SHELF_TOP = 30.0, 34.0
SHELF_R1 = 88.0
BIN_R0, BIN_R1 = 53.0, 86.0
BIN_TOP = ZD - 6.0
HOPPER_FLOOR_DEPTH = 53.0          # floor depth under the hopper (screws hang free)
HOPPER_HALF = 30.0                 # hopper sector: theta -30 .. +30
CHUTE_END_R, CHUTE_END_Z = 44.0, ZD + 22.0   # chute floor ends here (lane frame)
CHUTE_FOOT = (18.0, 53.5)          # (theta, r) of the two chute feet on the hopper wall
HOPPER_WALL_TOP = ZD + 32.0
LIFT_TRIG = 2.2                    # floor lifts screws with L >= T by >= 2.2 mm
FENCE_GAP = 1.5                    # fence bottom above an un-lifted head top
WIPER_GAP = 1.2
SWEEP_GAP = 1.0                    # final sweeper bottom above the disc
THRESH = [47.5, 42.5, 37.5, 32.5, 27.5, 22.5, 18.0, 14.0, 9.5]
BIN_NAMES = ['48+', '43-47', '38-42', '33-37', '28-32', '23-27', '19-22',
             '15-18', '10-14', '-9']
ST0 = 38.0                         # first ramp start
ST_RAMP = 7.5
ST_PITCH = 29.5
FENCE_GAMMA = 42.0                 # blade angle to the travel direction (< 45: no lock)
FENCE_R0, FENCE_R1 = 36.0, 53.0
SWEEP_R0 = 40.0
FENCE_T = 2.4
CROWN_Z0 = ZD + 40.0               # crown plate bottom
CROWN_T = 4.0
CROWN_R0, CROWN_R1 = 30.0, 60.0
POST_R = 93.0
POST_THETA = [33.0, 195.2]         # crown posts: after the hopper exit, and at the tray split


def plat_start(k):
    return ST0 + k * ST_PITCH + ST_RAMP


def fence_span_deg(r0=FENCE_R0):
    return math.degrees(math.log(FENCE_R1 / r0) / math.tan(math.radians(FENCE_GAMMA)))


def fence_a0(k):
    """Lane angle where fence k starts (at its inner radius). k = 9: final sweep."""
    if k < len(THRESH):
        return plat_start(k) - 3.0
    return fence_a0(len(THRESH) - 1) + ST_PITCH


def fence_theta(k, r):
    """Lane angle of fence k at radius r (log spiral: constant angle to travel)."""
    r0 = SWEEP_R0 if k >= len(THRESH) else FENCE_R0
    return fence_a0(k) + math.degrees(math.log(r / r0) / math.tan(math.radians(FENCE_GAMMA)))


FINAL_PLAT_END = fence_theta(len(THRESH), FENCE_R1) + 1.0
HOPPER_DROP = 360.0 - HOPPER_HALF


def floor_depth_knots():
    """(lane angle, depth below ZD) knots, linear in between, -25 .. 335."""
    pts = [(-HOPPER_HALF, HOPPER_FLOOR_DEPTH), (ST0, HOPPER_FLOOR_DEPTH)]
    for k, t in enumerate(THRESH):
        d = t - LIFT_TRIG
        pts.append((plat_start(k), d))
        end = plat_start(k + 1) - ST_RAMP if k + 1 < len(THRESH) else FINAL_PLAT_END
        pts.append((end, d))
    pts.append((HOPPER_DROP, HOPPER_FLOOR_DEPTH))
    return pts


def floor_depth(theta):
    t = theta % 360.0
    if t > HOPPER_DROP:
        t -= 360.0
    pts = floor_depth_knots()
    for (a0, d0), (a1, d1) in zip(pts[:-1], pts[1:]):
        if a0 <= t <= a1:
            return d0 + (d1 - d0) * (t - a0) / (a1 - a0) if a1 > a0 else d0
    return HOPPER_FLOOR_DEPTH


def bin_edges():
    """11 lane angles bounding the 10 bins; bin k is centred on fence k's drop point."""
    c0 = fence_a0(0) + 20.0
    return [c0 - ST_PITCH / 2.0 + j * ST_PITCH for j in range(len(THRESH) + 2)]


# ---- lane drive (world aligned, z from the table) -------------------------------
BASE_T = 5.0
PUSH_Z0, PUSH_Z1 = 5.2, 11.8       # push rod (slides along Y on the base plates)
LEVER_Z0, LEVER_Z1 = 12.4, 18.4
RATCHET_Z0, RATCHET_Z1 = 19.0, 27.0
BOSS_R = 10.0
LEVER_R = 28.0                     # drive pin radius on the lever
SWING = 10.0                       # half swing (deg): 20 deg stroke, 15 deg per tooth
ECC = LEVER_R * math.sin(math.radians(SWING))
ECC_R = 12.0                       # eccentric disc radius (contains the 8 mm shaft)
RATCHET_R_ROOT, RATCHET_R_TIP = 19.5, 23.0
ROTOR_R = 15.0                     # rotor tube (608 bearings inside, r 11)
FLANGE_R = 24.0
FLANGE_Z1 = ZD - DISC_T            # disc sits on the rotor flange
FLANGE_Z0 = FLANGE_Z1 - 4.0


def lane_pin_x(m):
    return LANE_POS[m][0] + LEVER_R


def hanger_holes():
    out = []
    for xa, xb in ((LIFT_X0 - 12, LIFT_X0 - 6), (LIFT_X1 + 6, LIFT_X1 + 12)):
        top = rail_z(xb) - 18.0
        for z in (top - 12, top - 35):
            out.append((xa, xb, -26.0, z))
    return out

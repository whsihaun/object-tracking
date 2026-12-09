"""Laser pan-tilt assembly sketch (v1): camera stand, shelf, MG90S pan J12 + tilt J13, laser J14.

The bracket is drawn as a common plastic MG90S / SG90 pan-tilt kit: pan servo fixed with its shaft up,
tilt servo lying on the pan bracket with its shaft to the side, L bracket on the tilt horn carrying the
laser (student approval 2026-12-09 21:02: draw the common kit, dimensions as assumptions). Every KIT
value is an assumption until the real kit is photographed and measured; the shelf height follows from
them so that the beam stays at the optical-axis height.

Rig frame (mm): x = camera -> board, y = camera's left, z = up from the plank top, x = 0 at the lens
front. Shared rig values are copied from rig_sketch_v4.py (cm there) and compared field by field.
Angles: pan + = beam turns to the camera's left (+y), tilt + = beam up; 0 / 0 = beam straight at the
board. These signs are this sketch's assumption until docs/frames.md (D2); the pulse direction comes
from the servo mapping measurement. Nothing here drives a servo or the laser, and no limit in
hw/limits.py is set from this sketch.
Run: python3 docs/design/cad/pantilt_sketch.py   (matplotlib, numpy) -> docs/design/images/pantilt_laser.png
"""
import ast
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Polygon, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE.parent / "images" / "pantilt_laser.png"
V4 = HERE / "rig_sketch_v4.py"
sys.path.insert(0, str(ROOT))
from hw import limits as LIM   # noqa: E402  (read only: the mover's ball box)

for _fam in ("AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
    if any(f.name == _fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _fam
        break
plt.rcParams["axes.unicode_minus"] = False

# ---------------- shared rig values (mm), same as rig_sketch_v4.py (cm there) ----------------
RIG = dict(
    D_BOARD=800.0, BOARD_W=600.0, BOARD_H=450.0, MARGIN=50.0,       # lens -> board face, board, work-area inset
    AXIS_H=200.0, CAM_Y=-30.0, LASER_Y=30.0,                          # optical axis = beam height, baseline 60
    STAND_X0=-40.0, STAND_X1=-22.0, STAND_HW=100.0,                   # camera stand, front face at x = -22
    STAND_HOLE=(60.0, 20.0),                                          # cable hole (y, z), dia 10 (proposal in v4)
    PCA1_BOX=(-19.0, 43.0, 55.0, 80.0, 0.0, 12.0),                    # PCA9685 #1 (J11) on the plank
    SERVO_LEAD=250.0, JUMPER_LEN=200.0,                               # assumptions in v4
    LENS_DFOV=130.0, PIX_MM=1.12e-3, SENSOR=(3280, 2464), CROP_WIDE=(3280, 1845),
    SV_L=22.8, SV_W=12.2, SV_H=22.7, SV_SHAFT_OFF=5.9,                # MG90S body (datasheet approx.)
    SV_TAB_L=32.5, SV_TAB_T=2.5, SV_TAB_FROM_TOP=7.0, HORN_TOP=10.0,
    D_BALL=103.4,                                                     # board face -> ball centre
)
V4_CM = ("D_BOARD", "BOARD_W", "BOARD_H", "MARGIN", "AXIS_H", "CAM_Y", "LASER_Y", "STAND_X0", "STAND_X1",
         "STAND_HW", "STAND_HOLE", "PCA1_BOX", "SERVO_LEAD", "JUMPER_LEN")
STAND_H = 260.0             # parts list: camera stand about 20 x 26 cm
STAND_T_SHELF = 5.0         # shelf thickness (v4 shelf 0.5 cm)

# ---------------- kit and parts (mm) -- ALL ASSUMPTIONS until the kit is photographed / measured -------------
KIT = dict(
    PAN_X=5.0,                     # pan axis 5 mm in front of the lens plane
    BASE_T=3.0, BASE_X=(-13.0, 24.0), BASE_Y=(-10.0, 10.0),            # base plate (rel. pan axis)
    POST_X=((-13.0, -8.0), (19.0, 24.0)),                             # posts under the pan servo tabs
    MID_T=3.0, MID_X=(-14.0, 25.0), MID_Y=(-14.0, 14.0),              # pan bracket plate on the pan horn
    GAP=1.0,                       # pan bracket plate -> tilt servo body
    POST_UP=2.0,                   # tilt-servo tab posts end this far above the tilt axis
    TOP_Z=14.0, TOP_T=3.0, TOP_X=(-8.0, 18.0), TOP_Y=(-10.0, 24.35),  # L bracket top plate (rel. tilt axis);
    # TOP_Z 12 was tried first: the plate came within 2 mm of the tilt servo at tilt -14 (inside the check range)
    ARM_X=(-7.0, 7.0), ARM_Z0=-7.0,                                   # L bracket arm on the tilt horn
    LASER_D=6.0, LASER_L=15.0, LASER_X0=-2.0,                         # laser module dia 6 x 15 (label not read)
    SHELF_FRONT=30.0, SHELF_Y=(-25.0, 30.0),                          # shelf: front edge rel. pan axis, y rel. laser
    CAM_PCB=(25.0, 24.0, 1.6), CAM_LENS=14.0, CAM_PCB_X=-12.0,        # IMX219 module: board, lens holder, PCB back
)
BOSS_H, HUB_Z0, HUB_R, HORN_ARM = 4.0, 4.5, 3.6, 16.0                  # cad/arm_cad.py values
CLEAR = 2.0                 # mm: parts closer than this count as touching (assumption)
CHECK_MARGIN = 5.0          # deg: the collision check covers the needed range plus this on every side
EXTRA_DEG = 2.0             # deg: required angle left before the beam leaves the board (assumption)
LOOP = 30.0                 # mm: slack loop on every lead that moves with pan or tilt (assumption)
SERVO_HALF = 90.0           # MG90S 0..180 deg (03 assumption) -> +-90 around the centre

C_WOOD, C_CAM, C_LASER, C_SERVO, C_TAB = "#d8b98a", "#12a39a", "#d62828", "#1f5fd6", "#9db8ee"
C_KIT, C_HORN, C_BRASS, C_PCA, C_BOARDC = "#6f7479", "#f4f4f4", "#c9a227", "#2b59c3", "#3a9d5d"
C_PAN_LEAD, C_TILT_LEAD, C_LAS_LEAD = "#8a4b14", "#e07b00", "#b0006e"


# ---------------- reading rig_sketch_v4.py without running it ----------------
def v4_values(path=V4):
    """Module-level constants of rig_sketch_v4.py, evaluated from the source (numbers, tuples, + - * /,
    names and subscripts only). Lines that need anything else are skipped."""
    ns = {}

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.Tuple):
            return tuple(ev(e) for e in n.elts)
        if isinstance(n, ast.Name):
            return ns[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            ops = {ast.Add: a.__add__, ast.Sub: a.__sub__, ast.Mult: a.__mul__, ast.Div: a.__truediv__}
            return ops[type(n.op)](b)
        if isinstance(n, ast.Subscript):
            return ev(n.value)[ev(n.slice)]
        raise ValueError

    for node in ast.parse(path.read_text()).body:
        if not isinstance(node, ast.Assign):
            continue
        try:
            val = ev(node.value)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError):
            continue
        for tgt in node.targets:
            if isinstance(tgt, ast.Name):
                ns[tgt.id] = val
            elif isinstance(tgt, ast.Tuple) and isinstance(val, tuple) and len(val) == len(tgt.elts):
                for e, v in zip(tgt.elts, val):
                    if isinstance(e, ast.Name):
                        ns[e.id] = v
    return ns


def check_constants(rig, v4):
    """Field-by-field comparison with rig_sketch_v4.py; returns (errors, fields compared)."""
    errs, n = [], 0
    for k, mine in rig.items():
        if k not in v4:
            errs.append(f"{k} not found in rig_sketch_v4.py")
            continue
        theirs = v4[k]
        scale = 10.0 if k in V4_CM else 1.0
        a = np.atleast_1d(np.asarray(mine, float))
        b = np.atleast_1d(np.asarray(theirs, float)) * scale
        n += a.size
        if a.shape != b.shape or not np.allclose(a, b, atol=0.051):
            errs.append(f"{k}: here {mine}, rig_sketch_v4 {theirs}{' cm' if scale > 1 else ''}")
    return errs, n


# ---------------- geometry ----------------
def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def ry_up(a):
    """Rotation about +y that turns +x upward for a > 0."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


class PanTilt:
    def __init__(self, rig=RIG, kit=KIT, tilt_sign=1.0):
        self.r, self.k, self.tilt_sign = rig, kit, tilt_sign
        r, k = rig, kit
        sv_top = k["BASE_T"] + r["SV_H"]                          # pan servo body top (rel. shelf top)
        self.mid_z = sv_top + r["HORN_TOP"]                       # pan bracket plate underside
        self.tilt_z = self.mid_z + k["MID_T"] + k["GAP"] + r["SV_W"] / 2
        self.lz = k["TOP_Z"] + k["TOP_T"] + k["LASER_D"] / 2      # beam above the tilt axis
        self.lx = k["LASER_X0"] + k["LASER_L"]                    # beam exit ahead of the tilt axis
        self.shelf_top = r["AXIS_H"] - self.tilt_z - self.lz
        self.pivot = np.array([k["PAN_X"], r["LASER_Y"], self.shelf_top])
        self.parts = self._parts()

    def _parts(self):
        r, k = self.r, self.k
        so, L, W, H = r["SV_SHAFT_OFF"], r["SV_L"], r["SV_W"], r["SV_H"]
        body_cx = -so + L / 2
        tab = (body_cx - r["SV_TAB_L"] / 2, body_cx + r["SV_TAB_L"] / 2)
        sv_top = k["BASE_T"] + H
        tz = self.tilt_z
        st, cy, ly, ah = self.shelf_top, r["CAM_Y"], r["LASER_Y"], r["AXIS_H"]
        pw, ph, pt = k["CAM_PCB"]
        cl = k["CAM_LENS"] / 2
        p = {}
        # (frame, box x0 x1 y0 y1 z0 z1, kind, label). abs = rig frame; fix = rel. pan axis on the shelf top;
        # pan = turns with pan; tilt = turns with pan and tilt, origin on the tilt axis.
        p["stand"] = ("abs", (r["STAND_X0"], r["STAND_X1"], -r["STAND_HW"], r["STAND_HW"], 0.0, STAND_H), "wood", "")
        p["cam_pcb"] = ("abs", (k["CAM_PCB_X"], k["CAM_PCB_X"] + pt, cy - pw / 2, cy + pw / 2, ah - ph / 2,
                                ah + ph / 2), "cam", "")
        p["cam_lens"] = ("abs", (k["CAM_PCB_X"] + pt, 0.0, cy - cl, cy + cl, ah - cl, ah + cl), "lens", "")
        p["shelf"] = ("abs", (r["STAND_X1"], k["PAN_X"] + k["SHELF_FRONT"], ly + k["SHELF_Y"][0],
                              ly + k["SHELF_Y"][1], st - STAND_T_SHELF, st), "wood", "")
        p["base"] = ("fix", (*k["BASE_X"], *k["BASE_Y"], 0.0, k["BASE_T"]), "kit", "")
        for i, (x0, x1) in enumerate(k["POST_X"]):
            p[f"post{i}"] = ("fix", (x0, x1, -W / 2, W / 2, k["BASE_T"], sv_top - r["SV_TAB_FROM_TOP"]
                                     - r["SV_TAB_T"]), "kit", "")
        p["pan_servo"] = ("fix", (-so, L - so, -W / 2, W / 2, k["BASE_T"], sv_top), "servo", "")
        p["pan_tabs"] = ("fix", (*tab, -W / 2, W / 2, sv_top - r["SV_TAB_FROM_TOP"] - r["SV_TAB_T"],
                                 sv_top - r["SV_TAB_FROM_TOP"]), "tab", "")
        p["pan_boss"] = ("fix", (-5.9, 5.9, -5.9, 5.9, sv_top, sv_top + BOSS_H), "servo", "")
        p["pan_hub"] = ("pan", (-HUB_R, HUB_R, -HUB_R, HUB_R, sv_top + HUB_Z0, self.mid_z), "horn", "")
        p["pan_horn_x"] = ("pan", (-HORN_ARM, HORN_ARM, -2.5, 2.5, self.mid_z - 2, self.mid_z), "horn", "")
        p["pan_horn_y"] = ("pan", (-2.5, 2.5, -HORN_ARM, HORN_ARM, self.mid_z - 2, self.mid_z), "horn", "")
        p["mid"] = ("pan", (*k["MID_X"], *k["MID_Y"], self.mid_z, self.mid_z + k["MID_T"]), "kit", "")
        # tilt servo lies on the pan bracket: length along x, width along z, shaft side (+y) outward
        y_top = H / 2
        t_tab_y = (y_top - r["SV_TAB_FROM_TOP"] - r["SV_TAB_T"], y_top - r["SV_TAB_FROM_TOP"])
        # posts behind the tilt servo tabs, up to the tab screw (tab centre = tilt axis height)
        p["mid_post0"] = ("pan", (k["MID_X"][0], tab[0] + 3.0, t_tab_y[0] - 4.0, t_tab_y[0],
                                  self.mid_z + k["MID_T"], tz + k["POST_UP"]), "kit", "")
        p["mid_post1"] = ("pan", (tab[1] - 3.0, k["MID_X"][1], t_tab_y[0] - 4.0, t_tab_y[0],
                                  self.mid_z + k["MID_T"], tz + k["POST_UP"]), "kit", "")
        p["tilt_servo"] = ("pan", (-so, L - so, -H / 2, H / 2, tz - W / 2, tz + W / 2), "servo", "")
        p["tilt_tabs"] = ("pan", (*tab, *t_tab_y, tz - W / 2, tz + W / 2), "tab", "")
        p["tilt_boss"] = ("pan", (-5.9, 5.9, y_top, y_top + BOSS_H, tz - 5.9, tz + 5.9), "servo", "")
        hub_y = (y_top + HUB_Z0, y_top + r["HORN_TOP"])
        p["tilt_hub"] = ("tilt", (-HUB_R, HUB_R, *hub_y, -HUB_R, HUB_R), "horn", "")
        p["tilt_horn"] = ("tilt", (-2.5, 2.5, hub_y[1] - 2, hub_y[1], -4.0, HORN_ARM - 4.0), "horn", "")
        arm_y = (hub_y[1], hub_y[1] + 3.0)
        p["arm"] = ("tilt", (*k["ARM_X"], *arm_y, k["ARM_Z0"], k["TOP_Z"] + k["TOP_T"]), "kit", "")
        p["top"] = ("tilt", (*k["TOP_X"], k["TOP_Y"][0], arm_y[1], k["TOP_Z"], k["TOP_Z"] + k["TOP_T"]), "kit", "")
        ld = k["LASER_D"]
        p["laser"] = ("tilt", (k["LASER_X0"], self.lx, -ld / 2, ld / 2, self.lz - ld / 2, self.lz + ld / 2),
                      "laser", "")
        return p

    # frames ------------------------------------------------------------
    def poses(self, pan_deg, tilt_deg):
        p, t = math.radians(pan_deg), math.radians(self.tilt_sign * tilt_deg)
        Rp = rz(p)
        return {"abs": (np.eye(3), np.zeros(3)), "fix": (np.eye(3), self.pivot),
                "pan": (Rp, self.pivot), "tilt": (Rp @ ry_up(t), self.pivot + Rp @ np.array([0, 0, self.tilt_z]))}

    def obbs(self, pan_deg=0.0, tilt_deg=0.0, names=None, offset=None):
        """name -> (centre, axes (columns), half extents) in the rig frame."""
        pose = self.poses(pan_deg, tilt_deg)
        out = {}
        for n in names or self.parts:
            fr, b, _, _ = self.parts[n]
            R, t = pose[fr]
            c = np.array([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2])
            h = np.array([(b[1] - b[0]) / 2, (b[3] - b[2]) / 2, (b[5] - b[4]) / 2])
            cw = R @ c + t
            if offset and n in offset:
                cw = cw + np.asarray(offset[n], float)
            out[n] = (cw, R, h)
        return out

    def beam(self, pan_deg, tilt_deg):
        """Beam origin and direction (vectorised over arrays of angles)."""
        p = np.radians(np.asarray(pan_deg, float))
        t = np.radians(self.tilt_sign * np.asarray(tilt_deg, float))
        cp, sp, ct, stt = np.cos(p), np.sin(p), np.cos(t), np.sin(t)
        opx = ct * self.lx - stt * self.lz
        opz = self.tilt_z + stt * self.lx + ct * self.lz
        o = (self.pivot[0] + cp * opx, self.pivot[1] + sp * opx, self.pivot[2] + opz)
        d = (cp * ct, sp * ct, stt)
        return o, d

    def hit(self, pan_deg, tilt_deg, x_plane):
        o, d = self.beam(pan_deg, tilt_deg)
        s = (x_plane - o[0]) / d[0]
        return o[1] + s * d[1], o[2] + s * d[2]

    def aim(self, x, y, z):
        """(pan, tilt) in deg that put the beam through (x, y, z); Newton with a numeric Jacobian."""
        q = np.array([math.degrees(math.atan2(y - self.pivot[1], x - self.pivot[0])),
                      math.degrees(math.atan2(z - self.r["AXIS_H"], x - self.pivot[0]))])
        for _ in range(30):
            f = np.array(self.hit(*q, x)) - (y, z)
            if np.max(np.abs(f)) < 1e-6:
                return q
            J = np.empty((2, 2))
            for j in range(2):
                dq = np.zeros(2)
                dq[j] = 1e-4
                J[:, j] = (np.array(self.hit(*(q + dq), x)) - (y, z) - f) / 1e-4
            q = q - np.linalg.solve(J, f)
        raise RuntimeError(f"aim did not converge for {(x, y, z)}")

    def beam_exit(self, pan=0.0, tilt=0.0):
        o, _ = self.beam(pan, tilt)
        return np.array([float(v) for v in o])


# ---------------- collisions (separating axis test on oriented boxes) ----------------
def obb_hit(a, b, margin=0.0):
    """True if box a, grown by margin, overlaps box b (15 separating axes; rig-frame axes first)."""
    ca, Ra, ha = a
    cb, Rb, hb = b
    d = cb - ca
    if np.any(np.abs(d) > np.abs(Ra) @ ha + np.abs(Rb) @ hb + margin):
        return False
    cr = np.cross(Ra.T[:, None, :], Rb.T[None, :, :]).reshape(9, 3)
    ax = np.vstack([Ra.T, Rb.T, cr])
    n = np.linalg.norm(ax, axis=1)
    ax = ax[n > 1e-9] / n[n > 1e-9, None]
    ra = np.abs(ax @ Ra) @ ha + margin
    rb = np.abs(ax @ Rb) @ hb
    return not np.any(np.abs(ax @ d) > ra + rb)


# designed contacts (part sits on / is screwed to the other)
TOUCH = {frozenset(p) for p in [("pan_hub", "pan_boss"), ("tilt_hub", "tilt_boss"), ("arm", "tilt_horn"),
                                 ("arm", "tilt_hub"), ("tilt_horn", "tilt_boss")]}


def collisions(m, pan, tilt, margin=CLEAR, first=False):
    ob = m.obbs(pan, tilt)
    fixed = [n for n, v in m.parts.items() if v[0] in ("abs", "fix")]
    panp = [n for n, v in m.parts.items() if v[0] == "pan"]
    tiltp = [n for n, v in m.parts.items() if v[0] == "tilt"]
    pairs = [(a, b) for a in panp + tiltp for b in fixed] + [(a, b) for a in tiltp for b in panp]
    out = []
    for a, b in pairs:
        if frozenset((a, b)) in TOUCH:
            continue
        if obb_hit(ob[a], ob[b], margin):
            out.append((a, b))
            if first:
                return out
    return out


def free_range(m, axis, step=0.25, limit=SERVO_HALF):
    """Largest |angle| reachable from 0 along one axis (other axis 0) without a collision."""
    res = []
    for sgn in (-1, 1):
        a = 0.0
        while abs(a) < limit:
            nxt = a + sgn * step
            if collisions(m, *((nxt, 0.0) if axis == "pan" else (0.0, nxt)), first=True):
                break
            a = nxt
        res.append(a)
    return tuple(res)


# ---------------- needed angles ----------------
def edge_samples(y0, y1, z0, z1, n=24):
    s = np.linspace(0, 1, n)
    ys = np.concatenate([y0 + (y1 - y0) * s, np.full(n, y1), y1 - (y1 - y0) * s, np.full(n, y0)])
    zs = np.concatenate([np.full(n, z0), z0 + (z1 - z0) * s, np.full(n, z1), z1 - (z1 - z0) * s])
    return ys, zs


def work_area(rig):
    hw = rig["BOARD_W"] / 2 - rig["MARGIN"]
    return -hw, hw, rig["MARGIN"], rig["BOARD_H"] - rig["MARGIN"]


def ball_box(rig):
    (h0, h1), (z0, z1) = LIM.MOVER_BALL_AREA_MM      # h = camera's right = -y
    return -h1, -h0, z0, z1, rig["D_BOARD"] - rig["D_BALL"]


def needed(m):
    """Angle ranges that put the beam on every point of the board work area and of the ball box."""
    r = m.r
    out = {}
    y0, y1, z0, z1 = work_area(r)
    ys, zs = edge_samples(y0, y1, z0, z1)
    q = np.array([m.aim(r["D_BOARD"], y, z) for y, z in zip(ys, zs)])
    out["board"] = (q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max())
    by0, by1, bz0, bz1, bx = ball_box(r)
    ys, zs = edge_samples(by0, by1, bz0, bz1)
    q = np.array([m.aim(bx, y, z) for y, z in zip(ys, zs)])
    out["ball"] = (q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max())
    hy = [m.hit(*a, r["D_BOARD"]) for a in q]
    out["ball_on_board"] = (min(h[0] for h in hy), max(h[0] for h in hy), min(h[1] for h in hy),
                            max(h[1] for h in hy))
    # point model of 03 / rig_sketch_v4: beam from (0, LASER_Y, AXIS_H), board plane
    d = r["D_BOARD"]
    out["point"] = (math.degrees(math.atan((y0 - r["LASER_Y"]) / d)), math.degrees(math.atan((y1 - r["LASER_Y"]) / d)),
                    math.degrees(math.atan((z0 - r["AXIS_H"]) / d)), math.degrees(math.atan((z1 - r["AXIS_H"]) / d)))
    u = [out["board"], out["ball"]]
    out["union"] = (min(a[0] for a in u), max(a[1] for a in u), min(a[2] for a in u), max(a[3] for a in u))
    return out


# ---------------- checks (each returns a list of error strings) ----------------
TEXT_03 = (-19.0, 15.0, -11.0, 14.0)      # 03 section 1: pan about -19..+15, tilt about -11..+14


def check_signs(m):
    errs = []
    r = m.r
    y0, z0 = m.hit(0.0, 0.0, r["D_BOARD"])
    if abs(y0 - r["LASER_Y"]) > 0.5 or abs(z0 - r["AXIS_H"]) > 0.5:
        errs.append(f"beam at 0/0 hits ({y0:.1f}, {z0:.1f}), not ({r['LASER_Y']}, {r['AXIS_H']})")
    if m.hit(10.0, 0.0, r["D_BOARD"])[0] <= y0:
        errs.append("pan +10 does not move the beam to +y (camera's left)")
    if m.hit(0.0, 10.0, r["D_BOARD"])[1] <= z0:
        errs.append("tilt +10 does not move the beam up")
    return errs


def check_vs_03(m, nd):
    b = nd["board"]
    return [f"{name}: {v:+.1f} deg here vs about {t:+.0f} in 03" for name, v, t in
            zip(("pan min", "pan max", "tilt min", "tilt max"), b, TEXT_03) if abs(v - t) > 1.0]


def check_clear(m, nd, step=1.0, first=True):
    p0, p1, t0, t1 = nd["union"]
    pans = np.arange(math.floor(p0 - CHECK_MARGIN), math.ceil(p1 + CHECK_MARGIN) + step / 2, step)
    tilts = np.arange(math.floor(t0 - CHECK_MARGIN), math.ceil(t1 + CHECK_MARGIN) + step / 2, step)
    errs = []
    for pa in pans:
        for ti in tilts:
            c = collisions(m, pa, ti, first=first)
            if c:
                errs.append(f"pan {pa:+.0f} tilt {ti:+.0f}: {c[0][0]} vs {c[0][1]}")
                if first:
                    return errs, len(pans) * len(tilts)
    return errs, len(pans) * len(tilts)


def fov_wide(rig):
    half_diag = math.hypot(*rig["SENSOR"]) / 2 * rig["PIX_MM"]
    f = half_diag / math.radians(rig["LENS_DFOV"] / 2)
    return tuple(2 * math.degrees(c / 2 * rig["PIX_MM"] / f) for c in rig["CROP_WIDE"])


def visible(rig, pts):
    """Equidistant lens model, widest crop of rig_sketch_v4 (130 deg assumption)."""
    hf, vf = fov_wide(rig)
    v = pts - np.array([0.0, rig["CAM_Y"], rig["AXIS_H"]])
    rho = np.hypot(v[:, 1], v[:, 2])
    th = np.degrees(np.arctan2(rho, v[:, 0]))
    with np.errstate(invalid="ignore", divide="ignore"):
        u = np.where(rho > 0, th * (-v[:, 1]) / rho, 0.0)
        w = np.where(rho > 0, th * v[:, 2] / rho, 0.0)
    return (v[:, 0] > 0) & (np.abs(u) <= hf / 2) & (np.abs(w) <= vf / 2)


def box_points(ob, n=3):
    c, R, h = ob
    g = np.linspace(-1, 1, n)
    loc = np.array([(a, b, d) for a in g for b in g for d in g]) * h
    return loc @ R.T + c


def check_fov(m, nd):
    p0, p1, t0, t1 = nd["union"]
    names = [n for n, v in m.parts.items() if n not in ("stand", "cam_pcb", "cam_lens")]
    errs, npts = [], 0
    for pa, ti in [(0, 0), (p0, t0), (p0, t1), (p1, t0), (p1, t1)]:
        ob = m.obbs(pa, ti, names)
        for n in names:
            pts = box_points(ob[n])
            npts += len(pts)
            if visible(m.r, pts).any():
                errs.append(f"{n} in the camera view at pan {pa:+.1f} tilt {ti:+.1f}")
    return errs, npts


def board_margins(m, nd):
    """Degrees left beyond the board-work-area range before the beam leaves the board, per side."""
    r = m.r
    bw, bh, d = r["BOARD_W"] / 2, r["BOARD_H"], r["D_BOARD"]
    y0, y1, z0, z1 = work_area(r)
    ys, zs = np.linspace(y0, y1, 9), np.linspace(z0, z1, 9)
    top = min(m.aim(d, y, bh)[1] - m.aim(d, y, z1)[1] for y in ys)
    bottom = min(m.aim(d, y, z0)[1] - m.aim(d, y, 0.0)[1] for y in ys)
    left = min(m.aim(d, bw, z)[0] - m.aim(d, y1, z)[0] for z in zs)
    right = min(m.aim(d, y0, z)[0] - m.aim(d, -bw, z)[0] for z in zs)
    return dict(top=top, bottom=bottom, left=left, right=right)


def check_board_margin(m, nd):
    mg = board_margins(m, nd)
    return [f"{k}: {v:.1f} deg < {EXTRA_DEG} before the beam leaves the board" for k, v in mg.items() if v < EXTRA_DEG]


def path_len(*pts):
    return sum(math.dist(p, q) for p, q in zip(pts, pts[1:]))


def cable_routes(m):
    r, k = m.r, m.k
    px, ly, st, tz = k["PAN_X"], r["LASER_Y"], m.shelf_top, m.tilt_z
    sf = px + k["SHELF_FRONT"] + 3.0
    pca = r["PCA1_BOX"]
    head = ((pca[0] + pca[1]) / 2, pca[2], pca[5])                       # J11 servo headers (v4 _pca1_ch)
    far = px + r["SV_L"] - r["SV_SHAFT_OFF"]       # assumption: the lead leaves the body end away from the shaft
    hy, hz = r["STAND_HOLE"]
    sy1 = ly + k["SHELF_Y"][1]
    ex = m.beam_exit()
    routes = {
        "pan": [(far, ly, st + k["BASE_T"] + 3), (sf, ly, st + k["BASE_T"] + 3), (sf, ly, 20.0),
                (sf, head[1] - 3, 20.0), (head[0], head[1] - 3, head[2]), head],
        "tilt": [(far, ly, st + tz - 3), (far + 8, ly - 6, st + tz - 3), (sf, ly - 6, st + 2), (sf, ly - 6, 20.0),
                 (sf, head[1] - 6, 20.0), (head[0] + 3, head[1] - 6, head[2]), (head[0] + 3, head[1], head[2])],
        "laser": [(ex[0] - k["LASER_L"], ly, r["AXIS_H"]), (px - 14, ly + 18, r["AXIS_H"] - 4),
                  (r["STAND_X1"] + 4, sy1 + 4, st + 8), (r["STAND_X1"] + 4, sy1 + 4, st - 12),
                  (r["STAND_X1"] + 2, hy, hz + 10), (r["STAND_X1"], hy, hz), (r["STAND_X0"], hy, hz)],
    }
    lens = {"pan": path_len(*routes["pan"]), "tilt": path_len(*routes["tilt"]) + LOOP,
            "laser": path_len(*routes["laser"]) + LOOP}
    return routes, lens


def check_cables(m, nd):
    _, lens = cable_routes(m)
    return [f"{k} lead needs {lens[k]:.0f} mm > {m.r['SERVO_LEAD']:.0f} mm" for k in ("pan", "tilt")
            if lens[k] > m.r["SERVO_LEAD"]]


# lead lengths compare two assumptions (MG90S lead 250, slack loop 30): a shortfall is reported, not fatal
WARN_ONLY = ("cables",)


def check_servo_range(m, nd):
    p0, p1, t0, t1 = nd["union"]
    return [f"needed {v:+.1f} deg is outside the MG90S +-{SERVO_HALF:.0f}" for v in (p0, p1, t0, t1)
            if abs(v) + CHECK_MARGIN > SERVO_HALF]


# ---------------- run the checks ----------------
def run_all(m, v4, rig=RIG):
    nd = needed(m)
    res = {}
    res["constants"], n_fields = check_constants(rig, v4)
    res["signs"] = check_signs(m)
    res["vs_03"] = check_vs_03(m, nd)
    res["clear"], n_cfg = check_clear(m, nd)
    res["fov"], n_pts = check_fov(m, nd)
    res["board"] = check_board_margin(m, nd)
    res["cables"] = check_cables(m, nd)
    res["servo"] = check_servo_range(m, nd)
    return nd, res, dict(fields=n_fields, configs=n_cfg, points=n_pts)


def positive_controls(v4):
    """Each deliberately wrong input must be caught by the named check."""
    def kit(**kw):
        return dict(KIT, **kw)

    def rig(**kw):
        return dict(RIG, **kw)

    cases = [
        ("baseline 60 -> 10 mm (kit into the camera)", "clear", PanTilt(rig(LASER_Y=-20.0))),
        ("top plate 4 mm lower (hits the tilt servo)", "clear", PanTilt(kit=kit(TOP_Z=KIT["TOP_Z"] - 4.0))),
        ("tilt sign flipped", "signs", PanTilt(tilt_sign=-1.0)),
        ("pan axis 60 mm in front of the lens", "fov", PanTilt(kit=kit(PAN_X=60.0))),
        ("work area 30 mm closer to the board edge", "board", PanTilt(rig(MARGIN=20.0))),
        ("board 100 mm closer", "vs_03", PanTilt(rig(D_BOARD=700.0))),
        ("servo lead 150 mm", "cables", PanTilt(rig(SERVO_LEAD=150.0))),
        ("v4 value changed (LASER_Y 31)", "constants", None),
    ]
    fns = {"clear": lambda m, nd: check_clear(m, nd)[0], "signs": lambda m, nd: check_signs(m),
           "fov": lambda m, nd: check_fov(m, nd)[0], "board": check_board_margin, "vs_03": check_vs_03,
           "cables": check_cables}
    caught = []
    for name, key, m in cases:
        if key == "constants":
            errs = check_constants(dict(RIG, LASER_Y=31.0), v4)[0]
        else:
            errs = fns[key](m, needed(m))
        if not errs:
            raise SystemExit(f"positive control NOT caught: {name} ({key})")
        caught.append((name, errs[0]))
    return caught


# ---------------- drawing helpers ----------------
KIND = {"wood": (C_WOOD, 1.0), "cam": (C_CAM, 1.0), "lens": ("#2b2b2b", 1.0), "kit": (C_KIT, 0.95),
        "servo": (C_SERVO, 1.0), "tab": (C_TAB, 1.0), "horn": (C_HORN, 1.0), "laser": (C_BRASS, 1.0)}


def hull(pts):
    pts = sorted(set(map(tuple, np.round(pts, 6))))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


def corners(ob):
    c, R, h = ob
    s = np.array([(a, b, d) for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)])
    return (s * h) @ R.T + c


def draw_parts(ax, m, view, pan=0.0, tilt=0.0, names=None, ghost=(), offset=None, alpha=None, z0=2, lw=0.6,
               ls="-", edge="k", fill=True):
    """Project boxes on a view: front (y, z, viewer at +x), side (x, z, viewer at -y), top (x, y)."""
    ij, depth, sign = {"front": ((1, 2), 0, 1), "side": ((0, 2), 1, -1), "top": ((0, 1), 2, 1)}[view]
    ob = m.obbs(pan, tilt, names, offset)
    order = sorted(ob, key=lambda n: sign * ob[n][0][depth])
    for i, n in enumerate(order):
        col, a = KIND[m.parts[n][2]]
        poly = hull(corners(ob[n])[:, list(ij)])
        g = n in ghost
        ax.add_patch(Polygon(poly, closed=True, fc=col if (fill and not g) else "none",
                             ec=edge if not g else col, lw=lw if not g else 0.9, ls=ls if not g else "--",
                             alpha=alpha if alpha is not None else a, zorder=z0 + i * 0.01))


def tag(ax, xy, text, xytext, color=C_SERVO, fs=7.5, tc="white"):
    ax.annotate(text, xy=xy, xytext=xytext, fontsize=fs, color=tc, fontweight="bold", ha="center", va="center",
                zorder=30, bbox=dict(fc=color, ec="k", boxstyle="round,pad=0.25"),
                arrowprops=dict(arrowstyle="-", color=color, lw=1.1))


def note(ax, xy, text, xytext, fs=7, color="k"):
    ax.annotate(text, xy=xy, xytext=xytext, fontsize=fs, color=color, ha="center", va="center", zorder=29,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6),
                arrowprops=dict(arrowstyle="-", color=color, lw=0.7))


def dim(ax, p0, p1, text, offset=(0, 0), color="k", fs=7.5, rot=0):
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="<->", color=color, lw=0.9), zorder=25)
    ax.text((p0[0] + p1[0]) / 2 + offset[0], (p0[1] + p1[1]) / 2 + offset[1], text, ha="center", va="center",
            fontsize=fs, color=color, rotation=rot, zorder=26, bbox=dict(fc="white", ec="none", pad=0.4))


def route(ax, pts, ij, color, label=None, lw=1.6, ls="-"):
    a = np.array(pts)[:, list(ij)]
    ax.plot(a[:, 0], a[:, 1], color=color, lw=lw, ls=ls, zorder=20, solid_capstyle="round", label=label)


def box3d(ax, ob, color, alpha=0.95, zorder=1):
    v = corners(ob)
    # corner order: index = 4a + 2b + d over (-1, 1)^3
    faces = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    pc = Poly3DCollection([[v[i] for i in f] for f in faces], facecolor=color, edgecolor="k", lw=0.25, alpha=alpha)
    pc.set_zorder(zorder)
    ax.add_collection3d(pc)


# ---------------- figure ----------------
def draw(m, nd, res, counts, controls, free, routes, lens, margins, coll_grid):
    r, k = m.r, m.k
    st, tz, ly, ah = m.shelf_top, m.tilt_z, r["LASER_Y"], r["AXIS_H"]
    ex = m.beam_exit()
    fig = plt.figure(figsize=(22, 19.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.12, 1.0, 0.58], hspace=0.24, wspace=0.16,
                          left=0.04, right=0.985, top=0.94, bottom=0.02)
    fig.suptitle("레이저 팬틸트 조립도 v1 — 카메라 받침 · 선반 · MG90S pan (J12, PCA9685 #1 ch0) + tilt (J13, ch1) · "
                 "레이저 J14   단위 mm, 키트 치수는 전부 가정 (흔한 플라스틱 키트형, 실물 사진 · 실측으로 고침)",
                 fontsize=14, fontweight="bold")
    p0, p1, t0, t1 = nd["board"]

    # ① 3D -----------------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0], projection="3d", computed_zorder=False)
    ax.set_title("① 조립 모습 (배경판 쪽 위에서 본 등각, 받침은 일부만)", fontsize=11)
    crop = PanTilt(r, k)
    crop.parts["stand"] = ("abs", (r["STAND_X0"], r["STAND_X1"], -55.0, 75.0, st - 30, ah + 28), "wood", "")
    ob = crop.obbs()
    elev, azim = math.radians(24), math.radians(32)
    eye = np.array([math.cos(elev) * math.cos(azim), math.cos(elev) * math.sin(azim), math.sin(elev)])
    for i, n in enumerate(sorted(ob, key=lambda n: (n != "stand", float(ob[n][0] @ eye)))):
        col, a = KIND[crop.parts[n][2]]
        box3d(ax, ob[n], col, 0.3 if n == "stand" else a, zorder=i)
    ax.plot([ex[0], 75], [ly, ly], [ah, ah], color=C_LASER, lw=1.6, zorder=100)
    ax.plot([k["PAN_X"]] * 2, [ly] * 2, [st - 8, st + tz + 25], color="k", lw=0.8, ls="-.")
    ax.plot([k["PAN_X"]] * 2, [ly - 30, ly + 34], [st + tz] * 2, color="k", lw=0.8, ls="-.")
    ax.text(k["PAN_X"], ly, st + tz + 30, "pan 축", fontsize=8, ha="center")
    ax.text(k["PAN_X"], ly + 40, st + tz, "tilt 축", fontsize=8)
    ax.text(72, ly, ah + 6, "빛 → 배경판", color=C_LASER, fontsize=8)
    ax.text(0, r["CAM_Y"], ah + 20, "카메라", color=C_CAM, fontsize=8, ha="center")
    ax.set_xlim(-45, 75)
    ax.set_ylim(-55, 75)
    ax.set_zlim(st - 30, ah + 28)
    ax.set_box_aspect((120, 130, ah + 28 - st + 30))
    ax.view_init(elev=24, azim=32)
    ax.set_xlabel("x (배경판 쪽)", fontsize=8)
    ax.set_ylabel("y (카메라 왼쪽 +)", fontsize=8)
    ax.set_zlabel("z (바닥판 위)", fontsize=8)
    ax.tick_params(labelsize=7)

    # ② front ----------------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    ax.set_title("② 정면도 (배경판 쪽에서 카메라를 봄) — 가로 = y, 카메라에서 볼 때 왼쪽 +", fontsize=11)
    draw_parts(ax, m, "front")
    pca = r["PCA1_BOX"]
    ax.add_patch(Rectangle((pca[2], pca[4]), pca[3] - pca[2], pca[5] - pca[4], fc=C_PCA, ec="k", zorder=3))
    ax.add_patch(Circle(r["STAND_HOLE"], 5, fc="white", ec="#8e44ad", lw=1.2, zorder=4))
    ax.plot([-90, 100], [0, 0], color="k", lw=1.5)
    for key, c in (("pan", C_PAN_LEAD), ("tilt", C_TILT_LEAD), ("laser", C_LAS_LEAD)):
        route(ax, routes[key], (1, 2), c)
    ax.add_patch(Circle((ly, ah), 1.6, fc=C_LASER, ec="k", zorder=40))
    dim(ax, (r["CAM_Y"], ah + 30), (ly, ah + 30), "기선 60 (03)", (0, 4))
    dim(ax, (88, 0), (88, ah), "빛 높이 200 = 광축 (03)", (0, 0), rot=90)
    dim(ax, (-80, 0), (-80, st), f"선반 윗면 {st:.1f}", (0, 0), rot=90, color="#7a5a2b")
    tag(ax, (ly, m.obbs(names=["pan_servo"])["pan_servo"][0][2]), "J12 pan (ch0)", (70, st - 25))
    tag(ax, (ly - 8, st + tz), "J13 tilt (ch1)", (-10, st + tz + 40))
    tag(ax, (ly, ah + 2), "J14 레이저", (75, ah + 50), color=C_BRASS, tc="k")
    note(ax, (r["CAM_Y"], ah), "카메라 (IMX219, 고정)", (-55, ah + 50), color=C_CAM)
    note(ax, (ly + 20, st - 2), "선반 (받침에 나사 + 삼각 받침)", (40, st - 60))
    note(ax, r["STAND_HOLE"], "받침 구멍 Ø10 → 받침 뒤 J5", (5, 55), color="#8e44ad")
    note(ax, ((pca[2] + pca[3]) / 2, pca[5]), "J11 PCA9685 #1 (바닥판)", (70, 40), color=C_PCA)
    ax.text(-95, ah - 30, "받침판 (뒤)", fontsize=8, color="#7a5a2b")
    ax.set_xlim(-100, 105)
    ax.set_ylim(-5, ah + 70)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_xlabel("y (mm)")
    ax.set_ylabel("z (mm, 바닥판 위)")

    # ③ side ----------------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    ax.set_title("③ 옆면도 (카메라 오른쪽에서 봄) — 기울기 범위 · 선 경로", fontsize=11)
    names = [n for n in m.parts if not n.startswith("cam")]
    draw_parts(ax, m, "side", names=names)
    draw_parts(ax, m, "side", names=["cam_pcb", "cam_lens"], fill=False, ls="--", edge=C_CAM, z0=50, lw=1.0)
    ax.add_patch(Rectangle((pca[0], pca[4]), pca[1] - pca[0], pca[5] - pca[4], fc=C_PCA, ec="k", zorder=3))
    ax.plot([-60, 130], [0, 0], color="k", lw=1.5)
    for key, c in (("pan", C_PAN_LEAD), ("tilt", C_TILT_LEAD), ("laser", C_LAS_LEAD)):
        route(ax, routes[key], (0, 2), c)
    for ti, ls_ in ((0.0, "-"), (t0, ":"), (t1, ":")):
        o, d = m.beam(0.0, ti)
        s = (130 - o[0]) / d[0]
        ax.plot([o[0], 130], [o[2], o[2] + s * d[2]], color=C_LASER, lw=1.4 if ti == 0 else 1.0, ls=ls_, zorder=35)
    ax.text(128, ah + 40, f"tilt {t1:+.1f}° (판 작업 영역 위 끝)", color=C_LASER, fontsize=7.5, ha="right")
    ax.text(128, ah - 34, f"tilt {t0:+.1f}° (아래 끝)", color=C_LASER, fontsize=7.5, ha="right")
    ax.plot([k["PAN_X"]] * 2, [st - 12, st + tz + 28], color="k", lw=0.8, ls="-.", zorder=36)
    ax.add_patch(Circle((k["PAN_X"], st + tz), 2.2, fc="white", ec="k", lw=1, zorder=37))
    ax.plot([k["PAN_X"]], [st + tz], "k+", ms=6, zorder=38)
    note(ax, (k["PAN_X"], st + tz), f"tilt 축 (선반 위 {tz:.1f})", (-30, st + tz + 45))
    note(ax, (k["PAN_X"], st - 10), "pan 축", (-30, st - 30))
    dim(ax, (k["PAN_X"] + 42, st), (k["PAN_X"] + 42, ah), f"{ah - st:.1f}", (6, 0), rot=90)
    dim(ax, (r["STAND_X1"], st - 22), (k["PAN_X"], st - 22), f"받침 → pan 축 {k['PAN_X'] - r['STAND_X1']:.0f}", (20, -6))
    note(ax, (-6, ah), "카메라 (앞쪽, 점선)", (-5, ah + 58), color=C_CAM)
    note(ax, (routes["tilt"][1][0], routes["tilt"][1][2]), f"회전 여유 고리 {LOOP:.0f}", (75, st + 30),
         color=C_TILT_LEAD)
    note(ax, ((pca[0] + pca[1]) / 2, pca[5]), "J11 ch0 · ch1\n(갈색 = G 줄)", (80, 45), color=C_PCA)
    ax.text(-58, 120, "받침판\n(단면)", fontsize=8, color="#7a5a2b")
    ax.set_xlim(-60, 130)
    ax.set_ylim(-5, ah + 70)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_xlabel("x (mm, 배경판 쪽 +)")
    ax.set_ylabel("z (mm)")

    # ④ top -----------------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    ax.set_title("④ 평면도 (위에서) — pan 범위 · 카메라 시야 · 선 경로", fontsize=11)
    moving = [n for n, v in m.parts.items() if v[0] in ("pan", "tilt")]
    for pa in (p0, p1):
        draw_parts(ax, m, "top", pan=pa, names=moving, ghost=set(moving), z0=1)
    draw_parts(ax, m, "top", z0=2)
    ax.add_patch(Rectangle((pca[0], pca[2]), pca[1] - pca[0], pca[3] - pca[2], fc=C_PCA, ec="k", zorder=1.5,
                           alpha=0.5))
    hf, vf = fov_wide(r)
    for sgn in (-1, 1):
        a = math.radians(hf / 2)
        ax.plot([0, 140], [r["CAM_Y"], r["CAM_Y"] + sgn * 140 * math.tan(a)], color=C_CAM, lw=0.9, ls="--")
    ax.text(96, -66, f"카메라 수평 시야 {hf:.0f}° (130° 렌즈 넓은 쪽 가정)\n청록 점선 밖 = 카메라에 안 보임",
            color=C_CAM, fontsize=7.5, ha="center")
    note(ax, (30, 78), "J11 PCA9685 #1 (바닥판, 선반 아래)", (95, 95), color=C_PCA)
    for pa, ls_ in ((0.0, "-"), (p0, ":"), (p1, ":")):
        o, d = m.beam(pa, 0.0)
        s = (140 - o[0]) / d[0]
        ax.plot([o[0], 140], [o[1], o[1] + s * d[1]], color=C_LASER, lw=1.4 if pa == 0 else 1.0, ls=ls_, zorder=35)
    ax.text(138, ly + 52, f"pan {p1:+.1f}°", color=C_LASER, fontsize=7.5, ha="right")
    ax.text(138, ly - 47, f"pan {p0:+.1f}°", color=C_LASER, fontsize=7.5, ha="right")
    for key, c in (("pan", C_PAN_LEAD), ("tilt", C_TILT_LEAD), ("laser", C_LAS_LEAD)):
        route(ax, routes[key], (0, 1), c)
    ax.add_patch(Circle((r["STAND_X1"] - 9, r["STAND_HOLE"][0]), 5, fc="white", ec="#8e44ad", lw=1.2, zorder=6))
    ax.plot([k["PAN_X"]], [ly], "k+", ms=9, mew=1.5, zorder=40)
    note(ax, (k["PAN_X"], ly), "pan 축", (-12, ly - 45))
    note(ax, (k["PAN_X"] + 10, ly + 18), "점선 = pan 끝 자세", (60, ly + 75), color=C_KIT)
    note(ax, (r["STAND_X1"] - 9, r["STAND_HOLE"][0]), "받침 구멍", (-30, 100), color="#8e44ad")
    dim(ax, (6, r["CAM_Y"]), (6, ly), "60", (5, 0))
    ax.set_xlim(-50, 140)
    ax.set_ylim(-75, 110)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm, 카메라 왼쪽 +)")
    ax.legend(handles=[Line2D([], [], color=C_PAN_LEAD, lw=2, label="J12 pan 서보선 → J11 ch0"),
                       Line2D([], [], color=C_TILT_LEAD, lw=2, label="J13 tilt 서보선 → J11 ch1"),
                       Line2D([], [], color=C_LAS_LEAD, lw=2, label="J14 레이저 2 가닥 → 받침 구멍 → J5"),
                       Line2D([], [], color=C_LASER, lw=1.4, label="빛 (0° · pan 끝 점선)")],
              loc="lower left", fontsize=7, framealpha=0.9)

    # ⑤ exploded -------------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    ax.set_title("⑤ 분해도 (정면, 번호 = 조립 순서) — 축이 맞물리는 방향으로 끼움", fontsize=11)
    groups = [
        (("shelf",), (0, 0), "1"),
        (("base", "post0", "post1", "pan_servo", "pan_tabs", "pan_boss"), (0, 0), "2"),
        (("pan_hub", "pan_horn_x", "pan_horn_y"), (0, 16), "3"),
        (("mid", "mid_post0", "mid_post1"), (0, 32), "3"),
        (("tilt_servo", "tilt_tabs", "tilt_boss"), (0, 46), "4"),
        (("tilt_hub", "tilt_horn"), (22, 46), "5"),
        (("arm", "top"), (44, 62), "5"),
        (("laser",), (44, 82), "6"),
    ]
    offs = {}
    for names_g, (dy, dz), _ in groups:
        for n in names_g:
            offs[n] = (0.0, dy, dz)
    allg = [n for g in groups for n in g[0]]
    draw_parts(ax, m, "front", names=allg, offset=offs)
    ob0, ob1 = m.obbs(names=allg), m.obbs(names=allg, offset=offs)
    for names_g, (dy, dz), num in groups:
        if dy == 0 and dz == 0:
            continue
        c0 = np.mean([ob0[n][0] for n in names_g], axis=0)
        c1 = np.mean([ob1[n][0] for n in names_g], axis=0)
        ax.annotate("", xy=(c0[1], c0[2]), xytext=(c1[1], c1[2]),
                    arrowprops=dict(arrowstyle="->", color="#555", lw=0.8, ls="--"), zorder=40)
    for names_g, (dy, dz), num in groups:
        c1 = np.mean([ob1[n][0] for n in names_g], axis=0)
        ext = max(ob1[n][0][1] + ob1[n][2][1] for n in names_g)
        ax.text(ext + 4, c1[2], num, fontsize=9, fontweight="bold", color="white", ha="center", va="center",
                zorder=45, bbox=dict(boxstyle="circle,pad=0.2", fc="#333", ec="none"))
    lab = {"pan_servo": ("J12 pan 서보 (축 위, 몸통 → 배경판 쪽)", (-55, st + 10)),
           "pan_horn_x": ("십자 혼 → 가운데 브래킷 밑면", (-55, st + 52)),
           "mid": ("가운데 브래킷 (pan 과 함께 돎)", (-55, st + 76)),
           "tilt_servo": ("J13 tilt 서보 (축 → +y, 카메라 반대쪽)", (-55, st + 100)),
           "tilt_horn": ("tilt 혼", (110, st + 70)),
           "top": ("L 브래킷 (윗판 수평일 때 끼움)", (110, st + 125)),
           "laser": ("J14 레이저 (빛 → 배경판)", (110, st + 150))}
    for n, (txt, xy) in lab.items():
        c = ob1[n][0]
        note(ax, (c[1], c[2]), txt, xy, fs=7.5)
    ax.set_xlim(-110, 160)
    ax.set_ylim(st - 15, st + 165)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_xlabel("y (mm, 카메라 왼쪽 +)")
    ax.set_ylabel("z (mm)")

    # ⑥ angle map ------------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 2])
    ax.set_title("⑥ 각도 지도 — 빛이 닿는 곳 · 기구 간섭 (축 어긋남 반영)", fontsize=11)
    g = np.arange(-40, 40.01, 0.25)
    P, T = np.meshgrid(g, g)
    yb, zb = m.hit(P, T, r["D_BOARD"])
    on_board = (np.abs(yb) <= r["BOARD_W"] / 2) & (zb >= 0) & (zb <= r["BOARD_H"])
    wy0, wy1, wz0, wz1 = work_area(r)
    in_work = (yb >= wy0) & (yb <= wy1) & (zb >= wz0) & (zb <= wz1)
    by0, by1, bz0, bz1, bx = ball_box(r)
    yy, zz = m.hit(P, T, bx)
    in_ball = (yy >= by0) & (yy <= by1) & (zz >= bz0) & (zz <= bz1)
    ax.contourf(P, T, (~on_board).astype(float), levels=[0.5, 1.5], colors=["#f6c9c9"], zorder=1)
    ax.contour(P, T, on_board.astype(float), levels=[0.5], colors=[C_LASER], linewidths=1.0, zorder=3)
    ax.contour(P, T, in_work.astype(float), levels=[0.5], colors=[C_BOARDC], linewidths=1.8, zorder=4)
    ax.contour(P, T, in_ball.astype(float), levels=[0.5], colors=["#f28c28"], linewidths=1.4,
               linestyles="--", zorder=4)
    cg, cmask = coll_grid
    if cmask.any():
        ax.contourf(cg[0], cg[1], cmask.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"],
                    zorder=2)
        ax.contour(cg[0], cg[1], cmask.astype(float), levels=[0.5], colors=["#444"], linewidths=1.0, zorder=2)
    u0, u1, v0, v1 = nd["union"]
    ax.add_patch(Rectangle((u0 - CHECK_MARGIN, v0 - CHECK_MARGIN), u1 - u0 + 2 * CHECK_MARGIN,
                           v1 - v0 + 2 * CHECK_MARGIN, fc="none", ec=C_SERVO, lw=1.2, ls="--", zorder=5))
    ax.plot(0, 0, "k+", ms=10, mew=1.5, zorder=6)
    ax.text(0.8, -2.6, "서보 중앙 = 정면", fontsize=7.5)
    ax.set_xlim(-40, 40)
    ax.set_ylim(-40, 40)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.set_xlabel("pan (°, + = 카메라 왼쪽)")
    ax.set_ylabel("tilt (°, + = 위)")
    ax.legend(handles=[Patch(fc="#f6c9c9", ec=C_LASER, label="빛이 판 밖 (판이 빛을 못 막음)"),
                       Line2D([], [], color=C_BOARDC, lw=1.8, label=f"판 작업 영역 50 × 35 (판 거리 {r['D_BOARD']:.0f})"),
                       Line2D([], [], color="#f28c28", lw=1.4, ls="--",
                              label=f"공 상자 (hw/limits MOVER_BALL_AREA_MM, 판 앞 {r['D_BALL']:.0f})"),
                       Patch(fc="white", ec="#444", hatch="////", label=f"기구 간섭 (틈 {CLEAR:.0f} mm 미만)"),
                       Line2D([], [], color=C_SERVO, lw=1.2, ls="--", label=f"간섭 검사 범위 = 필요 범위 ± {CHECK_MARGIN:.0f}°")],
              loc="upper left", fontsize=7, framealpha=0.95)

    # ⑦ text ---------------------------------------------------------------------------------
    ax = fig.add_subplot(gs[2, :])
    ax.axis("off")
    steps = [
        "⑦-a 조립 순서",
        "0. 혼을 끼우기 전에 J12 · J13 을 서보 중앙 (1500 µs) 에 둠 — 서보 구동이라 학생이 장치 옆에서 실행 (§3-1),",
        "    명령은 서보 매핑 측정 계획에서 따로 냄. 레이저는 끝까지 OFF",
        f"1. 선반: 받침 앞면, 바닥판 위 {st - STAND_T_SHELF:.0f}~{st:.0f} mm, 카메라 옆 (레이저 가운데 y = +{ly:.0f}).",
        "    아래 삼각 받침 + 나사, 수평 확인. 높이는 키트 실측 뒤 다시 계산 (⑦-c)",
        "2. 키트 바닥판을 선반에 나사 2 개 → J12 를 축이 위, 몸통이 배경판 쪽으로 넣고 귀 나사 2 개",
        "3. 십자 혼을 가운데 브래킷 밑면에 나사 → 브래킷 긴 쪽이 배경판 정면을 볼 때 pan 축에 눌러 끼우고 가운데 나사",
        "4. J13 을 가운데 브래킷 기둥에: 축이 카메라 반대쪽 (+y), 몸통이 배경판 쪽. 귀 나사 2 개",
        "5. L 브래킷을 tilt 혼에: 윗판이 수평일 때 축에 끼우고 가운데 나사. 혼 톱니 한 칸 이하 어긋남은",
        "    서보 매핑 측정에서 영점으로 맞춤",
        "6. J14 를 윗판에 케이블타이 2 개 (빛 → 배경판). 글루건은 위치 확인 뒤",
        "7. J12 · J13 선 → 선반 앞 끝 → 바닥판 → J11 ch0 (pan) · ch1 (tilt), 갈색 = G 줄. J13 선은 여유 고리",
        "8. J14 두 가닥 (여유 고리) → 선반 +y 쪽 바깥 → 받침 구멍 → J5: + = L+ 레일 26 줄, − = a15 (빵판 조립도)",
    ]
    bp, bt = nd["ball"][:2], nd["ball"][2:]
    ob_b = nd["ball_on_board"]
    pt = nd["point"]
    ok = lambda key: "통과" if not res[key] else "실패"   # noqa: E731
    checks = [
        "⑦-b 검사 (스크립트가 매번 다시 계산)",
        f"• rig_sketch_v4 공통 값 {counts['fields']} 필드 대조: {ok('constants')}",
        f"• 부호: pan + → 빛이 카메라 왼쪽, tilt + → 위, 0 / 0 → (y {ly:.0f}, z {ah:.0f}): {ok('signs')}",
        f"• 판 작업 영역에 필요한 각도: pan {p0:+.1f}° ~ {p1:+.1f}°, tilt {t0:+.1f}° ~ {t1:+.1f}°",
        f"    점 근사 (03 계산식) {pt[0]:+.1f} ~ {pt[1]:+.1f}, {pt[2]:+.1f} ~ {pt[3]:+.1f} · 03 본문 −19 ~ +15, −11 ~ +14"
        f" → 1° 안: {ok('vs_03')}",
        f"• 공 상자 (판 앞 {r['D_BALL']:.0f}) 에 필요한 각도: pan {bp[0]:+.1f}° ~ {bp[1]:+.1f}°, tilt {bt[0]:+.1f}° ~ {bt[1]:+.1f}°",
        f"    그 빛이 공을 비켜 가면 판 위 y {ob_b[0]:.0f} ~ {ob_b[1]:.0f}, z {ob_b[2]:.0f} ~ {ob_b[3]:.0f} 에 닿음 (판 ±300 × 0~450)",
        f"• 기구 간섭: 필요 범위 ± {CHECK_MARGIN:.0f}° 의 {counts['configs']} 자세에서 틈 {CLEAR:.0f} mm 미만 0 건: {ok('clear')}",
        f"    한 축씩 간섭 없이 도는 범위: pan {free['pan'][0]:+.1f}° ~ {free['pan'][1]:+.1f}°,"
        f" tilt {free['tilt'][0]:+.1f}° ~ {free['tilt'][1]:+.1f}° (±{SERVO_HALF:.0f}° 에서 멈춤)",
        f"• 카메라 시야 ({fov_wide(r)[0]:.0f} × {fov_wide(r)[1]:.0f}°, 넓은 쪽): 팬틸트 {counts['points']} 점 중 보이는 점 0: {ok('fov')}",
        f"• 판 밖으로 나가기까지 남는 각도: 위 {margins['top']:.1f}°, 아래 {margins['bottom']:.1f}°,"
        f" 왼 {margins['left']:.1f}°, 오른 {margins['right']:.1f}° (기준 {EXTRA_DEG:.0f}°): {ok('board')}",
        f"• 선 길이 (필요 / 가정 서보선): pan {lens['pan']:.0f} / {r['SERVO_LEAD']:.0f}, tilt {lens['tilt']:.0f} /"
        f" {r['SERVO_LEAD']:.0f} (여유 고리 {LOOP:.0f} 포함)"
        + (" → 주의: tilt 선이 모자랄 수 있음, 서보선 실측 · 모자라면 연장선 1 개" if res["cables"] else ": 통과"),
        f"    레이저 → 받침 구멍 뒤까지 {lens['laser']:.0f} mm + J5 까지 (받침 뒤 빵판 위치 미정)",
        f"• 양성 대조 {len(controls)} / {len(controls)} 잡음 (기선 10 mm · 윗판 4 mm 낮춤 · tilt 부호 · 축 60 mm 앞 ·",
        "    작업 영역을 판 끝 쪽으로 30 mm · 판 100 mm 가깝게 · 서보선 150 mm · v4 값 변경)",
    ]
    assume = [
        "⑦-c 가정 · 확인할 것",
        "• 키트 = 흔한 MG90S / SG90 플라스틱 팬틸트 (pan 서보 고정 · 축 위, tilt 서보 눕힘,",
        "   L 브래킷). 치수 전부 가정 → 실물 사진 · 실측 뒤 KIT 값을 고쳐 다시 실행",
        "   (선반 높이 · 간섭 · 선 길이가 같이 다시 나옴)",
        "• pan 서보를 거꾸로 달아 몸통이 도는 키트면 J12 선에도 여유 고리가 필요함",
        "• 레이저 Ø6 × 15 (라벨 확인 전) · 카메라 모듈 25 × 24, 렌즈 앞면 = x 0",
        "• pan 축 = 렌즈 앞면보다 5 mm 앞 (가정). 기선 60 · 빛 높이 200 · 판 거리 800 은",
        "   03 / rig_sketch_v4 값 (판 거리는 화각 실측 뒤 바뀔 수 있음)",
        "• 각도 부호 · 0° 는 이 그림의 가정 → docs/frames.md (D2) 에서 확정. 펄스 방향은",
        "   서보 매핑 측정에서 정함. MG90S 0~180° 가정 (03)",
        "• hw/limits.py LASER_* 는 이 그림으로 정하지 않음 (실측 + 승인 계획 뒤, §3-2)",
        "• 공 상자 기준 각도가 판 작업 영역 기준보다 넓음 → 한계를 어느 평면 기준으로",
        "   둘지는 D2 · 한계 계획에서 정함 (⑥ 주황 점선이 초록 실선 밖으로 나감)",
    ]
    for x, lines in ((0.0, steps), (0.365, checks), (0.73, assume)):
        ax.text(x, 1.0, lines[0], fontsize=10.5, fontweight="bold", va="top", transform=ax.transAxes)
        ax.text(x, 0.93, "\n".join(lines[1:]), fontsize=8.3, va="top", transform=ax.transAxes, linespacing=1.45)
    fig.savefig(OUT, dpi=110)
    plt.close(fig)


def collision_grid(m, step=1.5, lim=40.5):
    g = np.arange(-lim, lim + step / 2, step)
    P, T = np.meshgrid(g, g)
    mask = np.zeros(P.shape, bool)
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            mask[i, j] = bool(collisions(m, P[i, j], T[i, j], first=True))
    return (P, T), mask


def main():
    v4 = v4_values()
    m = PanTilt()
    nd, res, counts = run_all(m, v4)
    for key, errs in res.items():
        for e in errs:
            print(f"{'WARN' if key in WARN_ONLY else 'FAIL'} {key}: {e}")
    hard = {k: v for k, v in res.items() if k not in WARN_ONLY}
    if any(hard.values()):
        raise SystemExit("checks failed")
    controls = positive_controls(v4)
    free = {"pan": free_range(m, "pan"), "tilt": free_range(m, "tilt")}
    routes, lens = cable_routes(m)
    margins = board_margins(m, nd)
    cg = collision_grid(m)
    print(f"shelf top {m.shelf_top:.1f} mm, tilt axis {m.tilt_z:.1f} above the shelf, beam {m.lz:.1f} above the tilt axis")
    print(f"constants: {counts['fields']} fields match rig_sketch_v4.py")
    b, bb, pt = nd["board"], nd["ball"], nd["point"]
    print(f"board work area: pan {b[0]:+.2f}..{b[1]:+.2f}, tilt {b[2]:+.2f}..{b[3]:+.2f} "
          f"(point model {pt[0]:+.2f}..{pt[1]:+.2f}, {pt[2]:+.2f}..{pt[3]:+.2f}; 03 text -19..+15, -11..+14)")
    ob = nd["ball_on_board"]
    print(f"ball box: pan {bb[0]:+.2f}..{bb[1]:+.2f}, tilt {bb[2]:+.2f}..{bb[3]:+.2f}; "
          f"its beams reach the board at y {ob[0]:.0f}..{ob[1]:.0f}, z {ob[2]:.0f}..{ob[3]:.0f}")
    print(f"collision-free: {counts['configs']} poses in needed +-{CHECK_MARGIN:.0f} deg; single axis pan "
          f"{free['pan'][0]:+.2f}..{free['pan'][1]:+.2f}, tilt {free['tilt'][0]:+.2f}..{free['tilt'][1]:+.2f}")
    print(f"camera view: 0 of {counts['points']} points visible (FOV {fov_wide(RIG)[0]:.1f} x {fov_wide(RIG)[1]:.1f})")
    print("board margins: " + ", ".join(f"{k} {v:.2f} deg" for k, v in margins.items()))
    print("leads: " + ", ".join(f"{k} {v:.0f} mm" for k, v in lens.items()))
    for name, err in controls:
        print(f"positive control caught: {name}: {err}")
    print(f"positive controls: {len(controls)}/{len(controls)}")
    draw(m, nd, res, counts, controls, free, routes, lens, margins, cg)
    print(f"{OUT.name} written")
    print("ok")


if __name__ == "__main__":
    main()

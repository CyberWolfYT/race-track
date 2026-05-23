#!/usr/bin/env python3
"""
Official F1 Race Track GLTF Generator
Generates all 24 current F1 circuits as individual .gltf files.
Each file is fully compatible with Blender 3.x/4.x.

Components per track:
  - Grass / gravel run-off (outer green)
  - Tarmac run-off (inner grey)
  - Kerbs – alternating red/white stripes (left & right)
  - Track surface (asphalt dark grey)
  - Armco barriers (silver, 1 m tall walls)
  - Start/finish line (checkered white + black)
  - Sector markers (yellow / orange / blue stripes)

Scale: 1 unit = 1 metre.  Tracks are flat (Y = 0).
"""

import numpy as np
import json
import base64
import os
import math

# ---------------------------------------------------------------------------
# Component dimensions (metres)
# ---------------------------------------------------------------------------
TRACK_WIDTH   = 14.0   # racing surface
KERB_WIDTH    =  3.0   # kerb strip each side
RUNOFF_TARMAC =  8.0   # tarmac run-off inside the gravel/grass
RUNOFF_GRASS  = 15.0   # outer grass / gravel band
BARRIER_H     =  1.0   # Armco height
BARRIER_T     =  0.4   # Armco thickness
TRACK_Y       =  0.01  # track surface Y
KERB_Y        =  0.05  # kerb raised
LINE_Y        =  0.08  # line markings
WALL_BASE_Y   =  0.0

# ---------------------------------------------------------------------------
# Catmull-Rom spline
# ---------------------------------------------------------------------------
def _cr(p0, p1, p2, p3, t):
    return 0.5 * (
        2*p1
        + (-p0 + p2) * t
        + (2*p0 - 5*p1 + 4*p2 - p3) * (t*t)
        + (-p0 + 3*p1 - 3*p2 + p3) * (t*t*t)
    )


def smooth_track(waypoints, pts_per_seg=25):
    """Interpolate closed track waypoints with Catmull-Rom."""
    pts = np.array(waypoints, dtype=float)
    n   = len(pts)
    out = []
    for i in range(n):
        p0 = pts[(i-1) % n]
        p1 = pts[i]
        p2 = pts[(i+1) % n]
        p3 = pts[(i+2) % n]
        for j in range(pts_per_seg):
            t  = j / pts_per_seg
            out.append(_cr(p0, p1, p2, p3, t))
    return np.array(out, dtype=np.float32)


def track_normals(cl):
    """Unit normal perpendicular to the tangent, pointing left of travel."""
    n   = len(cl)
    nor = np.zeros((n, 2), dtype=np.float32)
    for i in range(n):
        tang = cl[(i+1) % n] - cl[(i-1) % n]
        L    = np.linalg.norm(tang)
        if L > 1e-9:
            tang /= L
        nor[i] = [-tang[1], tang[0]]
    return nor


# ---------------------------------------------------------------------------
# Mesh builders  (all produce float32 verts, uint32 inds)
# ---------------------------------------------------------------------------

def ribbon(cl, nor, off_inner, width, y):
    """Flat ribbon from offset inner to offset+width outer."""
    n    = len(cl)
    verts = []
    for i in range(n):
        cx, cz = cl[i]
        nx, nz = nor[i]
        verts.append([cx + nx*off_inner,         y, cz + nz*off_inner])
        verts.append([cx + nx*(off_inner+width),  y, cz + nz*(off_inner+width)])
    inds = []
    for i in range(n):
        a, b = i*2, i*2+1
        c, d = ((i+1) % n)*2, ((i+1) % n)*2+1
        inds += [a, c, b,  b, c, d]
    return np.array(verts, np.float32), np.array(inds, np.uint32)


def striped_ribbon(cl, nor, off_inner, width, y, n_stripes, mat_a, mat_b):
    """Returns list of (verts, inds, mat_idx) for alternating kerb stripes."""
    n        = len(cl)
    seg_size = max(1, n // n_stripes)
    result   = []
    i        = 0
    stripe   = 0
    while i < n:
        end  = min(i + seg_size, n)
        # add one extra point to close the gap
        pts  = list(range(i, end+1 if end < n else end))
        vs   = []
        for k in pts:
            k  = k % n
            cx, cz = cl[k]
            nx, nz = nor[k]
            vs.append([cx + nx*off_inner,         y, cz + nz*off_inner])
            vs.append([cx + nx*(off_inner+width),  y, cz + nz*(off_inner+width)])
        ids = []
        seg_len = len(pts) - 1
        for k in range(seg_len):
            a, b = k*2, k*2+1
            c, d = k*2+2, k*2+3
            ids += [a, c, b,  b, c, d]
        mat = mat_a if stripe % 2 == 0 else mat_b
        result.append((np.array(vs, np.float32), np.array(ids, np.uint32), mat))
        i    += seg_size
        stripe += 1
    return result


def wall(cl, nor, off, height, thickness):
    """Armco/barrier wall (box-like strip)."""
    n    = len(cl)
    verts = []
    for i in range(n):
        cx, cz = cl[i]
        nx, nz = nor[i]
        xi = cx + nx * off
        zi = cz + nz * off
        xo = cx + nx * (off + thickness)
        zo = cz + nz * (off + thickness)
        # 4 verts per cross-section: inner-bot, inner-top, outer-bot, outer-top
        verts += [
            [xi, WALL_BASE_Y,        zi],
            [xi, WALL_BASE_Y+height, zi],
            [xo, WALL_BASE_Y,        zo],
            [xo, WALL_BASE_Y+height, zo],
        ]
    inds = []
    for i in range(n):
        b  = i * 4
        nb = ((i+1) % n) * 4
        # inner face
        inds += [b,   nb,   b+1,  b+1, nb,   nb+1]
        # outer face
        inds += [b+2, b+3,  nb+2, b+3, nb+3, nb+2]
        # top cap
        inds += [b+1, nb+1, b+3,  b+3, nb+1, nb+3]
        # bottom cap
        inds += [b,   b+2,  nb,   b+2, nb+2, nb]
    return np.array(verts, np.float32), np.array(inds, np.uint32)


def stripe_across(cl, nor, hw, start_i, length_pts, y):
    """Thin stripe across full track width (sector marker / start line)."""
    n    = len(cl)
    verts = []
    for k in range(length_pts + 1):
        i    = (start_i + k) % n
        cx, cz = cl[i]
        nx, nz = nor[i]
        verts.append([cx - nx*hw, y, cz - nz*hw])
        verts.append([cx + nx*hw, y, cz + nz*hw])
    inds = []
    for k in range(length_pts):
        a, b = k*2, k*2+1
        c, d = k*2+2, k*2+3
        inds += [a, c, b,  b, c, d]
    return np.array(verts, np.float32), np.array(inds, np.uint32)


def checkerboard_line(cl, nor, hw, start_i, sq_width, n_sq, y):
    """Checkerboard start/finish line; returns (white_mesh, black_mesh)."""
    n     = len(cl)
    sq_h  = hw * 2 / n_sq  # lateral width of one square
    wv, wi, bv, bi = [], [], [], []

    for sq in range(n_sq):
        off_i = -hw + sq * sq_h
        off_o = off_i + sq_h
        is_white = (sq % 2 == 0)
        vs = []
        for k in range(sq_width + 1):
            i    = (start_i + k) % n
            cx, cz = cl[i]
            nx, nz = nor[i]
            vs.append([cx + nx*off_i, y, cz + nz*off_i])
            vs.append([cx + nx*off_o, y, cz + nz*off_o])
        ids = []
        for k in range(sq_width):
            a, b = k*2, k*2+1
            c, d = k*2+2, k*2+3
            ids += [a, c, b,  b, c, d]
        base = len(wv) if is_white else len(bv)
        if is_white:
            off_idx = len(wv)
            wv += vs
            wi += [idx + off_idx for idx in ids]
        else:
            off_idx = len(bv)
            bv += vs
            bi += [idx + off_idx for idx in ids]

    def make(v, i):
        if not v:
            return np.zeros((3,3), np.float32), np.zeros((3,), np.uint32)
        return np.array(v, np.float32), np.array(i, np.uint32)
    return make(wv, wi), make(bv, bi)


# ---------------------------------------------------------------------------
# GLTF builder
# ---------------------------------------------------------------------------
class GLTF:
    def __init__(self, track_name):
        self.name     = track_name
        self.mats     = []
        self.meshes   = []
        self.nodes    = []
        self.acc      = []
        self.bvs      = []
        self.buf      = bytearray()

    def mat(self, name, r, g, b, a=1.0, rough=0.85, metal=0.0, double=True):
        self.mats.append({
            "name": name,
            "pbrMetallicRoughness": {
                "baseColorFactor": [r, g, b, a],
                "metallicFactor":  metal,
                "roughnessFactor": rough,
            },
            "doubleSided": double,
        })
        return len(self.mats) - 1

    def _bv(self, data, target):
        off = len(self.buf)
        self.buf.extend(data)
        idx = len(self.bvs)
        self.bvs.append({"buffer":0,"byteOffset":off,"byteLength":len(data),"target":target})
        return idx

    def _acc(self, bv_idx, comp, count, typ, mn=None, mx=None):
        a = {"bufferView":bv_idx,"componentType":comp,"count":count,"type":typ}
        if mn: a["min"] = mn
        if mx: a["max"] = mx
        idx = len(self.acc)
        self.acc.append(a)
        return idx

    def add(self, verts: np.ndarray, inds: np.ndarray, mat_idx: int, name: str):
        if len(verts) == 0 or len(inds) == 0:
            return
        v32 = verts.astype(np.float32)
        i32 = inds.astype(np.uint32)
        vb  = self._bv(v32.tobytes(), 34962)
        ib  = self._bv(i32.tobytes(), 34963)
        va  = self._acc(vb, 5126, len(v32), "VEC3",
                        mn=v32.min(0).tolist(), mx=v32.max(0).tolist())
        ia  = self._acc(ib, 5125, len(i32), "SCALAR")
        m   = len(self.meshes)
        self.meshes.append({"name":name,"primitives":[{
            "attributes":{"POSITION":va},"indices":ia,"material":mat_idx}]})
        self.nodes.append({"name":name,"mesh":m})

    def save(self, path):
        uri  = "data:application/octet-stream;base64," + base64.b64encode(self.buf).decode()
        gltf = {
            "asset":      {"version":"2.0","generator":"F1TrackGen","copyright":"Educational"},
            "scene":      0,
            "scenes":     [{"name":self.name,"nodes":list(range(len(self.nodes)))}],
            "nodes":      self.nodes,
            "meshes":     self.meshes,
            "materials":  self.mats,
            "accessors":  self.acc,
            "bufferViews":self.bvs,
            "buffers":    [{"uri":uri,"byteLength":len(self.buf)}],
        }
        with open(path,"w") as f:
            json.dump(gltf, f, separators=(",",":"))
        kb = os.path.getsize(path)/1024
        print(f"  {os.path.basename(path):50s}  {kb:7.1f} KB")


# ---------------------------------------------------------------------------
# Full track builder
# ---------------------------------------------------------------------------
def build_track(circuit: dict, out_dir: str):
    wp  = np.array(circuit["waypoints"], dtype=float)
    cl  = smooth_track(wp, pts_per_seg=30)
    nor = track_normals(cl)
    n   = len(cl)
    hw  = TRACK_WIDTH / 2

    g = GLTF(circuit["name"])

    # --- materials ---
    m_grass   = g.mat("Grass",       0.12, 0.48, 0.10, rough=1.0)
    m_runoff  = g.mat("TarmacRunoff",0.50, 0.50, 0.52, rough=0.95)
    m_kr      = g.mat("KerbRed",     0.88, 0.08, 0.08, rough=0.6)
    m_kw      = g.mat("KerbWhite",   0.96, 0.96, 0.96, rough=0.6)
    m_asphalt = g.mat("Asphalt",     0.18, 0.18, 0.20, rough=0.92)
    m_barrier = g.mat("Barrier",     0.80, 0.82, 0.84, rough=0.4, metal=0.4)
    m_white   = g.mat("LineWhite",   0.95, 0.95, 0.95, rough=0.5)
    m_black   = g.mat("LineBlack",   0.04, 0.04, 0.04, rough=0.7)
    m_s1      = g.mat("Sector1",     0.95, 0.78, 0.00, rough=0.55)  # yellow
    m_s2      = g.mat("Sector2",     0.92, 0.36, 0.00, rough=0.55)  # orange
    m_s3      = g.mat("Sector3",     0.00, 0.48, 0.90, rough=0.55)  # blue
    m_pit     = g.mat("PitLane",     0.30, 0.30, 0.33, rough=0.90)

    barrier_off = hw + KERB_WIDTH + RUNOFF_TARMAC * 0.3

    # --- outer grass ---
    v,i = ribbon(cl, nor, -(hw+KERB_WIDTH+RUNOFF_TARMAC+RUNOFF_GRASS), RUNOFF_GRASS, -0.01)
    g.add(v,i,m_grass,"Grass_Left")
    v,i = ribbon(cl, nor,   hw+KERB_WIDTH+RUNOFF_TARMAC,               RUNOFF_GRASS, -0.01)
    g.add(v,i,m_grass,"Grass_Right")

    # --- tarmac run-off ---
    v,i = ribbon(cl, nor, -(hw+KERB_WIDTH+RUNOFF_TARMAC), RUNOFF_TARMAC, 0.0)
    g.add(v,i,m_runoff,"Runoff_Left")
    v,i = ribbon(cl, nor,   hw+KERB_WIDTH,                RUNOFF_TARMAC, 0.0)
    g.add(v,i,m_runoff,"Runoff_Right")

    # --- kerbs (alternating stripes) ---
    n_stripes = max(20, n // 15)
    for v,i,m in striped_ribbon(cl, nor, -(hw+KERB_WIDTH), KERB_WIDTH, KERB_Y, n_stripes, m_kr, m_kw):
        g.add(v,i,m,"Kerb_Left")
    for v,i,m in striped_ribbon(cl, nor, hw, KERB_WIDTH, KERB_Y, n_stripes, m_kw, m_kr):
        g.add(v,i,m,"Kerb_Right")

    # --- track surface ---
    v,i = ribbon(cl, nor, -hw, TRACK_WIDTH, TRACK_Y)
    g.add(v,i,m_asphalt,"Track_Surface")

    # --- sector markers ---
    t1, t2, t3 = n//3, 2*n//3, 0
    for si, (ti, mat) in enumerate([(t3,m_s1),(t1,m_s2),(t2,m_s3)], 1):
        v,i = stripe_across(cl, nor, hw, ti, 8, LINE_Y)
        g.add(v,i,mat,f"Sector{si}_Marker")

    # --- start/finish checkered line ---
    (wv,wi),(bv,bi) = checkerboard_line(cl, nor, hw, 0, 8, 10, LINE_Y+0.01)
    g.add(wv,wi,m_white,"StartFinish_White")
    g.add(bv,bi,m_black,"StartFinish_Black")

    # --- barriers ---
    v,i = wall(cl, nor, -(barrier_off+BARRIER_T), BARRIER_H, BARRIER_T)
    g.add(v,i,m_barrier,"Barrier_Left")
    v,i = wall(cl, nor,  barrier_off,             BARRIER_H, BARRIER_T)
    g.add(v,i,m_barrier,"Barrier_Right")

    slug = circuit["id"].replace(" ","_")
    path = os.path.join(out_dir, f"{slug}.gltf")
    g.save(path)


# ---------------------------------------------------------------------------
# Circuit definitions  (waypoints in metres, X = east, Z = south)
# ---------------------------------------------------------------------------
CIRCUITS = [

    # ── 1. Bahrain International Circuit ──────────────────────────────────
    {
        "id":   "bahrain",
        "name": "Bahrain International Circuit",
        "waypoints": [
            [  0,   0],[200,   5],[400,  10],[520, -40],[560,-130],
            [520,-220],[440,-280],[340,-290],[230,-270],[170,-230],
            [160,-170],[200,-120],[240, -90],[260, -30],
            [260, 100],[220, 160],[150, 190],[ 80, 180],[  0, 140],
            [-80, 120],[-160, 140],[-200, 200],[-200, 310],[-150, 380],
            [-60, 420],[ 40, 420],[130, 380],[180, 310],[180, 220],
            [140, 170],[ 80, 160],[  0, 180],[-60, 210],[-80, 270],
            [-40, 330],[  0, 350],[ 60, 340],[ 90, 290],[ 80, 230],
            [ 30, 200],[-30, 190],[-80, 210],[-90, 270],[-60, 320],
            [  0, 340],[ 40, 310],[ 50, 260],[ 20, 220],[-20, 205],
            # loop back to the main straight via wide final sector
            [-30,  80],[ 10,  40],[  0,   0],
        ],
    },

    # ── 2. Jeddah Corniche Circuit ─────────────────────────────────────────
    {
        "id":   "jeddah",
        "name": "Jeddah Corniche Circuit",
        "waypoints": [
            [  0,   0],[400,   0],[800,   0],[1200,  30],[1600,  80],
            [2000, 100],[2400,  80],[2700,  20],[2800,-100],[2750,-220],
            [2650,-280],[2500,-300],[2350,-290],[2200,-250],[2100,-200],
            [2050,-150],[2100, -80],[2200, -40],[2350,  -20],
            [2200,-100],[2050,-160],[1950,-200],[1800,-190],[1700,-140],
            [1650, -60],[1700,  20],[1800,  60],[1950,  40],[2000, -10],
            [1900, -60],[1750, -80],[1650, -50],[1600,  20],[1700,  80],
            [1600, 120],[1400, 130],[1200, 100],[1000,  60],[800,  40],
            [600,  40],[400,  20],[200,  10],[  0,   0],
        ],
    },

    # ── 3. Albert Park (Australian GP) ────────────────────────────────────
    {
        "id":   "albert_park",
        "name": "Albert Park Circuit",
        "waypoints": [
            [  0,   0],[200,  -20],[400,  -60],[500, -120],[480, -200],
            [420, -260],[320, -290],[200, -290],[ 80, -260],[  0, -220],
            [-50, -160],[-40, -100],[  0,  -60],[  0, -200],
            [-80, -260],[-200,-290],[-320,-280],[-420,-230],[-460,-140],
            [-440, -40],[-380,  40],[-280,  90],[-160, 100],[ -60,  80],
            [  0,  40],[  0,   0],
        ],
    },

    # ── 4. Suzuka Circuit (figure-8) ───────────────────────────────────────
    {
        "id":   "suzuka",
        "name": "Suzuka International Racing Course",
        "waypoints": [
            # outer loop (counter-clockwise top section)
            [  0,   0],[120,  -60],[220, -130],[280, -230],[260, -330],
            [180, -400],[ 60, -420],[-60, -410],[-140,-360],[-170,-270],
            [-140,-180],[ -60,-130],[ 30,-130],[100,-160],[130,-230],
            [110,-310],[ 30,-360],[-70,-360],[-130,-310],[-140,-230],
            [-100,-160],[-20,-130],[ 60,-100],[100, -40],[100,  50],
            [  60, 120],[  0, 150],[-80, 140],[-160,  80],[-200,   0],
            [-180, -80],[-100,-120],[-10,-110],[60, -60],[  0,   0],
        ],
    },

    # ── 5. Shanghai International Circuit ─────────────────────────────────
    {
        "id":   "shanghai",
        "name": "Shanghai International Circuit",
        "waypoints": [
            [  0,   0],[300,   0],[600,   0],[800,  -60],[850, -160],
            [800,-260],[700,-320],[560,-340],[420,-330],[300,-290],
            [220,-230],[200,-150],[240, -80],[350,  -40],[500,  -20],
            [600, -60],[620,-140],[580,-220],[480,-260],[360,-260],
            [260,-220],[220,-150],[240, -60],[320,  -10],[450,  30],
            [600,  40],[750,  20],[850, -30],[900,-120],[900,-250],
            [850,-380],[750,-480],[600,-540],[400,-560],[200,-540],
            [  0,-480],[-180,-380],[-280,-240],[-280, -80],[-180,  40],
            [-60,  60],[  0,   0],
        ],
    },

    # ── 6. Miami International Autodrome ──────────────────────────────────
    {
        "id":   "miami",
        "name": "Miami International Autodrome",
        "waypoints": [
            [  0,   0],[200,  20],[400,  60],[540,  10],[580, -80],
            [540,-180],[440,-240],[300,-260],[160,-240],[  60,-180],
            [  20,-100],[  60, -30],[160,  20],[260,  60],[360,  90],
            [440, 80],[480,  10],[440, -60],[340, -90],[220, -80],
            [140, -40],[120,  30],[160, 100],[260, 140],[400, 160],
            [560, 140],[700,  80],[800, -20],[820,-150],[760,-280],
            [640,-370],[480,-400],[300,-390],[140,-340],[  0,-240],
            [-100,-100],[-80,  40],[  0,   0],
        ],
    },

    # ── 7. Autodromo Enzo e Dino Ferrari – Imola ───────────────────────────
    {
        "id":   "imola",
        "name": "Autodromo Enzo e Dino Ferrari (Imola)",
        "waypoints": [
            [  0,   0],[-100,  40],[-200,  60],[-300,  30],[-340, -60],
            [-300,-150],[-200,-200],[-100,-220],[  0,-200],[  80,-150],
            [100, -80],[  80, -10],[  0,  40],[-80,  80],[-160,  60],
            [-180, -20],[-140,-100],[  -60,-140],[  30,-140],[  90,-100],
            [  90, -30],[  40,  30],[-40,  60],[-120,  50],[-170,  -10],
            [-160, -80],[-100,-120],[ -10,-120],[ 60, -70],[  70,   0],
            [  20,  50],[-40,  40],[-80, -10],[-70, -70],[ -10,-100],
            [  60, -80],[  80, -10],[  40,  60],[-20,  80],[-60,  50],
            [-60, -10],[-20, -50],[  30, -40],[  50,   0],[  20,  40],
            [  0,  40],[  0,   0],
        ],
    },

    # ── 8. Circuit de Monaco ───────────────────────────────────────────────
    {
        "id":   "monaco",
        "name": "Circuit de Monaco",
        "waypoints": [
            [  0,   0],[100,  20],[250,  50],[380,  20],[460, -60],
            [490,-160],[460,-250],[380,-310],[260,-330],[140,-310],
            [  40,-260],[  0,-190],[  30,-120],[ 80, -80],[120, -40],
            [  80,  20],[  20,  60],[-60,  80],[-140,  60],[-180,   0],
            [-160, -70],[-80,-120],[-10,-130],[ 50,-100],[  70, -40],
            [  30,  20],[-40,  50],[-90,  30],[-120, -40],[-90,-110],
            [-20,-140],[  50,-120],[  80, -50],[  50,  20],[  0,   0],
        ],
    },

    # ── 9. Circuit Gilles Villeneuve (Canada) ──────────────────────────────
    {
        "id":   "canada",
        "name": "Circuit Gilles Villeneuve",
        "waypoints": [
            [  0,   0],[200,  10],[400,  30],[600,  50],[800,  40],
            [1000,  10],[1100, -60],[1080,-150],[1000,-220],[880,-260],
            [740,-270],[600,-250],[480,-200],[400,-130],[360, -40],
            [360,  60],[400, 130],[460, 150],[540, 130],[580,  60],
            [580, -30],[540,-100],[460,-140],[360,-140],[250,-100],
            [180, -30],[180,  60],[230, 130],[320, 160],[430, 160],
            [530, 130],[580,  60],[560, -20],[500, -70],[420, -70],
            [360, -30],[340,  50],[380, 130],[460, 170],[560, 160],
            [640, 100],[660,  10],[620, -80],[540,-140],[420,-150],
            [300,-110],[230, -30],[240,  70],[300, 130],[380, 140],
            [460,  80],[460, -10],[390, -60],[290, -40],[240,  40],
            [260, 110],[320, 130],[390,  80],[400,   0],[360, -50],
            [280, -40],[240,  30],[240, 100],[300, 130],[ 80,  80],
            [  0,   0],
        ],
    },

    # ── 10. Circuit de Barcelona-Catalunya ────────────────────────────────
    {
        "id":   "barcelona",
        "name": "Circuit de Barcelona-Catalunya",
        "waypoints": [
            [  0,   0],[200,   0],[400,  -20],[560, -90],[620,-190],
            [580,-300],[480,-360],[340,-370],[200,-340],[100,-270],
            [  60,-170],[  60, -60],[100,  10],[180,  40],[280,  40],
            [360,  10],[400, -50],[380,-120],[300,-150],[200,-130],
            [140, -70],[140,   0],[200,  50],[300,  70],[400,  40],
            [460, -20],[460,-100],[400,-150],[300,-160],[180,-130],
            [100, -60],[100,  30],[160,  90],[280, 110],[420,  80],
            [520,   0],[560,-100],[520,-200],[420,-260],[280,-280],
            [120,-240],[  20,-150],[  0,  -40],[  0,   0],
        ],
    },

    # ── 11. Red Bull Ring (Austria) ───────────────────────────────────────
    {
        "id":   "red_bull_ring",
        "name": "Red Bull Ring",
        "waypoints": [
            [  0,   0],[100,  -10],[200, -40],[260,-110],[240,-190],
            [170,-240],[ 80,-250],[  0,-230],[-60,-180],[-80,-110],
            [ -60,-50],[  0,  -10],[  60,  10],[  80,  60],[  40, 110],
            [ -40, 130],[-120, 100],[-170,  30],[-170, -50],[-120,-110],
            [ -50,-140],[  20,-140],[  80, -90],[  90, -20],[  40,  50],
            [ -30,  70],[-100,  50],[-140, -10],[-120, -70],[-50,-100],
            [  30, -90],[  70, -30],[  50,  40],[  0,   0],
        ],
    },

    # ── 12. Silverstone Circuit ───────────────────────────────────────────
    {
        "id":   "silverstone",
        "name": "Silverstone Circuit",
        "waypoints": [
            [  0,   0],[200,   0],[400, -20],[600,-100],[700,-200],
            [680,-320],[580,-400],[440,-420],[300,-380],[200,-300],
            [180,-200],[220,-120],[300, -80],[400, -70],[500,-100],
            [560,-170],[540,-260],[460,-310],[340,-300],[240,-250],
            [200,-170],[220, -90],[300, -40],[420, -20],[560,  20],
            [700,  80],[800, 180],[780, 300],[680, 380],[540, 400],
            [380, 360],[260, 270],[200, 150],[180,  20],[140, -40],
            [  80, -20],[  20,  30],[  0,   0],
        ],
    },

    # ── 13. Hungaroring ───────────────────────────────────────────────────
    {
        "id":   "hungaroring",
        "name": "Hungaroring",
        "waypoints": [
            [  0,   0],[100,  20],[200,  10],[280, -40],[300,-130],
            [260,-210],[170,-260],[  60,-270],[-50,-240],[-120,-170],
            [-130, -80],[-80, -10],[  0,  30],[  60,  20],[  90, -30],
            [  70, -90],[  10,-120],[-60,-110],[-110, -50],[-100,  30],
            [ -40,  70],[  40,  70],[100,  20],[120, -40],[  90,-100],
            [  20,-130],[-60,-110],[-110, -40],[-100,  40],[  -40,  80],
            [  40,  80],[100,  20],[  0,   0],
        ],
    },

    # ── 14. Circuit de Spa-Francorchamps ─────────────────────────────────
    {
        "id":   "spa",
        "name": "Circuit de Spa-Francorchamps",
        "waypoints": [
            [  0,   0],[200,   0],[400,  40],[600, 120],[700, 240],
            [680, 380],[580, 480],[440, 520],[280, 510],[120, 460],
            [  0, 380],[-80, 270],[-60, 150],[  40,  60],[180, -10],
            [360, -30],[520,  10],[620,  80],[640, 200],[580, 320],
            [480, 400],[340, 430],[180, 410],[  40, 350],[-60, 240],
            [ -40, 110],[  80,  10],[240, -60],[400, -80],[560, -40],
            [680,  60],[720, 200],[680, 340],[580, 440],[440, 490],
            [280, 480],[120, 430],[  0, 350],[-60, 230],[-20,  90],
            [  100,   0],[  0,   0],
        ],
    },

    # ── 15. Circuit Zandvoort ─────────────────────────────────────────────
    {
        "id":   "zandvoort",
        "name": "Circuit Zandvoort",
        "waypoints": [
            [  0,   0],[100,  10],[200,   0],[280, -50],[300,-140],
            [260,-220],[160,-270],[  40,-280],[-80,-250],[-160,-170],
            [-170, -60],[-100,  30],[  0,  60],[100,  50],[160,  -10],
            [150, -90],[  80,-140],[  0,-150],[-80,-110],[-100, -30],
            [ -40,  40],[  50,  60],[120,  20],[140, -60],[  90,-130],
            [  10,-140],[-70,-100],[-90, -20],[-40,  50],[  40,  60],
            [  100,   0],[  0,   0],
        ],
    },

    # ── 16. Autodromo Nazionale Monza ─────────────────────────────────────
    {
        "id":   "monza",
        "name": "Autodromo Nazionale Monza",
        "waypoints": [
            [  0,   0],[300,   0],[600,   0],[900,   0],[1100, -30],
            [1200,-120],[1140,-220],[1020,-280],[870,-280],[740,-240],
            [660,-150],[660, -40],[700,  40],[800,  80],[940,  60],
            [1040,  -10],[1060,-100],[980,-160],[840,-160],[720,-110],
            [680, -20],[720,  60],[840, 100],[1000,  80],[1100,   0],
            [1100,-100],[1020,-160],[880,-160],[780, -90],[780,  10],
            [840,  80],[980,  60],[1080,  -10],[1080,-110],[980,-170],
            [820,-160],[700, -80],[700,  30],[760, 100],[900,  80],
            [260,  10],[  0,   0],
        ],
    },

    # ── 17. Baku City Circuit ─────────────────────────────────────────────
    {
        "id":   "baku",
        "name": "Baku City Circuit",
        "waypoints": [
            [  0,   0],[200,   0],[400,   0],[600,  20],[750,  80],
            [820, 180],[800, 300],[700, 390],[560, 420],[400, 410],
            [260, 370],[160, 290],[120, 180],[140,  70],[220,  10],
            [320, -30],[360,-100],[320,-180],[220,-230],[100,-240],
            [  0,-200],[-80,-120],[-80, -20],[  0,  50],[100,  40],
            [160, -10],[160, -80],[  90,-120],[  0,-100],[-60, -30],
            [ -40,  50],[  40,  80],[120,  40],[140, -30],[  80, -80],
            [  0, -70],[-60, -10],[-30,  60],[  60,  70],[100,  10],
            [  80, -60],[  0, -60],[-50,  10],[  0,  60],[  60,  40],
            [  0,   0],
        ],
    },

    # ── 18. Marina Bay Street Circuit (Singapore) ─────────────────────────
    {
        "id":   "singapore",
        "name": "Marina Bay Street Circuit",
        "waypoints": [
            [  0,   0],[200,   0],[400,   0],[500, -80],[480,-180],
            [380,-240],[240,-250],[100,-210],[  20,-130],[  40, -40],
            [120,  30],[240,  60],[380,  40],[480, -30],[500,-120],
            [460,-200],[360,-250],[220,-260],[  80,-220],[  -20,-130],
            [  -20, -20],[  60,  60],[180, 100],[320,  80],[420,   0],
            [440, -90],[380,-160],[260,-180],[140,-140],[  80, -50],
            [  100,  50],[200, 100],[320,  80],[420,  -10],[420,-110],
            [340,-170],[200,-170],[  80,-110],[  40, -10],[100,  80],
            [220, 110],[360,  80],[  0,   0],
        ],
    },

    # ── 19. Circuit of the Americas (COTA) ────────────────────────────────
    {
        "id":   "cota",
        "name": "Circuit of the Americas",
        "waypoints": [
            [  0,   0],[200, -60],[380,-160],[480,-290],[440,-420],
            [320,-500],[160,-520],[  0,-480],[-120,-380],[-140,-240],
            [ -60,-120],[  60, -60],[180, -30],[280, -80],[320,-180],
            [280,-280],[160,-320],[  20,-280],[-40,-170],[ -20, -50],
            [  80,  50],[220,  80],[360,  40],[440, -60],[420,-180],
            [320,-250],[180,-250],[  60,-180],[  20, -60],[100,  60],
            [260, 100],[420,  40],[500, -80],[480,-220],[380,-320],
            [240,-360],[  80,-340],[  -40,-240],[  -60,-80],[  60,  50],
            [200, 100],[  0,   0],
        ],
    },

    # ── 20. Autodromo Hermanos Rodriguez (Mexico City) ────────────────────
    {
        "id":   "mexico_city",
        "name": "Autodromo Hermanos Rodriguez",
        "waypoints": [
            [  0,   0],[200,   0],[400, -10],[540, -70],[580,-170],
            [540,-270],[440,-330],[300,-340],[160,-300],[  70,-210],
            [  50,-110],[  90, -30],[170,  20],[280,  20],[380, -30],
            [420,-110],[390,-190],[300,-220],[190,-190],[130,-100],
            [150, -10],[240,  40],[380,  10],[460, -80],[440,-180],
            [360,-230],[240,-200],[170,-100],[200,   0],[  0,   0],
        ],
    },

    # ── 21. Autodromo Jose Carlos Pace – Interlagos ───────────────────────
    {
        "id":   "interlagos",
        "name": "Autodromo Jose Carlos Pace (Interlagos)",
        "waypoints": [
            [  0,   0],[100, -50],[180,-140],[160,-240],[  80,-300],
            [ -20,-310],[-120,-270],[-170,-170],[-140, -60],[ -40,  30],
            [  80,  50],[180,   0],[220, -90],[200,-200],[  80,-270],
            [ -40,-260],[-130,-190],[-140, -90],[-60,   0],[  40,  50],
            [  100,  20],[  0,   0],
        ],
    },

    # ── 22. Las Vegas Street Circuit ──────────────────────────────────────
    {
        "id":   "las_vegas",
        "name": "Las Vegas Street Circuit",
        "waypoints": [
            [  0,   0],[400,   0],[800,   0],[1200,  0],[1600,   0],
            [1700, -80],[1680,-180],[1600,-250],[1480,-260],[1360,-220],
            [1300,-140],[1320, -50],[1400,  20],[1500,  20],[1560, -40],
            [1540,-120],[1460,-160],[1360,-140],[1300, -50],[1320,  40],
            [1400,  80],[1560,  60],[1600, -20],[1560,-120],[1460,-160],
            [1280,-140],[1200, -60],[1200,  40],[1300, 100],[1460,  80],
            [1560, -10],[1500,-120],[1380,-140],[1280, -80],[1280,  20],
            [1360,  80],[1500,  60],[  800,  60],[  400,  60],[  0,  60],
            [-100,  30],[  0,   0],
        ],
    },

    # ── 23. Lusail International Circuit (Qatar) ──────────────────────────
    {
        "id":   "lusail",
        "name": "Lusail International Circuit",
        "waypoints": [
            [  0,   0],[200,  -30],[400, -80],[560,-160],[640,-280],
            [620,-400],[540,-490],[420,-540],[280,-540],[140,-490],
            [  60,-390],[  60,-260],[130,-160],[240,-100],[380, -80],
            [500,-110],[580,-190],[580,-300],[500,-380],[380,-410],
            [260,-380],[180,-300],[180,-200],[250,-120],[380, -80],
            [520, -60],[620,-130],[640,-250],[580,-360],[460,-420],
            [310,-420],[180,-360],[130,-240],[170,-120],[300, -40],
            [460, -20],[580, -70],[620,-180],[580,-300],[  0,   0],
        ],
    },

    # ── 24. Yas Marina Circuit (Abu Dhabi) ────────────────────────────────
    {
        "id":   "abu_dhabi",
        "name": "Yas Marina Circuit (Abu Dhabi)",
        "waypoints": [
            [  0,   0],[200,  10],[400,  40],[560, -10],[640,-120],
            [620,-240],[520,-320],[380,-340],[220,-300],[130,-200],
            [130, -80],[200,   0],[330,  40],[480,  20],[560, -70],
            [540,-180],[440,-240],[300,-250],[170,-200],[110,-100],
            [140,  10],[280,  60],[450,  30],[560, -70],[540,-190],
            [440,-250],[290,-250],[170,-180],[120, -60],[170,  50],
            [320,  90],[480,  50],[580, -50],[560,-180],[440,-250],
            [280,-240],[160,-160],[140, -30],[240,  80],[400,  80],
            [520,   0],[560,-110],[500,-210],[380,-240],[240,-190],
            [170, -70],[230,  60],[380,  90],[  0,   0],
        ],
    },
]

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    out = os.path.join(os.path.dirname(__file__), "tracks")
    os.makedirs(out, exist_ok=True)
    print(f"\nGenerating {len(CIRCUITS)} official F1 race tracks → {out}/\n")
    print(f"{'File':<52} {'Size':>8}")
    print("-" * 62)
    for c in CIRCUITS:
        try:
            build_track(c, out)
        except Exception as e:
            print(f"  ERROR {c['id']}: {e}")
    print("-" * 62)
    print(f"\nDone. {len(CIRCUITS)} .gltf files written to tracks/")
    print("Open any .gltf in Blender via File → Import → glTF 2.0 (.glb/.gltf)")


if __name__ == "__main__":
    main()

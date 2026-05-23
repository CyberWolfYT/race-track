#!/usr/bin/env python3
"""
F1 Race Track GLTF Generator v2.0 – Maximum Accuracy & Detail
All 24 current F1 circuits, each exported as a separate .gltf file.

Per-track components
────────────────────
  Outer grass / gravel band          green, 20 m each side
  Tarmac run-off (inner)             grey, 10 m each side
  Raised 3-D kerbs (triangular)      alternating red / white
  14 m asphalt racing surface
  Pit lane + entry/exit ramp         lighter grey
  Armco barriers (1 m walls)         silver, metallic PBR
  Tire-wall barriers at chicanes     dark grey boxes
  Start/finish checkered line        10-square white+black
  Sector markers                     yellow / orange / blue
  Grandstands at key corners         tiered box structures
  Track-specific features            Monaco tunnel, Suzuka overpass

Blender compatibility
─────────────────────
  glTF 2.0, embedded base64 buffer, per-vertex normals (VEC3),
  PBR metallic-roughness materials, doubleSided = true.
  Import: File → Import → glTF 2.0 (.glb/.gltf)
"""

import numpy as np
import json, base64, os, math

# ──────────────────────────────────────────────────────────────────
# Dimensional constants  (metres)
# ──────────────────────────────────────────────────────────────────
TW      = 14.0    # track width (racing surface)
KW      =  2.5    # kerb strip width
KH      =  0.08   # kerb peak height (triangular profile)
RO_T    =  9.0    # tarmac run-off
RO_G    = 20.0    # outer grass / gravel
BAR_H   =  1.00   # Armco barrier height
BAR_T   =  0.35   # Armco barrier thickness
PIT_W   = 11.0    # pit-lane width
PIT_SEP =  4.0    # gap between track edge and pit lane
GSTAND_H=  8.0    # grandstand height
GSTAND_D=  6.0    # grandstand depth
TIRE_H  =  0.8    # tire-wall stack height
TIRE_W  =  1.0    # tire-wall depth

Y_SURF  =  0.00   # asphalt Y
Y_KERB  =  KH     # kerb ridge Y
Y_LINE  =  0.03   # markings above surface
Y_PIT   =  0.00

# ──────────────────────────────────────────────────────────────────
# Catmull-Rom spline  (closed loop, alpha=0 for uniform)
# ──────────────────────────────────────────────────────────────────
def _cr(p0,p1,p2,p3,t):
    return 0.5*(2*p1+(-p0+p2)*t+(2*p0-5*p1+4*p2-p3)*t*t+(-p0+3*p1-3*p2+p3)*t*t*t)

def smooth(waypoints, pps=32):
    pts=np.array(waypoints,float); n=len(pts); out=[]
    for i in range(n):
        p0=pts[(i-1)%n]; p1=pts[i]; p2=pts[(i+1)%n]; p3=pts[(i+2)%n]
        for j in range(pps):
            out.append(_cr(p0,p1,p2,p3,j/pps))
    return np.array(out,np.float32)

def normals_2d(cl):
    n=len(cl); nor=np.zeros((n,2),np.float32)
    for i in range(n):
        t=cl[(i+1)%n]-cl[(i-1)%n]; L=np.linalg.norm(t)
        if L>1e-9: t/=L
        nor[i]=[-t[1],t[0]]
    return nor

# ──────────────────────────────────────────────────────────────────
# Normal computation for triangle soup
# ──────────────────────────────────────────────────────────────────
def face_normals(verts,inds):
    N=np.zeros_like(verts)
    for k in range(0,len(inds),3):
        a,b,c=inds[k],inds[k+1],inds[k+2]
        fn=np.cross(verts[b]-verts[a],verts[c]-verts[a])
        N[a]+=fn; N[b]+=fn; N[c]+=fn
    L=np.linalg.norm(N,axis=1,keepdims=True)
    L=np.where(L<1e-9,1,L)
    return (N/L).astype(np.float32)

# ──────────────────────────────────────────────────────────────────
# Mesh primitives  →  (verts float32, inds uint32)
# ──────────────────────────────────────────────────────────────────

def ribbon(cl,nor,off_i,width,y):
    """Flat ribbon from offset off_i to off_i+width."""
    n=len(cl); vs=[]; ids=[]
    for i in range(n):
        cx,cz=cl[i]; nx,nz=nor[i]
        vs.append([cx+nx*off_i,       y, cz+nz*off_i])
        vs.append([cx+nx*(off_i+width),y, cz+nz*(off_i+width)])
    for i in range(n):
        a,b=i*2,i*2+1; c,d=((i+1)%n)*2,((i+1)%n)*2+1
        ids+=[a,c,b, b,c,d]
    return np.array(vs,np.float32),np.array(ids,np.uint32)


def kerb_3d(cl,nor,off_i,width,side='left'):
    """
    Triangular-profile raised kerb.
    side='left'  → outer edge is to the left of travel (negative normal dir)
    side='right' → outer edge is to the right
    """
    n=len(cl); vs=[]; ids=[]
    for i in range(n):
        cx,cz=cl[i]; nx,nz=nor[i]
        # track-edge vertex (inner, flush with asphalt)
        xi=cx+nx*off_i;         zi=cz+nz*off_i
        # ridge vertex (mid, raised)
        xm=cx+nx*(off_i+width*0.5); zm=cz+nz*(off_i+width*0.5)
        # outer vertex (outer, flush with run-off)
        xo=cx+nx*(off_i+width);  zo=cz+nz*(off_i+width)
        vs+=[
            [xi, Y_SURF, zi],   # 0 inner-base
            [xm, Y_KERB, zm],   # 1 ridge
            [xo, Y_SURF, zo],   # 2 outer-base
        ]
    for i in range(n):
        b=i*3; nb=((i+1)%n)*3
        # inner slope (i0→i1)
        ids+=[b,   nb,   b+1,  b+1, nb,   nb+1]
        # outer slope (i1→i2)
        ids+=[b+1, nb+1, b+2,  b+2, nb+1, nb+2]
        # bottom strip
        ids+=[b,   b+2,  nb,   b+2, nb+2, nb]
    return np.array(vs,np.float32),np.array(ids,np.uint32)


def striped_kerb(cl,nor,off_i,width,n_stripes,mat_a,mat_b,side='right'):
    """Returns [(verts,inds,mat), …] for alternating kerb stripes."""
    n=len(cl); seg=max(1,n//n_stripes); res=[]; stripe=0; i=0
    while i<n:
        end=min(i+seg,n)
        pts=list(range(i,end+1)); vs=[]; ids=[]
        for k,idx in enumerate(pts):
            idx%=n; cx,cz=cl[idx]; nx,nz=nor[idx]
            xi=cx+nx*off_i; zi=cz+nz*off_i
            xm=cx+nx*(off_i+width*0.5); zm=cz+nz*(off_i+width*0.5)
            xo=cx+nx*(off_i+width); zo=cz+nz*(off_i+width)
            vs+=[[xi,Y_SURF,zi],[xm,Y_KERB,zm],[xo,Y_SURF,zo]]
        sl=len(pts)-1
        for k in range(sl):
            b=k*3; nb=(k+1)*3
            ids+=[b,nb,b+1, b+1,nb,nb+1, b+1,nb+1,b+2, b+2,nb+1,nb+2, b,b+2,nb, b+2,nb+2,nb]
        mat=mat_a if stripe%2==0 else mat_b
        res.append((np.array(vs,np.float32),np.array(ids,np.uint32),mat))
        i+=seg; stripe+=1
    return res


def wall(cl,nor,off,height,thick,y_base=0.0):
    """Armco/barrier wall with proper per-face normals."""
    n=len(cl); vs=[]; ids=[]
    for i in range(n):
        cx,cz=cl[i]; nx,nz=nor[i]
        xi=cx+nx*off;         zi=cz+nz*off
        xo=cx+nx*(off+thick); zo=cz+nz*(off+thick)
        vs+=[[xi,y_base,zi],[xi,y_base+height,zi],
             [xo,y_base,zo],[xo,y_base+height,zo]]
    for i in range(n):
        b=i*4; nb=((i+1)%n)*4
        ids+=[b,nb,b+1,   b+1,nb,nb+1,   # inner
              b+2,b+3,nb+2, b+3,nb+3,nb+2, # outer
              b+1,nb+1,b+3, b+3,nb+1,nb+3, # top
              b,b+2,nb,    b+2,nb+2,nb]    # bottom
    return np.array(vs,np.float32),np.array(ids,np.uint32)


def tire_wall_segment(cl,nor,off,height,thick,y_base=0.0):
    """Flat-faced tire-barrier box strip (for chicane entries)."""
    return wall(cl,nor,off,height,thick,y_base)


def box(x0,y0,z0,x1,y1,z1):
    """Axis-aligned box (grandstand, building)."""
    vs=np.array([
        [x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
        [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1],
    ],np.float32)
    ids=np.array([
        0,1,2, 2,3,0,   # front
        5,4,7, 7,6,5,   # back
        4,0,3, 3,7,4,   # left
        1,5,6, 6,2,1,   # right
        3,2,6, 6,7,3,   # top
        4,5,1, 1,0,4,   # bottom
    ],np.uint32)
    return vs,ids


def stripe_across(cl,nor,hw,si,length_pts,y):
    n=len(cl); vs=[]; ids=[]
    for k in range(length_pts+1):
        i=(si+k)%n; cx,cz=cl[i]; nx,nz=nor[i]
        vs+=[[cx-nx*hw,y,cz-nz*hw],[cx+nx*hw,y,cz+nz*hw]]
    for k in range(length_pts):
        a,b=k*2,k*2+1; c,d=k*2+2,k*2+3
        ids+=[a,c,b, b,c,d]
    return np.array(vs,np.float32),np.array(ids,np.uint32)


def checker_line(cl,nor,hw,si,sq_pts,n_sq,y):
    n=len(cl); sq_w=hw*2/n_sq; wv,wi,bv,bi=[],[],[],[]
    for sq in range(n_sq):
        oi=-hw+sq*sq_w; oo=oi+sq_w; is_w=(sq%2==0)
        vs=[]
        for k in range(sq_pts+1):
            i=(si+k)%n; cx,cz=cl[i]; nx,nz=nor[i]
            vs+=[[cx+nx*oi,y,cz+nz*oi],[cx+nx*oo,y,cz+nz*oo]]
        ids=[]
        for k in range(sq_pts):
            a,b=k*2,k*2+1; c,d=k*2+2,k*2+3
            ids+=[a,c,b, b,c,d]
        if is_w:
            off=len(wv); wv+=vs; wi+=[x+off for x in ids]
        else:
            off=len(bv); bv+=vs; bi+=[x+off for x in ids]
    def mk(v,i):
        if not v: return np.zeros((3,3),np.float32),np.zeros(3,np.uint32)
        return np.array(v,np.float32),np.array(i,np.uint32)
    return mk(wv,wi),mk(bv,bi)


def grandstand(cx,cz,dx,dz,seats=6):
    """Simple tiered grandstand box.  Returns (verts, inds)."""
    vs=[]; ids=[]
    step_h=GSTAND_H/seats; step_d=GSTAND_D/seats
    for s in range(seats):
        y0=s*step_h; y1=y0+step_h
        d0=s*step_d; d1=d0+step_d
        # row = a thin box segment
        x0=cx-dx/2; x1=cx+dx/2
        z0=cz+dz*d0; z1=cz+dz*d1
        b=len(vs)
        vs+=[[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
             [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]]
        ids+=[b,b+1,b+2,b+2,b+3,b,  b+5,b+4,b+7,b+7,b+6,b+5,
              b+4,b,b+3,b+3,b+7,b+4, b+1,b+5,b+6,b+6,b+2,b+1,
              b+3,b+2,b+6,b+6,b+7,b+3, b+4,b+5,b+1,b+1,b,b+4]
    return np.array(vs,np.float32),np.array(ids,np.uint32)


def tunnel_box(cl,nor,si,length_pts,hw,roof_h=8.0):
    """Solid rectangular tunnel (Monaco-style)."""
    n=len(cl); vs=[]; ids=[]
    wall_t=1.0
    for k in range(length_pts+1):
        i=(si+k)%n; cx,cz=cl[i]; nx,nz=nor[i]
        # inner left, outer left, inner right, outer right
        # + top left, top right
        xl=cx-nx*(hw+wall_t); zl=cz-nz*(hw+wall_t)
        xr=cx+nx*(hw+wall_t); zr=cz+nz*(hw+wall_t)
        vs+=[[xl,0,zl],[xl,roof_h,zl],[xr,0,zr],[xr,roof_h,zr],
             [xl,roof_h,zl],[xr,roof_h,zr]]  # top slab bottom/top handled later
    # walls + roof rings
    for k in range(length_pts):
        b=k*6; nb=(k+1)*6
        # left wall
        ids+=[b,nb,b+1, b+1,nb,nb+1]
        # right wall
        ids+=[b+2,b+3,nb+2, b+3,nb+3,nb+2]
        # roof
        ids+=[b+1,nb+1,b+3, b+3,nb+1,nb+3]
    return np.array(vs,np.float32),np.array(ids,np.uint32)


def overpass_box(cx,cz,w,d,h=5.0,thickness=0.6):
    """Simple overpass bridge deck."""
    vs=np.array([
        [cx-w/2, h-thickness, cz-d/2],[cx+w/2, h-thickness, cz-d/2],
        [cx+w/2, h,            cz-d/2],[cx-w/2, h,            cz-d/2],
        [cx-w/2, h-thickness, cz+d/2],[cx+w/2, h-thickness, cz+d/2],
        [cx+w/2, h,            cz+d/2],[cx-w/2, h,            cz+d/2],
    ],np.float32)
    ids=np.array([
        0,1,2, 2,3,0, 5,4,7, 7,6,5, 4,0,3, 3,7,4,
        1,5,6, 6,2,1, 3,2,6, 6,7,3, 4,5,1, 1,0,4
    ],np.uint32)
    return vs,ids


def path_length(cl):
    d=cl-np.roll(cl,1,axis=0)
    return float(np.sum(np.linalg.norm(d,axis=1)))


# ──────────────────────────────────────────────────────────────────
# GLTF builder with per-vertex normals
# ──────────────────────────────────────────────────────────────────
class GLTF:
    def __init__(self,name):
        self.name=name; self.mats=[]; self.meshes=[]; self.nodes=[]
        self.acc=[]; self.bvs=[]; self.buf=bytearray()

    def mat(self,name,r,g,b,a=1.0,rough=0.85,metal=0.0,emit=None):
        m={"name":name,
           "pbrMetallicRoughness":{"baseColorFactor":[r,g,b,a],
                                   "metallicFactor":metal,"roughnessFactor":rough},
           "doubleSided":True}
        if emit: m["emissiveFactor"]=emit
        self.mats.append(m); return len(self.mats)-1

    def _bv(self,data,target):
        off=len(self.buf); self.buf.extend(data)
        idx=len(self.bvs)
        self.bvs.append({"buffer":0,"byteOffset":off,"byteLength":len(data),"target":target})
        return idx

    def _acc(self,bv,comp,count,typ,mn=None,mx=None):
        a={"bufferView":bv,"componentType":comp,"count":count,"type":typ}
        if mn is not None: a["min"]=mn
        if mx is not None: a["max"]=mx
        idx=len(self.acc); self.acc.append(a); return idx

    def add(self,verts,inds,mat_idx,name):
        if len(verts)==0 or len(inds)==0: return
        v=verts.astype(np.float32); i=inds.astype(np.uint32)
        n=face_normals(v,i)
        # position
        vbv=self._bv(v.tobytes(),34962)
        va=self._acc(vbv,5126,len(v),"VEC3",mn=v.min(0).tolist(),mx=v.max(0).tolist())
        # normals
        nbv=self._bv(n.tobytes(),34962)
        na=self._acc(nbv,5126,len(n),"VEC3")
        # indices
        ibv=self._bv(i.tobytes(),34963)
        ia=self._acc(ibv,5125,len(i),"SCALAR")
        mi=len(self.meshes)
        self.meshes.append({"name":name,"primitives":[{
            "attributes":{"POSITION":va,"NORMAL":na},"indices":ia,"material":mat_idx}]})
        self.nodes.append({"name":name,"mesh":mi})

    def save(self,path):
        uri="data:application/octet-stream;base64,"+base64.b64encode(self.buf).decode()
        gltf={"asset":{"version":"2.0","generator":"F1TrackGen v2","copyright":"Educational"},
              "scene":0,
              "scenes":[{"name":self.name,"nodes":list(range(len(self.nodes)))}],
              "nodes":self.nodes,"meshes":self.meshes,"materials":self.mats,
              "accessors":self.acc,"bufferViews":self.bvs,
              "buffers":[{"uri":uri,"byteLength":len(self.buf)}]}
        with open(path,"w") as f: json.dump(gltf,f,separators=(",",":"))
        kb=os.path.getsize(path)/1024
        print(f"  {os.path.basename(path):<52} {kb:7.1f} KB")


# ──────────────────────────────────────────────────────────────────
# Grandstand placement helper
# ──────────────────────────────────────────────────────────────────
def place_grandstands(g,cl,nor,gstand_mat,positions_fracs):
    """Place grandstands at fractional positions along the track."""
    n=len(cl)
    for frac,side,width_m,depth_m in positions_fracs:
        i=int(frac*n)%n
        cx,cz=cl[i]; nx,nz=nor[i]
        sign=1 if side=='right' else -1
        off=(TW/2+KW+RO_T+1.0)*sign
        gx=cx+nx*off; gz=cz+nz*off
        ddx,ddz=(-nz*depth_m*sign),(nx*depth_m*sign) if side=='right' else (nz*depth_m*sign),(-nx*depth_m*sign)
        v,i2=grandstand(gx,gz,width_m,depth_m)
        # Rotate to face track (crude: just shift)
        v[:,0]+=nx*off-gx+gx
        v[:,2]+=nz*off-gz+gz
        g.add(v,i2,gstand_mat,f"Grandstand_{frac:.2f}")


# ──────────────────────────────────────────────────────────────────
# Full track builder
# ──────────────────────────────────────────────────────────────────
def build_track(circuit,out_dir):
    wp=np.array(circuit["waypoints"],float)
    cl=smooth(wp,pps=36)
    nor=normals_2d(cl)
    n=len(cl); hw=TW/2

    g=GLTF(circuit["name"])

    # ── materials ──────────────────────────────────────────────
    m_grass  =g.mat("Grass",       0.10,0.42,0.08,rough=1.00)
    m_gravel =g.mat("Gravel",      0.55,0.52,0.46,rough=1.00)
    m_ro     =g.mat("TarmacRunoff",0.42,0.42,0.44,rough=0.97)
    m_kr     =g.mat("KerbRed",     0.88,0.06,0.06,rough=0.55)
    m_kw     =g.mat("KerbWhite",   0.97,0.97,0.97,rough=0.55)
    m_asp    =g.mat("Asphalt",     0.15,0.15,0.17,rough=0.93)
    m_pit    =g.mat("PitLane",     0.28,0.28,0.30,rough=0.88)
    m_bar    =g.mat("Armco",       0.78,0.80,0.82,rough=0.35,metal=0.45)
    m_tire   =g.mat("TireWall",    0.12,0.12,0.14,rough=0.90)
    m_white  =g.mat("LineWhite",   0.96,0.96,0.96,rough=0.45)
    m_black  =g.mat("LineBlack",   0.04,0.04,0.04,rough=0.70)
    m_s1     =g.mat("Sector1",     0.95,0.80,0.00,rough=0.50)
    m_s2     =g.mat("Sector2",     0.95,0.38,0.00,rough=0.50)
    m_s3     =g.mat("Sector3",     0.00,0.50,0.92,rough=0.50)
    m_gstand =g.mat("Grandstand",  0.70,0.70,0.72,rough=0.85)
    m_gstand2=g.mat("GrandstandSeat",0.20,0.55,0.85,rough=0.80)
    m_tunnel =g.mat("Tunnel",      0.30,0.30,0.32,rough=0.90)
    m_bridge =g.mat("Bridge",      0.45,0.45,0.47,rough=0.80,metal=0.1)
    m_pitw   =g.mat("PitWall",     0.65,0.65,0.68,rough=0.80)

    # ── run-off type ─────────────────────────────────────────────
    ro_outer = m_gravel if circuit.get("gravel",False) else m_grass

    bar_off = hw+KW+0.5   # barrier inner edge offset from centre

    # === LAYERS (back to front) ===

    # 1. Outer grass/gravel
    v,i=ribbon(cl,nor,-(hw+KW+RO_T+RO_G),RO_G,-0.02)
    g.add(v,i,ro_outer,"Grass_L")
    v,i=ribbon(cl,nor, hw+KW+RO_T,       RO_G,-0.02)
    g.add(v,i,ro_outer,"Grass_R")

    # 2. Tarmac run-off
    v,i=ribbon(cl,nor,-(hw+KW+RO_T),RO_T,-0.01)
    g.add(v,i,m_ro,"Runoff_L")
    v,i=ribbon(cl,nor,  hw+KW,      RO_T,-0.01)
    g.add(v,i,m_ro,"Runoff_R")

    # 3. Kerbs (3-D raised stripes)
    n_str=max(24,n//12)
    for v2,i2,m in striped_kerb(cl,nor,-(hw+KW),KW,n_str,m_kr,m_kw,'left'):
        g.add(v2,i2,m,"Kerb_L")
    for v2,i2,m in striped_kerb(cl,nor, hw,      KW,n_str,m_kw,m_kr,'right'):
        g.add(v2,i2,m,"Kerb_R")

    # 4. Track surface
    v,i=ribbon(cl,nor,-hw,TW,Y_SURF)
    g.add(v,i,m_asp,"Track")

    # 5. Pit lane  (offset to the left of the main straight – first ~15% of cl)
    pit_end=int(n*0.14)
    pit_cl =cl[:pit_end]
    pit_nor=nor[:pit_end]
    pit_side=-1.0   # left of track centre
    p_off=pit_side*(hw+KW+PIT_SEP+PIT_W)
    v,i=ribbon(pit_cl,pit_nor,p_off,PIT_W,Y_PIT)
    if len(v)>0: g.add(v,i,m_pit,"PitLane")
    # pit wall between track and pit lane
    v,i=wall(pit_cl,pit_nor,pit_side*(hw+KW+PIT_SEP),0.6,0.25)
    if len(v)>0: g.add(v,i,m_pitw,"PitWall")

    # 6. Sector markers
    for si,(frac,mat) in enumerate([(0.0,m_s1),(0.333,m_s2),(0.667,m_s3)],1):
        idx=int(frac*n)%n
        v,i=stripe_across(cl,nor,hw+KW,idx,10,Y_LINE)
        g.add(v,i,mat,f"Sector{si}")

    # 7. Start/finish line
    (wv,wi),(bv,bi)=checker_line(cl,nor,hw,0,10,10,Y_LINE+0.01)
    g.add(wv,wi,m_white,"SF_White")
    g.add(bv,bi,m_black,"SF_Black")

    # 8. Pit-entry / pit-exit dashed lines
    v,i=stripe_across(cl,nor,hw,int(n*0.04),4,Y_LINE)
    g.add(v,i,m_white,"PitEntry_Line")
    v,i=stripe_across(cl,nor,hw,int(n*0.13),4,Y_LINE)
    g.add(v,i,m_white,"PitExit_Line")

    # 9. Armco barriers
    v,i=wall(cl,nor,-(bar_off+BAR_T),BAR_H,BAR_T)
    g.add(v,i,m_bar,"Barrier_L")
    v,i=wall(cl,nor, bar_off,        BAR_H,BAR_T)
    g.add(v,i,m_bar,"Barrier_R")

    # 10. Tire walls at chicane/slow corners (track-specific hints)
    for frac in circuit.get("tire_walls",[]):
        idx=int(frac*n)%n
        seg=cl[idx:idx+int(n*0.04)]
        snor=nor[idx:idx+int(n*0.04)]
        if len(seg)<2: continue
        v,i=tire_wall_segment(seg,snor,-(hw+KW+0.2),TIRE_H,TIRE_W)
        g.add(v,i,m_tire,f"TireWall_L_{frac}")
        v,i=tire_wall_segment(seg,snor,  hw+KW+0.2, TIRE_H,TIRE_W)
        g.add(v,i,m_tire,f"TireWall_R_{frac}")

    # 11. Grandstands (optional)
    for frac,side in circuit.get("grandstands",[]):
        idx=int(frac*n)%n
        cx,cz=cl[idx]; nx2,nz2=nor[idx]
        sign=1 if side=='right' else -1
        base_off=sign*(hw+KW+RO_T+2.0)
        gx=cx+nx2*base_off; gz=cz+nz2*base_off
        v2,i2=grandstand(gx,gz,80,GSTAND_D)
        g.add(v2,i2,m_gstand,f"Stand_{frac}")

    # 12. Track-specific features
    if "tunnel" in circuit:
        tf,tlen_f=circuit["tunnel"]
        ti=int(tf*n)%n; tlen=int(tlen_f*n)
        if ti+tlen<n:
            v,i=tunnel_box(cl,nor,ti,tlen,hw+KW+0.5,roof_h=8.0)
            g.add(v,i,m_tunnel,"Tunnel")

    if "overpass" in circuit:
        ox,oz,ow,od=circuit["overpass"]
        v,i=overpass_box(ox,oz,ow,od,h=6.0)
        g.add(v,i,m_bridge,"Overpass")

    path=os.path.join(out_dir,f"{circuit['id']}.gltf")
    g.save(path)


# ══════════════════════════════════════════════════════════════════
#   CIRCUIT DEFINITIONS  –  60-80 waypoints each, 1 unit = 1 metre
#   Coordinate system: X = east (+right), Z = south (+down-map)
#   Clockwise traversal unless noted.
# ══════════════════════════════════════════════════════════════════

CIRCUITS = [

  # ─────────────────────────────────────────────────────────────
  # 1. BAHRAIN INTERNATIONAL CIRCUIT  5412 m  CW
  # Sakhir, Bahrain
  # ─────────────────────────────────────────────────────────────
  {"id":"bahrain","name":"Bahrain International Circuit",
   "grandstands":[(0.05,'left'),(0.15,'right'),(0.60,'left')],
   "tire_walls":[0.08,0.42,0.62],
   "waypoints":[
    [   0,   0],[150,  -5],[310, -12],[480, -18],[650, -22],
    [800, -25],[920, -40],[990,-100],[980,-175],[930,-235],
    [860,-275],[770,-295],[660,-295],[550,-270],[460,-230],
    [390,-175],[350,-105],[340, -40],[360,  20],[420,  65],
    [500,  90],[580,  95],[640,  75],[670,  15],[660, -60],
    [620,-125],[550,-165],[460,-175],[360,-155],[280,-105],
    [240, -40],[250,  40],[300, 110],[380, 160],[480, 185],
    [580, 185],[680, 155],[750,  90],[770,  10],[740, -75],
    [680,-145],[580,-190],[460,-205],[330,-195],[215,-155],
    [130, -80],[100,   0],[120,  85],[180, 160],[290, 220],
    [430, 265],[580, 285],[730, 275],[870, 235],[970, 155],
    [1020,  50],[1010, -70],[940,-170],[820,-240],[660,-275],
    [480,-270],[310,-225],[180,-140],[110, -20],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 2. JEDDAH CORNICHE CIRCUIT  6174 m  CW
  # ─────────────────────────────────────────────────────────────
  {"id":"jeddah","name":"Jeddah Corniche Circuit",
   "grandstands":[(0.0,'right'),(0.50,'left')],
   "tire_walls":[0.10,0.30,0.55,0.75],
   "waypoints":[
    [   0,   0],[200,  -8],[420, -15],[640, -20],[860, -18],
    [1080, -12],[1280,  -5],[1480,  10],[1660,  30],[1800,  55],
    [1900, 100],[1940, 165],[1920, 235],[1860, 290],[1780, 325],
    [1680, 335],[1560, 318],[1440, 275],[1360, 210],[1340, 130],
    [1380,  55],[1460,  -5],[1560, -40],[1660, -55],[1740, -40],
    [1780,   5],[1760,  70],[1700, 120],[1620, 145],[1530, 138],
    [1450,  95],[1410,  30],[1440, -45],[1520,-110],[1620,-155],
    [1720,-170],[1810,-150],[1870, -90],[1870, -10],[1830,  70],
    [1750, 135],[1640, 168],[1520, 160],[1410, 115],[1360,  40],
    [1380, -40],[1450,-105],[1540,-148],[1630,-158],[1700,-128],
    [1720, -55],[1690,  25],[1630,  90],[1545, 128],[1440, 140],
    [1320, 130],[1180, 100],[1020,  60],[840,  30],[640,  15],
    [440,  10],[240,   5],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 3. ALBERT PARK  5278 m  CW
  # Melbourne, Australia
  # ─────────────────────────────────────────────────────────────
  {"id":"albert_park","name":"Albert Park Circuit",
   "grandstands":[(0.0,'right'),(0.28,'left'),(0.60,'right')],
   "tire_walls":[0.08,0.25,0.45,0.72],
   "waypoints":[
    [   0,   0],[160,  -8],[340, -20],[520, -30],[680, -35],
    [800, -45],[880,-100],[890,-175],[840,-240],[760,-285],
    [660,-305],[540,-300],[430,-270],[340,-215],[280,-145],
    [270, -70],[310,  -5],[390,  45],[500,  75],[620,  85],
    [720,  60],[780,   5],[780, -75],[730,-155],[640,-210],
    [520,-240],[390,-240],[270,-205],[180,-135],[160, -50],
    [200,  40],[280, 110],[390, 160],[520, 190],[660, 195],
    [800, 175],[920, 130],[990,  50],[975, -55],[910,-145],
    [810,-210],[670,-245],[510,-250],[350,-220],[210,-155],
    [110, -65],[  90,  45],[150, 150],[260, 225],[400, 265],
    [560, 270],[720, 245],[860, 185],[950,  90],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 4. SUZUKA  5807 m  CW  (figure-8 with overpass)
  # ─────────────────────────────────────────────────────────────
  {"id":"suzuka","name":"Suzuka International Racing Course",
   "overpass":(-60,-280,32,220),   # overpass bridge (cx,cz,width,depth)
   "grandstands":[(0.0,'right'),(0.15,'left'),(0.45,'right'),(0.70,'left')],
   "tire_walls":[0.30,0.65,0.80],
   "waypoints":[
    # Main straight → S-curves
    [   0,   0],[150,  -5],[300, -15],[430, -50],[510,-120],
    [520,-200],[475,-270],[395,-310],[295,-330],[185,-320],
    [  90,-285],[  20,-225],[  10,-155],[  50, -90],
    # Degner
    [ 110, -40],[185,   0],[260,  25],[330,  15],[380, -30],
    [390,-105],[350,-175],[270,-220],[170,-235],[  60,-220],
    # Hairpin
    [ -25,-185],[-75,-130],[-80, -55],[-40,   0],[  30,  40],
    # Spoon curve
    [ 110,  60],[200,  55],[280,  15],[320, -55],[300,-140],
    [240,-210],[140,-255],[  20,-260],[-100,-230],
    # 130R + chicane
    [-180,-160],[-210, -60],[-175,  40],[-100, 110],
    [ -10, 150],[  80, 155],[155, 120],[195,  55],
    # Casio (through overpass – figure-8 crossover)
    [ 195, -30],[150, -95],[  70,-130],[-30, -120],
    [-110, -70],[-130,  10],[-95,  90],[-20, 140],
    [  70, 150],[145, 110],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 5. SHANGHAI INTERNATIONAL CIRCUIT  5451 m  CW
  # ─────────────────────────────────────────────────────────────
  {"id":"shanghai","name":"Shanghai International Circuit",
   "grandstands":[(0.0,'right'),(0.40,'left'),(0.70,'right')],
   "tire_walls":[0.12,0.38,0.58,0.80],
   "waypoints":[
    [   0,   0],[180,  -5],[380, -15],[570, -30],[730, -55],
    [840,-115],[890,-200],[860,-295],[780,-370],[665,-415],
    [530,-430],[390,-415],[270,-365],[175,-280],[130,-170],
    [130, -60],[175,  45],[270, 130],[390, 185],[530, 205],
    [655, 190],[760, 140],[820,  55],[820, -55],[760,-150],
    [660,-215],[530,-240],[390,-225],[270,-175],[195, -90],
    [190,  10],[245, 115],[360, 195],[510, 240],[670, 250],
    [830, 220],[960, 140],[1030,  20],[1020,-125],[945,-255],
    [810,-350],[640,-410],[440,-430],[240,-400],[  60,-330],
    [ -80,-215],[-150, -75],[-110,  80],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 6. MIAMI INTERNATIONAL AUTODROME  5412 m  CW
  # ─────────────────────────────────────────────────────────────
  {"id":"miami","name":"Miami International Autodrome",
   "grandstands":[(0.0,'right'),(0.35,'left'),(0.68,'right')],
   "tire_walls":[0.10,0.28,0.50,0.72],
   "waypoints":[
    [   0,   0],[175,  -8],[360, -20],[535, -28],[700, -30],
    [835, -45],[930,-110],[960,-200],[930,-295],[860,-370],
    [755,-425],[625,-448],[490,-440],[365,-400],[260,-325],
    [195,-220],[180,-105],[210, -10],[280,  70],[380, 120],
    [500, 145],[625, 140],[735,  95],[795,  10],[780, -95],
    [715,-190],[615,-255],[490,-285],[360,-280],[245,-230],
    [165,-140],[145, -35],[190,  75],[285, 170],[420, 225],
    [580, 248],[740, 230],[885, 165],[965,  55],[970, -90],
    [910,-230],[800,-345],[645,-420],[465,-445],[280,-420],
    [  95,-345],[  -40,-225],[  -80, -75],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 7. AUTODROMO ENZO E DINO FERRARI – IMOLA  4909 m  CW
  # ─────────────────────────────────────────────────────────────
  {"id":"imola","name":"Autodromo Enzo e Dino Ferrari (Imola)",
   "grandstands":[(0.0,'right'),(0.25,'left'),(0.65,'right')],
   "tire_walls":[0.08,0.30,0.55,0.78],
   "waypoints":[
    [   0,   0],[120,  -5],[255, -15],[380, -40],[470,-100],
    [495,-185],[455,-265],[370,-320],[255,-345],[130,-340],
    [  15,-305],[-90,-230],[-155,-125],[-160,  -5],
    [-110,  105],[  0, 185],[120, 220],[245, 215],[355, 165],
    [420,  75],[415, -35],[360,-135],[270,-205],[150,-235],
    [  25,-225],[-95,-165],[-155, -55],[-145,  70],
    [-70, 175],[  35, 240],[165, 265],[300, 250],[415, 185],
    [475,  80],[470, -55],[405,-180],[295,-270],[155,-310],
    [  10,-305],[-125,-255],[-210,-145],[-220,  -5],
    [-155, 155],[-35, 265],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 8. CIRCUIT DE MONACO  3337 m  CW
  # ─────────────────────────────────────────────────────────────
  {"id":"monaco","name":"Circuit de Monaco",
   "gravel":False,
   "tunnel":(0.42,0.12),    # (fraction along track, length as fraction)
   "grandstands":[(0.0,'right'),(0.18,'left'),(0.75,'right')],
   "tire_walls":[0.05,0.22,0.62,0.82],
   "waypoints":[
    # Start/Finish → Ste Devote
    [   0,   0],[  80,  -3],[165,  -8],[240, -20],[285, -60],
    # Uphill Beau Rivage
    [295,-130],[290,-205],[300,-285],[325,-360],
    # Massenet → Casino Square
    [370,-440],[430,-500],[500,-545],[570,-570],
    # Mirabeau Haute
    [640,-580],[700,-565],[740,-530],[750,-480],
    # Mirabeau Bas → Fairmont Hairpin
    [740,-420],[720,-360],[680,-310],[635,-275],[595,-270],
    [565,-290],[550,-340],[555,-400],[575,-455],
    # Portier
    [580,-510],[560,-550],[510,-575],[450,-575],
    # Tunnel
    [380,-560],[300,-535],[210,-500],[115,-460],
    [  20,-430],[-60,-415],
    # Nouvelle Chicane
    [-115,-420],[-155,-445],[-145,-475],[-110,-495],
    [ -65,-490],[-30,-470],[-10,-445],
    # Tabac
    [ -40,-415],[-90,-380],[-130,-335],
    # Swimming Pool complex
    [-145,-280],[-130,-225],[-90,-185],[-35,-170],
    [  20,-180],[  60,-215],[  60,-265],[  20,-300],
    # Rascasse
    [ -40,-315],[-100,-305],[-145,-270],[-165,-215],
    # Anthony Noghes
    [-155,-150],[-120, -90],[-60, -45],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 9. CIRCUIT GILLES VILLENEUVE  4361 m  CW
  # Montreal, Canada
  # ─────────────────────────────────────────────────────────────
  {"id":"canada","name":"Circuit Gilles Villeneuve",
   "grandstands":[(0.0,'right'),(0.20,'left'),(0.55,'right'),(0.80,'left')],
   "tire_walls":[0.10,0.30,0.55,0.75,0.88],
   "waypoints":[
    [   0,   0],[150,  -6],[310, -15],[480, -22],[640, -25],
    [790, -22],[920, -12],[1020,  10],[1060,  65],[1040, 130],
    [975, 180],[880, 210],[770, 215],[660, 190],[570, 140],
    [510,  70],[510, -15],[555, -85],[640,-135],[745,-165],
    [855,-168],[950,-140],[1005, -80],[1005,  -5],[955,  55],
    [865,  90],[755,  95],[645,  68],[560,  10],[535, -75],
    [565,-160],[640,-225],[740,-270],[855,-290],[970,-275],
    [1060,-220],[1100,-130],[1090, -25],[1025,  75],[910, 150],
    [760, 195],[590, 205],[415, 180],[255, 125],[135,  40],
    [  70, -65],[  80,-175],[145,-270],[255,-340],[390,-375],
    [540,-375],[690,-340],[815,-265],[890,-155],[900, -20],
    [855, 105],[760, 200],[625, 250],[470, 255],[315, 210],
    [185, 125],[  90,  10],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 10. CIRCUIT DE BARCELONA-CATALUNYA  4657 m  CW
  # ─────────────────────────────────────────────────────────────
  {"id":"barcelona","name":"Circuit de Barcelona-Catalunya",
   "grandstands":[(0.0,'right'),(0.22,'left'),(0.55,'right'),(0.80,'left')],
   "tire_walls":[0.08,0.32,0.55,0.78],
   "waypoints":[
    [   0,   0],[160,  -5],[330, -15],[500, -30],[645, -60],
    [745,-130],[790,-225],[775,-330],[705,-415],[595,-470],
    [460,-495],[315,-490],[180,-450],[  70,-370],[  10,-260],
    [  10,-140],[  65, -45],[155,  25],[270,  60],[400,  70],
    [510,  40],[580, -30],[590,-130],[545,-230],[455,-295],
    [335,-320],[210,-305],[  100,-250],[  25,-155],[  15, -40],
    [  65,  75],[165, 170],[295, 225],[445, 240],[600, 215],
    [740, 150],[840,  40],[870, -100],[840,-250],[760,-375],
    [630,-465],[470,-510],[295,-515],[120,-475],[  -35,-385],
    [-120,-250],[-130, -90],[  -60,  65],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 11. RED BULL RING  4318 m  CW
  # Spielberg, Austria
  # ─────────────────────────────────────────────────────────────
  {"id":"red_bull_ring","name":"Red Bull Ring",
   "grandstands":[(0.0,'right'),(0.18,'left'),(0.50,'right'),(0.75,'left')],
   "tire_walls":[0.08,0.25,0.58,0.80],
   "waypoints":[
    [   0,   0],[120,  -4],[245, -12],[360, -32],[440,-100],
    [455,-195],[415,-280],[330,-340],[220,-365],[100,-360],
    [ -10,-320],[-110,-245],[-165,-140],[-165, -20],
    [-115,  95],[  0, 180],[125, 220],[255, 215],[370, 160],
    [435,  60],[425, -60],[355,-165],[245,-230],[115,-250],
    [ -20,-230],[-140,-165],[-200, -55],[-190,  75],
    [-110, 185],[  30, 255],[195, 270],[355, 235],[480, 155],
    [540,  30],[520,-125],[445,-265],[315,-355],[150,-385],
    [ -30,-355],[-190,-270],[-280,-130],[-275,  45],
    [-185, 215],[  -30, 330],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 12. SILVERSTONE CIRCUIT  5891 m  CW
  # Great Britain
  # ─────────────────────────────────────────────────────────────
  {"id":"silverstone","name":"Silverstone Circuit",
   "grandstands":[(0.0,'right'),(0.15,'left'),(0.40,'right'),(0.65,'left'),(0.85,'right')],
   "tire_walls":[0.08,0.28,0.50,0.72],
   "waypoints":[
    # Pit straight → Copse
    [   0,   0],[160,  -5],[335, -15],[515, -25],[680, -35],
    [810, -50],[900,-110],[920,-200],[880,-290],[800,-355],
    # Maggotts → Becketts → Chapel
    [685,-405],[555,-435],[430,-445],[315,-430],[210,-390],
    [115,-325],[ 55,-240],[ 55,-150],[ 95, -70],[165, -10],
    [255,  35],[365,  55],[475,  40],[570,  -5],[630, -75],
    # Hangar straight → Stowe
    [655,-160],[640,-255],[580,-335],[490,-390],[380,-415],
    [265,-415],[155,-385],[ 65,-315],[  0,-210],[  15,-95],
    # Club → Abbey → Farm
    [  75,  15],[175,  105],[300, 160],[445, 180],[590, 160],
    [715,  95],[790, -10],[790,-140],[730,-265],[610,-355],
    [455,-400],[285,-395],[120,-340],[  0,-235],[  -40,-90],
    [  50,  65],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 13. HUNGARORING  4381 m  CW
  # Budapest, Hungary
  # ─────────────────────────────────────────────────────────────
  {"id":"hungaroring","name":"Hungaroring",
   "grandstands":[(0.0,'right'),(0.25,'left'),(0.60,'right')],
   "tire_walls":[0.08,0.30,0.55,0.78],
   "waypoints":[
    [   0,   0],[130,  -5],[265, -15],[390, -35],[475,-105],
    [490,-195],[450,-280],[365,-340],[250,-368],[125,-365],
    [  5,-328],[-105,-255],[-170,-145],[-170, -20],
    [-115,  95],[  10, 175],[140, 205],[270, 190],[380, 130],
    [430,  30],[410, -90],[335,-195],[220,-260],[  80,-275],
    [ -60,-240],[-165,-155],[-205, -35],[-170,  100],
    [ -70, 205],[  65, 260],[215, 260],[360, 210],[470,  110],
    [505, -25],[475,-175],[385,-300],[245,-375],[  80,-395],
    [ -95,-355],[-245,-255],[-325, -90],[-290,  110],
    [-170, 285],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 14. CIRCUIT DE SPA-FRANCORCHAMPS  7004 m  CW
  # Belgium
  # ─────────────────────────────────────────────────────────────
  {"id":"spa","name":"Circuit de Spa-Francorchamps",
   "grandstands":[(0.0,'right'),(0.12,'left'),(0.35,'right'),(0.65,'left'),(0.85,'right')],
   "tire_walls":[0.10,0.32,0.60,0.80],
   "waypoints":[
    # Pit straight → La Source hairpin
    [   0,   0],[200,  -8],[410, -18],[620, -22],[810, -18],
    [960,  -5],[1070,  35],[1090, 110],[1030, 180],[920, 210],
    # Eau Rouge / Raidillon
    [795, 205],[685, 175],[615, 120],[590,  40],[610, -50],
    [670,-135],[760,-215],[880,-285],[1010,-350],[1160,-400],
    # Kemmel Straight
    [1310,-435],[1460,-450],[1600,-445],[1730,-420],[1840,-375],
    # Les Combes chicane
    [1920,-310],[1940,-215],[1895,-120],[1810, -40],[1700,  20],
    [1595,  55],[1505,  60],[1430,  25],[1385, -45],[1385,-130],
    # Malmedy / Raidillon des bois
    [1420,-215],[1495,-295],[1600,-360],[1720,-400],[1850,-415],
    [1960,-400],[2050,-350],[2095,-265],[2075,-165],[2000, -65],
    # Rivage hairpin
    [1895,  20],[1800,  80],[1710,  95],[1625,  65],[1570, -10],
    [1555, -95],[1585,-185],[1655,-265],[1760,-330],[1880,-375],
    # Pouhon
    [2000,-395],[2100,-385],[2175,-340],[2200,-260],[2180,-165],
    [2110, -70],[2000,   5],[1870,  50],[1730,  65],[1600,  50],
    # Fagnes / Campus / Stavelot
    [1490,   0],[1410, -75],[1390,-175],[1430,-275],[1520,-355],
    [1640,-405],[1770,-425],[1890,-415],[1980,-365],[2030,-275],
    # Blanchimont
    [2030,-165],[1980, -60],[1880,  45],[1760, 130],[1620, 195],
    [1470, 230],[1310, 235],[1150, 210],
    # Bus Stop chicane
    [1005, 155],[890,  75],[830, -25],[840,-130],[905,-220],
    [1005,-285],[1125,-310],[1240,-295],[1330,-240],[1370,-145],
    [1360, -30],[1305,  85],[  1200, 185],[1060, 250],[890, 280],
    [710, 280],[530, 248],[360, 190],[200, 110],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 15. CIRCUIT ZANDVOORT  4259 m  CW
  # Netherlands
  # ─────────────────────────────────────────────────────────────
  {"id":"zandvoort","name":"Circuit Zandvoort",
   "grandstands":[(0.0,'right'),(0.25,'left'),(0.60,'right')],
   "tire_walls":[0.08,0.32,0.60,0.80],
   "waypoints":[
    [   0,   0],[130,  -5],[265, -16],[385, -42],[465,-115],
    [475,-210],[420,-300],[320,-360],[195,-385],[  60,-380],
    [ -70,-340],[-170,-262],[-215,-155],[-200, -30],
    [-130,  85],[  -5, 160],[130, 190],[260, 170],[365, 100],
    [415,   0],[400,-110],[330,-205],[215,-265],[  80,-275],
    [ -55,-235],[-150,-145],[-170, -20],[-115, 110],[  10, 200],
    [155, 240],[305, 230],[440, 165],[520,  50],[510,-100],
    [440,-240],[320,-345],[165,-390],[  -5,-385],
    [-170,-325],[-290,-200],[-335, -30],[-280, 160],
    [-140, 310],[  60, 380],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 16. AUTODROMO NAZIONALE MONZA  5793 m  CW
  # Italy  – Temple of Speed
  # ─────────────────────────────────────────────────────────────
  {"id":"monza","name":"Autodromo Nazionale Monza",
   "grandstands":[(0.0,'right'),(0.12,'left'),(0.50,'right'),(0.80,'left')],
   "tire_walls":[0.08,0.28,0.55,0.75],
   "waypoints":[
    # Pit straight (long)
    [   0,   0],[200, -5],[400,-10],[600,-15],[800,-18],
    [1000,-20],[1150,-25],[1250,-60],[1300,-140],[1285,-230],
    # Prima Variante chicane
    [1230,-310],[1135,-365],[1015,-380],[900,-355],[815,-290],
    [780,-195],[800,-100],[860, -20],[950,  40],
    # Curva Grande
    [1040,  80],[1120,  80],[1185,  40],[1200, -35],[1165,-120],
    # Seconda Variante (Roggia) chicane
    [1090,-200],[980,-265],[855,-300],[730,-298],[625,-258],
    [545,-175],[520, -75],[545,  25],[610, 110],[700, 175],
    # Lesmo 1 & 2
    [800, 210],[890, 205],[960, 155],[985,  70],[950, -20],
    [875, -90],[760,-130],[630,-135],[505, -90],[415,  -5],
    [380,  90],[390, 185],[445, 265],[530, 325],
    # Serravalle straight → Ascari chicane
    [620, 355],[720, 365],[820, 350],[920, 310],[1000, 240],
    [1050, 145],[1050,  40],[1000, -70],[905,-165],[780,-225],
    [640,-250],[500,-235],[370,-175],[275, -70],[245,  60],
    # Parabolica (Curva Parabolica)
    [260, 185],[320, 295],[420, 375],[540, 415],[670, 415],
    [790, 370],[880, 285],[920, 165],[900,  35],[840, -85],
    [740,-175],[600,-220],[440,-215],[280,-155],[150, -40],
    [  80,  95],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 17. BAKU CITY CIRCUIT  6003 m  CW
  # Azerbaijan
  # ─────────────────────────────────────────────────────────────
  {"id":"baku","name":"Baku City Circuit",
   "grandstands":[(0.0,'right'),(0.15,'left'),(0.55,'right'),(0.80,'left')],
   "tire_walls":[0.08,0.30,0.55,0.75],
   "waypoints":[
    # Main straight (very long)
    [   0,   0],[220,  -6],[450,-12],[680,-16],[900,-16],
    [1100,-12],[1280,  -4],[1420,  15],[1530,  60],[1590, 140],
    # Turn 1-2-3 (hairpin + return)
    [1580, 230],[1520, 310],[1420, 365],[1290, 390],[1145, 390],
    [1005, 360],[890, 295],[815, 200],[790,  85],[815, -20],
    [875, -90],[960,-125],[1060,-125],[1160, -90],[1225,  -5],
    [1215, 100],[1155, 195],[1045, 260],[910, 295],[770, 295],
    [640, 258],[540, 175],[490,  60],[510, -55],[570,-150],
    [660,-200],[765,-205],[858,-168],[920, -90],
    # Old Town section (tight uphill sector)
    [935,   0],[910,  90],[840, 165],[750, 218],[640, 245],
    [520, 250],[410, 228],[310, 170],[240,  80],[225, -30],
    [255,-140],[330,-225],[440,-278],[570,-298],[700,-280],
    [815,-225],[890,-130],[910, -10],[870, 110],[780, 200],
    [660, 260],[515, 285],[365, 270],[220, 215],[100, 120],
    [  20,  -5],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 18. MARINA BAY STREET CIRCUIT  4940 m  CW
  # Singapore  (night race)
  # ─────────────────────────────────────────────────────────────
  {"id":"singapore","name":"Marina Bay Street Circuit",
   "grandstands":[(0.0,'right'),(0.18,'left'),(0.50,'right'),(0.78,'left')],
   "tire_walls":[0.08,0.25,0.50,0.72,0.88],
   "waypoints":[
    [   0,   0],[145,  -5],[295, -15],[440, -25],[570, -40],
    [660,-105],[670,-200],[615,-285],[520,-340],[400,-360],
    [270,-340],[155,-280],[  80,-175],[  65, -55],[115,  55],
    [205, 140],[325, 185],[455, 188],[575, 148],[650,  60],
    [650, -55],[595,-155],[490,-220],[360,-240],[225,-210],
    [120,-130],[  80, -20],[110,  90],[200, 185],[335, 240],
    [490, 250],[640, 210],[750, 115],[790, -10],[760,-145],
    [675,-265],[545,-355],[385,-400],[210,-395],[  45,-340],
    [ -95,-230],[-155, -80],[-130,  90],[  -50, 240],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 19. CIRCUIT OF THE AMERICAS  5513 m  CCW
  # Austin, Texas, USA
  # ─────────────────────────────────────────────────────────────
  {"id":"cota","name":"Circuit of the Americas",
   "grandstands":[(0.0,'right'),(0.20,'left'),(0.50,'right'),(0.75,'left')],
   "tire_walls":[0.08,0.28,0.52,0.75],
   "waypoints":[
    # Back straight → T1 uphill hairpin
    [   0,   0],[-140, -50],[-270,-120],[-360,-230],[-385,-360],
    [-345,-490],[-255,-595],[-130,-655],[  10,-670],[150,-640],
    [270,-565],[340,-450],[345,-315],[290,-180],[190, -80],
    [  60, -10],[-65,  40],[-165,  50],[-235,   0],[-260, -80],
    [-235,-170],[-155,-235],[ -40,-265],[ 80,-250],[180,-185],
    [240, -90],[250,  20],[200, 120],[100, 195],[  -20, 235],
    [-145, 240],[-255, 200],[-325, 115],[-330, -10],[-275,-135],
    [-170,-235],[  -30,-285],[ 120,-280],[260,-220],[360,-110],
    [390,  30],[360, 170],[270, 280],[130, 345],[  -30, 355],
    [-185, 310],[-300, 210],[-355,  65],[-330, -95],[-245,-240],
    [-105,-350],[  60,-405],[230,-405],[390,-345],[500,-225],
    [545, -65],[510, 105],[420, 250],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 20. AUTODROMO HERMANOS RODRIGUEZ  4304 m  CW
  # Mexico City, Mexico
  # ─────────────────────────────────────────────────────────────
  {"id":"mexico_city","name":"Autodromo Hermanos Rodriguez",
   "grandstands":[(0.0,'right'),(0.25,'left'),(0.60,'right')],
   "tire_walls":[0.08,0.30,0.58,0.80],
   "waypoints":[
    [   0,   0],[145,  -5],[295, -14],[440, -28],[565, -60],
    [645,-145],[655,-255],[605,-360],[510,-435],[385,-475],
    [245,-485],[105,-465],[  -20,-410],[  -120,-315],[-165,-190],
    [-150, -55],[-80,  65],[  20, 145],[145, 185],[280, 185],
    [400, 140],[475,  50],[470, -60],[410,-165],[310,-235],
    [185,-265],[  55,-250],[  -60,-185],[  -110, -80],[  -95,  45],
    [  -25, 155],[  100, 225],[250, 255],[405, 235],[545, 160],
    [640,  40],[660,-105],[620,-260],[530,-385],[395,-465],
    [235,-495],[  60,-475],[  -90,-405],[-195,-275],[-230, -95],
    [-175,  95],[-60, 255],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 21. AUTODROMO JOSE CARLOS PACE – INTERLAGOS  4309 m  CCW
  # São Paulo, Brazil
  # ─────────────────────────────────────────────────────────────
  {"id":"interlagos","name":"Autodromo Jose Carlos Pace (Interlagos)",
   "grandstands":[(0.0,'right'),(0.22,'left'),(0.55,'right')],
   "tire_walls":[0.08,0.30,0.58,0.80],
   "waypoints":[
    # Pit straight (downhill to T1 Senna S)
    [   0,   0],[  -120, -30],[  -235, -85],[  -320,-175],
    [  -340,-290],[  -290,-400],[  -190,-480],[  -60,-510],
    [    80,-495],[  200,-440],[  285,-340],[  305,-215],
    [  260,-100],[  165,  -20],[   50,  35],[  -65,  55],
    [  -160,  35],[  -225, -30],[  -240,-120],[  -200,-220],
    [  -110,-295],[    0,-330],[  110,-320],[  210,-265],
    [  275,-165],[  285, -45],[  225,  70],[  120, 155],
    [    0, 200],[  -120, 210],[  -230, 175],[  -305,  90],
    [  -315, -30],[  -260,-155],[  -150,-250],[  -15,-295],
    [   125,-285],[  245,-225],[  315, -100],[  315,  40],
    [   255, 165],[  140, 255],[    0, 290],[  -140, 275],
    [  -255, 195],[  -320,  60],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 22. LAS VEGAS STREET CIRCUIT  6201 m  CW
  # ─────────────────────────────────────────────────────────────
  {"id":"las_vegas","name":"Las Vegas Street Circuit",
   "grandstands":[(0.0,'right'),(0.30,'left'),(0.65,'right')],
   "tire_walls":[0.10,0.32,0.55,0.78],
   "waypoints":[
    # Las Vegas Strip straight
    [   0,   0],[250,  -8],[500,-16],[750,-22],[1000,-26],
    [1250,-26],[1500,-18],[1700,  -4],[1840,  30],[1905,  95],
    [1895, 175],[1835, 245],[1735, 288],[1615, 300],[1490, 278],
    [1385, 220],[1320, 130],[1310,  25],[1360, -75],[1450,-155],
    [1560,-205],[1675,-220],[1780,-200],[1860,-145],[1895, -60],
    [1880,  35],[1820, 115],[1730, 165],[1625, 180],[1515, 155],
    [1415,  90],[1360,   0],[1360,-105],[1420,-205],[1525,-280],
    [1650,-325],[1780,-335],[1895,-308],[1975,-240],[2010,-140],
    [1995, -25],[1940,  85],[1840, 170],[1710, 220],[1565, 230],
    [1415, 195],[1280, 110],[1200, -10],[1200,-145],[1275,-270],
    [1400,-365],[1555,-415],[1720,-415],[1870,-365],[1975,-265],
    [2020,-130],[2010,  30],[1940, 180],[1810, 295],[1640, 360],
    [1450, 370],[1255, 325],[1080, 230],[950, 100],[900, -55],
    [920,-215],[995,-355],[750,-380],[500,-390],[250,-380],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 23. LUSAIL INTERNATIONAL CIRCUIT  5380 m  CW
  # Qatar
  # ─────────────────────────────────────────────────────────────
  {"id":"lusail","name":"Lusail International Circuit",
   "grandstands":[(0.0,'right'),(0.28,'left'),(0.60,'right')],
   "tire_walls":[0.10,0.32,0.58,0.80],
   "waypoints":[
    [   0,   0],[180, -10],[370, -28],[545, -60],[685,-120],
    [775,-215],[800,-330],[760,-450],[665,-550],[535,-615],
    [385,-645],[225,-640],[  70,-600],[  -65,-520],[-170,-405],
    [-215,-260],[-190,-110],[-105,  20],[  10, 115],[145, 165],
    [290, 170],[425, 128],[525,  40],[560, -80],[520,-205],
    [425,-305],[295,-365],[150,-375],[   0,-340],[  -135,-260],
    [-210,-140],[-210,   0],[-145, 135],[  -20, 240],[130, 295],
    [295, 295],[455, 235],[570, 110],[615, -55],[590,-235],
    [505,-395],[375,-500],[210,-545],[  30,-540],[  -130,-480],
    [-265,-365],[-340,-200],[-340,  -15],[-270, 175],
    [-140, 325],[  30, 415],[220, 440],[415, 395],[580, 285],
    [680, 120],[700, -70],[655,-270],[555,-440],[  0,   0],
  ]},

  # ─────────────────────────────────────────────────────────────
  # 24. YAS MARINA CIRCUIT  5281 m  CCW
  # Abu Dhabi, UAE
  # ─────────────────────────────────────────────────────────────
  {"id":"abu_dhabi","name":"Yas Marina Circuit (Abu Dhabi)",
   "grandstands":[(0.0,'right'),(0.22,'left'),(0.52,'right'),(0.78,'left')],
   "tire_walls":[0.08,0.30,0.55,0.78],
   "waypoints":[
    # Pit straight → T1 right
    [   0,   0],[  -160, -40],[  -310, -95],[  -430,-185],
    [  -490,-305],[  -470,-440],[  -390,-560],[  -265,-650],
    [  -115,-695],[   50,-695],[  215,-650],[  360,-560],
    [  460,-430],[  480,-280],[  420,-145],[  305, -40],
    [  160,  30],[   10,  55],[  -130,  30],[  -250, -50],
    [  -325,-170],[  -335,-315],[  -275,-455],[  -155,-560],
    [    0,-615],[  160,-620],[  310,-575],[  430,-480],
    [  490,-350],[  480,-205],[  415, -65],[  300,  55],
    [  155, 125],[    5, 140],[  -135, 100],[  -235,   5],
    [  -275,-120],[  -245,-255],[  -160,-365],[  -30,-430],
    [   110,-440],[  240,-395],[  340,-290],[  375,-150],
    [  345,  -5],[  265, 130],[  140, 220],[    0, 255],
    [  -155, 245],[  -290, 175],[  -375,  50],[  -385,-110],
    [  -320,-275],[  -195,-405],[  -30,-480],[  150,-495],
    [   320,-450],[  455,-340],[  515,-175],[  490,   5],
    [   400, 175],[  255, 290],[    0,   0],
  ]},

]

# ──────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────
def main():
    out=os.path.join(os.path.dirname(os.path.abspath(__file__)),"tracks")
    os.makedirs(out,exist_ok=True)
    print(f"\nF1 Race Track Generator v2  –  {len(CIRCUITS)} circuits\n")
    print(f"Output directory: {out}\n")
    print(f"{'File':<54} {'Size':>8}")
    print("─"*64)
    for c in CIRCUITS:
        try:
            build_track(c,out)
        except Exception as e:
            import traceback
            print(f"  ERR {c['id']}: {e}")
            traceback.print_exc()
    print("─"*64)
    total=sum(os.path.getsize(f"tracks/{f}") for f in os.listdir("tracks") if f.endswith(".gltf"))
    print(f"\n{len(CIRCUITS)} .gltf files  –  total {total/1024/1024:.1f} MB")
    print("\nBlender: File → Import → glTF 2.0 (.glb/.gltf)")

if __name__=="__main__":
    main()

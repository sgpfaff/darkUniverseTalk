"""Rotating 3D views of real galaxies from DESI DR1 (Bright Galaxy Survey, northern sky).

  wedge  : a thin, fully observed slice (the classic survey wedge), face-on, then tilting to show it is a 3D slab.
  survey : every galaxy with z < ZMAX, rotating about the celestial pole through the observer (us), to show the
           survey's real shape and sampling: dense nearby, thinning with distance (flux limit), gaps not yet observed.
  cube   : a cube the same size as the simulation box (default 75 Mpc/h), fully inside well-covered sky,
           rendered with the same camera as run_box3d.py so the two can be compared directly.
Distances: comoving, Planck 2018, in Mpc/h.  Coverage: DESI's random catalogue (1-degree cells).
Usage: python desi3d.py <dat.fits> <ran.fits> <outdir> [survey|wedge|cube|both]"""
import sys, os, json, subprocess
import numpy as np, torch
from astropy.io import fits
from astropy.cosmology import Planck18
from PIL import Image, ImageDraw, ImageFont
import matplotlib
from scipy.ndimage import gaussian_filter

dat, ran, outdir = sys.argv[1:4]
mode = sys.argv[4] if len(sys.argv) > 4 else 'both'
os.makedirs(outdir, exist_ok=True)
dev, h, fps = 'cuda', Planck18.h, 25
ZMAX, CUBE = 0.4, 75.0
VERTICAL = os.environ.get('VERTICAL', '0') == '1'           # 1080x1920 for YouTube Shorts
HOOK = os.environ.get('HOOK', '')                              # big text at the top (vertical)
W, H = (1080, 1920) if VERTICAL else (1920, 1080)
SUF = '_vertical' if VERTICAL else ''
FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'; FR = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
fT, fS, fC = ImageFont.truetype(FB, 40), ImageFont.truetype(FR, 28), ImageFont.truetype(FR, 21)
cmap = matplotlib.colormaps['magma']
MLY_PER_MPCH = 3.26156 / h

# ---------- data ----------
zg = np.linspace(0, ZMAX + 0.01, 2000); dg = Planck18.comoving_distance(zg).value * h
def to_xyz(ra, dec, r):
    a, b = np.radians(ra), np.radians(dec)
    return np.stack([r*np.cos(b)*np.cos(a), r*np.cos(b)*np.sin(a), r*np.sin(b)], -1)
CACHE = os.path.join(os.path.dirname(os.path.abspath(dat)), f"cache_{os.path.basename(dat).replace('.fits', '')}_z{ZMAX}.npz")
if os.path.exists(CACHE):   # 3D positions computed once, reused by every later render
    c_ = np.load(CACHE); ra, dec, dist, X = c_['ra'], c_['dec'], c_['dist'], c_['X']
else:
    d = fits.open(dat, memmap=True)[1].data
    ra, dec, z = np.asarray(d['RA'], float), np.asarray(d['DEC'], float), np.asarray(d['Z'], float)
    m = (z > 0.002) & (z < ZMAX); ra, dec, z = ra[m], dec[m], z[m]
    dist = np.interp(z, zg, dg)
    X = to_xyz(ra, dec, dist).astype(np.float32)
    np.savez(CACHE, ra=ra, dec=dec, dist=dist, X=X)
print(f"{len(X)} galaxies with z < {ZMAX}; max distance {dist.max():.0f} Mpc/h", flush=True)

rr = fits.open(ran, memmap=True)[1].data
Hc, xe, ye = np.histogram2d(np.asarray(rr['RA']), np.asarray(rr['DEC']), bins=[np.arange(0, 361, 1), np.arange(-90, 91, 1)])
covered_cells = Hc > 0.6 * np.median(Hc[Hc > 0])
def covered(ra_, dec_):
    i = np.clip(np.floor(ra_ % 360).astype(int), 0, 359); j = np.clip(np.floor(dec_ + 90).astype(int), 0, 179)
    return covered_cells[i, j]

# ---------- rendering helpers (perspective splat on the GPU) ----------
def rot(theta, elev):
    c, s = np.cos(theta), np.sin(theta); ce, se = np.cos(elev), np.sin(elev)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])              # turn about the vertical axis
    # camera frame: screen x = rotated x, screen y = rotated z tilted by the elevation, depth = rotated y
    T = np.array([[1, 0, 0], [0, -se, ce], [0, ce, se]])
    return torch.tensor(T @ Rz, dtype=torch.float32, device=dev)

def project(P, R, cam, f, npix):
    q = P @ R.T
    zc = cam - q[:, 2]
    return npix/2 + f*q[:, 0]/zc, npix/2 - f*q[:, 1]/zc, zc

def splat(P, R, cam, f, npix, w=None, depth_cue=0.0, scale=1.0):
    px, py, zc = project(P, R, cam, f, npix)
    ww = torch.ones(len(P), device=dev) if w is None else w
    if depth_cue: ww = ww * torch.exp(-depth_cue * (zc - cam) / scale)
    i0x, i0y = torch.floor(px), torch.floor(py); fx, fy = px - i0x, py - i0y; i0x, i0y = i0x.long(), i0y.long()
    img = torch.zeros(npix*npix, device=dev)
    for ox in (0, 1):
        for oy in (0, 1):
            ix, iy = i0x + ox, i0y + oy
            ok = (ix >= 0) & (ix < npix) & (iy >= 0) & (iy < npix) & (zc > 0)
            img.index_add_(0, iy[ok]*npix + ix[ok], (ww*(fx if ox else 1-fx)*(fy if oy else 1-fy))[ok])
    return img.view(npix, npix).cpu().numpy()

class Movie:
    def __init__(self, path):
        self.p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(fps),
            '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '19', '-preset', 'slow', '-movflags', '+faststart', path], stdin=subprocess.PIPE)
    def add(self, im): self.p.stdin.write(np.asarray(im).tobytes())
    def close(self): self.p.stdin.close(); self.p.wait()

def tone(img, lo, hi, blur):
    v = np.clip((np.log10(np.maximum(gaussian_filter(img, blur), 1e-6)) - lo) / (hi - lo), 0, 1)
    return Image.fromarray((cmap(v)[..., :3]*255).astype(np.uint8))

# ---------- 1. the whole survey, then a zoom into a thin slice to bring out the web ----------
if mode in ('survey', 'both'):
    P = torch.as_tensor(X, device=dev)
    DEC = torch.as_tensor(dec.astype(np.float32), device=dev)
    rmax = float(dist.max()); NPIX = 1000; ELEV0 = np.radians(28)
    RA_T, DEC_T, D_T, RAD_END, SIG_END = 185.0, -2.0, 330.0, 230.0, 2.0   # zoom target: fully observed equatorial band
    target = to_xyz(np.array([RA_T]), np.array([0.0]), np.array([D_T]))[0].astype(np.float32)
    n1, n2, n3 = 10 * fps, 7 * fps, 3 * fps   # 20 s total
    th1 = np.radians(-90) + np.linspace(0, np.radians(90), n1)
    th_t = np.radians(-90 - RA_T); th_t += 2*np.pi * np.round((th1[-1] - th_t) / (2*np.pi))   # nearest equivalent angle
    ease = lambda t: t*t*(3 - 2*t)
    plan = [dict(th=t, el=ELEV0, look=0.0, rad=rmax, sig=None) for t in th1]
    for u in np.linspace(0, 1, n2):
        e = ease(u)
        plan.append(dict(th=th1[-1] + (th_t - th1[-1])*e, el=ELEV0 + (np.pi/2 - ELEV0)*e, look=e,
                         rad=float(np.exp(np.log(rmax) + (np.log(RAD_END) - np.log(rmax))*e)), sig=float(np.exp(np.log(90) + (np.log(SIG_END) - np.log(90))*e))))
    for u in np.linspace(0, 1, n3):
        plan.append(dict(th=th_t + np.radians(6)*u, el=np.pi/2, look=1.0, rad=RAD_END, sig=SIG_END))
    if VERTICAL: NPIX = 1040
    mv = Movie(f"{outdir}/desi_survey_3d{SUF}.mp4"); x0, y0 = (W - NPIX)//2, ((H - NPIX)//2 + 60 if VERTICAL else 60)
    lo = hi = None
    for k, q in enumerate(plan):
        look = torch.as_tensor(target * float(q['look']), device=dev).float()
        rad = q['rad']; cam = 3.2 * rad; f = 0.97 * (NPIX/2) * (cam - rad) / rad
        R = rot(q['th'], q['el'])
        w = None if q['sig'] is None else torch.exp(-0.5 * ((DEC - DEC_T) / q['sig'])**2)   # fade galaxies outside a thin slice
        img = splat(P - look, R, cam, f, NPIX, w=w, depth_cue=0.25 if q['sig'] is None else 0.0, scale=rad)
        g = gaussian_filter(img, 1.0); v = g[g > 1e-3]
        l, hh = np.log10(np.percentile(v, 5)), np.log10(np.percentile(v, 99.9))
        lo, hi = (l, hh) if lo is None else (0.85*lo + 0.15*l, 0.85*hi + 0.15*hh)   # smooth the colour range in time
        im = Image.new('RGB', (W, H), (0, 0, 0)); dr = ImageDraw.Draw(im)
        im.paste(tone(img, lo, hi, 1.0), (x0, y0))
        ox, oy, _ = project(-look[None, :], R, cam, f, NPIX); ox, oy = x0 + float(ox), y0 + float(oy)
        if x0 < ox < x0 + NPIX and y0 < oy < y0 + NPIX - 50:   # hide once it would sit on the caption
            dr.ellipse([ox-6, oy-6, ox+6, oy+6], fill=(90, 209, 255)); dr.text((ox + 12, oy), 'We are here', font=fC, fill=(90, 209, 255), anchor='lm')
        if q['look'] > 0.3:   # scale bar once zoomed in
            ppm = f / cam                                          # pixels per Mpc/h at the zoom target
            mly = min([100, 200, 300, 500, 1000], key=lambda m: abs(m/MLY_PER_MPCH*ppm - 0.22*NPIX))
            L_px = mly / MLY_PER_MPCH * ppm; bx, by = x0 + NPIX - L_px - 20, y0 + NPIX - 30
            a = int(255 * min(1, (q['look'] - 0.3) / 0.3))
            dr.line([(bx, by), (bx + L_px, by)], fill=(a, a, a), width=3)
            dr.text((bx + L_px/2, by - 8), f"{mly} million light-years", font=fC, fill=(a, a, a), anchor='mb')
        if VERTICAL and HOOK: dr.text((W/2, 200), HOOK, font=ImageFont.truetype(FB, 58), fill=(255, 255, 255), anchor='ms')
        dr.text((W/2, y0 - 30 if VERTICAL else 44), "Real galaxies: DESI's 3D map", font=fT, fill=(238, 241, 248), anchor='ms')
        cap = (f"{len(X)/1e6:.1f} million galaxies, out to {rmax*MLY_PER_MPCH/1000:.1f} billion light-years. Each dot is a galaxy."
               if q['sig'] is None or q['sig'] > 30 else "Zooming in on a thin slice: the cosmic web. Each dot is a galaxy.")
        dr.text((W/2, (y0 + NPIX + 50) if VERTICAL else H - 22), cap, font=fC, fill=(150, 158, 180), anchor='ms')
        mv.add(im)
        if k == n1 // 2: im.save(f"{outdir}/desi_survey_3d{SUF}_mid.png")
    im.save(f"{outdir}/desi_survey_3d{SUF}_end.png")
    mv.close(); print(f"wrote desi_survey_3d{SUF}.mp4", flush=True)

# ---------- 1b. the classic wedge: a thin, fully observed slice, face-on then tilting to show it is 3D ----------
if mode in ('wedge', 'both'):
    DEC_LO, DEC_HI, RA_LO, RA_HI = -5.0, -1.0, 130.0, 230.0      # inside DR1's fully covered equatorial band
    sel = (dec >= DEC_LO) & (dec < DEC_HI) & (ra >= RA_LO) & (ra < RA_HI)
    Pw = X[sel]; ra0 = 0.5*(RA_LO + RA_HI)
    cen = np.array([np.cos(np.radians(ra0)), np.sin(np.radians(ra0)), 0]) * 0.5 * dist[sel].max()
    P = torch.as_tensor((Pw - cen).astype(np.float32), device=dev)
    rmax = float(dist[sel].max()); NPIX = 1000; cam = 3.0 * rmax
    f = 1.45 * (NPIX/2) * (cam - 0.6*rmax) / rmax
    NFR = 26 * fps; u = np.linspace(0, 1, NFR); ease = lambda t: t*t*(3 - 2*t)
    elev = np.radians(90 - 60 * ease(np.clip((u - 0.15) / 0.7, 0, 1)))   # hold face-on, then tilt to a 30-degree view
    theta = np.radians(-90 - ra0) + np.radians(25) * ease(np.clip((u - 0.15) / 0.85, 0, 1))
    probe = [splat(P, rot(theta[k], elev[k]), cam, f, NPIX) for k in range(0, NFR, 40)]
    vals = np.concatenate([gaussian_filter(im, 0.8)[im > 0] for im in probe])
    lo, hi = np.log10(np.percentile(vals, 8)), np.log10(np.percentile(vals, 99.8))
    mv = Movie(f"{outdir}/desi_wedge_3d.mp4"); x0, y0 = (W - NPIX)//2, 50
    obs = torch.as_tensor(-cen[None, :].astype(np.float32), device=dev)
    for k in range(NFR):
        R = rot(theta[k], elev[k])
        im = Image.new('RGB', (W, H), (0, 0, 0)); dr = ImageDraw.Draw(im)
        im.paste(tone(splat(P, R, cam, f, NPIX), lo, hi, 0.8), (x0, y0))
        ox, oy, _ = project(obs, R, cam, f, NPIX); ox, oy = x0 + float(ox), y0 + float(oy)
        dr.ellipse([ox-6, oy-6, ox+6, oy+6], fill=(90, 209, 255)); dr.text((ox, oy + 14), 'We are here', font=fC, fill=(90, 209, 255), anchor='mt')
        dr.text((W/2, 44), "A slice through DESI's 3D map", font=fT, fill=(238, 241, 248), anchor='ms')
        dr.text((W/2, H - 22), f"{sel.sum():,} galaxies in a {DEC_HI-DEC_LO:.0f}° thick slice, out to {rmax*MLY_PER_MPCH/1000:.1f} billion light-years. Each dot is a galaxy.",
                font=fC, fill=(150, 158, 180), anchor='ms')
        mv.add(im)
        if k in (0, NFR - 1): im.save(f"{outdir}/desi_wedge_3d_{'start' if k == 0 else 'end'}.png")
    mv.close(); print(f"wrote desi_wedge_3d.mp4 ({sel.sum()} galaxies)", flush=True)

# ---------- 2. a cube the size of the simulation box ----------
if mode in ('cube', 'both'):
    # search: cube centred at distance D in direction (ra0, dec0), edges along local (east, north, line of sight)
    best = None
    grid = np.linspace(-0.5, 0.5, 7); S = np.array([[a, b, c] for a in grid for b in grid for c in grid])
    for D in np.arange(120, 520, 10):
        for dec0 in np.arange(-6, 72, 2.0):
            for ra0 in np.arange(100, 290, 2.0):
                if not covered(np.array([ra0]), np.array([dec0]))[0]: continue
                a, b = np.radians(ra0), np.radians(dec0)
                los = np.array([np.cos(b)*np.cos(a), np.cos(b)*np.sin(a), np.sin(b)])
                east = np.array([-np.sin(a), np.cos(a), 0]); north = np.cross(los, east)
                pts = D*los + CUBE*(S[:, :1]*east + S[:, 1:2]*north + S[:, 2:3]*los)
                rp = np.linalg.norm(pts, axis=1)
                if rp.min() < 30: continue
                if not covered(np.degrees(np.arctan2(pts[:, 1], pts[:, 0])), np.degrees(np.arcsin(pts[:, 2]/rp))).all(): continue
                c = D*los; B = np.stack([east, north, los])
                loc = (X - c) @ B.T
                n_in = int((np.abs(loc) < CUBE/2).all(1).sum())
                if best is None or n_in > best[0]: best = (n_in, D, ra0, dec0, c, B)
    n_in, D, ra0, dec0, c, B = best
    print(f"cube: {n_in} galaxies, centre RA {ra0} Dec {dec0}, distance {D} Mpc/h (z~{np.interp(D, dg, zg):.3f})", flush=True)
    loc = (X - c) @ B.T; sel = (np.abs(loc) < CUBE/2).all(1)
    Pc = torch.as_tensor(loc[sel] / CUBE, dtype=torch.float32, device=dev)     # box units, centred
    # same camera as run_box3d.py
    NPIX, ELEV, CAM, ROT = 960, np.radians(22.0), 2.3, np.radians(100.0)
    NFR = 21 * fps; thetas = np.linspace(0, ROT, NFR)
    def Rbox(th):
        cc, ss = np.cos(th), np.sin(th); ce, se = np.cos(ELEV), np.sin(ELEV)
        Ry = np.array([[cc, 0, ss], [0, 1, 0], [-ss, 0, cc]]); Rx = np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]])
        return torch.tensor(Rx @ Ry, dtype=torch.float32, device=dev)
    corn = torch.tensor([[x, y, zz] for x in (-.5, .5) for y in (-.5, .5) for zz in (-.5, .5)], dtype=torch.float32, device=dev)
    ext = max(float(torch.max(torch.abs(torch.stack(project(corn, Rbox(th), CAM, 1.0, NPIX)[:2]) - NPIX/2))) for th in thetas)
    fbox = 0.92 * (NPIX/2) / ext
    EDGES = [(i, j) for i in range(8) for j in range(i+1, 8) if bin(i ^ j).count('1') == 1]
    P_ = 870; x0 = (W - P_)//2; TOP = 95
    imgs = [splat(Pc, Rbox(th), CAM, fbox, NPIX, depth_cue=0.35) for th in thetas[::25]]
    vals = np.concatenate([gaussian_filter(im, 1.6)[im > 0] for im in imgs])
    lo, hi = np.log10(np.percentile(vals, 30)), np.log10(np.percentile(vals, 99.8))
    mv = Movie(f"{outdir}/desi_cube_3d.mp4")
    side_mly = CUBE * MLY_PER_MPCH
    for k, th in enumerate(thetas):
        R = Rbox(th)
        pan = tone(splat(Pc, R, CAM, fbox, NPIX, depth_cue=0.35), lo, hi, 1.6).resize((P_, P_), Image.LANCZOS)
        px, py, zc = project(corn, R, CAM, fbox, NPIX); s = P_ / NPIX
        e = torch.stack([px, py, zc], 1).cpu().numpy(); zmid = np.median(e[:, 2]); dp = ImageDraw.Draw(pan)
        for i, j in EDGES:
            far = e[i, 2] > zmid and e[j, 2] > zmid
            dp.line([(e[i, 0]*s, e[i, 1]*s), (e[j, 0]*s, e[j, 1]*s)], fill=(90, 100, 130) if far else (170, 180, 210), width=2)
        im = Image.new('RGB', (W, H), (0, 0, 0)); im.paste(pan, (x0, TOP)); dr = ImageDraw.Draw(im)
        dr.text((W/2, TOP - 28), 'Real galaxies (DESI), in a box the size of the simulation', font=fT, fill=(238, 241, 248), anchor='ms')
        dr.text((W/2, TOP + P_ + 42), f"{sel.sum():,} galaxies about {D*MLY_PER_MPCH/1000:.1f} billion light-years away", font=fS, fill=(238, 241, 248), anchor='ms')
        dr.text((W/2, TOP + P_ + 74), f"The box is {side_mly:.0f} million light-years across. Each dot is a galaxy.", font=fC, fill=(150, 158, 180), anchor='ms')
        mv.add(im)
        if k == NFR // 2: im.save(f"{outdir}/desi_cube_3d_mid.png")
    mv.close()
    json.dump(dict(n=int(sel.sum()), D=float(D), ra=float(ra0), dec=float(dec0), side=CUBE), open(f"{outdir}/desi_cube.json", "w"))
    print("wrote desi_cube_3d.mp4", flush=True)

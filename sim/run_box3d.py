"""With vs without dark matter, rendered as slowly rotating 3D boxes (one movie frame per simulation step).

Physics and initial conditions as run_lss.py (matched phases; 'no_dm' starts from the baryon density contrast
at recombination, grown in a baryons-only universe; all approximations favour structure in 'no_dm').
Time steps are uniform in sqrt(cosmic time), so early, fast-changing epochs get more frames.
Each frame: rotate particles about the vertical axis through the box centre, view from slightly above with
perspective, and splat particles with brightness ∝ (1+delta)^GAMMA (delta = local density from the PM mesh),
mildly dimmed with depth. Raw float16 images are saved; render_box3d.py does tone mapping and labels.
Usage: python run_box3d.py <outdir> [n=320] [L=75] [nsteps=450] [npix=960]"""
import sys, os, time, json
import numpy as np, torch, camb
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(__file__))
from pm import Cosmo, PM, gaussian_ic, cic_read

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 320
L = float(sys.argv[3]) if len(sys.argv) > 3 else 75.0
NSTEP = int(sys.argv[4]) if len(sys.argv) > 4 else 450
NPIX = int(sys.argv[5]) if len(sys.argv) > 5 else 960
ng, dev, SEED, Z_START, Z_DEC, h = n, 'cuda', 42, 49.0, 1090.0, 0.6766
HOLD = 75                       # extra frames at z=0 while the box keeps turning (3 s at 25 fps)
ROT_TOTAL = np.radians(100.0)   # total rotation over the whole movie
ELEV = np.radians(22.0)         # camera elevation
CAM_DIST = 2.3                  # camera distance from the box centre, in box sides
GAMMA = float(os.environ.get('GAMMA', 0.6))   # brightness weight (1+delta)^GAMMA (0 = plain mass)
ONLY = os.environ.get('ONLY', 'with_dm,no_dm').split(',')   # which universes to run
# WEIGHT=thresh: faint haze for all matter + bright glow where density > 3x average (crisp filaments; see look_test.py)
WEIGHT = os.environ.get('WEIGHT', 'thresh'); THRESH, HAZE = 3.0, 0.08
RENDER3D = os.environ.get('RENDER3D', '1') == '1'          # set 0 to skip the rotating-box frames
SLAB = float(os.environ.get('SLAB', 0))                     # >0: also save a projected slice this thick (Mpc/h) through the box middle
SLAB_PIX, SLAB_SMOOTH = 960, 1.5
SNAP_EVERY = int(os.environ.get('SNAP_EVERY', 0))          # >0: save uint16-quantised positions every N steps (for render_snaps.py)
SAVE_FINAL = os.environ.get('SAVE_FINAL', '0') == '1'      # save today's positions + local density (for re-rendering)

# ---- CAMB (Planck 2018) and the two starting fields ----
pars = camb.set_params(H0=100*h, ombh2=0.02242, omch2=0.11933, ns=0.9665, As=2.105e-9, kmax=60, WantTransfer=True)
pars.set_matter_power(redshifts=[Z_DEC, Z_START, 0.0], kmax=60)
res = camb.get_results(pars)
Om = (0.02242 + 0.11933 + pars.omnuh2) / h**2; Ob = 0.02242 / h**2
PK = res.get_matter_power_interpolator(nonlinear=False, hubble_units=True, k_hunit=True)
tr = res.get_matter_transfer_data(); zs = [float(z) for z in res.transfer_redshifts]
kh = tr.transfer_data[camb.model.Transfer_kh - 1, :, 0]
ratio_arr = tr.transfer_data[camb.model.Transfer_b - 1, :, zs.index(Z_DEC)] / tr.transfer_data[camb.model.Transfer_tot - 1, :, zs.index(Z_START)]
cA, cB = Cosmo(Om), Cosmo(Ob)
a0, aDec = 1/(1 + Z_START), 1/(1 + Z_DEC)
DB = cB.growth([aDec, a0])[0]
pkA = lambda k: PK.P(Z_START, np.clip(k, 1e-4, 50))
scaleB = lambda k: np.interp(np.log(np.clip(k, kh[0], kh[-1])), np.log(kh), ratio_arr) * DB[1]/DB[0]

# ---- steps uniform in sqrt(t) (run A clock); both runs use the same scale factors ----
H0_GYR = 9.7779 / h
st = np.linspace(np.sqrt(cA.time(a0)), np.sqrt(cA.time(1.0)), NSTEP + 1)
a_steps = np.array([a0] + [brentq(lambda a: cA.time(a) - s**2, 1e-3, 1.5) for s in st[1:-1]] + [1.0])
t_gyr = np.array([cA.time(a) for a in a_steps]) * H0_GYR
NFR = len(a_steps) + HOLD
angles = np.linspace(0, ROT_TOTAL, NFR)

def camera(theta, f=None):
    """Rotation (box centred at the origin) and perspective projection to pixel coordinates."""
    c, s = np.cos(theta), np.sin(theta)
    Ry = torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=torch.float32, device=dev)   # turn about vertical (y)
    ce, se = np.cos(ELEV), np.sin(ELEV)
    Rx = torch.tensor([[1, 0, 0], [0, ce, -se], [0, se, ce]], dtype=torch.float32, device=dev)  # tilt to look down a bit
    R = Rx @ Ry
    f = F_FIT if f is None else f
    def proj(p):   # p: (N,3) in box units, centred
        q = p @ R.T
        zc = CAM_DIST - q[:, 2]                                   # depth from the camera
        return NPIX/2 + f * q[:, 0] / zc, NPIX/2 - f * q[:, 1] / zc, zc
    return proj

# focal length: the box's projected corners fill 92% of the half-frame at the widest angle of the rotation
_corn = torch.tensor([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)], dtype=torch.float32, device=dev)
_ext = max(float(torch.max(torch.abs(torch.stack(camera(th, 1.0)(_corn)[:2]) - NPIX/2))) for th in angles)
F_FIT = 0.92 * (NPIX / 2) / _ext

def splat(x, w, theta):
    px, py, zc = camera(theta)((x / L) - 0.5)
    w = w * torch.exp(-0.35 * (zc - CAM_DIST))                    # mild depth cue: far side dimmer
    i0x, i0y = torch.floor(px), torch.floor(py); fx, fy = px - i0x, py - i0y; i0x, i0y = i0x.long(), i0y.long()
    img = torch.zeros(NPIX * NPIX, device=dev)
    for ox in (0, 1):
        for oy in (0, 1):
            ix, iy = i0x + ox, i0y + oy
            ok = (ix >= 0) & (ix < NPIX) & (iy >= 0) & (iy < NPIX)
            ww = w * (fx if ox else 1 - fx) * (fy if oy else 1 - fy)
            img.index_add_(0, iy[ok] * NPIX + ix[ok], ww[ok])
    return img.view(NPIX, NPIX)

def slab_image(x):
    m = (x[:, 2] >= L/2 - SLAB/2) & (x[:, 2] < L/2 + SLAB/2)
    u = x[m][:, :2] / L * SLAB_PIX - 0.5
    i0 = torch.floor(u); fr = u - i0; i0 = i0.long()
    img = torch.zeros(SLAB_PIX * SLAB_PIX, device=dev)
    for ox in (0, 1):
        for oy in (0, 1):
            w = (fr[:, 0] if ox else 1 - fr[:, 0]) * (fr[:, 1] if oy else 1 - fr[:, 1])
            img.index_add_(0, ((i0[:, 1] + oy) % SLAB_PIX) * SLAB_PIX + (i0[:, 0] + ox) % SLAB_PIX, w)   # row = y
    img = img.view(SLAB_PIX, SLAB_PIX)
    fq = torch.fft.fftfreq(SLAB_PIX, device=dev)
    img = torch.fft.ifft2(torch.fft.fft2(img) * torch.exp(-2*(np.pi*SLAB_SMOOTH)**2*(fq[:, None]**2 + fq[None, :]**2))).real
    return (img / img.mean()).flipud().cpu().numpy().astype(np.float16)   # projected density / mean, y up

def box_edges(theta):
    corners = torch.tensor([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)], dtype=torch.float32, device=dev)
    px, py, zc = camera(theta)(corners)
    return torch.stack([px, py, zc], 1).cpu().numpy().tolist()

NORM = n**3 / NPIX**2   # store brightness relative to particles-per-pixel (keeps float16 in range)
meta = dict(n=n, L=L, h=h, Om=Om, Ob=Ob, npix=NPIX, t_gyr=t_gyr.tolist() + [float(t_gyr[-1])]*HOLD,
            edges=[box_edges(th) for th in angles], gamma=GAMMA)
for name, cosmo, scale in [r for r in [('with_dm', cA, None), ('no_dm', cB, scaleB)] if r[0] in ONLY]:
    t0 = time.time()
    x, p = gaussian_ic(n, L, pkA, SEED, dev, a0, cosmo, delta_scale_fn=scale)
    torch.cuda.empty_cache()
    pm = PM(ng, L, cosmo, dev)
    frames = np.lib.format.open_memmap(f"{out}/{name}_frames.npy", mode='w+', dtype=np.float16, shape=(NFR, NPIX, NPIX)) if RENDER3D else None
    slabs = np.lib.format.open_memmap(f"{out}/{name}_slab.npy", mode='w+', dtype=np.float16, shape=(len(a_steps), SLAB_PIX, SLAB_PIX)) if SLAB > 0 else None
    snap_steps = [i for i in range(len(a_steps)) if SNAP_EVERY and (i % SNAP_EVERY == 0 or i == len(a_steps) - 1)]
    snaps = np.lib.format.open_memmap(f"{out}/{name}_snaps_u16.npy", mode='w+', dtype=np.uint16, shape=(len(snap_steps), n**3, 3)) if SNAP_EVERY else None
    sidx = {st_: j for j, st_ in enumerate(snap_steps)}
    last = {}
    def cb(i, a, xx, delta):
        if slabs is not None: slabs[i] = slab_image(xx)
        if snaps is not None and i in sidx:   # positions quantised to L/65536 (~1 kpc/h)
            snaps[sidx[i]] = torch.clamp(torch.round(xx / L * 65536), 0, 65535).to(torch.int32).cpu().numpy().astype(np.uint16)
        if not RENDER3D:
            if i % 75 == 0: print(f"  {name} step {i}/{len(a_steps)-1} a={a:.3f} [{time.time()-t0:.0f}s]", flush=True)
            return
        dl = cic_read(delta, xx, L)
        w = HAZE + (dl > THRESH).float() if WEIGHT == 'thresh' else (1 + dl).clamp(min=0) ** GAMMA
        frames[i] = (splat(xx, w, angles[i]) / NORM).cpu().numpy().astype(np.float16)
        last['x'], last['w'] = xx, w
        if SAVE_FINAL and i == len(a_steps) - 1:
            np.save(f"{out}/{name}_final_pos.npy", xx.cpu().numpy()); np.save(f"{out}/{name}_final_delta.npy", cic_read(delta, xx, L).cpu().numpy().astype(np.float16))
        if i % 75 == 0: print(f"  {name} step {i}/{len(a_steps)-1} a={a:.3f} [{time.time()-t0:.0f}s]", flush=True)
    pm.run(x, p, a_steps, cb)
    if RENDER3D:
        for j in range(HOLD):   # keep turning at z=0
            frames[len(a_steps) + j] = (splat(last['x'], last['w'], angles[len(a_steps) + j]) / NORM).cpu().numpy().astype(np.float16)
        frames.flush()
    if slabs is not None: slabs.flush()
    if snaps is not None: snaps.flush()
    del frames, slabs, snaps, last, pm, x, p; torch.cuda.empty_cache()
    print(f"{name} done in {time.time()-t0:.0f}s", flush=True)
meta.update(slab=SLAB, slab_pix=SLAB_PIX, t_steps=t_gyr.tolist(), a_steps=a_steps.tolist(),
            snap_every=SNAP_EVERY, snap_steps=[i for i in range(len(a_steps)) if SNAP_EVERY and (i % SNAP_EVERY == 0 or i == len(a_steps) - 1)])
json.dump(meta, open(f"{out}/meta.json", "w"))
print("all done", flush=True)

"""With vs without dark matter: matched-phase PM runs + projected-slab movie frames.

A  'with dark matter':  Planck 2018 flat LCDM, linear total-matter P(k) from CAMB at z=49.
B  'normal matter only': same white-noise phases; amplitude = the baryon density contrast our universe
   actually had at recombination (CAMB baryon transfer at z=1090), grown to z=49 as a growing mode in a
   flat baryons-only universe (Om=Ob, same H0), then evolved in that universe.
   Approximations all favour B (more structure than it would really get): no radiation-era growth
   suppression after z=1090, no gas pressure, no decaying-mode loss.
Frames: projected density in a slab, matched by scale factor; clock = cosmic time in run A.
Usage: python run_lss.py <outdir> [n=256] [ng=n; a finer mesh gives spurious extra growth, see test_linear_growth.py] [L=100]
"""
import sys, os, time, json
import numpy as np, torch, camb
sys.path.insert(0, os.path.dirname(__file__))
from pm import Cosmo, PM, gaussian_ic, power_spectrum

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 256
ng = int(sys.argv[3]) if len(sys.argv) > 3 else 512
L = float(sys.argv[4]) if len(sys.argv) > 4 else 100.0
dev = 'cuda'
SEED, Z_START, Z_DEC = 42, 49.0, 1090.0
SLAB = (40.0, 55.0)          # Mpc/h slab along z for the projected images
NPIX, SMOOTH_PX = 768, 2.5   # image size; Gaussian smoothing (pixels) hides the initial particle lattice

# ---- CAMB: Planck 2018 ----
h = 0.6766
pars = camb.set_params(H0=100*h, ombh2=0.02242, omch2=0.11933, ns=0.9665, As=2.105e-9, kmax=60, WantTransfer=True)
pars.set_matter_power(redshifts=[Z_DEC, Z_START, 0.0], kmax=60)
res = camb.get_results(pars)
Om = (0.02242 + 0.11933 + pars.omnuh2) / h**2; Ob = 0.02242 / h**2
PK = res.get_matter_power_interpolator(nonlinear=False, hubble_units=True, k_hunit=True)
tr = res.get_matter_transfer_data()
zs = [float(z) for z in res.transfer_redshifts]
kh = tr.transfer_data[camb.model.Transfer_kh - 1, :, 0]
Tb_dec = tr.transfer_data[camb.model.Transfer_b - 1, :, zs.index(Z_DEC)]
Ttot_start = tr.transfer_data[camb.model.Transfer_tot - 1, :, zs.index(Z_START)]
ratio = lambda k: np.interp(np.log(k), np.log(kh), Tb_dec / Ttot_start)
print(f"Om={Om:.4f} Ob={Ob:.4f} sigma8={res.get_sigma8_0():.3f}", flush=True)

cA, cB = Cosmo(Om), Cosmo(Ob)
a0, aDec = 1 / (1 + Z_START), 1 / (1 + Z_DEC)
DB = cB.growth([aDec, a0])[0]
growB = DB[1] / DB[0]
pkA = lambda k: PK.P(Z_START, np.clip(k, 1e-4, 50))
scaleB = lambda k: ratio(np.clip(k, kh[0], kh[-1])) * growB
print(f"B: baryon/total ratio at k=0.1,1 h/Mpc = {ratio(0.1):.3g}, {ratio(1.0):.3g}; growth 1090->49 in B = {growB:.1f}", flush=True)

# ---- time grid: 20 log steps to a=0.1, then 300 steps uniform in cosmic time (run A clock) ----
early = list(np.geomspace(a0, 0.1, 21))
tgrid = np.linspace(cA.time(0.1), cA.time(1.0), 301)
from scipy.optimize import brentq
late = [brentq(lambda a: cA.time(a) - t, 0.05, 1.2) for t in tgrid[1:]]
a_steps = np.array(early + late)
H0_GYR = 9.7779 / h   # 1/H0 in Gyr
t_gyr = np.array([cA.time(a) for a in a_steps]) * H0_GYR
frame_steps = [0] + list(range(20, len(a_steps)))

def slab_image(x):
    m = (x[:, 2] >= SLAB[0]) & (x[:, 2] < SLAB[1])
    xy = x[m][:, :2] / L * NPIX - 0.5
    i0 = torch.floor(xy); d = xy - i0; i0 = i0.long()
    img = torch.zeros(NPIX * NPIX, device=x.device)
    for ox in (0, 1):
        for oy in (0, 1):
            w = (d[:, 0] if ox else 1 - d[:, 0]) * (d[:, 1] if oy else 1 - d[:, 1])
            img.index_add_(0, ((i0[:, 0] + ox) % NPIX) * NPIX + (i0[:, 1] + oy) % NPIX, w)
    img = img.view(NPIX, NPIX)
    f = torch.fft.fftfreq(NPIX, device=x.device)
    g = torch.exp(-2 * (np.pi * SMOOTH_PX)**2 * (f[:, None]**2 + f[None, :]**2))
    img = torch.fft.ifft2(torch.fft.fft2(img) * g).real
    return (img / img.mean()).cpu().numpy().astype(np.float16)

meta = dict(n=n, ng=ng, L=L, seed=SEED, z_start=Z_START, slab=SLAB, npix=NPIX, Om=Om, Ob=Ob, h=h,
            a=[float(a_steps[i]) for i in frame_steps], t_gyr=[float(t_gyr[i]) for i in frame_steps])
for name, cosmo, scale in [('with_dm', cA, None), ('no_dm', cB, scaleB)]:
    t0 = time.time()
    x, p = gaussian_ic(n, L, pkA, SEED, dev, a0, cosmo, delta_scale_fn=scale)
    pm = PM(ng, L, cosmo, dev)
    frames = np.lib.format.open_memmap(f"{out}/{name}_frames.npy", mode='w+', dtype=np.float16, shape=(len(frame_steps), NPIX, NPIX))
    fidx = {s: j for j, s in enumerate(frame_steps)}
    def cb(i, a, x, delta):
        if i in fidx: frames[fidx[i]] = slab_image(x)
        if i == 0 or i == len(a_steps) - 1:
            k, pk = power_spectrum(delta, L)
            np.save(f"{out}/{name}_pk_a{a:.3f}.npy", np.stack([k, pk]))
        if i % 50 == 0: print(f"  {name} step {i}/{len(a_steps)-1} a={a:.3f} rms delta(mesh)={delta.std().item():.3g} [{time.time()-t0:.0f}s]", flush=True)
    pm.run(x, p, a_steps, cb)
    frames.flush(); del frames
    print(f"{name} done in {time.time()-t0:.0f}s", flush=True)
    torch.cuda.empty_cache()

# linear-theory references for validation
kk = np.geomspace(2*np.pi/L, np.pi*ng/L, 60)
DA = cA.growth([a0, 1.0])[0]; DBz = cB.growth([a0, 1.0])[0]
np.save(f"{out}/linear_ref.npy", np.stack([kk, PK.P(0.0, kk), PK.P(Z_START, kk) * (DA[1]/DA[0])**2,
                                          PK.P(Z_START, kk) * scaleB(kk)**2 * (DBz[1]/DBz[0])**2]))
json.dump(meta, open(f"{out}/meta.json", "w"))
print("all done", flush=True)

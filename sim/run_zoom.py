"""Higher-resolution LCDM run for zooming into one Milky-Way-mass dark matter halo.
Small box (default 15 Mpc/h, 256^3 particles, 640^3 force mesh -> 23 kpc/h cells; 768^3 does not fit a 12 GB GPU; particle mass ~1.7e7 Msun/h).
Saves float16 positions every `every` late steps (for a formation time-lapse) and float32 final positions.
Usage: python run_zoom.py <outdir> [n=256] [ng=768] [L=15] [every=5]"""
import sys, os, time, json
import numpy as np, torch, camb
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(__file__))
from pm import Cosmo, PM, gaussian_ic

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 256
ng = int(sys.argv[3]) if len(sys.argv) > 3 else 640
L = float(sys.argv[4]) if len(sys.argv) > 4 else 15.0
every = int(sys.argv[5]) if len(sys.argv) > 5 else 5
SEED, Z_START, h = 7, 49.0, 0.6766
pars = camb.set_params(H0=100*h, ombh2=0.02242, omch2=0.11933, ns=0.9665, As=2.105e-9, kmax=200)
pars.set_matter_power(redshifts=[Z_START, 0.0], kmax=200); res = camb.get_results(pars)
PK = res.get_matter_power_interpolator(nonlinear=False, hubble_units=True, k_hunit=True)
Om = (0.02242 + 0.11933 + pars.omnuh2) / h**2; c = Cosmo(Om); a0 = 1 / (1 + Z_START)
early = list(np.geomspace(a0, 0.1, 21))
tg = np.linspace(c.time(0.1), c.time(1.0), 301)
a_steps = np.array(early + [brentq(lambda a: c.time(a) - t, 0.05, 1.2) for t in tg[1:]])
snap_steps = [i for i in range(20, len(a_steps)) if (i - 20) % every == 0 or i == len(a_steps) - 1]
mp = Om * 2.775e11 * L**3 / n**3
print(f"particle mass {mp:.3g} Msun/h, cell {L/ng*1000:.1f} kpc/h, {len(snap_steps)} snapshots", flush=True)

t0 = time.time()
x, p = gaussian_ic(n, L, lambda k: PK.P(Z_START, np.clip(k, 1e-4, 200)), SEED, 'cuda', a0, c)
torch.cuda.empty_cache()
pm = PM(ng, L, c, 'cuda')
snaps = np.lib.format.open_memmap(f"{out}/snaps_f16.npy", mode='w+', dtype=np.float16, shape=(len(snap_steps), n**3, 3))
sidx = {s: j for j, s in enumerate(snap_steps)}
def cb(i, a, xx, delta):
    if i in sidx: snaps[sidx[i]] = xx.half().cpu().numpy()
    if i % 50 == 0: print(f"  step {i}/{len(a_steps)-1} a={a:.3f} max delta={delta.max().item():.3g} [{time.time()-t0:.0f}s]", flush=True)
x, p = pm.run(x, p, a_steps, cb)
snaps.flush(); del snaps
np.save(f"{out}/final_pos.npy", x.cpu().numpy())
H0_GYR = 9.7779 / h
json.dump(dict(n=n, ng=ng, L=L, h=h, Om=Om, mp=mp, seed=SEED, a=[float(a_steps[i]) for i in snap_steps],
               t_gyr=[float(c.time(a_steps[i]) * H0_GYR) for i in snap_steps]), open(f"{out}/meta.json", "w"))
print(f"done in {time.time()-t0:.0f}s", flush=True)

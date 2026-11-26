"""Find an isolated Milky-Way-mass halo in the zoom run (spherical overdensity, 200 x critical density).
Usage: python halo_find.py <simdir> [Mtarget=1.2e12 Msun/h]"""
import sys, json, numpy as np, torch
import torch.nn.functional as F
d = sys.argv[1]; Mtarget = float(sys.argv[2]) if len(sys.argv) > 2 else 1.2e12
meta = json.load(open(f"{d}/meta.json")); L, mp = meta['L'], meta['mp']
RHO_CRIT = 2.775e11                               # h^2 Msun / Mpc^3  ->  Msun/h per (Mpc/h)^3
x = torch.as_tensor(np.load(f"{d}/final_pos.npy"), device='cuda')
ng = 256; hcell = L / ng
idx = torch.floor(x / hcell).long() % ng
rho = torch.zeros(ng**3, device='cuda'); rho.index_add_(0, (idx[:, 0]*ng + idx[:, 1])*ng + idx[:, 2], torch.ones(len(x), device='cuda'))
rho = rho.view(1, 1, ng, ng, ng)
peak = (rho == F.max_pool3d(F.pad(rho, (1,)*6, mode='circular'), 3, stride=1)) & (rho > 20 * len(x) / ng**3)
cand = torch.nonzero(peak[0, 0]).float()
order = torch.argsort(rho[0, 0][peak[0, 0]], descending=True)[:300]
cand = (cand[order] + 0.5) * hcell
halos = []
for c0 in cand:
    c = c0.clone()
    for rad in (0.4, 0.25, 0.15, 0.1, 0.06):      # shrinking sphere for the centre
        dx = torch.remainder(x - c + L/2, L) - L/2
        m = (dx**2).sum(1) < rad**2
        if m.sum() < 20: break
        c = torch.remainder(c + dx[m].mean(0), L)
    dx = torch.remainder(x - c + L/2, L) - L/2
    r = torch.sqrt((dx**2).sum(1)); r = torch.sort(r[r < 1.5]).values.cpu().numpy()
    if len(r) < 100: continue
    menc = mp * np.arange(1, len(r) + 1)
    dens = menc / (4/3 * np.pi * np.maximum(r, 1e-4)**3)
    j = np.where(dens < 200 * RHO_CRIT)[0]; j = j[j > 50]
    if not len(j): continue
    r200, m200 = r[j[0]], menc[j[0]]
    halos.append(dict(c=c.cpu().numpy().tolist(), r200=float(r200), m200=float(m200), npart=int(j[0])))
# de-duplicate (same halo found from several peaks)
uniq = []
for hh in sorted(halos, key=lambda q: -q['m200']):
    if all(np.linalg.norm((np.array(hh['c']) - np.array(u['c']) + L/2) % L - L/2) > u['r200'] for u in uniq): uniq.append(hh)
def isolated(hh):   # no halo of >= half its mass within 1.5 Mpc/h
    return all(u is hh or u['m200'] < 0.5*hh['m200'] or np.linalg.norm((np.array(hh['c']) - np.array(u['c']) + L/2) % L - L/2) > 1.5 for u in uniq)
pick = min([u for u in uniq if isolated(u)], key=lambda u: abs(np.log(u['m200'] / Mtarget)))
# circular-speed curve of the picked halo, v^2 = G M(<r) / r  (h cancels)
dx = torch.remainder(x - torch.as_tensor(pick['c'], device='cuda') + L/2, L) - L/2
r = np.sort(torch.sqrt((dx**2).sum(1)).cpu().numpy()); r = r[r < 3 * pick['r200']]
rr = np.geomspace(2 * L / meta['ng'], 2.5 * pick['r200'], 40)
vc = np.sqrt(4.30091e-9 * mp * np.searchsorted(r, rr) / rr)
pick.update(rc_r_mpch=rr.tolist(), rc_v_kms=vc.tolist())
print(f"{len(uniq)} halos above threshold; top masses {[f'{u['m200']:.2g}' for u in uniq[:5]]}")
print(f"picked: M200={pick['m200']:.3g} Msun/h, r200={pick['r200']*1000/meta['h']:.0f} kpc, {pick['npart']} particles, centre {np.round(pick['c'],2)}")
print("circular speed (km/s) at r[kpc]:", ' '.join(f"{a*1000/meta['h']:.0f}:{b:.0f}" for a, b in zip(rr[::5], vc[::5])))
json.dump(pick, open(f"{d}/halo.json", "w"))

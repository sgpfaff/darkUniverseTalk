"""Validation: in the linear regime the PM code must reproduce linear growth D(a) at every k it resolves.
Runs LCDM with the CAMB z=49 spectrum scaled down by 1e-6 (delta stays ~1e-3) and compares
P(a=1)/P(a_start) per k-bin with (D(1)/D(a_start))^2. Also compares our D scaling with CAMB's own z=0/z=49 ratio.
Usage: python test_linear_growth.py [n] [ng] [nsteps_late]"""
import sys, os, numpy as np, camb
sys.path.insert(0, os.path.dirname(__file__))
from pm import Cosmo, PM, gaussian_ic, power_spectrum

n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
ng = int(sys.argv[2]) if len(sys.argv) > 2 else 128
nlate = int(sys.argv[3]) if len(sys.argv) > 3 else 100
h = 0.6766
pars = camb.set_params(H0=100*h, ombh2=0.02242, omch2=0.11933, ns=0.9665, As=2.105e-9, kmax=60)
pars.set_matter_power(redshifts=[49.0, 0.0], kmax=60); res = camb.get_results(pars)
PK = res.get_matter_power_interpolator(nonlinear=False, hubble_units=True, k_hunit=True)
Om = (0.02242 + 0.11933 + pars.omnuh2) / h**2; c = Cosmo(Om); a0 = 1/50
D = c.growth([a0, 1.0])[0]; G2 = (D[1]/D[0])**2
print(f"CAMB P(z=0)/P(z=49) at k=0.05, 0.5: {PK.P(0,0.05)/PK.P(49,0.05):.0f}, {PK.P(0,0.5)/PK.P(49,0.5):.0f};  ours (D1/D0)^2 = {G2:.0f}")
L = 100.0
x, p = gaussian_ic(n, L, lambda k: 1e-6 * PK.P(49, np.clip(k, 1e-4, 50)), 42, 'cuda', a0, c)
pm = PM(ng, L, c, 'cuda'); saved = {}
a_steps = np.concatenate([np.geomspace(a0, 0.1, 21), np.linspace(0.1, 1, nlate + 1)[1:]])
def cb(i, a, x, delta):
    if i == 0: saved['p0'] = power_spectrum(delta, L)
    if i == len(a_steps) - 1: saved['p1'] = power_spectrum(delta, L)
pm.run(x, p, a_steps, cb)
(k, p0), (_, p1) = saved['p0'], saved['p1']
print("growth measured / linear, per k-bin [k in h/Mpc]:")
print(' '.join(f"{kk:.2f}:{r:.3f}" for kk, r in zip(k, p1 / p0 / G2)))

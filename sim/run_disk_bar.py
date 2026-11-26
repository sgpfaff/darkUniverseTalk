"""Bare disk vs disk + dark-matter halo (bar instability), for the 3D movie.
Setup copied from tambora-docs examples/09-disk-instability (same disk, same Q, same matched rotation curve);
only N, the output cadence and the saved format differ.
Usage: python run_disk_bar.py <bare|halo> <N> <t_end Gyr> <outdir>"""
import sys, json, time, warnings
import numpy as np, astropy.units as u
from galpy import potential
from galpy.potential import DoubleExponentialDiskPotential, NFWPotential
from tambora.simulation import Sim

case, N, T_END, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
G_KPC_KMS = 4.30091e-6
M_DISK_FULL, H_R, H_Z = 6.0e10, 3.0, 0.25
R_MAX, A_HALO, DISK_FRACTION, R_REF = 5.0 * H_R, 12.0, 0.25, 2.0 * H_R
DT, DT_OUT, EPS, Q0 = 2.5e-4, 2.5e-3, 0.10, 1.2

def vc_of(pot, R):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        vs = [potential.vcirc(pot, float(r) * u.kpc, ro=8.0, vo=220.0) for r in np.atleast_1d(R)]
        return np.array([v.to_value(u.km/u.s) if hasattr(v, 'unit') else float(v) for v in vs])
def disk_potential(m):
    d = DoubleExponentialDiskPotential(amp=m / (4*np.pi*H_R**2*H_Z) * u.Msun / u.kpc**3, hr=H_R*u.kpc, hz=H_Z*u.kpc, ro=8.0, vo=220.0)
    d.turn_physical_on(); return d
def halo_potential(m):
    h = NFWPotential(amp=m*u.Msun, a=A_HALO*u.kpc, ro=8.0, vo=220.0); h.turn_physical_on(); return h
def solve_halo_mass(f):
    deficit = vc_of(disk_potential(M_DISK_FULL), R_REF)[0]**2 - vc_of(disk_potential(M_DISK_FULL*f), R_REF)[0]**2
    return 1e11 * deficit / vc_of(halo_potential(1e11), R_REF)[0]**2
def grids_for(parts):
    Rg = np.linspace(0.05, R_MAX*1.3, 150); vcg = vc_of(parts, Rg); Og = vcg/Rg
    kg = np.sqrt(np.clip(Rg*np.gradient(Og**2, Rg) + 4*Og**2, 1e-12, None)); return Rg, vcg, Og, kg
def make_disk(n, m_disk, grids, Q=1.2, seed=0):
    Rg, vcg, Og, kg = grids; r = np.random.default_rng(seed)
    RR = np.linspace(0, R_MAX, 4000); cdf = 1 - (1 + RR/H_R)*np.exp(-RR/H_R); cdf /= cdf[-1]
    R = np.interp(r.random(n), cdf, RR); phi = r.uniform(0, 2*np.pi, n)
    z = np.where(r.random(n) < 0.5, -1.0, 1.0) * (-H_Z*np.log(r.random(n)))
    pos = np.column_stack([R*np.cos(phi), R*np.sin(phi), z])
    vc, Om, ka = np.interp(R, Rg, vcg), np.interp(R, Rg, Og), np.interp(R, Rg, kg)
    Sigma = m_disk/(2*np.pi*H_R**2)*np.exp(-R/H_R)
    sR = Q*3.36*G_KPC_KMS*Sigma/ka; sphi = sR*ka/(2*Om); sz = np.sqrt(2*np.pi*G_KPC_KMS*Sigma*H_Z)
    drift = sR**2*(1 - ka**2/(4*Om**2) - 2*R/H_R)
    vphi = np.sqrt(np.clip(vc**2 + drift, 0, None)) + r.normal(0, sphi); vR = r.normal(0, sR)
    vel = np.column_stack([vR*np.cos(phi) - vphi*np.sin(phi), vR*np.sin(phi) + vphi*np.cos(phi), r.normal(0, sz)])
    pos -= pos.mean(0); vel -= vel.mean(0)
    return pos, vel, np.full(n, m_disk/n)

f = 1.0 if case == 'bare' else DISK_FRACTION
m_disk = M_DISK_FULL*f; m_halo = 0.0 if case == 'bare' else solve_halo_mass(f)
parts = [disk_potential(m_disk)] + ([halo_potential(m_halo)] if m_halo > 0 else [])
pos, vel, mass = make_disk(N, m_disk, grids_for(parts), Q=Q0, seed=5)
s = Sim(); s.add_particles("disk", pos, vel, mass)
if m_halo > 0: s.add_external_pot(parts[1])
print(f"{case}: N={N} M_disk={m_disk:.3g} M_halo={m_halo:.3g}", flush=True)
t0 = time.time()
s.run(t_end=T_END, dt=DT, dt_out=DT_OUT, eps={"disk": EPS}, theta=0.6, progress=False)
print(f"ran in {time.time()-t0:.0f} s", flush=True)
nt = len(s.times)
X = np.empty((nt, N, 3), np.float32)
for i in range(nt): X[i] = np.column_stack([s.disk.x(t=i), s.disk.y(t=i), s.disk.z(t=i)])
np.save(f"{out}/{case}_pos.npy", X)
json.dump(dict(case=case, N=N, m_disk=m_disk, m_halo=m_halo, a_halo=A_HALO, times=np.asarray(s.times).tolist(),
               energy_drift=float(s.monitor.drift['energy'][-1]) if hasattr(s, 'monitor') else None),
          open(f"{out}/{case}_meta.json", "w"))
print("saved", X.shape, flush=True)

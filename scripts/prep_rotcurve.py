"""Prepare NGC 3198 rotation-curve data (SPARC; Lelli, McGaugh & Schombert 2016) for the orbits widget.

Visible-matter curve: V_vis^2 = Vgas|Vgas| + Y * Vdisk^2 (no bulge in NGC 3198).
Y is the 3.6-micron mass-to-light ratio. We use the *maximum disc*: the largest Y for
which the visible matter alone never exceeds the measured speed by more than 1 sigma.
This is the most generous assumption for visible matter, so the leftover gap is a
conservative estimate of the missing mass.
"""
import json, numpy as np, sys
d = np.loadtxt(sys.argv[1])
r, v, ev, vg, vd = d[:, 0], d[:, 1], d[:, 2], d[:, 3], d[:, 4]
def vvis(Y): return np.sqrt(np.clip(vg*np.abs(vg) + Y*vd**2, 0, None))
Ys = np.linspace(0.1, 1.5, 1401)
ok = [Y for Y in Ys if np.all(vvis(Y) <= v + ev)]
Ymax = max(ok)
G = 4.30091e-6  # kpc (km/s)^2 / Msun
Mtot = v[-1]**2 * r[-1] / G; Mvis = vvis(Ymax)[-1]**2 * r[-1] / G
print(f"Y_maxdisc = {Ymax:.3f}; Y=0.5 gives V_vis(rmax)={vvis(0.5)[-1]:.1f}")
print(f"at r={r[-1]} kpc: Vobs={v[-1]}, Vvis={vvis(Ymax)[-1]:.1f}; Mtot={Mtot:.3g}, Mvis={Mvis:.3g}, ratio={Mtot/Mvis:.2f}")
out = dict(name="NGC 3198", distance_Mpc=13.8, Y=round(float(Ymax), 3),
           source="SPARC (Lelli, McGaugh & Schombert 2016, AJ 152, 157)",
           r=r.tolist(), v=v.tolist(), ev=ev.tolist(), vgas=vg.tolist(), vdisk=vd.tolist())
json.dump(out, open(sys.argv[2], "w"))

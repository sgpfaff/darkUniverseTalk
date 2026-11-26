"""Prepare several SPARC galaxies (Lelli, McGaugh & Schombert 2016) for the orbits widget.

For each galaxy:
  * visible speed:  V_vis^2 = Vgas|Vgas| + Y Vdisk^2 + Yb Vbul^2, with Yb = 1.4 Y (SPARC's 0.5/0.7 ratio).
    Y is the *maximum disc* (largest Y with V_vis <= Vobs + err everywhere), capped at 0.8, a realistic
    upper limit for 3.6-micron stellar mass-to-light ratios. So the missing mass is conservative.
  * invisible matter: cored isothermal, M(<r) ∝ r - rc atan(r/rc) (the widget's halo with its edge
    beyond the data); rc and the amplitude are fit by chi^2 (error floor 3 km/s).
  * followed stars: one data radius per radial bin, chosen where the best fit matches the data best,
    so predicted and measured stars stay together at "Best match".
Usage: python prep_galaxies.py <rotmod_dir> <out.json>
"""
import json, sys
import numpy as np

GALAXIES = [  # SPARC id, display name, short description
    ("NGC3198", "NGC 3198", "classic spiral"),
    ("NGC2403", "NGC 2403", "nearby spiral"),
    ("NGC2841", "NGC 2841", "giant spiral"),
    ("NGC7814", "NGC 7814", "bulge-heavy"),
    ("DDO154", "DDO 154", "dwarf"),
    ("UGC00128", "UGC 128", "faint disc"),
]
G = 4.30091e-6   # kpc (km/s)^2 / Msun
Y_CAP = 0.8
N_TRACERS = 8


def prep(path, gid, name, desc):
    d = np.loadtxt(path)
    dist = float(open(path).readline().split("=")[1].split()[0])
    r, v, ev, vg, vd, vb, sbd, sbb = (d[:, i] for i in range(8))
    vis = lambda Y: np.sqrt(np.clip(vg*np.abs(vg) + Y*vd**2 + 1.4*Y*vb**2, 0, None))
    ok = [Y for Y in np.linspace(0.05, 1.5, 291) if np.all(vis(Y) <= v + ev)]
    Y = min(max(ok) if ok else 0.05, Y_CAP)
    vb2 = vis(Y)**2
    err = np.maximum(ev, 3.0)
    best = None
    for rc in np.geomspace(0.05, 30, 160):
        shape = 1 - rc/r*np.arctan(r/rc)
        # best amplitude for this rc by a 1-D grid on Vinf
        for Vi in np.linspace(5, 2.0*v.max(), 500):
            m = np.sqrt(vb2 + Vi**2*shape)
            c = np.sum(((m - v)/err)**2)
            if best is None or c < best[0]:
                best = (c, rc, Vi)
    chi2, rc, Vi = best
    model = np.sqrt(vb2 + Vi**2*(1 - rc/r*np.arctan(r/rc)))
    fH = lambda x: x - rc*np.arctan(x/rc)
    bestM = Vi**2 * fH(r[-1]) / G           # invisible mass inside the last point (Msun)
    Mvis = vb2[-1] * r[-1] / G
    # followed stars: in each of N_TRACERS radial bins, the data point with the smallest angular drift
    drift = np.abs(model - v) / r            # ∝ drift rate in angle
    edges = np.linspace(r[0] + 0.08*(r[-1]-r[0]), r[-1] + 1e-6, min(N_TRACERS, len(r)) + 1)
    tracers = []
    for a, b in zip(edges[:-1], edges[1:]):
        idx = np.where((r >= a) & (r < b))[0]
        if len(idx):
            tracers.append(float(r[idx[np.argmin(drift[idx])]]))
    print(f"{name:9s} Y={Y:.2f} rc={rc:5.2f} Vinf={Vi:6.1f} chi2/N={chi2/len(r):5.2f} "
          f"Mvis={Mvis/1e9:7.2f} bestM={bestM/1e9:7.1f} ratio={bestM/Mvis:4.1f} tracers={len(tracers)} "
          f"max|model-data| at tracers={np.max(np.abs(np.interp(tracers, r, model) - np.interp(tracers, r, v))):.1f} km/s")
    return dict(id=gid, name=name, desc=desc, distance_Mpc=dist, Y=round(float(Y), 3), Yb=round(1.4*float(Y), 3),
                r=r.tolist(), v=v.tolist(), ev=ev.tolist(), vgas=vg.tolist(), vdisk=vd.tolist(), vbul=vb.tolist(),
                sbdisk=sbd.tolist(), sbbul=sbb.tolist(), halo_rc=round(float(rc), 3), halo_Vinf=round(float(Vi), 2),
                tracers=tracers)


if __name__ == "__main__":
    rot, out = sys.argv[1], sys.argv[2]
    data = [prep(f"{rot}/{gid}_rotmod.dat", gid, name, desc) for gid, name, desc in GALAXIES]
    json.dump(data, open(out, "w"))

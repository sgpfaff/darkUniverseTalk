"""Compare rendering looks for the dark-matter cube at z=0 (same camera as run_box3d.py).
Usage: python look_test.py <simdir> <out.png>"""
import sys, json, numpy as np, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
d, outpng = sys.argv[1], sys.argv[2]
dev, NPIX, L = 'cuda', 960, 75.0
x = torch.as_tensor(np.load(f"{d}/with_dm_final_pos.npy"), device=dev)
dl = torch.as_tensor(np.load(f"{d}/with_dm_final_delta.npy").astype(np.float32), device=dev)
ELEV, CAM, th = np.radians(22.0), 2.3, np.radians(60)
c, s = np.cos(th), np.sin(th); ce, se = np.cos(ELEV), np.sin(ELEV)
R = torch.tensor(np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]]) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), dtype=torch.float32, device=dev)
f = 0.92 * NPIX / 2 / 0.36
def setup(sub):   # sub = fraction of the box side kept (a centred sub-cube), rescaled to fill the same frame
    global px, py, zc, keep
    u = x / L - 0.5; keep = (u.abs() < sub/2).all(1); qq = (u / sub) @ R.T
    zc = CAM - qq[:, 2]; px, py = NPIX/2 + f*qq[:, 0]/zc, NPIX/2 - f*qq[:, 1]/zc
setup(1.0)
def splat(w):
    w = w * keep.float()
    w = w * torch.exp(-0.35 * (zc - CAM))
    i0x, i0y = torch.floor(px), torch.floor(py); fx, fy = px - i0x, py - i0y; i0x, i0y = i0x.long(), i0y.long()
    img = torch.zeros(NPIX*NPIX, device=dev)
    for ox in (0, 1):
        for oy in (0, 1):
            ix, iy = i0x + ox, i0y + oy; ok = (ix >= 0) & (ix < NPIX) & (iy >= 0) & (iy < NPIX)
            img.index_add_(0, iy[ok]*NPIX + ix[ok], (w*(fx if ox else 1-fx)*(fy if oy else 1-fy))[ok])
    return img.view(NPIX, NPIX).cpu().numpy()
one = torch.ones_like(dl)
looks = [('(a) now: (1+delta)^0.6, top 0.03% white', splat((1+dl).clamp(min=0)**0.6), 99.97, 1.2),
         ('(b) plain mass, top 1% saturated', splat(one), 99.0, 1.0),
         ('(c) plain mass, only delta > 3', splat((dl > 3).float()), 99.0, 1.0)]
setup(0.5)
looks += [('(e) half-size cube, plain mass', splat(one), 99.0, 1.0),
          ('(f) half-size cube, only delta > 3', splat((dl > 3).float()), 99.0, 1.0),
          ('(g) half-size cube, (1+delta)^0.6', splat((1+dl).clamp(min=0)**0.6), 99.9, 1.2)]
fig, axs = plt.subplots(2, 3, figsize=(21, 14), facecolor='k'); axs = axs.ravel()
for ax, (t, img, pct, bl) in zip(axs, looks):
    g = gaussian_filter(img, bl); v = g[g > 0]
    lo, hi = np.log10(np.percentile(v, 20)), np.log10(np.percentile(v, pct))
    ax.imshow(np.clip((np.log10(np.maximum(g, 1e-6)) - lo)/(hi - lo), 0, 1), cmap='magma'); ax.set_title(t, color='w', fontsize=13); ax.axis('off')
fig.savefig(outpng, dpi=80, facecolor='k', bbox_inches='tight'); print('saved')

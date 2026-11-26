"""Full-frame (16:9) zoom-in on the most massive cluster in the with-dark-matter run, from saved snapshots.
Time runs from early on to today; partway through, the camera flies in toward the region where the cluster forms,
following the centre of the particles that end up in it. Projection: particles within a slab of half-thickness
min(window half-width, 5 Mpc/h) around the centre.
Usage: python render_cluster_zoom.py <snapdir> <out.mp4> [duration=26] [w_end=3.0 Mpc/h]"""
import sys, json, subprocess
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
import matplotlib
from scipy.ndimage import gaussian_filter
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from pm import cic_paint

d, out = sys.argv[1], sys.argv[2]
DUR = float(sys.argv[3]) if len(sys.argv) > 3 else 26.0
W_END = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
dev, fps, W, H = 'cuda', 25, 1920, 1080
meta = json.load(open(f"{d}/meta.json")); L, n, h = meta['L'], meta['n'], meta['h']
snap_steps = np.array(meta['snap_steps']); t_steps = np.array(meta['t_steps']); a_steps = np.array(meta['a_steps'])
S = np.load(f"{d}/with_dm_snaps_u16.npy", mmap_mode='r')
MLY = 3.26156 / h
cmap = matplotlib.colormaps['magma']
FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'; FR = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
fT, fS, fC = ImageFont.truetype(FB, 44), ImageFont.truetype(FR, 32), ImageFont.truetype(FR, 24)

cache = {}
def snap(j):
    if j not in cache:
        for k in [k for k in cache if abs(k - j) > 1]: del cache[k]
        cache[j] = torch.as_tensor(np.asarray(S[j]).astype(np.int32), device=dev).float() * (L / 65536)
    return cache[j]
def positions(s):
    j = int(np.clip(np.searchsorted(snap_steps, s, side='right') - 1, 0, len(snap_steps) - 2))
    f = float(np.clip((s - snap_steps[j]) / (snap_steps[j+1] - snap_steps[j]), 0, 1))
    x0, x1 = snap(j), snap(j + 1)
    return torch.remainder(x0 + f * (torch.remainder(x1 - x0 + L/2, L) - L/2), L)
wrap = lambda dx: torch.remainder(dx + L/2, L) - L/2

# ---- the most massive cluster today: densest smoothed cell, then a shrinking sphere ----
xf = snap(len(snap_steps) - 1)
ng = 256; rho = cic_paint(xf, ng, L).cpu().numpy()
rho = gaussian_filter(rho, 1.5, mode='wrap')
c = torch.tensor((np.array(np.unravel_index(np.argmax(rho), rho.shape)) + 0.5) * L / ng, dtype=torch.float32, device=dev)
for rad in (3.0, 2.0, 1.2, 0.8, 0.5):
    dx = wrap(xf - c); m = (dx**2).sum(1) < rad**2
    c = torch.remainder(c + dx[m].mean(0), L)
members = torch.nonzero((wrap(xf - c)**2).sum(1) < 1.0**2).squeeze(1)
mp = meta['Om'] * 2.775e11 * L**3 / n**3
print(f"cluster: {len(members)} particles within 1 Mpc/h (~{len(members)*mp:.2g} Msun/h), centre {c.cpu().numpy().round(2)}", flush=True)
def centre(x):
    ref = x[members[0]]
    return torch.remainder(ref + wrap(x[members] - ref).mean(0), L)

# ---- timeline: time uniform in step index (steps are uniform in sqrt t); zoom over the last 60% ----
ease = lambda u: u*u*(3 - 2*u)
s_start = float(np.interp(0.06, a_steps, np.arange(len(a_steps))))
NEV, NHOLD = int(DUR * fps), int(4 * fps)
s_grid = np.linspace(s_start, float(snap_steps[-1]), NEV)
u = np.linspace(0, 1, NEV); z = ease(np.clip((u - 0.4) / 0.6, 0, 1))
half = np.exp(np.log(L/2) + (np.log(W_END) - np.log(L/2)) * z)      # half-width of the window (Mpc/h)
ASP = H / W

def project(x, cen, w):
    dx = wrap(x - cen); dz = min(w, 5.0)
    m = (dx[:, 0].abs() < w) & (dx[:, 1].abs() < w*ASP) & (dx[:, 2].abs() < dz)
    px = (dx[m][:, 0] + w) / (2*w) * W - 0.5; py = (w*ASP - dx[m][:, 1]) / (2*w*ASP) * H - 0.5
    i0x, i0y = torch.floor(px), torch.floor(py); fx, fy = px - i0x, py - i0y; i0x, i0y = i0x.long(), i0y.long()
    img = torch.zeros(W*H, device=dev)
    for ox in (0, 1):
        for oy in (0, 1):
            ix, iy = i0x + ox, i0y + oy; ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
            img.index_add_(0, iy[ok]*W + ix[ok], ((fx if ox else 1-fx)*(fy if oy else 1-fy))[ok])
    return img.view(H, W).cpu().numpy()

def clock(t): return f"{t*1000:.0f} million years after the Big Bang" if t < 1 else f"{t:.1f} billion years after the Big Bang"
ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-',
                       '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', '-preset', 'slow', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
lo = hi = None; t_last = t_steps[-1]
for k in range(NEV + NHOLD):
    kk = min(k, NEV - 1); s = s_grid[kk]; w = half[kk]
    x = positions(s); cen = centre(x) if z[kk] > 0 else centre(x)   # (the centre is irrelevant for the periodic full-box view)
    img = project(x, cen, w)
    spacing_px = (L / n) / (2*w) * W
    tfrac = (t_steps[int(round(s))] / t_last)
    # adaptive smoothing: heavy where particles are sparse (voids, early times: hides the starting lattice),
    # sharp where they are dense (filaments, halos)
    g_large = gaussian_filter(img, min(10.0, max(1.5, 0.6 * spacing_px))); g_small = gaussian_filter(img, 1.3)
    mean = n**3 / L**3 * 2 * min(w, 5.0) * (2*w / W)**2       # cosmic-mean particles per pixel (not the mean of this view)
    alpha = np.clip(np.log10(np.maximum(g_large / mean, 1e-3)) / 1.0, 0, 1) * min(1, tfrac * 4)
    mean = g_large.mean() + 1e-9
    g = alpha * g_small + (1 - alpha) * g_large
    v = np.log10(np.maximum(g / mean, 1e-3))
    l, hh = np.percentile(v, 5), np.percentile(v, 99.8)
    lo, hi = (l, hh) if lo is None else (0.9*lo + 0.1*l, 0.9*hi + 0.1*hh)   # smooth the colour range in time
    im = Image.fromarray((cmap(np.clip((v - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    dr.text((40, 70), "Watching a galaxy cluster form", font=fT, fill=(255, 255, 255), anchor='ls')
    dr.text((40, H - 40), clock(t_steps[int(round(s))] if k < NEV else t_last), font=fS, fill=(238, 241, 248), anchor='ls')
    # scale bar in PHYSICAL light-years at that moment (the box was smaller in the past): ~1/5 of the frame width
    a_now = float(np.interp(s, np.arange(len(a_steps)), a_steps))
    target = 0.2 * 2*w * MLY * a_now
    mly = min([1, 2, 5, 10, 20, 50, 100, 200, 500], key=lambda m: abs(np.log(m / target)))
    Lpx = mly / (MLY * a_now) / (2*w) * W; bx, by = W - 40 - Lpx, H - 50
    dr.line([(bx, by), (bx + Lpx, by)], fill=(255, 255, 255), width=4)
    dr.text((bx + Lpx/2, by - 10), f"{mly} million light-years", font=fC, fill=(238, 241, 248), anchor='ms')
    ff.stdin.write(np.asarray(im).tobytes())
    if k in (NEV // 3, NEV - 1): im.save(out.replace('.mp4', f'_{k}.png'))
ff.stdin.close(); ff.wait(); print('wrote', out, flush=True)

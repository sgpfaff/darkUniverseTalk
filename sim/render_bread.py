"""YouTube Short (1080x1920): the universe as a slice of raisin bread, to explain the comoving box.

A slice through the with-dark-matter simulation is drawn as a slice of raisin bread: crumb colour = dark-matter
density, raisins = dense clumps (halos), with a grid and a crumb texture fixed to the dough.
  Part 1 (real view):        the slice is drawn at its physical size, which grows in proportion to the scale factor a
                             (from a = A_START to 1), so the bread rises, the grid stretches and raisins drift apart;
                             a 50-million-light-year ruler stays fixed.
  Part 2 (simulation view):  the same evolution, with the camera scaling along with the bread (comoving coordinates):
                             the slice and grid stay put, only the web forms, and the ruler shrinks as 1/a.
Usage: python render_bread.py <simdir> <out.mp4>   (simdir from run_box3d.py with SNAP_EVERY>0, ONLY=with_dm)"""
import sys, json, subprocess
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.ndimage import gaussian_filter, maximum_filter

simdir, out = sys.argv[1], sys.argv[2]
dev, fps = 'cuda', 25
meta = json.load(open(f"{simdir}/meta.json"))
L, h = meta['L'], meta['h']
snap_steps = np.array(meta['snap_steps']); t_steps = np.array(meta['t_steps']); a_steps = np.array(meta['a_steps'])
S = np.load(f"{simdir}/with_dm_snaps_u16.npy", mmap_mode='r')
MLY = 3.26156 / h                               # million light-years per (comoving) Mpc/h today
A_START, SLAB, NP = 0.1, 10.0, 960
W, H = 1080, 1920
FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'; FR = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
fHook, fSub, fClk, fSm = ImageFont.truetype(FB, 60), ImageFont.truetype(FB, 40), ImageFont.truetype(FR, 36), ImageFont.truetype(FR, 26)

# ---------- simulation slices at fractional step s ----------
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
def slab(s):
    x = positions(s); m = (x[:, 2] >= L/2 - SLAB/2) & (x[:, 2] < L/2 + SLAB/2)
    u = x[m][:, :2] / L * NP - 0.5
    i0 = torch.floor(u); fr = u - i0; i0 = i0.long(); img = torch.zeros(NP*NP, device=dev)
    for ox in (0, 1):
        for oy in (0, 1):
            w = (fr[:, 0] if ox else 1 - fr[:, 0]) * (fr[:, 1] if oy else 1 - fr[:, 1])
            img.index_add_(0, ((NP - 1 - (i0[:, 1] + oy)) % NP) * NP + (i0[:, 0] + ox) % NP, w)
    img = img.view(NP, NP).cpu().numpy()
    return gaussian_filter(img / img.mean(), 1.6)

# ---------- bread look ----------
yy, xx = np.mgrid[0:NP, 0:NP] / (NP - 1)                 # y = 0 at the top
body = (np.abs(xx - 0.5) < 0.42) & (yy > 0.30) & (yy < 0.97)
corner = ((np.maximum(np.abs(xx - 0.5) - 0.34, 0)**2 + np.maximum(yy - 0.89, 0)**2) <= 0.08**2) | ~((np.abs(xx - 0.5) > 0.34) & (yy > 0.89))
dome = ((xx - 0.5) / 0.49)**2 + ((yy - 0.36) / 0.34)**2 <= 1
lobes = (((xx - 0.17) / 0.17)**2 + ((yy - 0.30) / 0.22)**2 <= 1) | (((xx - 0.83) / 0.17)**2 + ((yy - 0.30) / 0.22)**2 <= 1)
shape = ((body & corner) | dome | lobes)
dist_in = gaussian_filter(shape.astype(float), 9)          # soft edge -> crust band
crumb = shape & (dist_in > 0.93)
crust = shape & ~crumb
rng = np.random.default_rng(5)
holes = np.zeros((NP, NP))
iy, ix = rng.integers(0, NP, 3200), rng.integers(0, NP, 3200)
np.add.at(holes, (iy, ix), rng.uniform(0.5, 1.5, 3200))
holes = gaussian_filter(holes, 2.2); holes /= np.percentile(holes, 99.5)
tex = 1 - 0.16 * np.clip(holes, 0, 1.3) + 0.03 * gaussian_filter(rng.standard_normal((NP, NP)), 3)   # soft round air holes, fixed to the dough
DOUGH = np.array([[0.00, 246, 232, 202], [0.45, 236, 206, 150], [0.70, 214, 160, 86], [0.88, 170, 104, 42], [1.00, 112, 62, 22]])
def dough(v):
    return np.stack([np.interp(v, DOUGH[:, 0], DOUGH[:, c]) for c in (1, 2, 3)], -1)

final = slab(float(snap_steps[-1])); lg = np.log10(np.maximum(final, 1e-3))
LO, HI = np.percentile(lg[crumb], 35), np.percentile(lg[crumb], 99.5)   # more contrast: golden filaments on pale dough
RAISIN_T = np.percentile(final[crumb], 99.6)              # raisin threshold: the densest clumps today

def bread_image(img):
    v = np.clip((np.log10(np.maximum(img, 1e-3)) - LO) / (HI - LO), 0, 1)
    rgb = dough(v) * tex[..., None]
    rgb[crust] = np.array([150, 88, 34]) * (0.75 + 0.25*tex[crust, None])
    a = np.where(shape, 255, 0).astype(np.uint8)
    im = Image.fromarray(np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), a]), 'RGBA')
    dr = ImageDraw.Draw(im)
    for k in range(1, 6):                                  # grid fixed to the dough (comoving)
        p = k * NP / 6
        for seg in ([(p, 0), (p, NP)], [(0, p), (NP, p)]): dr.line(seg, fill=(255, 255, 255, 70), width=3)
    pk = (img == maximum_filter(img, size=15)) & (img > RAISIN_T) & crumb   # raisins = dense clumps
    for y, x in zip(*np.nonzero(pk)):
        r = float(np.clip(4 + 3.5*np.log10(img[y, x] / RAISIN_T + 1)*3, 5, 16))
        dr.ellipse([x - r, y - 0.8*r, x + r, y + 0.8*r], fill=(62, 30, 44, 255))
        dr.ellipse([x - 0.45*r, y - 0.55*r, x - 0.05*r, y - 0.25*r], fill=(120, 80, 96, 255))
    im.putalpha(Image.fromarray(np.where(shape, 255, 0).astype(np.uint8)))
    return im

# ---------- timeline ----------
s0 = float(np.interp(A_START, a_steps, np.arange(len(a_steps)))); s1 = float(snap_steps[-1])
N_EV = 12 * fps
s_grid = np.linspace(s0, s1, N_EV)
print("rendering slices...", flush=True)
breads = [bread_image(slab(s)) for s in s_grid]
a_of = lambda s: float(np.interp(s, np.arange(len(a_steps)), a_steps))
t_of = lambda s: float(np.interp(s, np.arange(len(t_steps)), t_steps))
def clock(t): return f"{t*1000:.0f} million years after the Big Bang" if t < 1 else f"{t:.1f} billion years after the Big Bang"

CX, BOTTOM, PMAX = W // 2, 1450, 960
RULER_MLY = 50
def frame(k, part, sub, note=None, dim=0.0):
    s = s_grid[k]; a = a_of(s)
    im = Image.new('RGB', (W, H), (16, 12, 10)); dr = ImageDraw.Draw(im)
    dr.text((W/2, 120), "The universe is a loaf", font=fHook, fill=(255, 255, 255), anchor='ms')
    dr.text((W/2, 195), "of raisin bread", font=fHook, fill=(255, 255, 255), anchor='ms')
    dr.text((W/2, 290), sub, font=fSub, fill=(255, 214, 150), anchor='ms')
    size = PMAX * a if part == 1 else PMAX
    b = breads[k].resize((max(2, int(size)), max(2, int(size))), Image.LANCZOS)
    dr.ellipse([CX - size*0.45, BOTTOM - 12, CX + size*0.45, BOTTOM + 14], fill=(8, 6, 5))   # shadow on the table
    im.paste(b, (int(CX - size/2), int(BOTTOM - size)), b)
    # ruler: a fixed physical length (50 million light-years): constant on screen in part 1, shrinking as 1/a in part 2
    px_per_mly_today = PMAX / (L * MLY)
    Lr = RULER_MLY * px_per_mly_today * (1.0 if part == 1 else 1.0 / a)
    if part == 1: Lr = RULER_MLY * PMAX / (L * MLY)    # physical view: the ruler never changes
    if Lr < 0.95 * W:
        rx, ry = CX - Lr/2, BOTTOM + 70
        dr.line([(rx, ry), (rx + Lr, ry)], fill=(255, 255, 255), width=5)
        for xe in (rx, rx + Lr): dr.line([(xe, ry - 12), (xe, ry + 12)], fill=(255, 255, 255), width=5)
        dr.text((CX, ry + 24), f"{RULER_MLY} million light-years", font=fSm, fill=(230, 230, 230), anchor='mt')
    dr.text((W/2, BOTTOM + 170), clock(t_of(s)), font=fClk, fill=(238, 241, 248), anchor='ms')
    if note: dr.text((W/2, BOTTOM + 240), note, font=fSm, fill=(255, 214, 150), anchor='ms')
    dr.text((W/2, H - 40), "Raisins = dark matter halos, where galaxies form.  Simulation: 33 million particles.", font=ImageFont.truetype(FR, 22), fill=(150, 140, 130), anchor='ms')
    if dim: im = Image.blend(im, Image.new('RGB', (W, H), (0, 0, 0)), dim)
    return im

ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-',
                       '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', '-preset', 'slow', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
add = lambda im, n=1: [ff.stdin.write(np.asarray(im).tobytes()) for _ in range(n)]
SUB1, SUB2 = "Real view: the bread rises", "Simulation view: we rise with it"
add(frame(0, 1, SUB1), int(1.5*fps))
for k in range(N_EV):
    add(frame(k, 1, SUB1, "The dough stretches, the raisins drift apart" if k > N_EV*0.3 else None))
last = frame(N_EV - 1, 1, SUB1)
for k in range(int(1.0*fps)): add(Image.blend(last, Image.new('RGB', (W, H), (0, 0, 0)), 0.6 * k / fps))
card = Image.blend(last, Image.new('RGB', (W, H), (0, 0, 0)), 0.6); dc = ImageDraw.Draw(card)
for i, ln in enumerate(["Now shrink the camera", "as the bread rises..."]): dc.text((W/2, 880 + i*80), ln, font=fHook, fill=(255, 255, 255), anchor='ms')
add(card, int(1.8*fps))
for k in range(N_EV):
    add(frame(k, 2, SUB2, "Same dough, same grid: only the clumping shows" if k > N_EV*0.3 else None))
end = frame(N_EV - 1, 2, SUB2, "This is a 'comoving' box: what simulations show")
add(end, int(3*fps)); end.save(out.replace('.mp4', '_end.png')); frame(N_EV // 2, 1, SUB1).save(out.replace('.mp4', '_mid1.png'))
ff.stdin.close(); ff.wait(); print('wrote', out, flush=True)

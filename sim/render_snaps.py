"""Re-render the with/without dark matter universes from saved snapshots (run_box3d.py with SNAP_EVERY>0),
without re-simulating. Positions between snapshots are interpolated linearly (periodic-aware).

  --view cube   : rotating 3D boxes; brightness = faint haze for all matter + glow where density > 3x average
  --view slice  : projected density in a slice through the box middle (--slab thickness in Mpc/h)
  --layout landscape (1920x1080, side by side) | vertical (1080x1920, stacked; for YouTube Shorts)
Example (a 20 s vertical Short):
  python render_snaps.py sim/out/snaps media/shorts/cubes.mp4 --view cube --layout vertical --duration 20 \
      --hook "What if there were no dark matter?"
"""
import argparse, json, os, subprocess, sys
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
import matplotlib
from scipy.ndimage import gaussian_filter
sys.path.insert(0, os.path.dirname(__file__))
from pm import cic_paint, cic_read

ap = argparse.ArgumentParser()
ap.add_argument('simdir'); ap.add_argument('out')
ap.add_argument('--view', default='cube', choices=['cube', 'slice'])
ap.add_argument('--layout', default='landscape', choices=['landscape', 'vertical'])
ap.add_argument('--duration', type=float, default=20.0, help='seconds of evolution (plus holds)')
ap.add_argument('--hold-start', type=float, default=1.0); ap.add_argument('--hold-end', type=float, default=3.0)
ap.add_argument('--fps', type=int, default=25)
ap.add_argument('--slab', type=float, default=10.0, help='slice thickness, Mpc/h')
ap.add_argument('--rotate', type=float, default=100.0, help='total cube rotation, degrees')
ap.add_argument('--hook', default='', help='big text at the top (vertical layout)')
ap.add_argument('--only', default='', help='render a single universe: with_dm or no_dm')
ap.add_argument('--title', default='', help='panel title (overrides the default with/without dark matter label)')
ap.add_argument('--caption', default='', help='replace the bottom caption')
args = ap.parse_args()
dev = 'cuda'
meta = json.load(open(f"{args.simdir}/meta.json"))
L, n, h = meta['L'], meta['n'], meta['h']
snap_steps = np.array(meta['snap_steps']); t_steps = np.array(meta['t_steps'])
names = [args.only] if args.only else ['with_dm', 'no_dm']
TITLES = {'with_dm': 'With dark matter', 'no_dm': 'Without dark matter'}
if args.title: TITLES = {k: args.title for k in TITLES}
S = {nm: np.load(f"{args.simdir}/{nm}_snaps_u16.npy", mmap_mode='r') for nm in names}
MLY = 3.26156 / h
cmap = matplotlib.colormaps['magma']
FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'; FR = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'

# ---------- positions at fractional step s (interpolated between saved snapshots) ----------
cache = {}
def snap(nm, j):
    key = (nm, j)
    if key not in cache:
        for k in [k for k in cache if k[0] == nm and abs(k[1] - j) > 1]: del cache[k]
        cache[key] = torch.as_tensor(np.asarray(S[nm][j]).astype(np.int32), device=dev).float() * (L / 65536)
    return cache[key]
def positions(nm, s):
    j = int(np.clip(np.searchsorted(snap_steps, s, side='right') - 1, 0, len(snap_steps) - 2))
    f = float(np.clip((s - snap_steps[j]) / (snap_steps[j+1] - snap_steps[j]), 0, 1))
    x0, x1 = snap(nm, j), snap(nm, j + 1)
    return torch.remainder(x0 + f * (torch.remainder(x1 - x0 + L/2, L) - L/2), L)

# ---------- views ----------
NPIX = 960
ELEV, CAM = np.radians(22.0), 2.3
def Rmat(th):
    c, s_ = np.cos(th), np.sin(th); ce, se = np.cos(ELEV), np.sin(ELEV)
    return torch.tensor(np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]]) @ np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]]), dtype=torch.float32, device=dev)
def proj(p, R, f):
    q = p @ R.T; zc = CAM - q[:, 2]
    return NPIX/2 + f*q[:, 0]/zc, NPIX/2 - f*q[:, 1]/zc, zc
CORN = torch.tensor([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)], dtype=torch.float32, device=dev)
EDGES = [(i, j) for i in range(8) for j in range(i+1, 8) if bin(i ^ j).count('1') == 1]
nfr_ev = int(round(args.duration * args.fps)); nfr_hs = int(round(args.hold_start * args.fps)); nfr_he = int(round(args.hold_end * args.fps))
NFR = nfr_hs + nfr_ev + nfr_he
angles = np.linspace(0, np.radians(args.rotate), NFR)
F = 0.92 * (NPIX/2) / max(float(torch.max(torch.abs(torch.stack(proj(CORN, Rmat(th), 1.0)[:2]) - NPIX/2))) for th in angles[::10])

def splat2d(px, py, w, npix):
    i0x, i0y = torch.floor(px), torch.floor(py); fx, fy = px - i0x, py - i0y; i0x, i0y = i0x.long(), i0y.long()
    img = torch.zeros(npix*npix, device=dev)
    for ox in (0, 1):
        for oy in (0, 1):
            ix, iy = i0x + ox, i0y + oy; ok = (ix >= 0) & (ix < npix) & (iy >= 0) & (iy < npix)
            img.index_add_(0, iy[ok]*npix + ix[ok], (w*(fx if ox else 1-fx)*(fy if oy else 1-fy))[ok])
    return img.view(npix, npix)

def render_cube(x, th):
    dl = cic_read(cic_paint(x, n, L), x, L)
    w = 0.08 + (dl > 3.0).float()
    px, py, zc = proj(x / L - 0.5, Rmat(th), F)
    img = splat2d(px, py, w * torch.exp(-0.35 * (zc - CAM)), NPIX)
    return (img / (n**3 / NPIX**2)).cpu().numpy()

def render_slice(x):
    m = (x[:, 2] >= L/2 - args.slab/2) & (x[:, 2] < L/2 + args.slab/2)
    u = x[m][:, :2] / L * NPIX - 0.5
    img = splat2d(u[:, 0], NPIX - 1 - u[:, 1], torch.ones(int(m.sum()), device=dev), NPIX)   # y up
    return (img / img.mean()).cpu().numpy()

def edges_px(th):
    px, py, zc = proj(CORN, Rmat(th), F); e = torch.stack([px, py, zc], 1).cpu().numpy(); return e

# ---------- tone mapping (from the final with-dark-matter frame) ----------
ref = render_cube(positions('with_dm' if 'with_dm' in names else names[0], snap_steps[-1]), 0.0) if args.view == 'cube' \
      else render_slice(positions('with_dm' if 'with_dm' in names else names[0], snap_steps[-1]))
if args.view == 'cube':
    g = gaussian_filter(ref, 1.2); v = g[g > 0]; LO, HI, BLUR = np.log10(np.percentile(v, 20)), np.log10(np.percentile(v, 99.0)), 1.2
else:
    g = gaussian_filter(ref, 1.5); v = np.log10(np.maximum(g, 1e-3)); LO, HI, BLUR = np.percentile(v, 5), np.percentile(v, 99.9), 1.5

def to_rgb(img, P, th=None):
    v = np.clip((np.log10(np.maximum(gaussian_filter(img, BLUR), 1e-4)) - LO) / (HI - LO), 0, 1)
    im = Image.fromarray((cmap(v)[..., :3] * 255).astype(np.uint8)).resize((P, P), Image.LANCZOS)
    if th is not None:   # wireframe
        dr = ImageDraw.Draw(im); e = edges_px(th); s_ = P / NPIX; zm = np.median(e[:, 2])
        for i, j in EDGES:
            far = e[i, 2] > zm and e[j, 2] > zm
            dr.line([(e[i, 0]*s_, e[i, 1]*s_), (e[j, 0]*s_, e[j, 1]*s_)], fill=(90, 100, 130) if far else (170, 180, 210), width=2)
    return im

# ---------- layout ----------
if args.layout == 'landscape':
    W, H, P = 1920, 1080, 870
    fT, fS, fC = ImageFont.truetype(FB, 40), ImageFont.truetype(FR, 30), ImageFont.truetype(FR, 21)
else:
    W, H, P = 1080, 1920, 760
    fT, fS, fC, fH = ImageFont.truetype(FB, 40), ImageFont.truetype(FR, 36), ImageFont.truetype(FR, 26), ImageFont.truetype(FB, 58)
def clock(t): return f"{t*1000:.0f} million years after the Big Bang" if t < 1 else f"{t:.1f} billion years after the Big Bang"
side = f"{L*MLY:.0f} million light-years"
caption = args.caption or ((f"Each box is {side} across." if args.view == 'cube' else f"Slices {args.slab*MLY:.0f} million light-years thick, {side} across.") + " Brighter = denser.")

def compose(panels, t):
    im = Image.new('RGB', (W, H), (0, 0, 0)); dr = ImageDraw.Draw(im)
    if args.layout == 'landscape':
        gap = 40; x0 = (W - len(panels)*P - (len(panels)-1)*gap) // 2; top = 95
        for k, (nm, pim) in enumerate(panels):
            x = x0 + k*(P + gap); im.paste(pim, (x, top)); dr.text((x + P/2, top - 28), TITLES[nm], font=fT, fill=(238, 241, 248), anchor='ms')
        dr.text((W/2, top + P + 42), clock(t), font=fS, fill=(238, 241, 248), anchor='ms')
        dr.text((W/2, top + P + 74), caption, font=fC, fill=(150, 158, 180), anchor='ms')
    else:
        y = 70
        if args.hook:   # wrap the hook over at most two lines
            words, lines, cur = args.hook.split(), [], ''
            for wd in words:
                trial = (cur + ' ' + wd).strip()
                if dr.textlength(trial, font=fH) > W - 80 and cur: lines.append(cur); cur = wd
                else: cur = trial
            lines.append(cur)
            for ln in lines: dr.text((W/2, y + 58), ln, font=fH, fill=(255, 255, 255), anchor='ms'); y += 70
            y += 20
        for nm, pim in panels:
            dr.text((W/2, y + 40), TITLES[nm], font=fT, fill=(238, 241, 248), anchor='ms'); y += 55
            im.paste(pim, ((W - P)//2, y)); y += P + 10
        dr.text((W/2, H - 80), clock(t), font=fS, fill=(238, 241, 248), anchor='ms')
        dr.text((W/2, H - 38), caption, font=fC, fill=(150, 158, 180), anchor='ms')
    return im

# ---------- frames ----------
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(args.fps),
                       '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '19', '-preset', 'slow', '-movflags', '+faststart', args.out],
                      stdin=subprocess.PIPE)
last_s = snap_steps[-1]
s_of_frame = np.concatenate([np.zeros(nfr_hs), np.linspace(0, last_s, nfr_ev), np.full(nfr_he, last_s)])
prev = None
for k in range(NFR):
    s_ = float(s_of_frame[k]); th = angles[k]
    key = (s_, th if args.view == 'cube' else 0)
    if key != prev:   # holds of a static slice reuse the frame
        panels = []
        for nm in names:
            x = positions(nm, s_)
            img = render_cube(x, th) if args.view == 'cube' else render_slice(x)
            panels.append((nm, to_rgb(img, P, th if args.view == 'cube' else None)))
        t = float(np.interp(s_, np.arange(len(t_steps)), t_steps))
        frame = np.asarray(compose(panels, t)); prev = key
    ff.stdin.write(frame.tobytes())
    if k in (NFR // 3, NFR - 1): Image.fromarray(frame).save(args.out.replace('.mp4', f'_{k}.png'))
ff.stdin.close(); ff.wait(); print('wrote', args.out, NFR, 'frames', flush=True)

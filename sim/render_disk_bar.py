"""Side-by-side 3D movie of the disk bar instability (run_disk_bar.py): with a dark-matter halo vs without.
The camera orbits the galaxies (same view for both). Star brightness is proportional to mass, on one shared
scale, so the disk inside the halo (a quarter of the mass) is dimmer. The halo is drawn as violet dots of the
same mass per dot as the stars in that panel (it is a rigid potential in the simulation, so its dots don't move).
Usage: python render_disk_bar.py <rundir> <out.mp4> [t_end Gyr=2.0] [frames per output=2] [fps=30]"""
import sys, json, subprocess
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont

d, out = sys.argv[1], sys.argv[2]
T_END = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
SUB = int(sys.argv[4]) if len(sys.argv) > 4 else 2
fps = int(sys.argv[5]) if len(sys.argv) > 5 else 30
dev = 'cuda'
W, H, P, GAP, TOP = 1920, 1080, 900, 40, 120
FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'; FR = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
fT, fS, fC = ImageFont.truetype(FB, 42), ImageFont.truetype(FR, 27), ImageFont.truetype(FR, 32)

runs = {}
for case in ('halo', 'bare'):
    m = json.load(open(f"{d}/{case}_meta.json"))
    runs[case] = dict(meta=m, X=np.load(f"{d}/{case}_pos.npy", mmap_mode='r'), mp=m['m_disk'] / m['N'])
times = np.array(runs['bare']['meta']['times'])
n_out = int(np.searchsorted(times, T_END + 1e-9))

# ---- dark-matter halo dots: NFW (amp, a) inside R_HALO, same mass per dot as the disk stars in that run ----
R_HALO = 30.0
mh, a = runs['halo']['meta']['m_halo'], runs['halo']['meta']['a_halo']
mu = lambda x: np.log1p(x) - x / (1 + x)
n_dm = int(mh * mu(R_HALO / a) / runs['halo']['mp'])
rng = np.random.default_rng(3)
rg = np.linspace(0, R_HALO, 20001); cdf = mu(rg / a) / mu(R_HALO / a)
r = np.interp(rng.random(n_dm), cdf, rg)
cth = rng.uniform(-1, 1, n_dm); ph = rng.uniform(0, 2*np.pi, n_dm); sth = np.sqrt(1 - cth**2)
DM = torch.tensor(np.column_stack([r*sth*np.cos(ph), r*sth*np.sin(ph), r*cth]), dtype=torch.float32, device=dev)
print(f"halo: {n_dm} dots inside {R_HALO} kpc ({mh*mu(R_HALO/a):.2g} Msun) vs disk {runs['halo']['meta']['m_disk']:.2g}", flush=True)

# ---- camera ----
D_CAM, HALF = 110.0, 35.0                 # camera distance; half-width of the view at the centre (kpc)
FPIX = (P / 2) * D_CAM / HALF
def camera(u):
    """u in [0,1] over the movie: one full orbit in azimuth at a fixed 45 deg view from above."""
    az = np.deg2rad(-30 - 360 * u)          # orbit so the view turns the same way the stars do
    el = np.deg2rad(45.0)
    fwd = -np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])     # from camera toward origin
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right); up = np.cross(right, fwd)
    return torch.tensor(np.stack([right, up, fwd]), dtype=torch.float32, device=dev)

def splat(x, Rm, weight):
    c = x @ Rm.T                               # (right, up, depth-from-origin along fwd)
    z = D_CAM + c[:, 2]
    ok = z > 1.0
    w_ = weight[ok] if torch.is_tensor(weight) else weight
    px = P/2 + FPIX * c[ok, 0] / z[ok] - 0.5; py = P/2 - FPIX * c[ok, 1] / z[ok] - 0.5
    i0x, i0y = torch.floor(px), torch.floor(py); fx, fy = px - i0x, py - i0y; i0x, i0y = i0x.long(), i0y.long()
    img = torch.zeros(P*P, device=dev)
    for ox in (0, 1):
        for oy in (0, 1):
            ix, iy = i0x + ox, i0y + oy; m = (ix >= 0) & (ix < P) & (iy >= 0) & (iy < P)
            img.index_add_(0, iy[m]*P + ix[m], (w_[m] if torch.is_tensor(w_) else w_) * ((fx if ox else 1-fx) * (fy if oy else 1-fy))[m])
    return img.view(1, 1, P, P)

def blur(img, s):
    k = int(3*s) + 1; xs = torch.arange(-k, k+1, device=dev, dtype=torch.float32); g = torch.exp(-xs**2 / (2*s*s)); g /= g.sum()
    img = torch.nn.functional.conv2d(img, g.view(1, 1, 1, -1), padding=(0, k))
    return torch.nn.functional.conv2d(img, g.view(1, 1, -1, 1), padding=(k, 0))

# star colour ramp: black -> deep orange -> gold -> cream -> white  (on a log-mass scale shared by both panels)
STOPS = torch.tensor([[0, 0, 0], [70, 22, 8], [190, 90, 30], [255, 190, 100], [255, 236, 200], [255, 255, 255]],
                     dtype=torch.float32, device=dev) / 255
def ramp(v):
    v = v.clamp(0, 1) * (len(STOPS) - 1); i = v.floor().long().clamp(max=len(STOPS) - 2); f = (v - i)[..., None]
    return STOPS[i] * (1 - f) + STOPS[i + 1] * f
VIOLET = torch.tensor([0.62, 0.42, 1.0], device=dev)
_q = torch.linspace(-1, 1, P, device=dev); _rr = torch.hypot(_q[None, :], _q[:, None])
VIGNETTE = ((1.02 - _rr) / 0.3).clamp(0, 1) ** 1.5        # fade the halo glow out before the panel edge

def stars_at(case, k):
    """positions at fractional output index k, interpolated in cylindrical coordinates (the disk rotates fast)."""
    X = runs[case]['X']; i = min(int(k), n_out - 2); f = k - i
    a0 = torch.as_tensor(np.asarray(X[i]), device=dev); a1 = torch.as_tensor(np.asarray(X[i+1]), device=dev)
    if f == 0: return a0
    R0, R1 = torch.hypot(a0[:, 0], a0[:, 1]), torch.hypot(a1[:, 0], a1[:, 1])
    p0, p1 = torch.atan2(a0[:, 1], a0[:, 0]), torch.atan2(a1[:, 1], a1[:, 0])
    dp = torch.remainder(p1 - p0 + np.pi, 2*np.pi) - np.pi
    R, p, z = R0 + f*(R1 - R0), p0 + f*dp, a0[:, 2] + f*(a1[:, 2] - a0[:, 2])
    return torch.stack([R*torch.cos(p), R*torch.sin(p), z], 1)

# shared brightness scale, fixed from the bare disk at t=0 seen from the first camera position
img0 = blur(splat(torch.as_tensor(np.asarray(runs['bare']['X'][0]), device=dev), camera(0), runs['bare']['mp']), 1.0)
pos0 = img0[img0 > 0]
LO, HI = torch.log10(torch.quantile(pos0[::7], 0.05)).item() - 0.3, torch.log10(img0.max()).item() + 0.2
dm0 = blur(splat(DM, camera(0), runs['halo']['mp']), 2.5)
DM_HI = torch.quantile(dm0.flatten()[::5], 0.999).item()

def panel(case, k, Rm):
    xs_ = stars_at(case, k); r3 = xs_.norm(dim=1)
    s = blur(splat(xs_, Rm, runs[case]['mp'] * ((34.0 - r3) / 10.0).clamp(0, 1)), 1.0)   # stars flung beyond ~24-34 kpc fade out (by 3D distance, so the disk keeps its shape)
    glow = blur(s, 7.0)
    v = (torch.log10(s + 0.25 * glow + 10**(LO - 1)) - LO) / (HI - LO)
    rgb = ramp(v[0, 0])
    if case == 'halo':
        dm = blur(splat(DM, Rm, runs['halo']['mp']), 2.5)[0, 0]
        dv = ((torch.log10(dm + 1e-30) - np.log10(DM_HI)) / 1.6 + 1).clamp(0, 1) ** 1.3 * VIGNETTE   # log column density
        lum = rgb.max(-1, keepdim=True).values
        rgb = rgb + (0.95 * dv)[..., None] * VIOLET * (1 - lum) ** 0.6     # behind the stars, never whitening them
    return (rgb.clamp(0, 1) * 255).byte().cpu().numpy()

def clock(t):
    return f"{t*1000:.0f} million years" if t < 0.995 else f"{t:.1f} billion years"

NF = (n_out - 1) * SUB + 1
HOLD0, HOLD1 = 0, int(1.3 * fps)              # start moving at once; hold the last frame
x0 = (W - 2*P - GAP) // 2; xs = [x0, x0 + P + GAP]
ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-',
                       '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '17', '-preset', 'slow', '-movflags', '+faststart', out],
                      stdin=subprocess.PIPE)
TOTAL = HOLD0 + NF + HOLD1
SAVE = [int(x) for x in sys.argv[6].split(',')] if len(sys.argv) > 6 else []
ONLY = len(sys.argv) > 7   # preview: render only the SAVE frames
for j in (SAVE if ONLY else range(TOTAL)):
    kf = min(max(j - HOLD0, 0), NF - 1); k = kf / SUB
    Rm = camera(j / TOTAL)
    im = Image.new('RGB', (W, H), (0, 0, 0)); dr = ImageDraw.Draw(im)
    for x, case, title, sub in [(xs[0], 'halo', 'With dark matter', 'Most of the mass is dark matter (purple)'),
                                (xs[1], 'bare', 'Without dark matter', 'All of the mass is in the stars')]:
        im.paste(Image.fromarray(panel(case, k, Rm)), (x, TOP))
        dr.text((x + P/2, 58), title, font=fT, fill=(255, 255, 255), anchor='ms')
        dr.text((x + P/2, 100), sub, font=fS, fill=(200, 190, 235) if case == 'halo' else (238, 222, 196), anchor='ms')
    dr.line([(W/2, TOP + 30), (W/2, TOP + P - 30)], fill=(60, 66, 90), width=2)
    t = times[min(int(round(k)), n_out - 1)]
    dr.text((W/2, H - 16), clock(t), font=fC, fill=(238, 241, 248), anchor='ms')
    frame = np.asarray(im)
    ff.stdin.write(frame.tobytes())
    if j in SAVE or j in (HOLD0, HOLD0 + NF // 6, HOLD0 + NF // 2, TOTAL - 1): im.save(out.replace('.mp4', f'_{j}.png'))
    if j % 200 == 0: print(j, '/', TOTAL, flush=True)
ff.stdin.close(); ff.wait(); print('wrote', out, TOTAL / fps, 's', flush=True)

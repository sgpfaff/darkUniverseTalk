"""Vertical (1080x1920) YouTube Shorts version of the disk bar movie (run_disk_bar.py), with selectable looks.
Layout: hook question at the top, 'with dark matter' panel above 'without dark matter', both seen by the same camera.
Timeline: motion from 0 to T_SHOW (one full camera orbit), a push-in while the bar forms, then a short end in which the answer
replaces the question, then a dissolve into the first frame so the Short loops cleanly.
Usage: python render_short.py <rundir> <out.mp4> <style> [frames to save as PNG, comma-separated] [only]
Styles: gold, galaxy, ice, magma, mono, rings, doppler, trails"""
import sys, json, subprocess
import numpy as np, torch, matplotlib
from PIL import Image, ImageDraw, ImageFont

d, out, STYLE = sys.argv[1], sys.argv[2], sys.argv[3]
SAVE = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 and sys.argv[4] else []
ONLY = len(sys.argv) > 5
dev, fps = 'cuda', 30
W, H, PW, PH = 1080, 1920, 1080, 660
Y_PAN = (420, 1090)                     # panel tops (top panel: with dark matter)
FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'; FR = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
fQ, fL, fS, fC, fE = (ImageFont.truetype(FB, 62), ImageFont.truetype(FB, 40), ImageFont.truetype(FR, 28),
                      ImageFont.truetype(FR, 34), ImageFont.truetype(FB, 58))

GOLD = [[0, 0, 0], [70, 22, 8], [190, 90, 30], [255, 190, 100], [255, 236, 200], [255, 255, 255]]
STY = {
    'gold':    dict(stops=GOLD, dm=(0.62, 0.42, 1.0), dmword='purple glow'),
    'galaxy':  dict(stops=[[0, 0, 0], [12, 22, 60], [50, 95, 200], [150, 190, 255], [255, 232, 190], [255, 255, 255]],
                    dm=(0.95, 0.35, 0.75), dmword='pink glow', glow=0.3),
    'ice':     dict(stops=[[0, 0, 0], [12, 22, 60], [50, 95, 200], [150, 190, 255], [225, 235, 255], [255, 255, 255]],
                    dm=(0.95, 0.35, 0.75), dmword='pink glow', glow=0.3),      # one hue: brightness only, no 'warm core'
    'magma':   dict(stops=(matplotlib.colormaps['magma'](np.linspace(0, 1, 64))[:, :3] * 255).tolist(),
                    dm=(0.15, 0.8, 0.75), dmword='teal glow', glow=0.15),
    'mono':    dict(stops=[[0, 0, 0], [25, 28, 40], [110, 118, 140], [205, 210, 225], [245, 246, 250], [255, 255, 255]],
                    dm=(0.6, 0.45, 1.0), dmword='purple dots', glow=0.1, blur=0.7, dmdots=40),
    'rings':   dict(color='rings', dm=(0.55, 0.55, 0.7), dmword='grey glow'),
    'doppler': dict(color='doppler', dm=(0.55, 0.55, 0.7), dmword='grey glow'),
    'trails':  dict(stops=GOLD, dm=(0.62, 0.42, 1.0), dmword='purple glow', trails=8),
}[STYLE]
GLOW, BL = STY.get('glow', 0.25), STY.get('blur', 1.0)

runs = {}
for case in ('halo', 'bare'):
    m = json.load(open(f"{d}/{case}_meta.json"))
    runs[case] = dict(meta=m, X=np.load(f"{d}/{case}_pos.npy", mmap_mode='r'), mp=m['m_disk'] / m['N'])
DT_OUT = runs['bare']['meta']['times'][1]

# ---- timeline ----
T_SHOW = 1.2
NM, NE, ND = 330, 45, 18                 # motion, end card, dissolve-to-start (frames)
TOTAL = NM + NE + ND
KK = np.linspace(0, T_SHOW / DT_OUT, NM)  # fractional output index for each motion frame
ease = lambda u: u * u * (3 - 2 * u)
def zoom_at(t):                          # push in while the bar forms, then back out
    c = lambda u: ease(float(np.clip(u, 0, 1)))
    return 1 + 0.6 * (c((t - 0.20) / 0.13) - c((t - 0.55) / 0.20))

# ---- dark-matter halo dots (same as render_disk_bar.py) ----
R_HALO = 30.0
mh, a = runs['halo']['meta']['m_halo'], runs['halo']['meta']['a_halo']
mu = lambda x: np.log1p(x) - x / (1 + x)
n_dm = int(mh * mu(R_HALO / a) / runs['halo']['mp'])
rng = np.random.default_rng(3)
rg = np.linspace(0, R_HALO, 20001); cdf = mu(rg / a) / mu(R_HALO / a)
r = np.interp(rng.random(n_dm), cdf, rg)
cth = rng.uniform(-1, 1, n_dm); ph = rng.uniform(0, 2*np.pi, n_dm); sth = np.sqrt(1 - cth**2)
DM = torch.tensor(np.column_stack([r*sth*np.cos(ph), r*sth*np.sin(ph), r*cth]), dtype=torch.float32, device=dev)
if STY.get('dmdots'): DM = DM[::STY['dmdots']]

# ---- camera ----
D_CAM, S0 = 110.0, 15.0                  # camera distance (kpc); pixels per kpc at the centre at zoom 1
def camera(u):
    az = np.deg2rad(-30 - 360 * u); el = np.deg2rad(45.0)
    fwd = -np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right); up = np.cross(right, fwd)
    return torch.tensor(np.stack([right, up, fwd]), dtype=torch.float32, device=dev)

def splat(x, Rm, zoom, w):
    """bilinear splat; w is (n,) or (n,C); returns (C,PH,PW)."""
    if w.dim() == 1: w = w[:, None]
    c = x @ Rm.T; z = D_CAM + c[:, 2]; ok = z > 1.0; fp = S0 * D_CAM * zoom
    w = w[ok]; px = PW/2 + fp * c[ok, 0] / z[ok] - 0.5; py = PH/2 - fp * c[ok, 1] / z[ok] - 0.5
    i0x, i0y = torch.floor(px), torch.floor(py); fx, fy = px - i0x, py - i0y; i0x, i0y = i0x.long(), i0y.long()
    img = torch.zeros(PH*PW, w.shape[1], device=dev)
    for ox in (0, 1):
        for oy in (0, 1):
            ix, iy = i0x + ox, i0y + oy; m = (ix >= 0) & (ix < PW) & (iy >= 0) & (iy < PH)
            img.index_add_(0, iy[m]*PW + ix[m], w[m] * ((fx if ox else 1-fx) * (fy if oy else 1-fy))[m, None])
    return img.T.reshape(-1, PH, PW)

def blur(img, s):
    k = int(3*s) + 1; xs = torch.arange(-k, k+1, device=dev, dtype=torch.float32); g = torch.exp(-xs**2 / (2*s*s)); g /= g.sum()
    img = img[:, None]
    img = torch.nn.functional.conv2d(img, g.view(1, 1, 1, -1), padding=(0, k))
    return torch.nn.functional.conv2d(img, g.view(1, 1, -1, 1), padding=(k, 0))[:, 0]

def lut(stops):
    S = torch.tensor(stops, dtype=torch.float32, device=dev) / 255
    def f(v):
        v = v.clamp(0, 1) * (len(S) - 1); i = v.floor().long().clamp(max=len(S) - 2); fr = (v - i)[..., None]
        return S[i] * (1 - fr) + S[i + 1] * fr
    return f
ramp = lut(STY['stops']) if 'stops' in STY else None
TURBO = lut((matplotlib.colormaps['turbo'](np.linspace(0.08, 0.92, 64))[:, :3] * 255).tolist())
DIVERGE = lut([[40, 110, 255], [120, 175, 255], [235, 235, 240], [255, 150, 90], [255, 50, 40]])
DMC = torch.tensor(STY['dm'], device=dev)
_qx = torch.linspace(-1, 1, PW, device=dev); _qy = torch.linspace(-1, 1, PH, device=dev)
_rr = torch.hypot(_qx[None, :] * PW / PH, _qy[:, None])               # radius in units of the panel half-height
VIGNETTE = ((1.45 - _rr) / 0.6).clamp(0, 1) ** 1.5                     # halo glow fades well before the panel edge
EDGE = (torch.minimum(torch.arange(PH, device=dev), PH - 1 - torch.arange(PH, device=dev)).float() / 45).clamp(0, 1)[:, None]

def stars_at(case, k):
    X = runs[case]['X']; n = X.shape[0]; i = min(int(k), n - 2); f = k - i
    a0 = torch.as_tensor(np.asarray(X[i]), device=dev); a1 = torch.as_tensor(np.asarray(X[i+1]), device=dev)
    if f == 0: return a0
    R0, R1 = torch.hypot(a0[:, 0], a0[:, 1]), torch.hypot(a1[:, 0], a1[:, 1])
    p0, p1 = torch.atan2(a0[:, 1], a0[:, 0]), torch.atan2(a1[:, 1], a1[:, 0])
    dp = torch.remainder(p1 - p0 + np.pi, 2*np.pi) - np.pi
    R, p, z = R0 + f*(R1 - R0), p0 + f*dp, a0[:, 2] + f*(a1[:, 2] - a0[:, 2])
    return torch.stack([R*torch.cos(p), R*torch.sin(p), z], 1)
def vel_at(case, k):                                                      # km/s, from neighbouring outputs
    X = runs[case]['X']; i = min(int(k), X.shape[0] - 2)
    a0 = torch.as_tensor(np.asarray(X[i]), device=dev); a1 = torch.as_tensor(np.asarray(X[i+1]), device=dev)
    return (a1 - a0) / DT_OUT * 0.9778
R_START = {c: torch.as_tensor(np.hypot(*np.asarray(runs[c]['X'][0])[:, :2].T), device=dev) for c in runs}
fade = lambda x: ((34.0 - x.norm(dim=1)) / 10.0).clamp(0, 1)

# shared brightness scales from the bare disk at t=0, zoom 1, first camera position
_s0 = blur(splat(torch.as_tensor(np.asarray(runs['bare']['X'][0]), device=dev), camera(0), 1.0,
                 torch.full((runs['bare']['meta']['N'],), runs['bare']['mp'], device=dev)), BL)[0]
_p = _s0[_s0 > 0]
LO, HI = torch.log10(torch.quantile(_p[::7], 0.05)).item() - 0.3, torch.log10(_s0.max()).item() + 0.2
DM_HI = torch.quantile(blur(splat(DM, camera(0), 1.0, torch.ones(len(DM), device=dev)), 2.5).flatten()[::5], 0.999).item()

def panel(case, k, Rm, zoom):
    wz = zoom ** 2                                       # keep surface brightness fixed while zooming
    x = stars_at(case, k); w = runs[case]['mp'] * fade(x) * wz
    if STY.get('trails'):                                # motion trails: fading copies over the last ~3 frames
        dk = (KK[1] - KK[0]) * 3 / STY['trails']; s = 0; wsum = 0
        for m in range(STY['trails']):
            q = 0.75 ** m; xm = stars_at(case, max(k - m * dk, 0)); s = s + q * splat(xm, Rm, zoom, runs[case]['mp'] * fade(xm) * wz); wsum += q
        s = blur(s / wsum, BL)
    elif 'color' in STY:
        if STY['color'] == 'rings': col = TURBO(R_START[case] / 15.0)
        else:
            vlos = (vel_at(case, k) * Rm[2]).sum(1)      # + = moving away from the camera (red)
            col = DIVERGE(0.5 + vlos / 500.0)
        acc = blur(splat(x, Rm, zoom, torch.cat([w[:, None], w[:, None] * col], 1)), BL)
        s = acc[:1]; colimg = (acc[1:] / (s + 1e-30)).permute(1, 2, 0)
    else:
        s = blur(splat(x, Rm, zoom, w), BL)
    glow = blur(s, 7.0)
    v = ((torch.log10(s + GLOW * glow + 10**(LO - 1)) - LO) / (HI - LO))[0]
    if 'color' in STY:
        L = v.clamp(0, 1)[..., None]; wh = ((v - 0.86) / 0.14).clamp(0, 1)[..., None] ** 2
        rgb = colimg * L ** 0.9 * (1 - wh) + wh
    else:
        rgb = ramp(v)
    if case == 'halo':
        dw = torch.ones(len(DM), device=dev) * wz
        if STY.get('dmdots'):
            dv = (1 - torch.exp(-splat(DM, Rm, zoom, dw)[0] / wz * 1.5)) * 0.6 * VIGNETTE
        else:
            dm = blur(splat(DM, Rm, zoom, dw), 2.5)[0]
            dv = ((torch.log10(dm + 1e-30) - np.log10(DM_HI)) / 1.6 + 1).clamp(0, 1) ** 1.3 * VIGNETTE
        lum = rgb.max(-1, keepdim=True).values
        rgb = rgb + (0.95 * dv)[..., None] * DMC * (1 - lum) ** 0.6
    return ((rgb * EDGE[..., None]).clamp(0, 1) * 255).byte().cpu().numpy()

def clock(t): return f"{t*1000:.0f} million years" if t < 0.995 else f"{t:.1f} billion years"

QUESTION = (("What happens to a galaxy", "with no dark matter?"), (255, 255, 255))
ANSWER = (("Dark matter keeps", "the disk steady."), (215, 200, 255))

def scene(j):
    """the two panels and their labels, without the top caption or clock."""
    k = KK[j]; t = k * DT_OUT; zoom = zoom_at(t); Rm = camera(j / (NM - 1))
    im = Image.new('RGB', (W, H), (0, 0, 0)); dr = ImageDraw.Draw(im)
    for y0, case, title, sub in [(Y_PAN[0], 'halo', 'With dark matter', f"{STY['dmword']} = dark matter"),
                                 (Y_PAN[1], 'bare', 'Without dark matter', 'only stars')]:
        im.paste(Image.fromarray(panel(case, k, Rm, zoom)), (0, y0))
        dr.text((44, y0 + 56), title, font=fL, fill=(255, 255, 255), anchor='ls')
        dr.text((44, y0 + 96), sub, font=fS, fill=(200, 190, 235) if case == 'halo' else (238, 222, 196), anchor='ls')
    dr.line([(80, Y_PAN[1] - 5), (W - 80, Y_PAN[1] - 5)], fill=(60, 66, 90), width=2)
    return im

def caption(im, text, t, a=1.0, ca=1.0):
    """draw the top caption (alpha a) and the clock (alpha ca) on a copy of im."""
    im = im.copy(); dr = ImageDraw.Draw(im)
    (l1, l2), col = text
    mix = lambda c, al: tuple(int(v * al) for v in c)        # background is black up there
    if a > 0:
        dr.text((W/2, 225), l1, font=fQ, fill=mix(col, a), anchor='ms'); dr.text((W/2, 305), l2, font=fQ, fill=mix(col, a), anchor='ms')
    if ca > 0: dr.text((W/2, 385), clock(t), font=fC, fill=mix((200, 205, 220), ca), anchor='ms')
    return im

ff = None if ONLY else subprocess.Popen(
    ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-',
     '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '17', '-preset', 'slow', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
sc = {}
T_LAST = KK[-1] * DT_OUT
for j in (SAVE if ONLY else range(TOTAL)):
    if j < NM:
        im = caption(scene(j), QUESTION, KK[j] * DT_OUT)
    else:
        for jj in (0, NM - 1):
            if jj not in sc: sc[jj] = scene(jj)
        if j < NM + NE:                                   # question fades out, then the answer fades in
            u = (j - NM + 1) / 8
            im = caption(sc[NM - 1], QUESTION, T_LAST, a=1 - u) if u <= 1 else caption(sc[NM - 1], ANSWER, T_LAST, a=min(1.0, u - 1))
        else:                                             # scene dissolves back to the start; captions swap through black
            u = (j - NM - NE + 1) / ND
            base = Image.blend(sc[NM - 1], sc[0], ease(u))
            im = caption(base, ANSWER, T_LAST, a=1 - 2*u, ca=1 - 2*u) if u < 0.5 else caption(base, QUESTION, 0.0, a=2*u - 1, ca=2*u - 1)
    if ff: ff.stdin.write(np.asarray(im).tobytes())
    if j in SAVE: im.save(out.replace('.mp4', f'_{j}.png'))
    if j % 100 == 0: print(j, '/', TOTAL, flush=True)
if ff: ff.stdin.close(); ff.wait()
print('wrote', out, TOTAL / fps, 's', flush=True)

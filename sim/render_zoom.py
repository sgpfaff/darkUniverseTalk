"""Two clips from the zoom run:
  1. zoom_halo.mp4      : today's dark-matter web, zooming into one Milky-Way-mass halo, then a galaxy the size of
                          NGC 3198 (its measured starlight profile + gas extent) drawn to scale inside it.
  2. halo_formation.mp4 : the same region from early times to today (comoving window centred on the halo's particles).
Usage: python render_zoom.py <simdir> <galaxies.json> <outdir> [fps=25]"""
import sys, json, subprocess, numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
import matplotlib

d, galfile, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
fps = int(sys.argv[4]) if len(sys.argv) > 4 else 25
meta, halo = json.load(open(f"{d}/meta.json")), json.load(open(f"{d}/halo.json"))
L, hh = meta['L'], meta['h']
KPC = hh / 1000.0                        # 1 kpc in Mpc/h
LY_PER_KPC = 3261.56
W, H, P = 1920, 1080, 960
X0, Y0 = (W - P) // 2, 70
cmap = matplotlib.colormaps['magma']
FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'; FR = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
fT, fS, fC = ImageFont.truetype(FB, 36), ImageFont.truetype(FR, 28), ImageFont.truetype(FR, 22)
dev = 'cuda'

def project(x, c, w, npix=P, smooth=1.4):
    """Projected particle counts in a cube of half-width w (Mpc/h) around c."""
    dx = torch.remainder(x - c + L/2, L) - L/2
    m = (dx.abs() < w).all(1)
    u = (dx[m][:, :2] + w) / (2*w) * npix - 0.5
    i0 = torch.floor(u); f = u - i0; i0 = i0.long()
    img = torch.zeros(npix * npix, device=dev)
    for ox in (0, 1):
        for oy in (0, 1):
            wgt = (f[:, 0] if ox else 1 - f[:, 0]) * (f[:, 1] if oy else 1 - f[:, 1])
            ix, iy = i0[:, 0] + ox, i0[:, 1] + oy
            ok = (ix >= 0) & (ix < npix) & (iy >= 0) & (iy < npix)
            img.index_add_(0, (iy[ok] * npix + ix[ok]), wgt[ok])   # row = y
    img = img.view(npix, npix)
    fr = torch.fft.fftfreq(npix, device=dev)
    img = torch.fft.ifft2(torch.fft.fft2(img) * torch.exp(-2*(np.pi*smooth)**2*(fr[:, None]**2 + fr[None, :]**2))).real
    return torch.flipud(img).clamp(min=0).cpu().numpy()   # y up

def colour(img, lo, hi):
    v = np.clip((np.log10(img + 1e-3) - lo) / (hi - lo), 0, 1)
    return Image.fromarray((cmap(v)[..., :3] * 255).astype(np.uint8))

def scale_bar(dr, w, ly):
    px = ly / LY_PER_KPC * KPC / (2*w) * P
    bx, by = X0 + P - px - 20, Y0 + P - 30
    dr.line([(bx, by), (bx + px, by)], fill=(238, 241, 248), width=3)
    lab = f"{ly/1e6:.0f} million light-years" if ly >= 1e6 else f"{ly/1e3:,.0f},000 light-years".replace(',000,000', ' million')
    dr.text((bx + px/2, by - 8), lab, font=fC, fill=(238, 241, 248), anchor='mb')

def nice_ly(w):   # a bar of ~1/4 panel width, rounded
    target = 0.25 * 2*w / KPC * LY_PER_KPC
    return min([1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6, 2e6, 5e6, 1e7, 2e7], key=lambda v: abs(np.log(v/target)))

class Movie:
    def __init__(self, path):
        self.p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(fps),
            '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-preset', 'slow', '-movflags', '+faststart', path], stdin=subprocess.PIPE)
    def add(self, im, n=1):
        b = np.asarray(im).tobytes()
        for _ in range(n): self.p.stdin.write(b)
    def close(self): self.p.stdin.close(); self.p.wait()

def base(title):
    im = Image.new('RGB', (W, H), (5, 7, 13)); dr = ImageDraw.Draw(im)
    dr.text((W/2, Y0 - 18), title, font=fT, fill=(238, 241, 248), anchor='ms')
    return im, dr

# ---------------- clip 1: zoom ----------------
x = torch.as_tensor(np.load(f"{d}/final_pos.npy"), device=dev)
c = torch.as_tensor(halo['c'], device=dev)
w0, w1, K = L/2, 0.36, 8 * fps
ease = lambda t: t*t*(3 - 2*t)
widths = np.exp(np.log(w0) + (np.log(w1) - np.log(w0)) * ease(np.linspace(0, 1, K)))
imgs = []; los, his = [], []
for w in widths:
    img = project(x, c, w) / (len(x) * (2*w/P)**2 * (2*w) / L**3)   # counts / mean counts per pixel column -> projected overdensity
    lg = np.log10(img + 1e-3); los.append(np.percentile(lg, 35)); his.append(np.percentile(lg, 99.97)); imgs.append(img)
sm = lambda a: np.convolve(np.pad(a, 12, mode='edge'), np.ones(25)/25, mode='valid')   # smooth the colour range in time
los, his = sm(np.array(los)), sm(np.array(his))
mv = Movie(f"{outdir}/zoom_halo.mp4")
for k, (w, img) in enumerate(zip(widths, imgs)):
    im, dr = base('Dark matter today: zooming in on one halo')
    im.paste(colour(img, los[k], his[k]), (X0, Y0)); scale_bar(ImageDraw.Draw(im), w, nice_ly(w))
    mv.add(im, 1 if 0 < k < K - 1 else fps)
# ---- overlay: r200 and a galaxy like NGC 3198, to scale ----
g = json.load(open(galfile))[0]
rng = np.random.default_rng(3198)
r_kpc = np.array(g['r']); sb = np.array(g['sbdisk'])
cum = np.concatenate([[0], np.cumsum(0.5*(sb[1:]*r_kpc[1:] + sb[:-1]*r_kpc[:-1]) * np.diff(r_kpc))]); cum /= cum[-1]
rs = np.interp(rng.random(2500), cum, r_kpc)
rg = 8 + (r_kpc[-1] - 8) * rng.random(900)**0.8
pix = lambda rk: rk * KPC / (2*w1) * P
cx, cy = X0 + P/2, Y0 + P/2
base_img = colour(imgs[-1], los[-1], his[-1])
black = Image.new('RGB', base_img.size, (0, 0, 0))
th_s, th_g = rng.random(len(rs)) * 2*np.pi, rng.random(len(rg)) * 2*np.pi   # fixed positions (no flicker)
for k in range(5 * fps):
    a_halo = min(1, k / fps); a_gal = min(1, max(0, (k - 1.5*fps) / fps))
    im, dr = base('Dark matter today: zooming in on one halo')
    im.paste(Image.blend(base_img, black, 0.5 * a_gal), (X0, Y0))   # dim the halo while the galaxy appears
    ov = Image.new('RGBA', (W, H), (0, 0, 0, 0)); do = ImageDraw.Draw(ov)
    R = halo['r200'] / (2*w1) * P
    for t in np.linspace(0, 2*np.pi, 90, endpoint=False):   # dashed circle at r200
        do.arc([cx - R, cy - R, cx + R, cy + R], np.degrees(t), np.degrees(t) + 2.4, fill=(150, 220, 255, int(230*a_halo)), width=3)
    do.text((cx, cy - R - 14), f"Dark matter halo: {2*halo['r200']/KPC*LY_PER_KPC/1e6:.1f} million light-years across",
            font=fS, fill=(150, 220, 255, int(255*a_halo)), anchor='ms')
    if a_gal > 0:
        for rr, th in zip(rg, th_g):
            px_, py_ = cx + pix(rr)*np.cos(th), cy + pix(rr)*np.sin(th)
            do.rectangle([px_, py_, px_ + 1, py_ + 1], fill=(120, 180, 255, int(230*a_gal)))
        for rr, th in zip(rs, th_s):
            px_, py_ = cx + pix(rr)*np.cos(th), cy + pix(rr)*np.sin(th)
            do.rectangle([px_, py_, px_ + 1, py_ + 1], fill=(255, 245, 220, int(255*a_gal)))
        ty = cy + R + 50   # label below the halo circle, with a pointer to the galaxy
        do.line([(cx, ty - 30), (cx, cy + pix(r_kpc[-1]) + 6)], fill=(255, 233, 194, int(220*a_gal)), width=2)
        do.text((cx, ty), "A galaxy like NGC 3198, to scale", font=fS, fill=(255, 233, 194, int(255*a_gal)), anchor='mt')
    im = Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB')
    scale_bar(ImageDraw.Draw(im), w1, nice_ly(w1))
    mv.add(im)
mv.add(im, 2 * fps); im.save(f"{outdir}/zoom_halo_final.png"); mv.close()
print('wrote zoom_halo.mp4')

# ---------------- clip 2: formation time-lapse ----------------
snaps = np.load(f"{d}/snaps_f16.npy", mmap_mode='r')
dx = torch.remainder(x - c + L/2, L) - L/2
members = torch.nonzero((dx**2).sum(1) < halo['r200']**2).squeeze(1)
wf = 1.0
frames, cents = [], []
for s in range(snaps.shape[0]):
    xs = torch.as_tensor(np.asarray(snaps[s], dtype=np.float32), device=dev)
    ref = xs[members[0]]
    cen = torch.remainder(ref + (torch.remainder(xs[members] - ref + L/2, L) - L/2).mean(0), L)
    spacing_px = (L / meta['n']) / (2*wf) * P
    sm_px = max(1.4, 0.7 * spacing_px * min(1, meta['t_gyr'][0] / meta['t_gyr'][s])**1.5)   # heavy early, light once structure forms
    frames.append(project(xs, cen, wf, smooth=sm_px) / (len(xs) * (2*wf/P)**2 * (2*wf) / L**3))
lo, hi = np.percentile(np.log10(frames[-1] + 1e-3), 35), np.percentile(np.log10(frames[-1] + 1e-3), 99.97)
mv = Movie(f"{outdir}/halo_formation.mp4")
per = max(1, int(round(8 * fps / len(frames))))
for s, img in enumerate(frames):
    t = meta['t_gyr'][s]
    im, dr = base('How the halo formed')
    im.paste(colour(img, lo, hi), (X0, Y0)); dr = ImageDraw.Draw(im)
    dr.text((W/2, Y0 + P + 40), f"{t*1000:.0f} million years after the Big Bang" if t < 1 else f"{t:.1f} billion years after the Big Bang",
            font=fS, fill=(238, 241, 248), anchor='ms')
    # no scale bar here: the window is fixed in comoving units, so a single physical scale would mislead at early times
    mv.add(im, per if 0 < s < len(frames) - 1 else 2 * fps)
mv.close(); print('wrote halo_formation.mp4')

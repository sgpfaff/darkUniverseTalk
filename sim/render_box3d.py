"""Compose the rotating-box frames (run_box3d.py) into a side-by-side 1080p movie.
Same log colour scale in both boxes; wireframe box edges; clock; size label.
Usage: python render_box3d.py <simdir> <out.mp4> [fps=25]"""
import sys, json, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
from scipy.ndimage import gaussian_filter
BLUR = 1.2   # px: about the projected particle spacing; hides the starting lattice

d, outmp4 = sys.argv[1], sys.argv[2]
fps = int(sys.argv[3]) if len(sys.argv) > 3 else 25
meta = json.load(open(f"{d}/meta.json"))
A = np.load(f"{d}/with_dm_frames.npy", mmap_mode='r'); B = np.load(f"{d}/no_dm_frames.npy", mmap_mode='r')
NP = meta['npix']
W, H, P, GAP, TOP = 1920, 1080, 870, 40, 95
cmap = matplotlib.colormaps['magma']
fin = np.asarray(A[-1], dtype=np.float32)
LO = np.log10(np.percentile(fin[fin > 0], 20))              # faint haze
HI = np.log10(np.percentile(fin[fin > 0], 99.0))            # let the brightest 1% (halos) saturate so filaments show
FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'; FR = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
fT, fS, fC = ImageFont.truetype(FB, 40), ImageFont.truetype(FR, 30), ImageFont.truetype(FR, 21)
side_mly = meta['L'] / meta['h'] * 3.26156
x0 = (W - 2*P - GAP) // 2; xs = [x0, x0 + P + GAP]
EDGES = [(i, j) for i in range(8) for j in range(i+1, 8) if bin(i ^ j).count('1') == 1]   # corners differing in one axis

def panel(f, edges):
    v = np.clip((np.log10(np.maximum(gaussian_filter(np.asarray(f, dtype=np.float32), BLUR), 1e-4)) - LO) / (HI - LO), 0, 1)
    im = Image.fromarray((cmap(v)[..., :3] * 255).astype(np.uint8)).resize((P, P), Image.LANCZOS)
    dr = ImageDraw.Draw(im); s = P / NP
    zmid = np.median([e[2] for e in edges])
    for i, j in EDGES:
        far = edges[i][2] > zmid and edges[j][2] > zmid   # edge on the far side of the box: fainter
        dr.line([(edges[i][0]*s, edges[i][1]*s), (edges[j][0]*s, edges[j][1]*s)], fill=(90, 100, 130) if far else (170, 180, 210), width=2)
    return im

def frame(i):
    im = Image.new('RGB', (W, H), (0, 0, 0)); dr = ImageDraw.Draw(im)
    for x, title, fr in [(xs[0], 'With dark matter', A[i]), (xs[1], 'Without dark matter', B[i])]:
        im.paste(panel(fr, meta['edges'][i]), (x, TOP))
        dr.text((x + P/2, TOP - 28), title, font=fT, fill=(238, 241, 248), anchor='ms')
    t = meta['t_gyr'][i]
    dr.text((W/2, TOP + P + 42), f"{t*1000:.0f} million years after the Big Bang" if t < 1 else f"{t:.1f} billion years after the Big Bang",
            font=fS, fill=(238, 241, 248), anchor='ms')
    dr.text((W/2, TOP + P + 74), f"Each box is {side_mly:.0f} million light-years across. Same pattern of starting ripples; brighter = denser than average.",
            font=fC, fill=(150, 158, 180), anchor='ms')
    return im

n = A.shape[0]
order = [0] * fps + list(range(n))
ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(fps),
                       '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '19', '-preset', 'slow',
                       '-movflags', '+faststart', outmp4], stdin=subprocess.PIPE)
for i in order:
    ff.stdin.write(np.asarray(frame(i)).tobytes())
ff.stdin.close(); ff.wait()
frame(n - 1).save(outmp4.replace('.mp4', '_final.png')); frame(n // 3).save(outmp4.replace('.mp4', '_mid.png'))
print('wrote', outmp4, len(order), 'frames')

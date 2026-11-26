"""Side-by-side 2D slice movie from run_box3d.py (SLAB>0): projected density in a slice through the middle of
each box, same log colour scale in both (set from the final with-dark-matter slice). One frame per simulation step
(steps are uniform in sqrt(time), so early epochs already play slower).
Usage: python render_slab2d.py <simdir> <out.mp4> [fps=25]"""
import sys, json, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib

d, outmp4 = sys.argv[1], sys.argv[2]
fps = int(sys.argv[3]) if len(sys.argv) > 3 else 25
meta = json.load(open(f"{d}/meta.json"))
A = np.load(f"{d}/with_dm_slab.npy", mmap_mode='r'); B = np.load(f"{d}/no_dm_slab.npy", mmap_mode='r')
W, H, P, GAP, TOP = 1920, 1080, 840, 60, 110
cmap = matplotlib.colormaps['magma']
fin = np.log10(np.maximum(np.asarray(A[-1], dtype=np.float32), 1e-3))
LO, HI = np.percentile(fin, 5), np.percentile(fin, 99.9)
FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'; FR = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
fT, fS, fC = ImageFont.truetype(FB, 40), ImageFont.truetype(FR, 30), ImageFont.truetype(FR, 20)
MLY = 3.26156 / meta['h']                      # million light-years per Mpc/h
bar_px = P * (100 / MLY) / meta['L']           # 100 million light-years
x0 = (W - 2*P - GAP) // 2; xs = [x0, x0 + P + GAP]

def panel(f):
    v = np.clip((np.log10(np.maximum(np.asarray(f, dtype=np.float32), 1e-3)) - LO) / (HI - LO), 0, 1)
    return Image.fromarray((cmap(v)[..., :3] * 255).astype(np.uint8)).resize((P, P), Image.LANCZOS)

def frame(i):
    im = Image.new('RGB', (W, H), (0, 0, 0)); dr = ImageDraw.Draw(im)
    for x, title, fr in [(xs[0], 'With dark matter', A[i]), (xs[1], 'Without dark matter', B[i])]:
        im.paste(panel(fr), (x, TOP))
        dr.text((x + P/2, TOP - 30), title, font=fT, fill=(238, 241, 248), anchor='ms')
    t = meta['t_steps'][i]
    dr.text((W/2, TOP + P + 48), f"{t*1000:.0f} million years after the Big Bang" if t < 1 else f"{t:.1f} billion years after the Big Bang",
            font=fS, fill=(238, 241, 248), anchor='ms')
    bx = xs[1] + P - bar_px; by = TOP + P + 26
    dr.line([(bx, by), (bx + bar_px, by)], fill=(238, 241, 248), width=3)
    dr.text((bx + bar_px/2, by + 10), '100 million light-years', font=fC, fill=(200, 205, 220), anchor='mt')
    dr.text((W/2, TOP + P + 92), f"A {meta['slab']*MLY:.0f}-million-light-year-thick slice through the middle of each box. "
            "Same pattern of starting ripples; brighter = denser.", font=fC, fill=(150, 158, 180), anchor='ms')
    return im

n = A.shape[0]
order = [0] * fps + list(range(n)) + [n - 1] * (3 * fps)
ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(fps),
                       '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '19', '-preset', 'slow',
                       '-movflags', '+faststart', outmp4], stdin=subprocess.PIPE)
cache = {}
for i in order:
    if i not in cache: cache = {i: np.asarray(frame(i))}
    ff.stdin.write(cache[i].tobytes())
ff.stdin.close(); ff.wait()
frame(n - 1).save(outmp4.replace('.mp4', '_final.png')); frame(n // 3).save(outmp4.replace('.mp4', '_mid.png'))
print('wrote', outmp4, len(order), 'frames')

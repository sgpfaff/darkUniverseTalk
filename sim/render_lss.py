"""Render the with/without dark matter frames (from run_lss.py) into a side-by-side 1080p movie.
Same colour scale in both panels: log10 of projected density / mean.
Usage: python render_lss.py <simdir> <out.mp4> [fps=25]"""
import sys, json, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib

d, outmp4 = sys.argv[1], sys.argv[2]
fps = int(sys.argv[3]) if len(sys.argv) > 3 else 25
meta = json.load(open(f"{d}/meta.json"))
A = np.load(f"{d}/with_dm_frames.npy", mmap_mode='r'); B = np.load(f"{d}/no_dm_frames.npy", mmap_mode='r')
W, H, P, GAP, TOP = 1920, 1080, 840, 60, 110
cmap = matplotlib.colormaps['magma']
LO, HI = -0.7, 1.6   # log10(density/mean) range, from the final with-dark-matter frame
FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'; FR = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
fT, fS, fC = ImageFont.truetype(FB, 40), ImageFont.truetype(FR, 30), ImageFont.truetype(FR, 20)
L_mly = meta['L'] / meta['h'] * 3.26156                 # box side in millions of light-years
bar_px = P * 100 / L_mly                                # 100 million light-years
x0 = (W - 2*P - GAP) // 2; xs = [x0, x0 + P + GAP]

def panel(f):
    v = np.clip((np.log10(np.maximum(f.astype(np.float32), 1e-3)) - LO) / (HI - LO), 0, 1)
    rgb = (cmap(v)[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb).resize((P, P), Image.LANCZOS)

def frame(i):
    im = Image.new('RGB', (W, H), (5, 7, 13)); dr = ImageDraw.Draw(im)
    for x, title, fr in [(xs[0], 'With dark matter', A[i]), (xs[1], 'Without dark matter', B[i])]:
        im.paste(panel(fr), (x, TOP))
        dr.text((x + P/2, TOP - 30), title, font=fT, fill=(238, 241, 248), anchor='ms')
    t = meta['t_gyr'][i]
    label = f"{t*1000:.0f} million years after the Big Bang" if t < 1 else f"{t:.1f} billion years after the Big Bang"
    dr.text((W/2, TOP + P + 48), label, font=fS, fill=(238, 241, 248), anchor='ms')
    bx = xs[1] + P - bar_px; by = TOP + P + 30
    dr.line([(bx, by), (bx + bar_px, by)], fill=(238, 241, 248), width=3)
    dr.text((bx + bar_px/2, by + 12), '100 million light-years', font=fC, fill=(200, 205, 220), anchor='mt')
    dr.text((W/2, TOP + P + 92), "Same pattern of starting ripples; without dark matter they start as small as normal matter's really were. Brighter = denser.",
            font=fC, fill=(150, 158, 180), anchor='ms')
    return im

n = A.shape[0]
# playback time per frame ∝ d(sqrt(t)): early, fast-changing times play slower (~14 s total)
st = np.sqrt(np.array(meta['t_gyr'])); dur = np.diff(st, prepend=st[0]); dur[0] = 0
reps = np.maximum(1, np.round(dur / dur[1:].sum() * 14 * fps)).astype(int); reps[1] = min(reps[1], fps // 3)   # no long freeze on the first late frame (no frames saved between z=49 and z=9)
order = [0] * fps + [i for i in range(n) for _ in range(reps[i])] + [n - 1] * (3 * fps)   # 1 s hold at start, 3 s at the end
ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(fps),
                       '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-preset', 'slow',
                       '-movflags', '+faststart', outmp4], stdin=subprocess.PIPE)
cache = {}
for i in order:
    if i not in cache: cache = {i: np.asarray(frame(i))}
    ff.stdin.write(cache[i].tobytes())
ff.stdin.close(); ff.wait()
frame(n - 1).save(outmp4.replace('.mp4', '_final.png')); frame(0).save(outmp4.replace('.mp4', '_start.png'))
print('wrote', outmp4, len(order), 'frames')

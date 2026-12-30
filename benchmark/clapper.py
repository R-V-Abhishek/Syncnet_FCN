"""True audio-video offset of the AVbook rig: LED onset against beep onset. Usage: clapper.py VIDEO..."""
import subprocess, sys
import numpy as np

for p in sys.argv[1:]:
    W, H = 132, 180
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-vf", f"scale={W}:{H}", "-pix_fmt", "gray", "-f", "rawvideo", "-fps_mode", "passthrough", "-"], capture_output=True, check=True).stdout
    v = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)
    a = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-ac", "1", "-ar", "48000", "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32)
    fps = 120000 / 1001
    peak = v.max(0) - np.median(v, 0)
    led = v.reshape(len(v), -1)[:, np.argsort(peak.ravel())[-8:]].mean(1)
    # a flash is a sharp jump that lasts: 5 dark frames, then at most 2 frames to a much brighter level
    d_ = np.array([led[i + 2:i + 5].min() - led[i - 5:i].max() for i in range(5, len(led) - 5)])
    on = [i + 5 for i in np.flatnonzero(d_ > 0.4 * d_.max()) if led[i + 5] - led[i + 4] > 0.2 * d_.max()]
    on = [f for j, f in enumerate(on) if j == 0 or f - on[j - 1] > 5]
    e = np.sqrt(np.convolve(a ** 2, np.ones(48) / 48, "same")); tone = np.percentile(e, 98)
    d = []
    for f in on:                     # beep onset: quiet before, loud and sustained after, within 100 ms
        c = int(f / fps * 48000); w = e[max(0, c - 4800):c + 4800]
        up = [k for k in np.flatnonzero((w[1:] > 0.3 * tone) & (w[:-1] <= 0.3 * tone))
              if w[max(0, k - 480):k].mean() < 0.1 * tone and np.median(w[k + 48:k + 960]) > 0.4 * tone]
        if up: d.append(1000 * (up[0] - min(c, 4800)) / 48000)
    d = np.array(d)
    print(p.split("/")[-1], "flashes", len(on), "matched to a beep", len(d),
          "beep minus LED ms: median %.1f, range %.1f to %.1f" % (np.median(d), d.min(), d.max()))

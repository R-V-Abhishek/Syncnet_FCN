"""Turn source videos into fixed benchmark items (one .npz per clip).

An item holds one 25-frame test window plus the margins needed to shift the audio
by up to 12 frames and search +-15 frames without ever touching a clip edge.

    uv run python -I prep.py --out DIR --list clips.txt [--shard 0/4] [--babble DIR]
"""
import argparse, json, subprocess, sys, tempfile, warnings
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.signal import medfilt

ROOT = Path(__file__).resolve().parent.parent
warnings.filterwarnings("ignore", message="An output with one or more elements")
sys.path.insert(0, str(ROOT))

FPS, SR, SPF = 25, 16000, 640          # samples per frame
CTX, SEARCH, MAXSHIFT, PAD = 25, 15, 12, 6
VMARGIN = SEARCH                       # video frames kept each side (only the FCN uses them)
AMARGIN = SEARCH + MAXSHIFT + PAD      # audio frames kept each side
MAX_SECONDS = 12
CRF, AAC, FACE_PX, SNR_DB = 40, "24k", 40, 0.0


def ff(*args, data=None):
    p = subprocess.run(["ffmpeg", "-v", "error", "-nostdin" if data is None else "-y", *map(str, args)],
                       input=data, capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr.decode()[-400:])
    return p.stdout


def size(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
                         capture_output=True, text=True, check=True).stdout.strip()
    w, h = out.split("x")[:2]
    return int(w), int(h)


def decode(path, vf=f"fps={FPS}:start_time=0", scale=None, start=0.0):
    """25 fps BGR frames and 16 kHz mono audio on one shared clock that starts at 0."""
    w, h = scale or size(path)
    vf = vf + (f",scale={w}:{h}" if scale else "")
    raw = ff("-ss", start, "-i", path, "-t", MAX_SECONDS, "-vf", vf, "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-")
    video = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    pcm = ff("-ss", start, "-i", path, "-t", MAX_SECONDS, "-vn", "-af", "aresample=async=1:first_pts=0",
             "-ac", 1, "-ar", SR, "-f", "s16le", "-")
    return video, np.frombuffer(pcm, np.int16)


def pick_window(audio, nframes):
    """Audio-only choice: the window with the most speech-like (loud) frames."""
    n = min(nframes, len(audio) // SPF)
    rms = np.sqrt((audio[:n * SPF].reshape(n, SPF).astype(np.float64) ** 2).mean(1)) + 1e-9
    active = rms > 0.1 * np.percentile(rms, 95)
    starts = range(AMARGIN, n - AMARGIN - CTX + 1)
    if len(starts) == 0:
        raise ValueError(f"too short: {n} frames")
    best = max(starts, key=lambda v: (active[v:v + CTX].sum(), rms[v:v + CTX].mean()))
    if rms[best:best + CTX].mean() < 50 or active[best:best + CTX].mean() < 0.5:
        raise ValueError("no speech-level audio")
    return best


def face_boxes(det, frames):
    """Largest face per frame, near the previous one. Raises if faces are often missing."""
    s = min(1.0, 320 / max(frames.shape[1:3]))
    out = []
    for f in frames:
        b = det.detect_faces(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), conf_th=0.8, scales=[s])
        out.append(max(b[:, :4].tolist(), key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if len(b) else None)
    ok = [i for i, b in enumerate(out) if b is not None]
    if len(ok) < 0.9 * len(out):
        raise ValueError(f"face in only {len(ok)}/{len(out)} frames")
    arr = np.array([out[i] for i in ok])
    boxes = np.stack([np.interp(range(len(out)), ok, arr[:, k]) for k in range(4)], 1)
    c = (boxes[:, :2] + boxes[:, 2:]) / 2
    if np.abs(np.diff(c, axis=0)).max() > 0.5 * (boxes[:, 2] - boxes[:, 0]).mean():
        raise ValueError("face jumps: scene cut or second face")
    return boxes


def syncnet_crop(frames, boxes, out=224, cs=0.4):
    """Same crop as crop_video() in run_pipeline.py of joonson/syncnet_python."""
    s = medfilt(np.maximum(boxes[:, 3] - boxes[:, 1], boxes[:, 2] - boxes[:, 0]) / 2, 13)
    y, x = medfilt((boxes[:, 1] + boxes[:, 3]) / 2, 13), medfilt((boxes[:, 0] + boxes[:, 2]) / 2, 13)
    # medfilt zero-pads: restore the ends
    for a, raw in ((s, np.maximum(boxes[:, 3] - boxes[:, 1], boxes[:, 2] - boxes[:, 0]) / 2),
                   (y, (boxes[:, 1] + boxes[:, 3]) / 2), (x, (boxes[:, 0] + boxes[:, 2]) / 2)):
        a[:6], a[-6:] = np.median(raw[:13]), np.median(raw[-13:])
    res = []
    for f, bs, my, mx in zip(frames, s, y, x):
        p = int(bs * (1 + 2 * cs))
        f = np.pad(f, ((p, p), (p, p), (0, 0)), constant_values=110)
        my, mx = my + p, mx + p
        c = f[int(my - bs):int(my + bs * (1 + 2 * cs)), int(mx - bs * (1 + cs)):int(mx + bs * (1 + cs))]
        res.append(cv2.resize(c, (out, out)))
    return np.stack(res)


def tight_crop(frames, boxes, out=96):
    """Tight detector box, as in Wav2Lip preprocessing."""
    res = []
    for f, b in zip(frames, boxes):
        x1, y1, x2, y2 = np.maximum(b, 0).astype(int)
        res.append(cv2.resize(f[y1:y2, x1:x2], (out, out), interpolation=cv2.INTER_AREA))
    return np.stack(res)


def crops(frames, boxes):
    return {"syncnet": syncnet_crop(frames, boxes), "tight": tight_crop(frames, boxes),
            "whole112": np.stack([cv2.resize(f, (112, 112)) for f in frames])}


def add_babble(audio, babble, rng):
    mix = np.zeros(len(audio))
    for i in rng.choice(len(babble), 6, replace=False):
        b = babble[i].astype(np.float64)
        b = np.resize(np.roll(b, rng.integers(len(b))), len(audio))
        mix += b / (b.std() + 1e-9)
    a = audio.astype(np.float64)
    out = a + mix / mix.std() * a.std() * 10 ** (-SNR_DB / 20)
    return (out / max(1.0, np.abs(out).max() / 32767)).astype(np.int16)


def make_item(path, det, babble, out, start=0.0, scale=None):
    v, a = decode(path, scale=scale, start=start)
    w0 = pick_window(a, len(v))
    vs = slice(w0 - VMARGIN, w0 + CTX + VMARGIN)
    as_ = slice((w0 - AMARGIN) * SPF, (w0 + CTX + AMARGIN) * SPF)
    boxes = face_boxes(det, v[vs])
    h, w = v.shape[1:3]
    item = {f"clean_{k}": x for k, x in crops(v[vs], boxes).items()}
    item["clean_audio"] = a[as_]

    item["noise_audio"] = add_babble(a[as_], babble, np.random.default_rng(abs(hash_id(out.stem))))

    r = FACE_PX / (boxes[:, 3] - boxes[:, 1]).mean()
    low = np.stack([cv2.resize(cv2.resize(f, None, fx=r, fy=r, interpolation=cv2.INTER_AREA), (w, h),
                               interpolation=cv2.INTER_LINEAR) for f in v[vs]]) if r < 1 else v[vs]
    item |= {f"lowres_{k}": x for k, x in crops(low, boxes).items()}

    with tempfile.TemporaryDirectory() as t:
        t = f"{t}/c.mp4"
        ff("-y", "-ss", start, "-i", path, "-t", MAX_SECONDS, "-vf",
           f"fps={FPS}:start_time=0" + (f",scale={w}:{h}" if scale else "") + ",pad=ceil(iw/2)*2:ceil(ih/2)*2",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", CRF, "-pix_fmt", "yuv420p",
           "-af", "aresample=async=1:first_pts=0", "-ac", 1, "-ar", SR, "-c:a", "aac", "-b:a", AAC, t)
        cv, ca = decode(t)
    if abs(len(cv) - len(v)) > 1 or len(ca) < as_.stop:
        raise ValueError("compressed copy has a different length")
    item |= {f"compress_{k}": x for k, x in crops(cv[vs][:, :h, :w], boxes).items()}
    item["compress_audio"] = ca[as_]
    item["meta"] = json.dumps({"source": Path(path).name, "start_s": start, "window_frame": int(w0),
                               "face_px": float((boxes[:, 3] - boxes[:, 1]).mean()), "size": [w, h]})
    np.savez(out, **item)


def hash_id(s):
    import hashlib
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", required=True, help="lines of: id<TAB>path[<TAB>start_s[<TAB>WxH]]")
    p.add_argument("--out", required=True)
    p.add_argument("--babble", required=True, help="text file of source videos for babble; not benchmark clips")
    p.add_argument("--shard", default="0/1")
    a = p.parse_args()
    import os
    os.chdir(ROOT)
    from detectors import S3FD, s3fd
    s3fd.PATH_WEIGHT = str(ROOT / "data/bench/weights/sfd_face.pt")
    torch.set_num_threads(2)
    det = S3FD(device="mps" if torch.backends.mps.is_available() else "cpu")
    babble = [decode(l.strip())[1] for l in open(a.babble) if l.strip()]
    i, n = map(int, a.shard.split("/"))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for line in [l.rstrip("\n").split("\t") for l in open(a.list)][i::n]:
        cid, path, start = line[0], line[1], float(line[2]) if len(line) > 2 else 0.0
        scale = tuple(map(int, line[3].split("x"))) if len(line) > 3 else None
        if (out / f"{cid}.npz").exists():
            print("have", cid); continue
        try:
            make_item(path, det, babble, out / f"{cid}.npz", start, scale)
            print("ok", cid, flush=True)
        except (ValueError, RuntimeError) as e:      # counted, never replaced
            print("SKIP", cid, str(e).replace("\n", " "), flush=True)


if __name__ == "__main__":
    main()

"""Score sync models on prepared items.

    uv run python -I bench.py run --items DIR --model syncnet --out results/x.jsonl
    uv run python -I bench.py latency --items DIR
    uv run python -I bench.py report results/*.jsonl

Sign convention: s > 0 means the audio is delayed by s video frames, and every
adapter returns its estimate of that delay, one score per candidate in -15..15.
"""
import argparse, json, sys, time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
MTD = ROOT / "data/bench/third_party/MTDVocaLiST"
SPF, CTX, SEARCH, MAXSHIFT, PAD = 640, 25, 15, 12, 6
AMARGIN = SEARCH + MAXSHIFT + PAD
SHIFTS = list(range(-12, 13, 3))
CONDS = ["clean", "compress", "noise", "lowres"]
CAND = np.arange(-SEARCH, SEARCH + 1)


def views(item, cond, kind):
    """Video crop for a condition. Noise only touches audio, low resolution only video."""
    return item[f"{'clean' if cond == 'noise' else cond}_{kind}"]


def audio(item, cond, s, before, after):
    """Audio frames [-before, CTX+after) around the window after delaying the sound by s frames."""
    a = item[f"{'clean' if cond == 'lowres' else cond}_audio"]
    i = (AMARGIN - before - s) * SPF
    j = (AMARGIN + CTX + after - s) * SPF
    assert i >= 0 and j <= len(a), "window would touch the clip edge"
    return a[i:j]


class SyncNet:
    """Original SyncNet: 21 windows of 5 frames in 25 frames, distances averaged."""
    def __init__(self, dev):
        from SyncNetModel import S
        self.m, self.dev = S(num_layers_in_fc_layers=1024), dev
        self.m.load_state_dict(torch.load(ROOT / "data/bench/weights/syncnet_v2.pt", map_location="cpu", weights_only=True))
        self.m.eval().to(dev)

    def video(self, item, cond):
        v = views(item, cond, "syncnet")[SEARCH:SEARCH + CTX]
        x = torch.from_numpy(v).float().permute(3, 0, 1, 2)
        return self.m.forward_lip(torch.stack([x[:, i:i + 5] for i in range(CTX - 4)]).to(self.dev))

    def score(self, vf, item, cond, s):
        import python_speech_features
        a = audio(item, cond, s, SEARCH, SEARCH + 1)
        c = torch.from_numpy(python_speech_features.mfcc(a, 16000).T).float()
        n = CTX - 4 + 2 * SEARCH
        af = self.m.forward_aud(torch.stack([c[None, :, 4 * i:4 * i + 20] for i in range(n)]).to(self.dev))
        d = torch.stack([torch.nn.functional.pairwise_distance(vf, af[k:k + CTX - 4]).mean() for k in range(len(CAND))])
        return -d.cpu().numpy()


class MTDVocaLiST:
    """MTD-VocaLiST with its own test_stu.py preprocessing (0-255 RGB, no pre-emphasis)."""
    def __init__(self, dev):
        sys.path.insert(0, str(MTD))
        import librosa
        from hparams import hparams as hp
        import models.transformer_encoder_all as enc
        from models.student_thin_200_all import SyncTransformer
        mask = enc.buffered_future_mask           # upstream builds it on the CPU unless CUDA is used
        enc.buffered_future_mask = lambda *t: mask(*t).to(t[0].device)
        self.hp, self.dev, self.m = hp, dev, SyncTransformer(d_model=200)
        ck = torch.load(MTD / "pretrained/pure_MTDVocaLiST.pth", map_location="cpu", weights_only=True)
        self.m.load_state_dict(ck["state_dict"])
        self.m.eval().to(dev)
        self.mel = torch.from_numpy(librosa.filters.mel(sr=16000, n_fft=hp.n_fft, n_mels=80, fmin=hp.fmin, fmax=hp.fmax))

    def video(self, item, cond):
        v = views(item, cond, "tight")[SEARCH:SEARCH + CTX, 48:, :, ::-1].copy()
        x = torch.from_numpy(v).float().permute(0, 3, 1, 2)                       # T,3,48,96
        w = torch.stack([x[i:i + 5] for i in range(CTX - 4)]).to(self.dev)        # 21,5,3,48,96
        return self.m.vid_prenet(w.permute(0, 2, 3, 4, 1).contiguous()).squeeze(2).squeeze(2).permute(2, 0, 1)

    def score(self, vf, item, cond, s):
        hp = self.hp
        a = torch.from_numpy(audio(item, cond, s, SEARCH + 5, SEARCH + 5).astype(np.float32) / 32768)
        spec = torch.stft(a, hp.n_fft, hp.hop_size, hp.win_size, torch.hann_window(hp.win_size), return_complex=True).abs()
        db = 20 * torch.log10(torch.clamp(self.mel @ spec, min=10 ** (hp.min_level_db / 20))) - hp.ref_level_db
        mel = torch.clip(2 * hp.max_abs_value * (db - hp.min_level_db) / -hp.min_level_db - hp.max_abs_value,
                         -hp.max_abs_value, hp.max_abs_value)
        n = CTX - 4 + 2 * SEARCH
        t = [int(80. * ((k + 5) / 25.)) for k in range(n)]
        af = self.m.aud_prenet(torch.stack([mel[None, :, i:i + 16] for i in t]).to(self.dev)).squeeze(2).permute(2, 0, 1)
        w = CTX - 4
        vi = torch.arange(w).repeat_interleave(len(CAND)); ai = vi + torch.arange(len(CAND)).repeat(w)
        out = []
        for v_, a_ in zip(vi.split(256), ai.split(256)):
            V, A = vf[:, v_.to(self.dev)], af[:, a_.to(self.dev)]
            av, va = self.m.av_transformer(A, V, V)[0], self.m.va_transformer(V, A, A)[0]
            o = self.m.mem_transformer(av, va, va)[0].amax(0)
            out.append(self.m.classifier(torch.tanh(self.m.fc(o))).squeeze(-1))
        return torch.cat(out).view(w, len(CAND)).mean(0).cpu().numpy()


class FCN:
    """The project's FCN through its shipped loader. It gets 55 frames of both streams, more than the others."""
    def __init__(self, dev, fixed):
        import contextlib, io
        from detect_sync import load_model
        with contextlib.redirect_stdout(io.StringIO()):
            self.m = load_model(str(ROOT / "checkpoints/syncnet_fcn_epoch2.pth"), 15).fcn_model
        self.m.eval().to(dev)
        self.dev, self.fixed = dev, fixed

    def video(self, item, cond):
        if self.fixed:                                     # face crop, BGR, 0-255 as SyncNet expects
            v = np.stack([cv2.resize(f, (112, 112)) for f in views(item, cond, "syncnet")]).astype(np.float32)
        else:                                              # as shipped: whole frame, RGB, 0-1
            v = views(item, cond, "whole112")[..., ::-1].astype(np.float32) / 255
        return self.m.video_encoder(torch.from_numpy(v.copy()).permute(3, 0, 1, 2)[None].to(self.dev))

    def score(self, vf, item, cond, s):
        import python_speech_features
        c = python_speech_features.mfcc(audio(item, cond, s, SEARCH, SEARCH), 16000, numcep=13)
        af = self.m.audio_encoder(torch.from_numpy(c.T).float()[None, None].to(self.dev))
        t = min(af.shape[2], vf.shape[2])
        return self.m.correlation(vf[:, :, :t], af[:, :, :t]).mean(2)[0].cpu().numpy()


MODELS = {"syncnet": SyncNet, "mtd": MTDVocaLiST, "fcn_shipped": lambda d: FCN(d, False), "fcn_fixed": lambda d: FCN(d, True)}


def load(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


@torch.inference_mode()
def run(a):
    dev = a.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    m = MODELS[a.model](dev)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["clip"], r["cond"]) for r in map(json.loads, open(out))} if out.exists() else set()
    i, n = map(int, a.shard.split("/"))
    with open(out, "a") as f:
        for p in sorted(Path(a.items).glob("*.npz"))[i::n]:
            item = load(p)
            for cond in a.conds.split(","):
                if (p.stem, cond) in done:
                    continue
                vf = m.video(item, cond)
                sc = {s: m.score(vf, item, cond, s) for s in SHIFTS}
                assert all(np.isfinite(x).all() for x in sc.values()), (p, cond)
                f.write(json.dumps({"model": a.model, "clip": p.stem, "cond": cond, "device": dev,
                                    "scores": {s: np.round(x, 5).tolist() for s, x in sc.items()}}) + "\n")
                f.flush()


def predictions(r):
    raw = {int(s): int(CAND[int(np.argmax(x))]) for s, x in r["scores"].items()}
    if r["model"] == "fcn_shipped":     # shipped calibration, then the sign that suits it best (chosen in report)
        return {s: int(round(3 - 0.5 * (o + 15))) for s, o in raw.items()}
    return raw


def score_clip(pred, sign=1):
    e = [sign * (pred[s] - pred[0]) - s for s in SHIFTS if s]
    return np.mean(np.abs(e) <= 1), np.mean(np.abs(e))


def report(a):
    rows = {}
    for f in a.files:
        for r in map(json.loads, open(f)):
            rows.setdefault(r["model"], {}).setdefault(r["cond"], {})[r["clip"]] = r
    clips = set.intersection(*[set(c) for m in rows.values() for c in m.values()])
    if a.exclude:
        lab = json.loads(Path(a.exclude).read_text())
        clips -= {c for v in lab.values() if isinstance(v, list) for c in v}
    clips = sorted(clips)
    print(f"{len(clips)} clips scored by every model\n\n| Model | Condition | Recovered within 1 frame | 95% CI | Mean error (frames) | Unshifted: median, share within 1 of it |\n|---|---|---|---|---|---|")
    rng = np.random.default_rng(0)
    pick = rng.integers(len(clips), size=(2000, len(clips)))
    out = {"clips": len(clips)}
    const = {s: 0 for s in SHIFTS}
    for name in ["constant", *rows]:
        for cond in CONDS:
            if name != "constant" and cond not in rows[name]:
                continue
            preds = [const if name == "constant" else predictions(rows[name][cond][c]) for c in clips]
            best = max(([score_clip(p, g) for p in preds] for g in ((1, -1) if name == "fcn_shipped" else (1,))),
                       key=lambda x: np.mean([y[0] for y in x]))
            acc, err = np.array(best).T
            lo, hi = np.percentile(acc[pick].mean(1), [2.5, 97.5])
            z = np.array([p[0] for p in preds]); md = np.median(z)
            out[f"{name}/{cond}"] = {"acc": acc.mean(), "lo": lo, "hi": hi, "mae": err.mean(), "zero_median": md,
                                     "zero_within1": float(np.mean(np.abs(z - md) <= 1))}
            print(f"| {name} | {cond} | {acc.mean():.1%} | {lo:.1%} to {hi:.1%} | {err.mean():.2f} | {md:+.0f}, {np.mean(np.abs(z - md) <= 1):.0%} |")
    sign = {n: 1 for n in rows}
    if "fcn_shipped" in rows:       # one sign for the whole model, the one that suits its clean clips
        P = [predictions(rows["fcn_shipped"]["clean"][c]) for c in clips]
        sign["fcn_shipped"] = max((1, -1), key=lambda g: np.mean([score_clip(p, g)[0] for p in P]))
    print("\nDrop from clean, in points, paired by clip (95% CI):")
    for name in rows:
        A = {c: np.array([score_clip(predictions(rows[name][c][k]), sign[name])[0] for k in clips])
             for c in CONDS if c in rows[name]}
        for c in CONDS[1:]:
            d = 100 * (A["clean"] - A[c]); lo, hi = np.percentile(d[pick].mean(1), [2.5, 97.5])
            out[f"{name}/{c}"]["drop"] = [d.mean(), lo, hi]
            print(f"  {name:12} {c:9} {d.mean():5.1f} ({lo:.1f} to {hi:.1f})")
    print("\nShare recovered on clean clips, by shift:")
    for name in rows:
        P = [predictions(rows[name]["clean"][c]) for c in clips]
        print(f"  {name:12}", " ".join(f"{s:+d}:{np.mean([abs(sign[name] * (p[s] - p[0]) - s) <= 1 for p in P]):.0%}" for s in SHIFTS if s))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


@torch.inference_mode()
def latency(a):
    """One CPU thread: full +-15 search on one second of video, face detection apart."""
    import resource
    torch.set_num_threads(1); cv2.setNumThreads(1)
    items = [load(p) for p in sorted(Path(a.items).glob("*.npz"))[:3]]
    m = MODELS[a.model]("cpu")
    params = sum(p.numel() for p in m.m.parameters())
    m.score(m.video(items[0], "clean"), items[0], "clean", 0)
    ts = []
    for _ in range(a.repeats):
        for it in items:
            t = time.perf_counter(); m.score(m.video(it, "clean"), it, "clean", 0); ts.append(time.perf_counter() - t)
    secs = (55 if a.model.startswith("fcn") else CTX) / 25
    print(json.dumps({"model": a.model, "params": params, "cpu_s_per_window": round(float(np.median(ts)), 3),
                      "cpu_s_per_video_s": round(float(np.median(ts)) / secs, 3),
                      "min": round(min(ts), 3), "max": round(max(ts), 3),
                      "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)}))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--items", required=True); r.add_argument("--model", choices=MODELS, required=True)
    r.add_argument("--out", required=True); r.add_argument("--device"); r.add_argument("--shard", default="0/1")
    r.add_argument("--conds", default=",".join(CONDS)); r.set_defaults(fn=run)
    l = sp.add_parser("latency"); l.add_argument("--items", required=True); l.add_argument("--model", choices=MODELS, required=True)
    l.add_argument("--repeats", type=int, default=3); l.set_defaults(fn=latency)
    q = sp.add_parser("report"); q.add_argument("files", nargs="+"); q.add_argument("--json"); q.add_argument("--exclude", help="clip-labels.json: leave these clips out"); q.set_defaults(fn=report)
    a = p.parse_args(); a.fn(a)

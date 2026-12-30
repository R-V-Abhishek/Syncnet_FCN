"""Sanity checks on development clips: harness geometry, adapters against the authors' code, CPU against GPU.

    uv run python -I check.py DEV_ITEMS_DIR MODEL
"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import bench as B

items = {p.stem: B.load(p) for p in sorted(Path(sys.argv[1]).glob("*.npz"))}
name = sys.argv[2]
it = items["dev_example"]
with torch.inference_mode():
    # shifting is sample-exact and never leaves the clip
    a0 = B.audio(it, "clean", 0, 15, 15)
    for s in B.SHIFTS:
        a = B.audio(it, "clean", s, 15, 15)
        assert len(a) == len(a0)
        if s > 0: assert np.array_equal(a[s * B.SPF:], a0[:-s * B.SPF])
        if s < 0: assert np.array_equal(a[:s * B.SPF], a0[-s * B.SPF:])
    c, g = B.MODELS[name]("cpu"), B.MODELS[name]("mps")
    for n, item in items.items():
        for s in (0, 6):
            x, y = (m.score(m.video(item, "clean"), item, "clean", s) for m in (c, g))
            print(name, n, s, "argmax cpu/mps", x.argmax() - 15, y.argmax() - 15, "max diff %.1e" % np.abs(x - y).max(), "range %.2f" % np.ptp(x))
            assert x.argmax() == y.argmax()
    if name == "mtd":
        # the authors' forward() on the same windows must equal the split version
        vf = c.video(it, "clean"); fast = c.score(vf, it, "clean", 0)
        v = torch.from_numpy(B.views(it, "clean", "tight")[15:40, 48:, :, ::-1].copy()).float().permute(0, 3, 1, 2)
        grabbed = []
        prenet = c.m.aud_prenet.forward
        c.m.aud_prenet.forward = lambda x: (grabbed.append(x), prenet(x))[1]
        c.score(vf, it, "clean", 0); c.m.aud_prenet.forward = prenet
        mel = grabbed[0]; j = int(fast.argmax())
        ref = [np.mean([c.m(v[i:i + 5].reshape(1, 15, 48, 96), mel[i + k][None])[0].item() for i in range(21)]) for k in (j, 0, 30)]
        print("authors' forward vs split", np.round(ref, 4), np.round(fast[[j, 0, 30]], 4)); assert np.allclose(ref, fast[[j, 0, 30]], atol=1e-3)
print(name, "all checks passed")

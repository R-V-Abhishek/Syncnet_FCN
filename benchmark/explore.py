"""Exploratory, added after seeing the results: how much do clips whose own offset leaves the search range cost?

Each clip's own offset is taken as the most common (prediction - shift) over all 9 shifts and both SyncNet and MTD on
the clean copy; shifts that would push it outside +-15 are then left out. This is generous to the models.
"""
import collections, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as B
D = B.ROOT / "data/bench/out_th"
P = {}
for f in D.glob("*.jsonl"):
    for r in map(json.loads, open(f)): P[r["model"], r["cond"], r["clip"]] = B.predictions(r)
lab = json.loads((B.ROOT / "experiments/001/clip-labels.json").read_text())
bad = {c for v in lab.values() if isinstance(v, list) for c in v}
clips = sorted({k[2] for k in P} - bad)
own, votes = {}, {}
for c in clips:
    n = collections.Counter(p[s] - s for m in ("syncnet", "mtd") for p in [P[m, "clean", c]] for s in B.SHIFTS)
    own[c], votes[c] = n.most_common(1)[0]
print("talking clips", len(clips), "| own offset supported by at least 9 of 18 votes:", sum(v >= 9 for v in votes.values()))
print("own offset beyond 3 frames:", sum(abs(o) > 3 for o in own.values()), "| beyond 15:", sum(abs(o) > 15 for o in own.values()))
print("own offsets:", sorted(collections.Counter(own.values()).items()))
rng = np.random.default_rng(0)
for m in ("syncnet", "mtd", "fcn_fixed"):
    for cond in B.CONDS:
        a = []
        for c in clips:
            ss = [s for s in B.SHIFTS if abs(own[c] + s) <= 14]
            if ss: a.append(np.mean([abs(P[m, cond, c][s] - own[c] - s) <= 1 for s in ss]))
        a = np.array(a); b = a[rng.integers(len(a), size=(2000, len(a)))].mean(1)
        print(f"{m:10} {cond:9} {a.mean():.1%} ({np.percentile(b, 2.5):.1%} to {np.percentile(b, 97.5):.1%}) on {len(a)} clips")

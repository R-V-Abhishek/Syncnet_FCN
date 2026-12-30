"""Re-save old-format weights so they load with weights_only=True. Refuses pickles that import anything unexpected."""
import pickletools, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
OK = {"torch._utils _rebuild_tensor", "torch._utils _rebuild_tensor_v2", "collections OrderedDict", "torch FloatStorage",
      "torch LongStorage", "torch._utils _rebuild_parameter"}
out = ROOT / "data/bench/weights"; out.mkdir(parents=True, exist_ok=True)
for src in ("detectors/s3fd/weights/sfd_face.pth", "data/syncnet_v2.model"):
    p = ROOT / src
    try:
        sd = torch.load(p, map_location="cpu", weights_only=True)
    except Exception:
        found = set()
        with open(p, "rb") as f:
            for _ in range(4):                      # magic, protocol, sys info, object
                for op, arg, _ in pickletools.genops(f):
                    if op.name == "GLOBAL": found.add(arg)
                    if op.name == "STACK_GLOBAL": found.add("STACK_GLOBAL")
        print(src, "imports", found)
        if found - OK: sys.exit(f"unexpected imports: {found - OK}")
        sd = torch.load(p, map_location="cpu", weights_only=False)
    torch.save(dict(sd), out / (p.stem + ".pt")); print("saved", out / (p.stem + ".pt"), len(sd))

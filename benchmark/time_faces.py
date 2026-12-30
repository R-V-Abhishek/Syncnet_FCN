"""Face detection cost on one CPU thread, at the frame size prep.py uses (longest side 320)."""
import json, os, sys, time
from pathlib import Path
import cv2, numpy as np, torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from detectors import S3FD, s3fd
s3fd.PATH_WEIGHT = str(ROOT / "data/bench/weights/sfd_face.pt")
torch.set_num_threads(1); cv2.setNumThreads(1)
d = S3FD(device="cpu"); cap = cv2.VideoCapture("data/bench/dev/videoplayback.mp4"); t = []
for i in range(12):
    f = cap.read()[1]; a = time.perf_counter(); d.detect_faces(f, conf_th=0.8, scales=[320 / max(f.shape[:2])]); t.append(time.perf_counter() - a)
print(json.dumps({"model": "face detection (S3FD)", "params": sum(p.numel() for p in d.net.parameters()), "cpu_s_per_frame": round(float(np.median(t[2:])), 3), "cpu_s_per_video_s": round(float(np.median(t[2:])) * 25, 2)}))

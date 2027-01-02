"""YOLO in its own Python (torch lives in a different venv than ROS): image path in, JSON detections out, one per line.

Full-size masks go to an .npz next to the image."""
import json
import sys
from pathlib import Path

import numpy as np

from ultralytics import YOLO

model = YOLO(sys.argv[1])
print("READY", flush=True)
for line in sys.stdin:
    r = model.predict(line.strip(), imgsz=640, conf=0.20, verbose=False, retina_masks=True)[0]
    dets = [
        {"cls_name": model.names[int(b.cls)], "conf": round(float(b.conf), 4), "xyxy": [round(float(v), 1) for v in b.xyxy[0]]}
        for b in r.boxes
    ]
    masks = [] if r.masks is None else r.masks.data.cpu().numpy().astype("uint8")
    np.savez_compressed(Path(line.strip()).with_suffix(".npz"), **{f"m{i}": m for i, m in enumerate(masks)})
    print("DET " + json.dumps(dets), flush=True)

"""Side-by-side qualitative panels for the presentation: ground-truth boxes (left) and the
model's panoptic prediction (right: river/road as translucent fill, each thing instance as a
filled mask with its class and score). Same color per class in both panels.

Usage (repo root, Windows):
    .venv\\Scripts\\python scripts\\pred_examples.py --checkpoint <epoch_150.pt> --data ..\\datos_nuevo_lau_hud ^
        --split test --frames NAME1 NAME2 ... --out <dir>
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from panoptic_mining.data.torch_dataset import DEFAULT_CLASS_SPLIT  # noqa: E402
from panoptic_mining.inference import load_image_like_training, load_model  # noqa: E402

# RGB, one per class (label ids 0 vehicle, 1 building, 2 road, 3 river, 4 SDZI, 5 machinery)
COL = {0: (255, 230, 0), 1: (0, 229, 255), 2: (255, 255, 255), 3: (41, 98, 255), 4: (158, 158, 158), 5: (255, 23, 68)}
THING_ID = {"vehicle": 0, "building": 1, "machinery": 5}
STUFF_ID = {"river": 3, "road": 2}
NAME = {0: "vehiculo", 1: "edificacion", 5: "maquinaria"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--score", type=float, default=0.3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    model = load_model(a.checkpoint, device=a.device)
    stuff_names = DEFAULT_CLASS_SPLIT.stuff_class_names
    for name in a.frames:
        img_path = next((a.data / a.split / "images").glob(f"{name}.*"))
        bgr = cv2.imread(str(img_path)); H, W = bgr.shape[:2]; rgb = bgr[..., ::-1].astype(float)
        tensor, _ = load_image_like_training(img_path, model.image_size)
        with torch.no_grad():
            out = model(tensor.to(a.device))
            stuff = F.interpolate(out.stuff_logits, size=(H, W), mode="bilinear", align_corners=False)[0].argmax(0).cpu().numpy()
            color = np.zeros_like(rgb); alpha = np.zeros((H, W))
            for k, nm in enumerate(stuff_names):
                if nm in STUFF_ID:
                    color[stuff == k] = COL[STUFF_ID[nm]]; alpha[stuff == k] = 0.45
            tags = []
            for nm, ti in DEFAULT_CLASS_SPLIT.thing_index.items():
                kept = []
                for score, m in model.decode_instances(out, ti, top_k=100, score_threshold=a.score):
                    m = F.interpolate(m[None, None].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy() > 0.5
                    if m.sum() < 20 or any((m & k).sum() / max((m | k).sum(), 1) > 0.5 for k in kept):
                        continue
                    kept.append(m); c = THING_ID[nm]
                    color[m] = COL[c]; alpha[m] = 0.7
                    ys, xs = np.nonzero(m); tags.append((int(xs.min()), int(ys.min()), f"{NAME[c]} {float(score):.2f}", COL[c]))
        pred = (rgb * (1 - alpha[..., None]) + color * alpha[..., None]).astype(np.uint8)[..., ::-1].copy()
        for x, y, t, c in tags:
            cv2.putText(pred, t, (x, max(30, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 24, 28), 6, cv2.LINE_AA)
            cv2.putText(pred, t, (x, max(30, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, c[::-1], 2, cv2.LINE_AA)
        gt = bgr.copy()
        lab = a.data / a.split / "labels" / f"{name}.txt"
        for line in lab.read_text().splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            c, x, y, w, h = int(p[0]), *map(float, p[1:5])
            cv2.rectangle(gt, (int((x - w / 2) * W), int((y - h / 2) * H)), (int((x + w / 2) * W), int((y + h / 2) * H)), COL[c][::-1], 6)
        panel = np.concatenate([cv2.resize(gt, (960, 540)), np.full((540, 16, 3), 251, np.uint8), cv2.resize(pred, (960, 540))], 1)
        cv2.imwrite(str(a.out / f"pred_{name}.jpg"), panel, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("written", a.out / f"pred_{name}.jpg", len(tags), "instances")


if __name__ == "__main__":
    main()

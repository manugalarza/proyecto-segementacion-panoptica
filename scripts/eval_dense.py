"""Panoptic evaluation against the hand-made dense masks (anotacion_densa_test_s1_0).

Ground truth: PNG masks from annotate_semantic.py, gt_manual ids
  0 vehicle, 1 building, 2 road, 3 river, 4 SDZI, 5 background, 6 machinery, 255 unlabeled.
SDZI and unlabeled pixels are ignored everywhere. GT segments:
  stuff (road, river)  one segment per class and frame
  things               connected components of each thing class (>= --min-area px).
  Touching objects of the same class become one GT instance (semantic masks have no ids).

Methods (each NAME may end in @sN; names that differ only in the seed are averaged):
  --checkpoint NAME=PATH   Panoptic FCN: stuff argmax + thing instances (decode_instances,
                           score >= --thing-score), things painted over stuff by score.
  --sam-gt-boxes DIR       SAM run on the ground-truth boxes of each frame (YOLO txt named by
                           out_name): quality of the training pseudo-labels on the test frames.
  --yolo NAME=DIR          [curiosity] YOLO boxes (conf >= --conf, SDZI dropped) -> SAM masks.
                           Also scores the same boxes as filled rectangles (NAME_box).
  --hybrid PANOPTIC_NAME   [curiosity] things from every --yolo source (+SAM) and stuff (road,
                           river) from that Panoptic FCN checkpoint.

Metrics per class: pixel IoU (pooled over frames) and PQ = SQ x RQ (Kirillov et al. 2019):
segments match when IoU > 0.5; SQ = mean IoU of matches; RQ = TP / (TP + FP/2 + FN/2).
Predicted stuff regions smaller than --min-stuff-frac of the frame are dropped (spurious specks).
Ignored pixels are removed from both sides before computing IoU; a predicted segment that is
mostly (>50 %) ignored pixels is not counted as a false positive.

Usage (repo root, Windows) -- thesis run:
    .venv\\Scripts\\python scripts\\eval_dense.py --dense ..\\anotacion_densa_test_s1_0 ^
        --checkpoint r50coco@s0=..\\checkpoints_nuevo_lau_hud\\resnet50_coco_aug\\epoch_150.pt ^
        --checkpoint r50coco@s1=..\\checkpoints_nuevo_lau_hud\\resnet50_coco_aug_s1\\epoch_150.pt ^
        --checkpoint r50coco@s2=..\\checkpoints_nuevo_lau_hud\\resnet50_coco_aug_s2\\epoch_150.pt ^
        --sam-gt-boxes ..\\datos_nuevo_lau_hud\\test\\labels --out ..\\resultados_densa --device cuda
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from panoptic_mining.data.torch_dataset import DEFAULT_CLASS_SPLIT  # noqa: E402
from panoptic_mining.inference import load_image_like_training, load_model  # noqa: E402

NAMES = {0: "vehicle", 1: "building", 2: "road", 3: "river", 6: "machinery"}
THINGS, STUFF = (0, 1, 6), (2, 3)
YOLO2GT = {0: 0, 1: 1, 2: 2, 3: 3, 5: 6}          # 6-class YOLO ids -> gt_manual ids (SDZI dropped)
THING2GT = {"vehicle": 0, "building": 1, "machinery": 6}
STUFF2GT = {"river": 3, "road": 2}
COL = {0: (0, 230, 255), 1: (255, 229, 0), 2: (255, 0, 190), 3: (255, 98, 41), 6: (68, 23, 255)}  # BGR; road violet


# ---------------------------------------------------------------- segments
def compose(h, w, stuff: dict, things: list, min_area: int, stuff_min: int = 1):
    """stuff {cls: mask}, things [(cls, mask, score)] -> list of (cls, mask) non-overlapping segments.
    Stuff is painted first (river, then road); things on top in ascending score."""
    seg = np.zeros((h, w), np.int32)
    info = {}
    nid = 1
    for c in (3, 2):
        if c in stuff:
            seg[stuff[c]] = nid; info[nid] = c; nid += 1
    for c, m, s in sorted(things, key=lambda t: t[2]):
        seg[m] = nid; info[nid] = c; nid += 1
    out = []
    for i, c in info.items():
        m = seg == i
        if m.sum() >= (min_area if c in THINGS else stuff_min):
            out.append((c, m))
    return out


def gt_segments(gt, min_area):
    out = []
    for c in STUFF:
        m = gt == c
        if m.any():
            out.append((c, m))
    for c in THINGS:
        n, lab = cv2.connectedComponents((gt == c).astype(np.uint8), connectivity=8)
        for k in range(1, n):
            m = lab == k
            if m.sum() >= min_area:
                out.append((c, m))
    return out


class Scorer:
    def __init__(self):
        self.inter = defaultdict(int); self.union = defaultdict(int)
        self.tp = defaultdict(int); self.fp = defaultdict(int); self.fn = defaultdict(int); self.iou_sum = defaultdict(float)

    def add(self, gt_segs, pred_segs, valid):
        sem_g = np.full(valid.shape, -1, np.int16); sem_p = np.full(valid.shape, -1, np.int16)
        for c, m in gt_segs: sem_g[m] = c
        for c, m in pred_segs: sem_p[m] = c
        for c in NAMES:
            g, p = (sem_g == c) & valid, (sem_p == c) & valid
            self.inter[c] += int((g & p).sum()); self.union[c] += int((g | p).sum())
        for c in NAMES:
            G = [m & valid for cc, m in gt_segs if cc == c]
            P = [(m & valid, m.sum()) for cc, m in pred_segs if cc == c]
            used = set()
            for pm, full in P:
                best, bi = 0.0, None
                for gi, gm in enumerate(G):
                    if gi in used:
                        continue
                    i = (pm & gm).sum()
                    if i == 0:
                        continue
                    iou = i / (pm | gm).sum()
                    if iou > best:
                        best, bi = iou, gi
                if best > 0.5:
                    used.add(bi); self.tp[c] += 1; self.iou_sum[c] += best
                elif pm.sum() >= 0.5 * full:      # mostly ignored pixels -> not a false positive
                    self.fp[c] += 1
            self.fn[c] += len(G) - len(used)

    def result(self):
        r = {}
        for c, n in NAMES.items():
            tp, fp, fn = self.tp[c], self.fp[c], self.fn[c]
            den = tp + 0.5 * fp + 0.5 * fn
            r[n] = {"IoU": self.inter[c] / self.union[c] if self.union[c] else None,
                    "PQ": self.iou_sum[c] / den if den else None,
                    "SQ": self.iou_sum[c] / tp if tp else None,
                    "RQ": tp / den if den else None, "TP": tp, "FP": fp, "FN": fn}
        return r


# ---------------------------------------------------------------- predictions
def panoptic_pred(model, img_path, h, w, thr, device):
    tensor, _ = load_image_like_training(img_path, model.image_size)
    with torch.no_grad():
        out = model(tensor.to(device))
        stuff_map = F.interpolate(out.stuff_logits, size=(h, w), mode="bilinear", align_corners=False)[0].argmax(0).cpu().numpy()
        stuff = {STUFF2GT[n]: stuff_map == i for i, n in enumerate(DEFAULT_CLASS_SPLIT.stuff_class_names) if n in STUFF2GT}
        things = []
        for n, ti in DEFAULT_CLASS_SPLIT.thing_index.items():
            for score, m in model.decode_instances(out, ti, top_k=100, score_threshold=thr):
                m = F.interpolate(m[None, None].float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0].cpu().numpy() > 0.5
                things.append((THING2GT[n], m, float(score)))
    return stuff, things


def read_boxes(path, w, h, conf=None):
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) < 5 or int(p[0]) not in YOLO2GT:
            continue
        s = float(p[5]) if len(p) > 5 else 1.0
        if conf is not None and s < conf:
            continue
        xc, yc, bw, bh = map(float, p[1:5])
        out.append((YOLO2GT[int(p[0])], [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h], s))
    return out


def sam_masks(sam, rgb, boxes, device):
    if not boxes:
        return []
    h, w = rgb.shape[:2]
    res = sam(rgb, bboxes=[b for _, b, _ in boxes], device=device, verbose=False)[0]
    if res.masks is None:
        return []
    data = res.masks.data.cpu().numpy() > 0.5
    return [(c, cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool), s)
            for (c, _, s), m in zip(boxes, data)]


def rect_masks(boxes, h, w):
    out = []
    for c, (x0, y0, x1, y1), s in boxes:
        m = np.zeros((h, w), bool); m[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)] = True
        out.append((c, m, s))
    return out


def split(items):
    """[(cls, mask, score)] -> stuff {cls: union mask}, things list."""
    stuff, things = {}, []
    for c, m, s in items:
        if c in STUFF:
            stuff[c] = stuff.get(c, np.zeros_like(m)) | m
        else:
            things.append((c, m, s))
    return stuff, things


def overlay(bgr, segs):
    out = bgr.astype(float)
    for c, m in segs:
        out[m] = out[m] * 0.3 + np.array(COL[c]) * 0.7
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, COL[c] if c in STUFF else (20, 20, 20), 3)
    return out.astype(np.uint8)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", required=True, type=Path, help="Folder with images/, masks/, seleccion.csv")
    ap.add_argument("--checkpoint", action="append", default=[], help="NAME=PATH (Panoptic FCN)")
    ap.add_argument("--sam-gt-boxes", type=Path, default=None, help="GT YOLO labels dir (named by out_name)")
    ap.add_argument("--yolo", action="append", default=[], help="NAME=DIR of YOLO txt with confidence [curiosity]")
    ap.add_argument("--hybrid", default=None, help="Panoptic NAME whose stuff is combined with YOLO+SAM things [curiosity]")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--thing-score", type=float, default=0.3)
    ap.add_argument("--min-area", type=int, default=20)
    ap.add_argument("--min-stuff-frac", type=float, default=0.01,
                    help="Predicted stuff segments smaller than this fraction of the frame are dropped (as COCO PQ does with small stuff)")
    ap.add_argument("--sam", default="sam_b.pt")
    ap.add_argument("--panels", type=int, default=8, help="Frames with a side-by-side panel")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    sel = {r["nombre_frame"]: r["out_name"] for r in csv.DictReader(open(a.dense / "seleccion.csv", encoding="utf-8-sig"))}
    masks = sorted((a.dense / "masks").glob("*.png"))
    print(f"{len(masks)} frames with a hand-made mask")
    models = {}
    for item in a.checkpoint:
        n, _, p = item.partition("=")
        models[n] = load_model(p, device=a.device)
    yolos = [(n, Path(d)) for n, _, d in (x.partition("=") for x in a.yolo)]
    sam = None
    if a.sam_gt_boxes or yolos:
        from ultralytics import SAM
        sam = SAM(a.sam)

    scorers = defaultdict(Scorer)
    for k, mp in enumerate(masks):
        name = mp.stem
        img_path = next((a.dense / "images").glob(f"{name}.*"))
        bgr = cv2.imread(str(img_path)); h, w = bgr.shape[:2]; rgb = bgr[..., ::-1].copy()
        gt = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
        valid = (gt != 255) & (gt != 4)
        smin = int(a.min_stuff_frac * h * w)
        gsegs = gt_segments(np.where(valid, gt, 5), a.min_area)
        preds = {}
        pan_stuff = {}
        for n, model in models.items():
            st, th = panoptic_pred(model, img_path, h, w, a.thing_score, a.device)
            pan_stuff[n] = st
            preds[n] = compose(h, w, st, th, a.min_area, smin)
        if a.sam_gt_boxes:
            boxes = read_boxes(a.sam_gt_boxes / f"{sel.get(name, name)}.txt", w, h)
            boxes = [(c, b, -((b[2] - b[0]) * (b[3] - b[1]))) for c, b, _ in boxes]   # small boxes painted last
            preds["sam_gt_boxes"] = compose(h, w, *split(sam_masks(sam, rgb, boxes, a.device)), a.min_area, smin)
        for n, d in yolos:
            boxes = read_boxes(d / f"{sel.get(name, name)}.txt", w, h, a.conf)
            ys = sam_masks(sam, rgb, boxes, a.device)
            preds[f"{n.split('@')[0]}_sam" + (f"@{n.split('@')[1]}" if "@" in n else "")] = compose(h, w, *split(ys), a.min_area, smin)
            preds[f"{n.split('@')[0]}_box" + (f"@{n.split('@')[1]}" if "@" in n else "")] = compose(h, w, *split(rect_masks(boxes, h, w)), a.min_area, smin)
            if a.hybrid in pan_stuff:
                _, things = split(ys)
                preds[f"hybrid_{n.split('@')[0]}" + (f"@{n.split('@')[1]}" if "@" in n else "")] = compose(h, w, pan_stuff[a.hybrid], things, a.min_area, smin)
        for n, segs in preds.items():
            scorers[n].add(gsegs, segs, valid)
        if k < a.panels:
            shown = ["manual"] + [n for n in preds if "@" not in n or n.endswith("@s0")]
            tiles = [overlay(bgr, gsegs)] + [overlay(bgr, preds[n]) for n in shown[1:]]
            tiles = [cv2.resize(t, (480, 270)) for t in tiles]
            for t, label in zip(tiles, shown):
                cv2.putText(t, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(t, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(str(a.out / f"panel_{name}.jpg"), np.concatenate(tiles, 1), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"  {k + 1}/{len(masks)} {name}")

    results = {n: s.result() for n, s in scorers.items()}
    (a.out / "dense_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    groups = defaultdict(list)
    for n in results:
        groups[n.split("@")[0]].append(n)

    def cell(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return "  n/a"
        return f"{vals[0]:.2f}" if len(vals) == 1 else f"{statistics.mean(vals):.2f}+-{statistics.stdev(vals):.2f}"

    rows = []
    for metric in ("IoU", "PQ", "SQ", "RQ"):
        print(f"\n{metric:<20}" + "".join(f"{NAMES[c]:>14}" for c in NAMES))
        for g, ns in groups.items():
            cells = [cell([results[n][NAMES[c]][metric] for n in ns]) for c in NAMES]
            print(f"{g:<20}" + "".join(f"{x:>14}" for x in cells))
            rows.append([metric, g, len(ns)] + cells)
    print("\nCounts (first seed of each group): TP/FP/FN")
    for g, ns in groups.items():
        r = results[ns[0]]
        print(f"{g:<20}" + "".join(f"{r[NAMES[c]]['TP']}/{r[NAMES[c]]['FP']}/{r[NAMES[c]]['FN']:<6}".rjust(14) for c in NAMES))
    with open(a.out / "dense_table.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh); wr.writerow(["metric", "method", "n_seeds"] + [NAMES[c] for c in NAMES]); wr.writerows(rows)
    print(f"\nWritten: {a.out}")


if __name__ == "__main__":
    main()

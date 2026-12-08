"""Converts Jorge's YOLO test predictions (predictions.parquet, boxes in 640x640 letterboxed
validator-input pixels) to YOLO txt files "cls xc yc w h conf" normalized to the original frame,
one file per frame named by our dataset stem (out_name), matched by content_id.

Ultralytics val with imgsz=640, rect=False letterboxes a 16:9 frame to 640x360 centred in
640x640 (140 px pad top and bottom), so x_n = x/640 and y_n = (y - pad)/(640*h/w).

Usage:
    python scripts/yolo_parquet_to_txt.py --parquet <predictions.parquet> --records <records.csv> \
        --manifest ../datos_nuevo_lau_hud/manifest.csv --images ../datos_nuevo_lau_hud/test/images --out <dir>
"""
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True, type=Path)
    ap.add_argument("--records", required=True, type=Path, help="common-test/records.csv (frame_id -> content_id)")
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    d = pd.read_parquet(a.parquet)
    assert (d.coordinates == "validator_input_pixels_xyxy").all()
    m = pd.read_csv(a.manifest, encoding="utf-8-sig")
    m = m[m.split == "test"].drop_duplicates("content_id").set_index("content_id")
    fid2cid = pd.read_csv(a.records).set_index("frame_id").content_id
    a.out.mkdir(parents=True, exist_ok=True)
    frames = 0
    for fid, g in d.groupby("frame_id"):
        stem = m.loc[fid2cid[fid], "out_name"]
        w, h = Image.open(a.images / f"{stem}.jpg").size
        S = int(g.input_width.iloc[0])
        r = S / max(w, h)
        nw, nh = w * r, h * r
        px, py = (S - nw) / 2, (S - nh) / 2
        lines = []
        for _, b in g.iterrows():
            x0 = min(max((b.x1 - px) / nw, 0), 1); x1 = min(max((b.x2 - px) / nw, 0), 1)
            y0 = min(max((b.y1 - py) / nh, 0), 1); y1 = min(max((b.y2 - py) / nh, 0), 1)
            if x1 <= x0 or y1 <= y0:
                continue
            lines.append(f"{int(b.class_id)} {(x0+x1)/2:.6f} {(y0+y1)/2:.6f} {x1-x0:.6f} {y1-y0:.6f} {b.confidence:.5f}")
        (a.out / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        frames += 1
    print(f"{a.parquet}: {len(d)} boxes, {frames} frames with detections -> {a.out}")


if __name__ == "__main__":
    main()

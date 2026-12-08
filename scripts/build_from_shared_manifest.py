"""Build a training dataset from the team's shared manifest (Jorge, FLIR_Split_Unico_Equipo_20261116).

Split assignment comes only from the shared manifest views:
  * APLICAR_MANUELA_PANOPTICO.csv: the 1459 panoptic identities (out_name -> shared_split). Images and
    labels are copied from an already built dataset that holds every out_name (datos_hist_s1_0:
    datos_v2 labels + machinery review, boxes clipped to the border). Its old split is ignored.
  * APLICAR_LAURA_HUD_Y_SIN_HUD.csv (optional): only the LAURA_ONLY identities are added (the other
    Lau frames are the same content as panoptic identities already included). Labels are Manuela's
    6-class correction of Lau's labels (lau_6clases), NOT the merged machinery_and_SDZI class 4.
Quarantine is never copied. Writes <split>/images, <split>/labels, dataset.yaml (6 classes) and
manifest.csv (out_name, split, content_id, label_source, src_image) for eval_detection.py.
"""
import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

NAMES = ["vehicle", "building", "road", "river", "SDZI", "machinery"]
SPLITS = ("train", "val", "test")


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manuela-csv", required=True, type=Path)
    ap.add_argument("--source-dataset", required=True, type=Path, help="Built dataset holding every out_name.")
    ap.add_argument("--lau-csv", type=Path)
    ap.add_argument("--lau-images", type=Path)
    ap.add_argument("--lau-labels", type=Path)
    ap.add_argument("--lau-tag", default="lau")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"output exists and is not empty: {a.out}")

    src_img, src_lab = {}, {}
    for s in SPLITS:
        for p in (a.source_dataset / s / "images").iterdir():
            src_img[p.stem] = p
        for p in (a.source_dataset / s / "labels").glob("*.txt"):
            src_lab[p.stem] = p
    src_rows = {r["out_name"]: r for r in read(a.source_dataset / "manifest.csv")}

    for s in SPLITS:
        (a.out / s / "images").mkdir(parents=True)
        (a.out / s / "labels").mkdir(parents=True)
    rows, counts = [], Counter()

    def add(name, split, img, lab_text, cid, source):
        shutil.copy2(img, a.out / split / "images" / f"{name}{img.suffix}")
        (a.out / split / "labels" / f"{name}.txt").write_text(lab_text)
        rows.append({"out_name": name, "split": split, "content_id": cid, "label_source": source, "src_image": str(img)})
        counts[(source, split)] += 1
        for line in lab_text.splitlines():
            if line.strip():
                counts[(split, NAMES[int(line.split()[0])])] += 1

    for r in read(a.manuela_csv):
        split = r["shared_split"]
        if split not in SPLITS:
            continue
        name = r["out_name"]
        if name not in src_img or name not in src_lab:
            raise SystemExit(f"missing in source dataset: {name}")
        if src_rows[name]["content_id"] != r["content_id"]:
            raise SystemExit(f"content_id mismatch: {name}")
        add(name, split, src_img[name], src_lab[name].read_text(), r["content_id"], r["label_source"])

    if a.lau_csv:
        # Lau images are found by name anywhere under --lau-images; a "<prefix>__" before the
        # original name is ignored (Fernanda's denoised set: denoised_<id>__video1_....png in
        # images/train|val|test of HER candidate split, which is NOT used here).
        lau_index = {}
        for p in a.lau_images.rglob("*"):
            if p.is_file():
                lau_index.setdefault(p.name.split("__", 1)[-1], p)
        for r in read(a.lau_csv):
            if not r["canonical_id"].startswith("LAURA_ONLY") or r["split"] not in SPLITS:
                continue
            stem = Path(r["imagen"]).stem
            img = lau_index.get(r["imagen"], a.lau_images / r["imagen"])
            lab = a.lau_labels / f"{stem}.txt"
            if not img.exists() or not lab.exists():
                raise SystemExit(f"missing Lau file: {img} / {lab}")
            add(stem, r["split"], img, lab.read_text(), r["canonical_id"], a.lau_tag)

    with open(a.out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (a.out / "dataset.yaml").write_text("path: .\ntrain: train/images\nval: val/images\ntest: test/images\nnc: 6\nnames:\n"
                                        + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    for s in SPLITS:
        print(s, {k[0]: v for k, v in counts.items() if k[1] == s and k[0] not in NAMES},
              {k[1]: v for k, v in counts.items() if k[0] == s and k[1] in NAMES})


if __name__ == "__main__":
    main()

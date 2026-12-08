"""Mean and standard deviation across seeds, from eval_detection.py outputs whose checkpoint
names are '<config>@s<seed>' (e.g. r50coco_aug_hud@s1). One row per (validation set, config).

Usage (repo root):  .venv\\Scripts\\python scripts\\summarize_seeds.py ..\\resultados_semillas
"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def get(r, cls, key):
    return r.get(cls, {}).get(key)


def main():
    root = Path(sys.argv[1])
    rows = defaultdict(lambda: defaultdict(list))
    for p in sorted(root.rglob("detection_summary.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        conf = d["settings"].get("conf", 0.25)
        for name, r in d["models"].items():
            cfg, _, seed = name.partition("@")
            m = rows[(p.parent.name, cfg)]
            m["seeds"].append(seed)
            m["mAP50"].append(r.get("mAP50"))
            vb = [x for x in (get(r, "vehicle", "AP50"), get(r, "building", "AP50")) if x is not None]
            m["veh+bld"].append(sum(vb) / len(vb) if vb else None)
            m["mac AP50"].append(get(r, "machinery", "AP50"))
            m["mac maxR"].append(get(r, "machinery", "max_recall"))
            m["mac R@c"].append(get(r, "machinery", f"recall@conf{conf}"))
    keys = ["mAP50", "veh+bld", "mac AP50", "mac maxR", "mac R@c"]
    print(" | ".join(["val set", "config", "n seeds"] + [f"{k} mean+-sd" for k in keys]))
    for (val, cfg), m in sorted(rows.items()):
        cells = []
        for k in keys:
            xs = [x for x in m[k] if x is not None]
            if not xs:
                cells.append("n/a")
            elif len(xs) == 1:
                cells.append(f"{xs[0]:.3f}")
            else:
                cells.append(f"{statistics.mean(xs):.3f}+-{statistics.stdev(xs):.3f}")
        print(" | ".join([val, cfg, str(len(m["seeds"]))] + cells))


if __name__ == "__main__":
    main()

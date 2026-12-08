"""Inference time of the final panoptic model (2026-12-07).

Runs the model on every test frame (default: the 416 of C10 completo) one image at a time, as in
eval_detection.py, and reports per-image times split into: reading + resizing, forward pass on the
GPU, and decoding (stuff map upsampled to full resolution + thing instances with mask NMS).
The first --warmup images are run but not counted.

    .venv\\Scripts\\python.exe scripts\\time_inference.py
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
THINGS = ["vehicle", "building", "machinery"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=str(REPO.parent / "checkpoints_nuevo_lau_hud" / "resnet50_coco_aug" / "epoch_150.pt"))
    ap.add_argument("--images", default=str(REPO.parent / "datos_nuevo_lau_hud" / "test" / "images"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--top-k", type=int, default=100)
    ap.add_argument("--score-floor", type=float, default=0.01)
    ap.add_argument("--out", default=str(REPO.parent / "resultados_tiempos" / "tiempos_inferencia.json"))
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from panoptic_mining.data.torch_dataset import DEFAULT_CLASS_SPLIT
    from panoptic_mining.inference import load_image_like_training, load_model

    def sync():
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()

    images = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    t0 = time.perf_counter()
    model = load_model(args.checkpoint, device=args.device)
    sync()
    load_s = time.perf_counter() - t0
    size = getattr(model, "image_size", (512, 512))
    thing_index = DEFAULT_CLASS_SPLIT.thing_index
    rows = []
    with torch.no_grad():
        for k, img in enumerate(images):
            a = time.perf_counter()
            tensor, (h, w) = load_image_like_training(img, size)
            tensor = tensor.to(args.device)
            sync(); b = time.perf_counter()
            out = model(tensor)
            sync(); c = time.perf_counter()
            stuff = F.interpolate(out.stuff_logits, size=(h, w), mode="bilinear", align_corners=False).argmax(1)
            n_inst = 0
            for name in THINGS:
                if name not in thing_index:
                    continue
                kept = []
                for score, m in model.decode_instances(out, thing_index[name], top_k=args.top_k, score_threshold=args.score_floor):
                    mask = F.interpolate(m[None, None].float(), size=(h // 2, w // 2), mode="bilinear",
                                         align_corners=False)[0, 0] > 0.5
                    if all((mask & km).sum() / (mask | km).sum().clamp(min=1) < 0.5 for km in kept):
                        kept.append(mask)
                n_inst += len(kept)
            _ = stuff.cpu()
            sync(); d = time.perf_counter()
            if k >= args.warmup:
                rows.append({"read_ms": (b - a) * 1e3, "forward_ms": (c - b) * 1e3, "decode_ms": (d - c) * 1e3,
                             "total_ms": (d - a) * 1e3, "instances": n_inst})
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(images)}", flush=True)

    def stats(key):
        v = [r[key] for r in rows]
        return {"mean": statistics.mean(v), "median": statistics.median(v), "p95": float(np.percentile(v, 95))}

    gpu = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else platform.processor()
    report = {"gpu": gpu, "torch": torch.__version__, "checkpoint": args.checkpoint, "input_size_hw": list(size),
              "original_size_hw": [h, w], "n_images_timed": len(rows), "warmup": args.warmup,
              "model_load_s": load_s, "peak_gpu_mem_mb": (torch.cuda.max_memory_allocated() / 2**20) if args.device.startswith("cuda") else None,
              **{k: stats(k) for k in ("read_ms", "forward_ms", "decode_ms", "total_ms")}}
    report["fps_total"] = 1000 / report["total_ms"]["mean"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nGPU: {gpu} | torch {torch.__version__} | input {size[0]}x{size[1]} | original {h}x{w}")
    print(f"Model load: {load_s:.1f} s | images timed: {len(rows)}")
    for k in ("read_ms", "forward_ms", "decode_ms", "total_ms"):
        s = report[k]
        print(f"  {k:<11} mean {s['mean']:7.1f}  median {s['median']:7.1f}  p95 {s['p95']:7.1f}")
    print(f"  -> {report['fps_total']:.1f} images/s | peak GPU memory {report['peak_gpu_mem_mb']:.0f} MB")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()

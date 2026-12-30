# Chỉnh tham số mặc định trên TẬP CHỈNH (dsb2018/tune và ảnh tổng hợp seed 123)
# Tập này tách riêng với tập kiểm tra để không chỉnh tham số trên chính ảnh dùng để báo cáo
# Chạy:  python -m evaluation.tune --data DIR_DATASET
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from imgproc import PipelineConfig                       # noqa: E402
from imgproc.synth import make_sample, CONDITIONS        # noqa: E402
from evaluation.run_eval import load_dsb, eval_one       # noqa: E402


def synth_tune(n_per=4, seed=123):
    items = []
    for cond in CONDITIONS:
        for i in range(n_per):
            s = make_sample(cond, i, seed=seed)
            items.append(dict(name=f"{cond}_{i}", group="synthetic/" + cond,
                              img=s["input"], gt=s["labels"], angle=s["angle"]))
    return items


def score(items, cfg):
    results = [eval_one(it, cfg) for it in items]
    return float(np.mean([r["f1"] for r in results])), float(np.mean([abs(r["count_err"]) for r in results]))


def make_cfg(min_area):
    cfg = PipelineConfig()
    cfg.obj.min_area = min_area
    return cfg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    dsb = load_dsb(a.data, "tune")
    syn = synth_tune()

    for name, items, min_area in (("dsb tune", dsb, 20), ("synthetic seed 123", syn, 60)):
        print("==", name)
        for h in (0.0, 0.05, 0.08, 0.12, 0.16, 0.22, 0.3):
            cfg = make_cfg(min_area)
            cfg.obj.h_ratio = h
            cfg.obj.split_touching = h > 0
            f1, err = score(items, cfg)
            print(f"  h_ratio={h:<5} F1={f1:.3f}  |count err|={err:.2f}")
        for method in ("otsu", "sauvola", "auto"):
            cfg = make_cfg(min_area)
            cfg.seg.method = method
            f1, err = score(items, cfg)
            print(f"  method={method:<8} F1={f1:.3f}  |count err|={err:.2f}")
        for eta in (0.5, 0.6, 0.7, 0.8):
            cfg = make_cfg(min_area)
            cfg.seg.auto_eta = eta
            f1, err = score(items, cfg)
            print(f"  auto eta>={eta}: F1={f1:.3f}  |count err|={err:.2f}")
        for k in (0.1, 0.2, 0.3, 0.4):
            cfg = make_cfg(min_area)
            cfg.seg.method = "sauvola"
            cfg.seg.k = k
            f1, err = score(items, cfg)
            print(f"  sauvola k={k}: F1={f1:.3f}  |count err|={err:.2f}")

# Đánh giá bằng số liệu:
#   A. So sánh các bộ lọc khử nhiễu (PSNR, SSIM) trên ảnh tổng hợp có nhiễu
#   B. Thêm dần từng bước để xem mỗi bước giúp được bao nhiêu (F1@IoU0.5, Dice, sai số đếm)
#   C. Sai số của góc nghiêng tự tìm được trên ảnh tổng hợp bị xoay
# Chạy:  python -m evaluation.run_eval --data DIR_DATASET --out DIR_KETQUA
import argparse
import csv
import glob
import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from imgproc import run_pipeline, PipelineConfig                       # noqa: E402
from imgproc import metrics, preprocess                                # noqa: E402
from imgproc.geometry import apply_transform                           # noqa: E402


def load_synthetic(root):
    items = []
    for f in sorted(glob.glob(os.path.join(root, "synthetic", "*_input.png"))):
        stem = f[:-len("_input.png")]
        cond = os.path.basename(stem).rsplit("_", 1)[0]
        items.append(dict(name=os.path.basename(stem), group="synthetic/" + cond, img=cv2.imread(f, 0),
                          clean=cv2.imread(stem + "_clean.png", 0),
                          gt=cv2.imread(stem + "_labels.png", cv2.IMREAD_UNCHANGED).astype(np.int32)))
    ang = {}
    with open(os.path.join(root, "synthetic", "meta.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            ang[r["name"]] = float(r["angle_deg"])
    for it in items:
        it["angle"] = ang[it["name"]]
    return items


def load_dsb(root, split="test"):
    items = []
    for f in sorted(glob.glob(os.path.join(root, "real_dsb2018", split, "images", "*.png"))):
        m = f.replace(os.sep + "images" + os.sep, os.sep + "masks" + os.sep)
        items.append(dict(name=os.path.basename(f)[:-4], group="dsb2018_" + split, img=cv2.imread(f, 0),
                          gt=cv2.imread(m, cv2.IMREAD_UNCHANGED).astype(np.int32), clean=None, angle=0.0))
    return items


def variants(base):
    def mk(pre, geo, method, split):
        c = base.copy()
        c.pre.enabled = pre
        c.geo.enabled = geo
        c.seg.method = method
        c.obj.split_touching = split
        return c
    return {
        "1 Otsu (baseline)":          mk(False, False, "otsu", False),
        "2 +Tiền xử lý":               mk(True,  False, "otsu", False),
        "3 +Chỉnh hình":               mk(True,  True,  "otsu", False),
        "4 +Watershed":                mk(True,  True,  "otsu", True),
        "5 Đầy đủ, ngưỡng Sauvola":    mk(True,  True,  "sauvola", True),
        "6 Đầy đủ, ngưỡng tự chọn":    mk(True,  True,  "auto", True),
    }


def eval_one(item, cfg):
    res = run_pipeline(item["img"], cfg)
    gt = apply_transform(item["gt"], res.geo, nearest=True)
    m = metrics.instance_metrics(gt, res.labels)
    dice, iou = metrics.dice_iou(gt, res.labels)
    m.update(dice=dice, iou=iou, time=res.timings["total"], method=res.info.get("method", ""))
    return m


def part_denoise(items):
    methods = ["none", "gaussian", "median", "bilateral", "median+bilateral", "nlm"]
    scores = {m: [] for m in methods}
    for it in items:
        if not it["group"].endswith("/noisy"):
            continue
        for m in methods:
            d = preprocess.denoise(it["img"], m, 3, 40)
            scores[m].append((metrics.psnr(it["clean"], d), metrics.ssim(it["clean"], d)))
    lines = ["| Bộ lọc | PSNR (dB) | SSIM |", "|---|---|---|"]
    for m in methods:
        a = np.array(scores[m])
        lines.append(f"| {m} | {a[:, 0].mean():.2f} ± {a[:, 0].std():.2f} | {a[:, 1].mean():.3f} ± {a[:, 1].std():.3f} |")
    return "\n".join(lines)


def part_angle(items):
    rows = []
    for it in items:
        if abs(it["angle"]) < 1e-6:
            continue
        cfg = PipelineConfig()
        cfg.seg.enabled = False
        res = run_pipeline(it["img"], cfg)
        rows.append((it["name"], it["angle"], -res.info["angle_detected"]))
    lines = ["| Ảnh | Góc thật | Góc ước lượng | Sai số |", "|---|---|---|---|"]
    for name, real, found in rows:
        lines.append(f"| {name} | {real:.2f} | {found:.2f} | {abs(real - found):.2f} |")
    err = np.array([abs(real - found) for _, real, found in rows])
    summary = f"Sai số góc trung bình {err.mean():.2f}°, lớn nhất {err.max():.2f}° (n={len(err)})"
    return summary, "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true", help="chạy ít ảnh để thử")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("Đang nạp dữ liệu...", flush=True)
    syn = load_synthetic(a.data)
    dsb = load_dsb(a.data, "test")
    print(f"Ảnh tổng hợp: {len(syn)}, DSB2018 test: {len(dsb)}", flush=True)
    if a.quick:
        syn, dsb = syn[::5], dsb[:6]

    # min_area khác nhau vì vật trong 2 bộ dữ liệu to nhỏ khác nhau
    base = {"synthetic": PipelineConfig(), "dsb2018": PipelineConfig()}
    base["synthetic"].obj.min_area = 60
    base["dsb2018"].obj.min_area = 20

    md = []

    print("A. So sánh bộ lọc khử nhiễu...", flush=True)
    md += ["## A. So sánh bộ lọc khử nhiễu (ảnh tổng hợp nhóm 'noisy', nhiễu Gauss σ=20 + muối tiêu 1%)", "",
           part_denoise(syn), ""]

    rows = []
    for dname, items in (("synthetic", syn), ("dsb2018", dsb)):
        for vname, cfg in variants(base[dname]).items():
            print(f"B. {dname} | {vname} ({len(items)} ảnh)...", flush=True)
            for it in items:
                m = eval_one(it, cfg)
                rows.append([dname, it["group"], vname, it["name"], m["f1"], m["dice"], m["iou"], m["miou"],
                             abs(m["count_err"]), m["count_err"], m["n_gt"], m["n_pred"], m["time"]])
    with open(os.path.join(a.out, "ablation_per_image.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "group", "variant", "name", "f1", "dice", "iou", "mean_iou_matched",
                    "abs_count_err", "count_err", "n_gt", "n_pred", "time_s"])
        w.writerows(rows)

    def table(chon, title):
        L = [f"### {title}", "", "| Biến thể | F1@0.5 | Dice (nền/vật) | Sai số đếm TB | Thời gian (ms) |", "|---|---|---|---|---|"]
        for v in variants(PipelineConfig()):
            r = np.array([[x[4], x[5], x[8], x[12]] for x in rows if x[2] == v and chon(x)], float)
            if len(r) == 0:
                continue
            L.append(f"| {v} | {r[:, 0].mean():.3f} | {r[:, 1].mean():.3f} | {r[:, 2].mean():.2f} | {r[:, 3].mean() * 1000:.0f} |")
        return "\n".join(L) + "\n"

    md += ["## B. Thêm dần từng bước để xem mỗi bước giúp được bao nhiêu", ""]
    md.append(table(lambda x: x[0] == "synthetic", "Ảnh tổng hợp (tất cả điều kiện)"))
    for cond in ["easy", "noisy", "uneven", "rotated", "hard"]:
        md.append(table(lambda x, c=cond: x[1] == "synthetic/" + c, f"Ảnh tổng hợp – điều kiện '{cond}'"))
    md.append(table(lambda x: x[0] == "dsb2018", "Ảnh thật DSB2018 (test)"))

    print("C. Ước lượng góc nghiêng...", flush=True)
    summary, table_angle = part_angle(syn)
    md += ["## C. Ước lượng góc nghiêng", "", summary, "", table_angle, ""]

    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))
    print(f"\nXONG. Kết quả đã ghi vào: {os.path.abspath(a.out)}", flush=True)


if __name__ == "__main__":
    main()

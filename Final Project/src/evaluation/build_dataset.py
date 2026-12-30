# Dựng bộ ảnh để đối chiếu:
#   synthetic/     ảnh tổng hợp có đáp án (5 điều kiện x 10 ảnh)
#   real_dsb2018/  ảnh nhân tế bào thật (DSB2018), test (50 ảnh) và tune (30 ảnh để chỉnh tham số)
#   real_misc/     vài ảnh thật không có đáp án, chỉ để xem bằng mắt
# Chạy:  python -m evaluation.build_dataset --dsb DIR_DSB2018 --out DIR_RA
import argparse
import csv
import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from imgproc.synth import make_sample, CONDITIONS  # noqa: E402


def build_synthetic(out, n_per=10, seed=0):
    folder = os.path.join(out, "synthetic")
    os.makedirs(folder, exist_ok=True)
    rows = []
    for cond in CONDITIONS:
        for i in range(n_per):
            s = make_sample(cond, i, seed=seed)
            name = f"{cond}_{i:02d}"
            cv2.imwrite(os.path.join(folder, name + "_input.png"), s["input"])
            cv2.imwrite(os.path.join(folder, name + "_clean.png"), s["clean"])
            cv2.imwrite(os.path.join(folder, name + "_labels.png"), s["labels"].astype(np.uint16))
            rows.append([name, cond, s["kind"], "sang" if s["bright"] else "toi", s["n_objects"],
                         f"{s['angle']:.2f}", s["noise_sigma"], s["sp_amount"], s["illum"]])
    with open(os.path.join(folder, "meta.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "condition", "kind", "object_polarity", "n_objects", "angle_deg",
                    "noise_sigma", "salt_pepper", "illum_strength"])
        w.writerows(rows)
    return len(rows)


def build_dsb(dsb_dir, out, n_test=50, n_tune=30):
    base = os.path.join(out, "real_dsb2018")
    counts = {}
    # tập test lấy từ thư mục test, tập tune lấy từ thư mục train của DSB2018
    for split, src, n in (("test", "test", n_test), ("tune", "train", n_tune)):
        img_dir = os.path.join(base, split, "images")
        mask_dir = os.path.join(base, split, "masks")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)
        names = sorted(os.listdir(os.path.join(dsb_dir, src, "images")))[:n]
        for name in names:
            img = cv2.imread(os.path.join(dsb_dir, src, "images", name), cv2.IMREAD_UNCHANGED)
            mask = cv2.imread(os.path.join(dsb_dir, src, "masks", name), cv2.IMREAD_UNCHANGED)
            stem = name.rsplit(".", 1)[0][:12]
            cv2.imwrite(os.path.join(img_dir, stem + ".png"), img)
            cv2.imwrite(os.path.join(mask_dir, stem + ".png"), mask.astype(np.uint16))
        counts[split] = len(names)
    return counts


def build_misc(out):
    from skimage import data
    folder = os.path.join(out, "real_misc")
    os.makedirs(folder, exist_ok=True)
    cv2.imwrite(os.path.join(folder, "coins.png"), data.coins())
    cv2.imwrite(os.path.join(folder, "page.png"), data.page())
    cv2.imwrite(os.path.join(folder, "text.png"), data.text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsb", required=True, help="thư mục dsb2018 (có train/ và test/)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print("synthetic:", build_synthetic(a.out))
    print("dsb2018:", build_dsb(a.dsb, a.out))
    build_misc(a.out)
    print("xong ->", a.out)

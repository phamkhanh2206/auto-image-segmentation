"""Chạy bằng dòng lệnh, không cần giao diện.

  python cli.py anh.png --out ketqua/              # một ảnh
  python cli.py thu_muc_anh/ --out ketqua/         # cả thư mục
  python cli.py anh.png --out ketqua/ --method otsu --min-area 60 --no-geo
"""
import argparse
import glob
import os
import sys
import time
from imgproc import PipelineConfig, run_pipeline
from imgproc.objects import export_objects
from imgproc.utils import read_image, write_image

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def build_config(a):
    cfg = PipelineConfig()
    cfg.pre.enabled = not a.no_pre
    cfg.geo.enabled = not a.no_geo
    cfg.geo.auto_perspective = a.perspective
    cfg.seg.enabled = not a.no_seg
    cfg.seg.method = a.method
    cfg.seg.objects = a.objects
    cfg.obj.min_area = a.min_area
    cfg.obj.h_ratio = a.h
    cfg.obj.split_touching = not a.no_split
    cfg.obj.normalize = a.normalize
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="ảnh hoặc thư mục ảnh")
    ap.add_argument("--out", required=True, help="thư mục lưu kết quả")
    ap.add_argument("--method", default="sauvola", choices=["sauvola", "otsu", "auto", "niblack", "adaptive_gauss"])
    ap.add_argument("--objects", default="auto", choices=["auto", "bright", "dark"])
    ap.add_argument("--min-area", type=int, default=30)
    ap.add_argument("--h", type=float, default=0.04, help="độ sâu h-maxima (0 = không tách vật dính)")
    ap.add_argument("--no-pre", action="store_true", help="bỏ qua tiền xử lý")
    ap.add_argument("--no-geo", action="store_true", help="bỏ qua chỉnh hình học")
    ap.add_argument("--perspective", action="store_true", help="nắn phối cảnh theo 4 góc tờ giấy")
    ap.add_argument("--no-seg", action="store_true", help="chỉ chỉnh ảnh, không tách vật")
    ap.add_argument("--no-split", action="store_true", help="không tách vật dính")
    ap.add_argument("--normalize", action="store_true", help="xoay thẳng từng vật khi xuất")
    a = ap.parse_args(argv)

    if os.path.isdir(a.input):
        files = sorted(f for f in glob.glob(os.path.join(a.input, "*")) if f.lower().endswith(EXT))
    else:
        files = [a.input]
    if not files:
        sys.exit("Không tìm thấy ảnh")

    cfg = build_config(a)
    for f in files:
        t = time.perf_counter()
        r = run_pipeline(read_image(f), cfg)
        name = os.path.splitext(os.path.basename(f))[0]
        folder = os.path.join(a.out, name)
        os.makedirs(folder, exist_ok=True)
        write_image(os.path.join(folder, "corrected.png"), r.view)
        if not a.no_seg:
            export_objects(folder, r.objects, r.labels, overlay=r.overlay, mask=r.mask)
        ms = 1000 * (time.perf_counter() - t)
        print(f"{os.path.basename(f)}: {len(r.objects)} đối tượng, góc {-r.info['angle_detected']:+.1f}°, "
              f"{r.info.get('method', '-')}, {ms:.0f} ms -> {folder}")


if __name__ == "__main__":
    main()

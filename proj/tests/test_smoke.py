# Kiểm thử nhanh. Chạy từ thư mục gốc của project:  python -m unittest discover -s tests -v
import os
import sys
import unittest
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from imgproc import run_pipeline, PipelineConfig      # noqa: E402
from imgproc import metrics, geometry                 # noqa: E402
from imgproc.synth import make_sample                 # noqa: E402


class TestMetrics(unittest.TestCase):
    def test_giong_nhau_thi_diem_toi_da(self):
        gt = np.zeros((20, 20), np.int32)
        gt[2:8, 2:8] = 1
        gt[10:18, 10:18] = 2
        m = metrics.instance_metrics(gt, gt.copy())
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (2, 0, 0))
        self.assertAlmostEqual(m["f1"], 1.0)
        self.assertEqual(metrics.dice_iou(gt, gt), (1.0, 1.0))

    def test_hai_vat_bi_gop(self):
        gt = np.zeros((20, 20), np.int32)
        gt[2:8, 2:8] = 1
        gt[2:8, 9:15] = 2
        pred = np.zeros_like(gt)
        pred[2:8, 2:15] = 1
        m = metrics.instance_metrics(gt, pred)
        self.assertEqual(m["tp"], 0)
        self.assertEqual(m["count_err"], -1)


class TestGeometry(unittest.TestCase):
    def test_xoay_nhan_chuan_cung_anh(self):
        s = make_sample("rotated", 1, seed=5)
        cfg = PipelineConfig()
        cfg.seg.enabled = False
        r = run_pipeline(s["input"], cfg)
        self.assertLess(abs(-r.info["angle_detected"] - s["angle"]), 1.0)
        lab = geometry.apply_transform(s["labels"], r.geo, nearest=True)
        self.assertEqual(lab.shape, r.geo_img.shape)
        self.assertEqual(lab.max(), s["labels"].max())

    def test_khong_xoay_khi_khong_co_duong_thang(self):
        s = make_sample("easy", 0, seed=5)
        angle, _ = geometry.estimate_skew_angle(s["input"])
        self.assertEqual(angle, 0.0)


class TestPipeline(unittest.TestCase):
    def test_anh_de(self):
        s = make_sample("easy", 0, seed=7)
        cfg = PipelineConfig()
        cfg.obj.min_area = 60
        r = run_pipeline(s["input"], cfg)
        m = metrics.instance_metrics(s["labels"], r.labels)
        self.assertGreater(m["f1"], 0.9)

    def test_tach_vat_dinh(self):
        img = np.full((100, 160), 40, np.uint8)
        cv2.circle(img, (55, 50), 25, 200, -1)
        cv2.circle(img, (95, 50), 25, 200, -1)
        cfg = PipelineConfig()
        cfg.pre.enabled = False
        cfg.geo.enabled = False
        self.assertEqual(len(run_pipeline(img, cfg).objects), 2)
        cfg.obj.split_touching = False
        self.assertEqual(len(run_pipeline(img, cfg).objects), 1)

    def test_vat_toi_tren_nen_sang(self):
        img = np.full((100, 160), 210, np.uint8)
        cv2.circle(img, (40, 50), 20, 50, -1)
        cv2.circle(img, (110, 50), 20, 50, -1)
        r = run_pipeline(img, PipelineConfig())
        self.assertEqual(len(r.objects), 2)
        self.assertFalse(r.info["polarity_bright"])

    def test_anh_trong(self):
        r = run_pipeline(np.full((80, 80), 100, np.uint8))
        self.assertEqual(len(r.objects), 0)


if __name__ == "__main__":
    unittest.main()

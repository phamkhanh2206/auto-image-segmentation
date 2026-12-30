import time
from dataclasses import dataclass, field, replace
import numpy as np
import cv2
from .config import PipelineConfig
from .utils import to_gray
from . import preprocess, geometry, segmentation, objects as objmod


@dataclass
class PipelineResult:
    pre: np.ndarray          # ảnh xám sau tiền xử lý (còn nguyên khung ảnh gốc)
    geo_img: np.ndarray
    view: np.ndarray         # ảnh màu gốc sau khi chỉnh hình (dùng để hiển thị và cắt vật)
    mask: np.ndarray
    labels: np.ndarray
    overlay: np.ndarray
    objects: list
    geo: geometry.GeometryResult = None
    info: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)


def run_pipeline(img, cfg=None):
    cfg = cfg or PipelineConfig()
    timings = {}
    info = {}
    gray = to_gray(img)
    if img.ndim == 3 and img.dtype == np.uint8:
        bgr = img[:, :, :3]
    else:
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    t0 = time.perf_counter()
    pre, pre_info = preprocess.run_preprocess(gray, cfg.pre, cfg.seg.objects)
    info.update(pre_info)
    timings["preprocess"] = time.perf_counter() - t0

    # tìm góc trên ảnh gốc, không phải ảnh đã tiền xử lý
    t0 = time.perf_counter()
    geo = geometry.compute_geometry(gray.shape, cfg.geo, angle_source=gray)
    geo_img = geometry.apply_transform(pre, geo)
    view = geometry.apply_transform(bgr, geo)
    info.update(angle_detected=geo.angle_detected, angle_confidence=geo.confidence,
                crop_rect=geo.crop_rect, perspective=geo.perspective)
    timings["geometry"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    if cfg.seg.enabled:
        seg = cfg.seg
        # sau khi trừ nền vật luôn sáng, nên không được đảo ảnh thêm lần nữa
        if seg.objects != "auto" and "polarity_bright" in pre_info:
            seg = replace(seg, objects="bright")
        mask, seg_info = segmentation.segment(geo_img, seg)
    else:
        mask, seg_info = np.zeros_like(geo_img), {}
    info.update(seg_info)
    timings["segment"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    h = cfg.obj.h_ratio if cfg.obj.split_touching else 0
    labels = objmod.split_touching(mask, h)
    labels = objmod.filter_and_sort(labels, cfg.obj)
    objs = objmod.extract_objects(labels, view, normalize=cfg.obj.normalize)
    overlay = objmod.draw_overlay(view, labels)
    timings["objects"] = time.perf_counter() - t0

    timings["total"] = sum(timings.values())
    return PipelineResult(pre, geo_img, view, mask, labels, overlay, objs, geo, info, timings)

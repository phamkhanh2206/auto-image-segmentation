import csv
import os
from dataclasses import dataclass, field
import numpy as np
import cv2
from skimage.morphology import h_maxima
from skimage.segmentation import watershed
from skimage.measure import regionprops, label as sk_label
from .utils import auto_contrast, write_image

# màu để tô từng vật (BGR)
PALETTE = [(233, 180, 86), (0, 94, 213), (115, 158, 0), (66, 228, 240), (167, 121, 204),
           (178, 114, 0), (0, 159, 230), (120, 120, 120)]


@dataclass
class ObjectInfo:
    id: int
    area: int
    bbox: tuple              # (x0, y0, x1, y1)
    centroid: tuple
    perimeter: float
    circularity: float
    angle: float             # góc trục chính, đơn vị độ
    crop: np.ndarray = field(repr=False, default=None)
    crop_norm: np.ndarray = field(repr=False, default=None)


def split_touching(mask, h_ratio=0.04):
    # h_ratio = 0 nghĩa là không tách
    m = (mask > 0).astype(np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros(m.shape, np.int32)
    next_id = 1
    H, W = m.shape
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        x0, y0 = max(x - 1, 0), max(y - 1, 0)
        x1, y1 = min(x + w + 1, W), min(y + h + 1, H)
        comp = (cc[y0:y1, x0:x1] == i)
        sub = out[y0:y1, x0:x1]

        if h_ratio <= 0 or area < 20:
            sub[comp] = next_id
            next_id += 1
            continue
        dist = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5)
        dist = cv2.GaussianBlur(dist, (0, 0), 1.0)
        dmax = float(dist.max())
        # comp.all() = vùng kín hết khung, distanceTransform sẽ cho số rất lớn nên không tách
        if dmax < 3 or comp.all():
            sub[comp] = next_id
            next_id += 1
            continue
        peaks = h_maxima(dist, h_ratio * dmax)
        markers, k = sk_label(peaks > 0, return_num=True, connectivity=2)
        if k <= 1:
            sub[comp] = next_id
            next_id += 1
            continue
        ws = watershed(-dist, markers, mask=comp)
        for j in range(1, k + 1):
            sub[ws == j] = next_id
            next_id += 1
    return out


def filter_and_sort(labels, p):
    # bỏ vật quá nhỏ, quá lớn hoặc chạm mép, rồi đánh số lại theo thứ tự đọc (hàng trên trước, trái trước)
    H, W = labels.shape
    keep = []
    for r in regionprops(labels):
        if r.area < p.min_area or (p.max_area and r.area > p.max_area):
            continue
        y0, x0, y1, x1 = r.bbox
        if p.border_clear and (x0 == 0 or y0 == 0 or x1 == W or y1 == H):
            continue
        keep.append(r)
    out = np.zeros_like(labels)
    if not keep:
        return out
    diam = float(np.median([r.equivalent_diameter_area for r in keep]))
    keep.sort(key=lambda r: (int(r.centroid[0] // max(diam, 1)), r.centroid[1]))
    for new_id, r in enumerate(keep, start=1):
        out[labels == r.label] = new_id
    return out


def normalize_crop(crop, mask_crop):
    contours, _ = cv2.findContours(mask_crop.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return crop
    c = max(contours, key=cv2.contourArea)
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
    if rw < rh:
        ang += 90.0
    h, w = mask_crop.shape
    pad = int(np.ceil(np.hypot(h, w)))      # chừa viền để xoay không bị mất góc
    big = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    R = cv2.getRotationMatrix2D((cx + pad, cy + pad), ang, 1.0)
    rot = cv2.warpAffine(big, R, (big.shape[1], big.shape[0]))
    m = cv2.copyMakeBorder(mask_crop.astype(np.uint8) * 255, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    mr = cv2.warpAffine(m, R, (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(mr)
    if len(ys) == 0:
        return crop
    return rot[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def extract_objects(labels, image, normalize=False):
    objs = []
    for r in regionprops(labels):
        y0, x0, y1, x1 = r.bbox
        mk = (labels[y0:y1, x0:x1] == r.label)
        crop = image[y0:y1, x0:x1].copy()
        crop[~mk] = 0
        per = float(r.perimeter) if r.perimeter > 0 else 1.0
        circ = float(min(1.0, 4 * np.pi * r.area / (per * per)))
        ang = float(np.degrees(r.orientation))
        crop_n = normalize_crop(crop, mk) if normalize else None
        objs.append(ObjectInfo(id=int(r.label), area=int(r.area), bbox=(x0, y0, x1, y1),
                               centroid=(float(r.centroid[1]), float(r.centroid[0])),
                               perimeter=per, circularity=circ, angle=ang, crop=crop, crop_norm=crop_n))
    objs.sort(key=lambda o: o.id)
    return objs


def draw_overlay(image, labels, alpha=0.35):
    base = auto_contrast(image)
    if base.ndim == 2:
        base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    fill = base.copy()
    ids = [i for i in np.unique(labels) if i != 0]
    for i in ids:
        fill[labels == i] = PALETTE[(i - 1) % len(PALETTE)]
    out = cv2.addWeighted(fill, alpha, base, 1 - alpha, 0)
    size = 0.4 if base.shape[0] < 400 else 0.55
    for i in ids:
        mk = (labels == i).astype(np.uint8)
        contours, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, PALETTE[(i - 1) % len(PALETTE)], 1)
        mo = cv2.moments(mk)
        if mo["m00"] > 0:
            cx, cy = int(mo["m10"] / mo["m00"]), int(mo["m01"] / mo["m00"])
            cv2.putText(out, str(i), (cx - 6, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(out, str(i), (cx - 6, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def export_objects(outdir, objects, labels, overlay=None, mask=None, csv_file=True, crops=True):
    os.makedirs(outdir, exist_ok=True)
    if csv_file:
        with open(os.path.join(outdir, "objects.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "area_px", "cx", "cy", "x0", "y0", "x1", "y1", "perimeter", "circularity", "angle_deg"])
            for o in objects:
                w.writerow([o.id, o.area, f"{o.centroid[0]:.1f}", f"{o.centroid[1]:.1f}", *o.bbox,
                            f"{o.perimeter:.1f}", f"{o.circularity:.3f}", f"{o.angle:.1f}"])
    if crops:
        os.makedirs(os.path.join(outdir, "crops"), exist_ok=True)
        for o in objects:
            img = o.crop_norm if o.crop_norm is not None else o.crop
            write_image(os.path.join(outdir, "crops", f"obj_{o.id:03d}.png"), img)
    if csv_file and crops:
        write_image(os.path.join(outdir, "labels.png"), labels.astype(np.uint16))
    if mask is not None:
        write_image(os.path.join(outdir, "mask.png"), mask)
    if overlay is not None:
        write_image(os.path.join(outdir, "overlay.png"), overlay)

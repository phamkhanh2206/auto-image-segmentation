# Tất cả phép biến đổi được nhân lại thành 1 ma trận 3x3 tên là M
# nhờ vậy ảnh chỉ bị nội suy 1 lần, và có thể biến đổi nhãn chuẩn giống hệt ảnh khi đánh giá
from dataclasses import dataclass
import numpy as np
import cv2
from .utils import to_gray


@dataclass
class GeometryResult:
    M: np.ndarray             # ma trận 3x3: ảnh gốc -> ảnh sau khi chỉnh
    out_shape: tuple          # (cao, rộng) của ảnh sau khi chỉnh
    angle_detected: float     # góc đã xoay để làm thẳng (theo getRotationMatrix2D)
    confidence: float
    crop_rect: tuple          # (x0, y0, x1, y1) vùng được cắt
    perspective: bool = False


def estimate_skew_angle(gray, max_angle=30.0):
    # ảnh không có đường thẳng rõ thì trả về góc 0
    h, w = gray.shape
    blur = cv2.GaussianBlur(cv2.medianBlur(gray, 5), (0, 0), 2.0)

    # ngưỡng Canny lấy theo độ tương phản của ảnh để ảnh tối vẫn thấy cạnh
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy) / 4.0
    hi = float(np.clip(np.percentile(mag, 97), 12, 120))
    edges = cv2.Canny(blur, 0.5 * hi, hi)

    min_len = max(40, int(0.4 * min(h, w)))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=80, minLineLength=min_len, maxLineGap=10)
    if lines is None:
        return 0.0, 0.0

    angles, lengths = [], []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        a = ((a + 45.0) % 90.0) - 45.0      # đưa về khoảng (-45, 45], đường ngang hay dọc đều cho ra góc nghiêng
        angles.append(a)
        lengths.append(np.hypot(x2 - x1, y2 - y1))
    angles, lengths = np.array(angles), np.array(lengths)

    bins = np.arange(-45.25, 45.5, 0.5)
    hist, _ = np.histogram(angles, bins=bins, weights=lengths)
    hist = np.convolve(hist, np.ones(3), mode="same")
    peak = int(np.argmax(hist))
    centre = 0.5 * (bins[peak] + bins[peak + 1])

    near = np.abs(angles - centre) <= 2.0
    conf = float(lengths[near].sum() / lengths.sum())
    angle = float(np.average(angles[near], weights=lengths[near]))
    support = float(lengths[near].sum()) / min(h, w)
    if conf < 0.5 or abs(angle) > max_angle or support < 0.5:
        return 0.0, conf
    return angle, conf


def largest_valid_rect(valid):
    # bắt đầu từ hình chữ nhật bao quanh, mỗi lần co vào 1 pixel ở cạnh có nhiều điểm không hợp lệ nhất
    ys, xs = np.nonzero(valid)
    if len(ys) == 0:
        return 0, 0, valid.shape[1], valid.shape[0]
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1

    invalid = (~valid).astype(np.int32)
    I = np.zeros((invalid.shape[0] + 1, invalid.shape[1] + 1), np.int64)
    I[1:, 1:] = invalid.cumsum(0).cumsum(1)

    def dem(a, b, c, d):
        return I[b, d] - I[a, d] - I[b, c] + I[a, c]

    while dem(y0, y1, x0, x1) > 0 and (y1 - y0) > 8 and (x1 - x0) > 8:
        cands = [(dem(y0, y0 + 1, x0, x1), 0), (dem(y1 - 1, y1, x0, x1), 1),
                 (dem(y0, y1, x0, x0 + 1), 2), (dem(y0, y1, x1 - 1, x1), 3)]
        _, side = max(cands)
        if side == 0:
            y0 += 1
        elif side == 1:
            y1 -= 1
        elif side == 2:
            x0 += 1
        else:
            x1 -= 1
    return int(x0), int(y0), int(x1), int(y1)


def order_quad(pts):
    # sắp 4 điểm theo thứ tự: trên-trái, trên-phải, dưới-phải, dưới-trái
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    tong = pts.sum(1)
    hieu = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(tong)], pts[np.argmin(hieu)],
                     pts[np.argmax(tong)], pts[np.argmax(hieu)]], np.float32)


def find_page_quad(gray, min_frac=0.2):
    h, w = gray.shape[:2]
    scale = 600.0 / max(h, w) if max(h, w) > 600 else 1.0
    g = gray
    if scale < 1:
        g = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (7, 7), 0)
    gh, gw = g.shape

    _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    canny = cv2.dilate(cv2.Canny(g, 40, 120), np.ones((5, 5), np.uint8), iterations=2)
    masks = [otsu, 255 - otsu, canny]

    best, best_area = None, 0
    kernel = np.ones((9, 9), np.uint8)
    for m in masks:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
            area = cv2.contourArea(c)
            if area < min_frac * gh * gw or area > 0.97 * gh * gw:
                continue
            hull = cv2.convexHull(c)
            peri = cv2.arcLength(hull, True)
            poly = cv2.approxPolyDP(hull, 0.03 * peri, True)
            if len(poly) == 4 and area > best_area:
                best, best_area = poly, area
    if best is None:
        return None

    quad = order_quad(best.reshape(4, 2) / scale)
    # nếu tứ giác gần trùng với 4 góc ảnh thì đó không phải tờ giấy, bỏ qua
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    if np.linalg.norm(quad - corners, axis=1).max() < 0.06 * np.hypot(h, w):
        return None
    return quad


def rotation_matrix(angle, centre):
    R = np.eye(3)
    R[:2] = cv2.getRotationMatrix2D(centre, angle, 1.0)
    return R


def compute_geometry(shape, p, angle_source=None):
    # angle_source: ảnh xám dùng để tìm góc nghiêng và tìm tờ giấy (nên dùng ảnh gốc)
    h, w = shape[:2]
    if not p.enabled:
        return GeometryResult(np.eye(3), (h, w), 0.0, 0.0, (0, 0, w, h), False)

    angle, conf = 0.0, 0.0
    if p.auto_deskew and angle_source is not None:
        angle, conf = estimate_skew_angle(to_gray(angle_source))
    total_angle = angle + p.manual_angle
    M = rotation_matrix(total_angle, ((w - 1) / 2.0, (h - 1) / 2.0))

    persp = False
    if p.auto_perspective and angle_source is not None:
        quad = find_page_quad(to_gray(angle_source))
        if quad is not None:
            tl, tr, br, bl = quad
            out_w = int(round((np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2))
            out_h = int(round((np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2))
            dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], np.float32)
            M = cv2.getPerspectiveTransform(quad, dst).astype(float)
            persp = True
            total_angle, angle, conf = 0.0, 0.0, 1.0
            h, w = out_h, out_w

    if p.flip_h:
        F = np.array([[-1, 0, w - 1], [0, 1, 0], [0, 0, 1]], float)
        M = F @ M
    if p.flip_v:
        F = np.array([[1, 0, 0], [0, -1, h - 1], [0, 0, 1]], float)
        M = F @ M
    if p.shift_x or p.shift_y:
        T = np.array([[1, 0, p.shift_x], [0, 1, p.shift_y], [0, 0, 1]], float)
        M = T @ M

    rect = (0, 0, w, h)
    if p.auto_crop and not persp and (abs(total_angle) > 1e-3 or p.shift_x or p.shift_y):
        valid = cv2.warpPerspective(np.ones((h, w), np.uint8), M, (w, h), flags=cv2.INTER_NEAREST) > 0
        valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        rect = largest_valid_rect(valid)
    x0, y0, x1, y1 = rect
    c = int(p.crop_px)
    x0, y0, x1, y1 = x0 + c, y0 + c, x1 - c, y1 - c
    if x1 - x0 < 8 or y1 - y0 < 8:      # cắt quá tay thì quay lại vùng cũ
        x0, y0, x1, y1 = rect

    C = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
    return GeometryResult(C @ M, (y1 - y0, x1 - x0), float(angle), float(conf), (x0, y0, x1, y1), persp)


def apply_transform(img, geo, nearest=False):
    h, w = geo.out_shape
    if img.dtype == np.int32 or img.dtype == np.uint16:     # ảnh nhãn: phải dùng nearest để không trộn số nhãn
        out = cv2.warpPerspective(img.astype(np.float32), geo.M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        return np.rint(out).astype(img.dtype)
    flag = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.warpPerspective(img, geo.M, (w, h), flags=flag, borderValue=0)

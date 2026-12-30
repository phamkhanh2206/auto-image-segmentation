import numpy as np
import cv2
from .utils import to_gray, odd, detect_polarity


def estimate_noise(gray):
    # ước lượng độ lệch chuẩn của nhiễu theo phương pháp Immerkaer
    g = gray.astype(np.float64)
    h, w = g.shape
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    tong = np.abs(cv2.filter2D(g, -1, kernel)[1:-1, 1:-1]).sum()
    return float(tong * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2)))


def denoise(gray, method, median_k=3, bilateral_sigma=40.0):
    out = gray
    if method in ("median", "median+bilateral"):
        out = cv2.medianBlur(out, odd(median_k, 3))
    if method == "gaussian":
        out = cv2.GaussianBlur(out, (5, 5), 0)
    if method in ("bilateral", "median+bilateral"):
        out = cv2.bilateralFilter(out, 7, float(bilateral_sigma), 5)
    if method == "nlm":
        out = cv2.fastNlMeansDenoising(out, None, h=max(3.0, bilateral_sigma / 4),
                                       templateWindowSize=7, searchWindowSize=21)
    return out


def auto_illum_size(gray, bright, default=51):
    # chọn cỡ phần tử cấu trúc khoảng 1.6 lần đường kính của các vật lớn
    work = cv2.GaussianBlur(gray, (0, 0), 1.5)
    if not bright:
        work = 255 - work
    _, m = cv2.threshold(work, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return default
    areas = stats[1:, cv2.CC_STAT_AREA]
    areas = areas[areas >= 20]
    if len(areas) == 0:
        return default
    d = 2.0 * np.sqrt(np.percentile(areas, 95) / np.pi)
    return odd(max(15, 1.6 * d), 15)


def correct_illumination(gray, size, bright):
    # ước lượng nền bằng morphology rồi trừ đi, kết quả luôn là vật sáng trên nền tối
    k = odd(size, 3)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    if bright:
        nen = cv2.morphologyEx(gray, cv2.MORPH_OPEN, se)
        nen = cv2.GaussianBlur(nen, (0, 0), max(k / 4.0, 1.0))
        out = cv2.subtract(gray, np.minimum(nen, gray))
    else:
        nen = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, se)
        nen = cv2.GaussianBlur(nen, (0, 0), max(k / 4.0, 1.0))
        out = cv2.subtract(np.maximum(nen, gray), gray)
    mx = float(out.max())
    if mx > 0:
        out = (out.astype(np.float32) * (255.0 / mx)).astype(np.uint8)
    return out


def sharpen(gray, amount):
    blur = cv2.GaussianBlur(gray, (0, 0), 1.5)
    return cv2.addWeighted(gray, 1 + amount, blur, -amount, 0)


def run_preprocess(img, p, objects="auto"):
    gray = to_gray(img)
    info = {"noise_sigma_in": estimate_noise(gray)}
    if not p.enabled:
        return gray, info
    out = gray
    if p.denoise != "none":
        out = denoise(gray, p.denoise, p.median_k, p.bilateral_sigma)
    info["noise_sigma_out"] = estimate_noise(out)
    if p.fix_illum:
        bright = detect_polarity(out) if objects == "auto" else objects == "bright"
        info["polarity_bright"] = bright
        size = p.illum_size if p.illum_size > 0 else auto_illum_size(out, bright)
        info["illum_size"] = size
        out = correct_illumination(out, size, bright)
    if p.clahe_clip > 0:
        out = cv2.createCLAHE(clipLimit=float(p.clahe_clip), tileGridSize=(8, 8)).apply(out)
    if p.sharpen > 0:
        out = sharpen(out, p.sharpen)
    return out, info

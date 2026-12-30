import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage.filters import threshold_sauvola, threshold_niblack
from .utils import odd, detect_polarity


def otsu_eta(gray):
    # eta = phương sai giữa 2 lớp / phương sai toàn ảnh, càng gần 1 thì ảnh càng có 2 đỉnh rõ
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    g = gray.astype(np.float64)
    thap, cao = g[g <= t], g[g > t]
    if len(thap) == 0 or len(cao) == 0 or g.var() == 0:
        return 0.0, float(t)
    w0, w1 = len(thap) / g.size, len(cao) / g.size
    var_giua = w0 * w1 * (thap.mean() - cao.mean()) ** 2
    return float(var_giua / g.var()), float(t)


def segment(gray, p):
    info = {}
    if p.objects == "bright":
        bright = True
    elif p.objects == "dark":
        bright = False
    else:
        bright = detect_polarity(gray)
    info["seg_polarity_bright"] = bright

    work = gray if bright else 255 - gray
    work = cv2.GaussianBlur(work, (0, 0), 1.0)

    method = p.method
    eta, t_otsu = otsu_eta(work)
    info["otsu_eta"] = eta
    if method == "auto":
        method = "otsu" if eta >= p.auto_eta else "sauvola"
    info["method"] = method

    if method == "otsu":
        mask = work > t_otsu
        info["threshold"] = t_otsu
    elif method == "manual":
        mask = work > p.threshold
        info["threshold"] = float(p.threshold)
    elif method in ("sauvola", "niblack"):
        win = odd(p.window, 3)
        if method == "sauvola":
            thr = threshold_sauvola(work, window_size=win, k=p.k)
        else:
            thr = threshold_niblack(work, window_size=win, k=p.k)
        # vùng nền phẳng dễ bị nhận nhầm là vật, nên đòi thêm điều kiện sáng hơn nửa ngưỡng Otsu
        mask = (work > thr) & (work > 0.5 * t_otsu)
        info["threshold"] = float(np.mean(thr))
    elif method == "adaptive_gauss":
        win = odd(p.window, 3)
        mask = cv2.adaptiveThreshold(work, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, win, -5) > 0
        mask &= work > 0.5 * t_otsu
        info["threshold"] = float("nan")
    else:
        raise ValueError("method không hợp lệ: " + str(method))

    mask = mask.astype(np.uint8) * 255
    if p.morph_k > 1:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(p.morph_k), odd(p.morph_k)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, se)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, se)
    if p.fill_holes:
        mask = ndi.binary_fill_holes(mask > 0).astype(np.uint8) * 255
    return mask, info

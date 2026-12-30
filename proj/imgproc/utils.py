import os
import numpy as np
import cv2


def to_gray(img):
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = img[:, :, :3]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = stretch_to_8bit(img)
    return img


def stretch_to_8bit(img):
    f = img.astype(np.float32)
    lo, hi = float(f.min()), float(f.max())
    return ((f - lo) / (hi - lo + 1e-9) * 255).astype(np.uint8)


def odd(k, minimum=1):
    k = max(int(round(k)), minimum)
    if k % 2 == 0:
        k += 1
    return k


def read_image(path):
    # np.fromfile + imdecode: đọc được cả đường dẫn có dấu tiếng Việt trên Windows
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Không đọc được ảnh: " + str(path))
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    if img.dtype != np.uint8:
        img = stretch_to_8bit(img)
    return img


def write_image(path, img):
    ok, data = cv2.imencode(os.path.splitext(str(path))[1], img)
    if not ok:
        raise OSError("Không ghi được ảnh: " + str(path))
    data.tofile(str(path))


def detect_polarity(gray):
    # dùng Otsu chia ảnh làm 2 phần, phần nào ít điểm ảnh hơn thì coi là vật
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    sang = blur > t
    if sang.sum() == 0 or sang.sum() == sang.size:
        return True
    return sang.sum() < (~sang).sum()


def auto_contrast(img, low=1.0, high=99.5):
    # chỉ để hiển thị: ảnh quá tối thì kéo giãn độ tương phản, ảnh bình thường giữ nguyên
    hi = float(np.percentile(img, high))
    if hi >= 140 or hi <= 0:
        return img
    lo = float(np.percentile(img, low))
    out = (img.astype(np.float32) - lo) / max(hi - lo, 1.0) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)

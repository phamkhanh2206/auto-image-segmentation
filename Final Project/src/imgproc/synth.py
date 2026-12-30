import zlib
import numpy as np
import cv2


def _place(rng, shape, specs, kind, touch_frac, n):
    H, W = shape
    objs = []
    tries = 0
    while len(objs) < n and tries < 4000:
        tries += 1
        if kind == "discs":
            r = rng.uniform(*specs["r"]); a = b = r; ang = 0.0
        else:
            a = rng.uniform(*specs["a"]); b = rng.uniform(*specs["b"]); ang = rng.uniform(0, 180)
        ext = max(a, b)
        if objs and rng.random() < touch_frac:
            ox, oy, oa, ob, _ = objs[rng.integers(len(objs))]
            d = rng.uniform(0, 2 * np.pi)
            dist = (max(oa, ob) + ext) * rng.uniform(0.8, 1.0)
            x, y = ox + dist * np.cos(d), oy + dist * np.sin(d)
        else:
            x, y = rng.uniform(ext + 6, W - ext - 6), rng.uniform(ext + 6, H - ext - 6)
        if not (ext + 4 < x < W - ext - 4 and ext + 4 < y < H - ext - 4):
            continue
        ok = True
        for (ox, oy, oa, ob, _) in objs:
            dd = np.hypot(x - ox, y - oy)
            lim = (max(oa, ob) + ext) * 0.75
            if dd < lim:
                ok = False; break
        if ok:
            objs.append((x, y, a, b, ang))
    return objs


def make_scene(kind="discs", shape=(360, 480), n=14, rng=None, bright=True, touch_frac=0.3):
    # trả về (ảnh sạch, ảnh nhãn). Nhãn chỉ tính phần nhìn thấy của mỗi vật
    rng = rng or np.random.default_rng()
    H, W = shape
    specs = {"r": (16, 34), "a": (24, 40), "b": (10, 17)}
    objs = _place(rng, shape, specs, kind, touch_frac, n)
    bg_lvl = rng.uniform(55, 80) if bright else rng.uniform(175, 205)
    ob_lvl = rng.uniform(185, 215) if bright else rng.uniform(55, 85)
    img = np.full((H, W), bg_lvl, np.float32)
    labels = np.zeros((H, W), np.int32)
    yy, xx = np.mgrid[0:H, 0:W]
    order = rng.permutation(len(objs))
    for k, idx in enumerate(order, start=1):
        x, y, a, b, ang = objs[idx]
        mk = np.zeros((H, W), np.uint8)
        cv2.ellipse(mk, (int(round(x)), int(round(y))), (int(round(a)), int(round(b))), ang, 0, 360, 1, -1)
        m = mk > 0
        c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        u = ((xx - x) * c + (yy - y) * s) / a; v = (-(xx - x) * s + (yy - y) * c) / b
        rr = np.sqrt(u * u + v * v)
        shade = ob_lvl + (14 if bright else -14) * np.cos(np.clip(rr, 0, 1) * 1.2)
        img[m] = shade[m]
        labels[m] = k
    img += rng.normal(0, 1.5, img.shape).astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    out = np.zeros_like(labels); nid = 0
    for l in np.unique(labels):
        if l == 0: continue
        a_ = int((labels == l).sum())
        if a_ < 60: continue
        nid += 1; out[labels == l] = nid
    return np.clip(img, 0, 255).astype(np.uint8), out


def degrade(clean, labels, rng, noise_sigma=0.0, sp_amount=0.0, illum=0.0, blur=0.0, angle=0.0, frame_value=30):
    H, W = clean.shape
    img = clean.astype(np.float32)
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    if illum > 0:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        th = rng.uniform(0, 2 * np.pi)
        plane = (np.cos(th) * (xx / W - 0.5) + np.sin(th) * (yy / H - 0.5))
        cx, cy = rng.uniform(0.2, 0.8) * W, rng.uniform(0.2, 0.8) * H
        bump = np.exp(-(((xx - cx) / (0.25 * W)) ** 2 + ((yy - cy) / (0.3 * H)) ** 2))
        field = 1.0 + illum * plane * 1.2 - illum * 0.45 * bump
        img = img * np.clip(field, 0.2, 2.0)
    lab = labels.astype(np.float32)
    clean_f = clean.astype(np.float32)
    if abs(angle) > 1e-6:
        Mrot = cv2.getRotationMatrix2D(((W - 1) / 2, (H - 1) / 2), angle, 1.0)
        img = cv2.warpAffine(img, Mrot, (W, H), flags=cv2.INTER_LINEAR, borderValue=frame_value)
        clean_f = cv2.warpAffine(clean_f, Mrot, (W, H), flags=cv2.INTER_LINEAR, borderValue=frame_value)
        lab = cv2.warpAffine(lab, Mrot, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
    if noise_sigma > 0:
        img = img + rng.normal(0, noise_sigma, img.shape).astype(np.float32)
    img = np.clip(img, 0, 255)
    if sp_amount > 0:
        r = rng.random(img.shape)
        img[r < sp_amount / 2] = 0
        img[r > 1 - sp_amount / 2] = 255
    return dict(input=img.astype(np.uint8), clean=np.clip(clean_f, 0, 255).astype(np.uint8),
                labels=np.rint(lab).astype(np.int32), angle=angle)


CONDITIONS = {
    "easy":    dict(noise_sigma=4,  sp_amount=0.0,  illum=0.0, rotate=False),
    "noisy":   dict(noise_sigma=20, sp_amount=0.01, illum=0.0, rotate=False),
    "uneven":  dict(noise_sigma=6,  sp_amount=0.0,  illum=0.6, rotate=False),
    "rotated": dict(noise_sigma=6,  sp_amount=0.0,  illum=0.0, rotate=True),
    "hard":    dict(noise_sigma=18, sp_amount=0.01, illum=0.6, rotate=True),
}


def make_sample(condition, idx, seed=0):
    # tạo 1 mẫu. idx % 5 quyết định loại vật (đĩa hay elip) và mẫu thứ 5 là vật tối trên nền sáng
    cfg = CONDITIONS[condition]
    rng = np.random.default_rng([seed, zlib.crc32(condition.encode()) % 10_000, idx])
    kind = "discs" if idx % 5 in (0, 1, 2) else "ellipses"
    bright = idx % 5 != 4
    clean, labels = make_scene(kind, n=int(rng.integers(10, 18)), rng=rng, bright=bright)
    angle = float(rng.choice([-1, 1]) * rng.uniform(5, 25)) if cfg["rotate"] else 0.0
    s = degrade(clean, labels, rng, cfg["noise_sigma"], cfg["sp_amount"], cfg["illum"], 0.0, angle)
    s.update(kind=kind, bright=bright, condition=condition, noise_sigma=cfg["noise_sigma"],
             sp_amount=cfg["sp_amount"], illum=cfg["illum"], n_objects=int(labels.max()))
    return s

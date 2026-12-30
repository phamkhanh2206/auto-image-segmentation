import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(a, b):
    return float(peak_signal_noise_ratio(a, b, data_range=255))


def ssim(a, b):
    return float(structural_similarity(a, b, data_range=255))


def dice_iou(gt, pred):
    g, p = gt > 0, pred > 0
    inter = np.logical_and(g, p).sum()
    tong = g.sum() + p.sum()
    union = np.logical_or(g, p).sum()
    dice = 2 * inter / tong if tong else 1.0
    iou = inter / union if union else 1.0
    return float(dice), float(iou)


def instance_metrics(gt, pred, iou_thr=0.5):
    # IoU > 0.5 thì mỗi vật chỉ khớp được tối đa 1 vật khác, nên không cần ghép cặp thêm
    gt = gt.astype(np.int64)
    pred = pred.astype(np.int64)
    n_gt_max, n_pred_max = int(gt.max()), int(pred.max())
    area_gt = np.bincount(gt.ravel(), minlength=n_gt_max + 1)
    area_pred = np.bincount(pred.ravel(), minlength=n_pred_max + 1)

    both = (gt > 0) & (pred > 0)
    pairs, inter = np.unique(gt[both] * (n_pred_max + 1) + pred[both], return_counts=True)
    gi, pj = pairs // (n_pred_max + 1), pairs % (n_pred_max + 1)
    iou = inter / (area_gt[gi] + area_pred[pj] - inter)
    ok = iou > iou_thr

    tp = int(ok.sum())
    n_gt = int((area_gt[1:] > 0).sum())
    n_pr = int((area_pred[1:] > 0).sum())
    fp, fn = n_pr - tp, n_gt - tp
    prec = tp / n_pr if n_pr else (1.0 if n_gt == 0 else 0.0)
    rec = tp / n_gt if n_gt else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return dict(n_gt=n_gt, n_pred=n_pr, tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f1=f1,
                count_err=n_pr - n_gt, miou=float(iou[ok].mean()) if tp else 0.0)

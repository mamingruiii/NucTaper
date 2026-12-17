"""PanNuke instance matching and fold metrics."""

import numpy as np


def _inter_area_matrix(a, b):
    na, nb = int(a.max()), int(b.max())
    if na == 0 or nb == 0:
        return np.zeros((na, nb)), np.zeros(na), np.zeros(nb)
    idx = a.astype(np.int64) * (nb + 1) + b
    cm = np.bincount(idx.ravel(), minlength=(na + 1) * (nb + 1)).reshape(na + 1, nb + 1)
    return (
        cm[1:, 1:].astype(np.float64),
        cm[1:, :].sum(1).astype(np.float64),
        cm[:, 1:].sum(0).astype(np.float64),
    )


def mode_types(gt, typ, c):
    pairs = (gt > 0) & (typ > 0) & (typ <= c)
    votes = np.bincount(
        gt[pairs] * (c + 1) + typ[pairs], minlength=(int(gt.max()) + 1) * (c + 1)
    )
    return votes.reshape((-1, c + 1)).argmax(1)


def present_ids(inst):
    return np.flatnonzero(np.bincount(inst.ravel())[1:]) + 1


def remap_ids(inst, ids=None):
    ids = present_ids(inst) if ids is None else ids
    lookup = np.zeros(int(inst.max()) + 1, dtype=np.int32)
    lookup[ids] = np.arange(1, len(ids) + 1, dtype=np.int32)
    return ids, lookup[inst]


def match(gt, pred, valid, typ, n_types, *, typed=True):
    pred_original = present_ids(pred)
    if not valid.all():
        pix = np.bincount(pred.ravel(), minlength=int(pred.max()) + 1)
        valid_pix = np.bincount(pred[valid], minlength=len(pix))
        keep = pred_original[2 * valid_pix[pred_original] >= pix[pred_original]]
        drop = np.ones(len(pix), dtype=bool)
        drop[keep] = False
        pred = np.where(valid & ~drop[pred], pred, 0)
        gt = np.where(valid, gt, 0)
        pred_ids = present_ids(pred)
    else:
        pred_ids = pred_original
    gids, a = remap_ids(gt)
    pids, b = remap_ids(pred, pred_ids)
    gtype = (
        mode_types(gt, typ, n_types)[gids] if typed else np.zeros(len(gids), np.int32)
    )
    inter, ga, pa = _inter_area_matrix(a, b)
    union = ga[:, None] + pa[None, :] - inter
    iou = inter / np.maximum(union, 1)
    g, p = np.where(iou > 0.5)
    aligned = np.searchsorted(pred_original, pids)
    true = np.zeros(len(pids), dtype=np.int32)
    true[p] = gtype[g]
    matched_ious = np.zeros(len(pids), dtype=np.float32)
    matched_ious[p] = iou[g, p]
    truth = np.bincount(gtype, minlength=n_types + 1)[1:]
    return (
        aligned,
        true,
        matched_ious,
        truth,
        (inter, union, iou, g, p, len(gids), len(pids)),
    )


def metrics(d, p):
    lab = d["lab"]
    ok = (p == lab) & (lab > 0)
    C = d["truth"].shape[1]
    truth = d["truth"].sum(0)

    def count(y, w=None):
        return np.bincount(y, weights=w, minlength=C + 1)[1:]

    tp = count(p[ok])
    fp = count(p) - tp
    pq = 2 * count(p[ok], d["iou"][ok]) / (truth + tp + fp).clip(1)
    n = len(d["truth"])

    def tile(w):
        return np.bincount(d["tile"], weights=w, minlength=n)

    keep = p > 0
    m = count(lab[keep])
    bpq = (2 * tile(keep * d["iou"]) / (d["truth"].sum(1) + tile(keep)).clip(1)).mean()
    return dict(
        mPQ=float(pq.mean()),
        bPQ=float(bpq),
        TP=tp.tolist(),
        FP=fp.tolist(),
        matched=m.tolist(),
        gt=truth.tolist(),
        PQ=pq.tolist(),
        geomFP=int(keep.sum() - m.sum()),
        geomTP=int(m.sum()),
    )

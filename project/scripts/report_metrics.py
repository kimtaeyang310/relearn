"""Metrics and accessible figures shared by the training reports."""
from collections import defaultdict

import numpy as np
from scipy import ndimage
from sklearn.metrics import (
    average_precision_score, precision_recall_curve, roc_auc_score, roc_curve,
)


def operating_point(tp, fp, tn, fn):
    def ratio(a, b):
        return a / b if b else None

    recall, specificity = ratio(tp, tp + fn), ratio(tn, tn + fp)
    denominator = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return {
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
        "Precision": ratio(tp, tp + fp), "Recall": recall, "F1": ratio(2 * tp, 2 * tp + fp + fn),
        "Specificity": specificity, "Accuracy": ratio(tp + tn, tp + fp + tn + fn),
        "Balanced accuracy": (recall + specificity) / 2 if recall is not None and specificity is not None else None,
        "MCC": ratio(tp * tn - fp * fn, denominator), "FPR": ratio(fp, fp + tn), "FNR": ratio(fn, fn + tp),
        "IoU": ratio(tp, tp + fp + fn),
    }


def binary_metrics(labels, scores, threshold=None, select_threshold=False):
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all():
        raise FloatingPointError("평가 점수에 NaN 또는 Inf가 있습니다")
    result = {"count": len(labels), "positives": int(labels.sum()), "AUROC": None, "AP": None}
    if labels.any() and not labels.all():
        fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
        precision, recall, candidates = precision_recall_curve(labels, scores)
        result.update(AUROC=float(roc_auc_score(labels, scores)), AP=float(average_precision_score(labels, scores)))
        result["Recall at FPR ≤ 1%"] = float(tpr[fpr <= 0.01].max())
        result["FPR at Recall ≥ 95%"] = float(fpr[tpr >= 0.95].min())
        result["curves"] = {"ROC": (fpr, tpr), "Precision–Recall": (recall, precision)}
        if select_threshold:
            f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
            threshold = float(candidates[np.argmax(f1)])
    if threshold is not None:
        predicted = scores >= threshold
        result["threshold"] = threshold
        result["operating"] = operating_point(
            int((predicted & labels).sum()), int((predicted & ~labels).sum()),
            int((~predicted & ~labels).sum()), int((~predicted & labels).sum()),
        )
    return result


def anomaly_breakdown(records, scores, thresholds, select_threshold):
    items = defaultdict(list)
    views = defaultdict(list)
    products = {}
    item_products = defaultdict(list)
    for record, score in zip(records, scores, strict=True):
        pair = (record.image_label, score)
        items[record.item].append(pair)
        views[record.view].append(pair)
        previous = products.get(record.product_key)
        if previous is None or score > previous[1]:
            products[record.product_key] = (record.product_label, score)
    for (item, _), pair in products.items():
        item_products[item].append(pair)

    def compute(pairs, level):
        labels, values = zip(*pairs)
        return binary_metrics(labels, values, thresholds.get(level), select_threshold)

    image = compute([(r.image_label, s) for r, s in zip(records, scores, strict=True)], "image")
    product = compute(list(products.values()), "product")
    shared = {name: row["threshold"] for name, row in (("image", image), ("product", product)) if "threshold" in row}
    breakdown = {}
    for title, groups, level in (("품목별 이미지", items, "image"), ("시점별 이미지", views, "image"),
                                 ("품목별 제품", item_products, "product")):
        breakdown[title] = {key: binary_metrics(*zip(*pairs), threshold=shared.get(level))
                            for key, pairs in sorted(groups.items())}
    errors = []
    if "image" in shared:
        threshold = shared["image"]
        mistakes = [(record, score) for record, score in zip(records, scores, strict=True)
                    if (score >= threshold) != bool(record.image_label)]
        for label, name in ((0, "오탐"), (1, "미탐")):
            selected = ((record, score) for record, score in mistakes if record.image_label == label)
            for record, score in sorted(selected, key=lambda pair: pair[1], reverse=label == 0)[:5]:
                errors.append((name, record.image_id or record.image_path.name, record.item, record.view, score))
    return {"image": image, "product": product, "breakdown": breakdown,
            "thresholds": shared, "errors": errors}


class PixelMetrics:
    """Streaming 4096-bin estimates on atan-transformed nonnegative anomaly scores."""

    bins = 4096

    def __init__(self):
        self.positive = np.zeros(self.bins, dtype=np.int64)
        self.negative = np.zeros(self.bins, dtype=np.int64)
        self.regions = np.zeros(self.bins)
        self.region_count = 0

    def update(self, maps, masks):
        if not np.isfinite(maps).all():
            raise FloatingPointError("픽셀 점수에 NaN 또는 Inf가 있습니다")
        indexes = (np.arctan(np.maximum(maps, 0)) * (2 / np.pi) * (self.bins - 1)).astype(np.int32)
        for scores, mask in zip(indexes[:, 0], masks[:, 0].astype(bool), strict=True):
            self.positive += np.bincount(scores[mask], minlength=self.bins)
            self.negative += np.bincount(scores[~mask], minlength=self.bins)
            regions, n = ndimage.label(mask, structure=np.ones((3, 3)))
            if n:
                region_ids = regions[mask]
                weights = 1 / np.bincount(region_ids)[region_ids]
                self.regions += np.bincount(scores[mask], weights=weights, minlength=self.bins)
                self.region_count += n

    def result(self, threshold=None, select_threshold=False):
        pos = np.r_[0, self.positive[::-1].cumsum()]
        neg = np.r_[0, self.negative[::-1].cumsum()]
        result = {"pixels": int(pos[-1] + neg[-1]), "defect pixels": int(pos[-1]),
                  "regions": self.region_count}
        if not pos[-1] or not neg[-1]:
            return result
        recall, fpr = pos / pos[-1], neg / neg[-1]
        precision = pos / np.maximum(pos + neg, 1)
        precision[0] = 1
        result.update(AUROC=float(np.trapz(recall, fpr)), AP=float(np.dot(np.diff(recall), precision[1:])))
        if self.region_count:
            pro = np.r_[0, self.regions[::-1].cumsum()] / self.region_count
            cutoff = int(np.searchsorted(fpr, .30, side="right"))
            limit = np.interp(.30, fpr, pro)
            result["AUPRO@0.30"] = float(np.trapz(np.r_[pro[:cutoff], limit], np.r_[fpr[:cutoff], .30]) / .30)
            result["PRO curve"] = (np.r_[fpr[:cutoff], .30], np.r_[pro[:cutoff], limit])
        if select_threshold:
            threshold = self.bins - int(np.argmax(2 * pos / np.maximum(pos + neg + pos[-1], 1)))
        if threshold is not None:
            index = self.bins - threshold
            op = operating_point(int(pos[index]), int(neg[index]), int(neg[-1] - neg[index]),
                                 int(pos[-1] - pos[index]))
            result.update({"threshold_bin": threshold, "F1 / Dice": op["F1"], "IoU": op["IoU"]})
        result["curves"] = {"ROC": (fpr, recall), "Precision–Recall": (recall, precision)}
        return result

"""YOLO detection metrics using Ultralytics matching and COCO size bins."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import torch
from report_metrics import anomaly_breakdown, operating_point


def coco_sizes(rows, classes):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    annotations, predictions = [], []
    for index, row in enumerate(rows, 1):
        width, height = row["size"]
        for boxes, labels, scores in ((row["boxes"], row["labels"], None),
                                       (row["predictions"][:, :4], row["predictions"][:, 5], row["confidence"])):
            boxes = np.clip(boxes.reshape(-1, 2, 2), 0, [width, height])
            for offset, ((x, y), (x2, y2)) in enumerate(boxes):
                if scores is not None and (x2 <= x or y2 <= y):
                    continue
                category = int(labels[offset])
                entry = {"image_id": index, "category_id": category,
                         "bbox": [float(x), float(y), float(x2 - x), float(y2 - y)]}
                if scores is None:
                    entry.update(id=len(annotations) + 1, area=float((x2 - x) * (y2 - y)), iscrowd=0)
                    annotations.append(entry)
                else:
                    entry["score"] = float(scores[offset])
                    predictions.append(entry)
    if not predictions:
        areas = [entry["area"] for entry in annotations]
        return {name: 0.0 if any(low <= area <= high for area in areas) else None
                for name, low, high in (("small", 0, 32**2), ("medium", 32**2, 96**2),
                                        ("large", 96**2, float("inf")))}
    coco = COCO()
    coco.dataset = {"info": {}, "images": [{"id": i} for i in range(1, len(rows) + 1)],
                    "categories": [{"id": k, "name": v["name"]} for k, v in classes.items()],
                    "annotations": annotations}
    with redirect_stdout(StringIO()):
        coco.createIndex()
        evaluator = COCOeval(coco, coco.loadRes(predictions), "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {key: float(value) if value >= 0 else None
            for key, value in zip(("small", "medium", "large"), evaluator.stats[3:6], strict=True)}


def summarize_ap(rows):
    from ultralytics.utils.metrics import ap_per_class

    targets = np.concatenate([row["labels"] for row in rows])
    values = ap_per_class(np.concatenate([row["matches"] for row in rows]),
                          np.concatenate([row["confidence"] for row in rows]),
                          np.concatenate([row["predictions"][:, 5] for row in rows]), targets)
    ap, ids = values[5:7]
    f1_by_confidence, grid, precision_by_recall = values[9:12]
    # Ultralytics omits target classes without predictions from precision_by_recall.
    mean_precision = np.zeros_like(grid)
    if len(precision_by_recall):
        mean_precision = precision_by_recall.sum(axis=0) / len(ids)
    return ap, ids, Counter(targets.astype(int)), (grid, mean_precision, f1_by_confidence)


def aggregate(ap):
    return {"mAP50": float(ap[:, 0].mean()) if len(ap) else None,
            "mAP75": float(ap[:, 5].mean()) if len(ap) else None,
            "mAP50-95": float(ap.mean()) if len(ap) else None}


def box_confusion(rows, threshold, n_classes):
    matrix = np.zeros((n_classes + 1, n_classes + 1), dtype=np.int64)
    class_iou = []
    for row in rows:
        selected = row["confidence"] >= threshold
        predicted = row["predictions"][selected, 5].astype(int)
        labels = row["labels"].astype(int)
        iou = row["iou"][:, selected]
        candidates = np.argwhere(iou >= .5)
        matched_labels, matched_preds = set(), set()
        for index in np.argsort(-iou[tuple(candidates.T)], kind="stable"):
            label, pred = candidates[index]
            if label in matched_labels or pred in matched_preds:
                continue
            matrix[labels[label], predicted[pred]] += 1
            matched_labels.add(label)
            matched_preds.add(pred)
            if labels[label] == predicted[pred]:
                class_iou.append(iou[label, pred])
        for i, label in enumerate(labels):
            if i not in matched_labels:
                matrix[label, -1] += 1
        for i, pred in enumerate(predicted):
            if i not in matched_preds:
                matrix[-1, pred] += 1
    tp = int(matrix.diagonal()[:-1].sum())
    fp = int(matrix[:, :-1].sum()) - tp
    fn = int(matrix[:-1, :].sum()) - tp
    overall = operating_point(tp, fp, 0, fn)
    return matrix, class_iou, {key: overall[key] for key in ("TP", "FP", "FN", "Precision", "Recall", "F1")}


def evaluate_detection(model, loader, device, output, classes, thresholds, validation, detailed):
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.utils.metrics import box_iou
    from ultralytics.utils.ops import non_max_suppression, xywh2xyxy

    validator = DetectionValidator(args={"plots": False}, save_dir=output)
    validator.iouv = torch.linspace(.5, .95, 10)
    records = loader.dataset.source.records
    rows = []
    image_scores = []
    losses = np.zeros(3)
    defects = {i for i, entry in classes.items() if entry["kind"] == "defect"}
    for batch in loader:
        images = batch["img"].to(device).float().div_(255)
        outputs = model(images)
        targets = {key: batch[key].to(device) for key in ("batch_idx", "cls", "bboxes")}
        targets["img"] = images
        _, components = model.loss(targets, preds=outputs)
        losses += components.cpu().numpy() * len(images)
        predictions = non_max_suppression(outputs, conf_thres=.001, iou_thres=.7,
                                          max_det=300, multi_label=True)
        for index, detection in enumerate(predictions):
            selected = batch["batch_idx"] == index
            labels = batch["cls"][selected, 0].to(device)
            boxes = xywh2xyxy(batch["bboxes"][selected].to(device) * images.shape[-1])
            iou = box_iou(boxes, detection[:, :4])
            matches = validator.match_predictions(detection[:, 5], labels, iou)
            pred = detection.cpu().numpy()
            defect_scores = pred[np.isin(pred[:, 5], list(defects)), 4]
            image_scores.append(float(defect_scores.max(initial=0)))
            height, width = batch["ori_shape"][index]
            geometry = batch["geometry"][index]
            offset = np.array([geometry["pad_x"], geometry["pad_y"]] * 2)
            scale = np.array([geometry["scale_x"], geometry["scale_y"]] * 2)
            crop = np.array([geometry["crop_x"], geometry["crop_y"]] * 2)
            original_boxes = (boxes.cpu().numpy() - offset) / scale + crop
            original_predictions = pred.copy()
            original_predictions[:, :4] = (pred[:, :4] - offset) / scale + crop
            rows.append({"boxes": original_boxes, "labels": labels.cpu().numpy(), "size": (width, height),
                         "predictions": original_predictions, "confidence": pred[:, 4],
                         "matches": matches.cpu().numpy(), "iou": iou.cpu().numpy()})

    ap, ids, counts, curves = summarize_ap(rows)
    confidences, mean_precision, f1_curve = curves
    threshold = thresholds.get("box")
    if validation:
        eligible = np.flatnonzero(confidences >= .001)
        threshold = float(confidences[eligible[np.argmax(f1_curve.mean(0)[eligible])]])
    result = aggregate(ap)
    result.update(images=len(rows), objects=sum(counts.values()),
                  unverified_target_images=sum(r.detection_target_review_required for r in records))
    result["eval loss"] = float(losses.sum() / len(rows))
    result["eval loss components"] = dict(zip(("box", "classification", "DFL"), losses / len(rows), strict=True))
    result["prediction"] = anomaly_breakdown(records, image_scores, thresholds, validation)
    result["thresholds"] = dict(result["prediction"]["thresholds"])
    result["classes"] = [
        {"id": int(i), "name": classes[i]["name"], "objects": counts[int(i)],
         "AP50": float(v[0]), "AP75": float(v[5]), "AP50-95": float(v.mean())}
        for i, v in zip(ids, ap, strict=True)
    ]
    result["groups"] = {group: aggregate(ap[mask]) for group, mask in (
        ("결함", np.array([i in defects for i in ids], dtype=bool)),
        ("정상", np.array([i not in defects for i in ids], dtype=bool))
    )}
    if threshold is not None:
        result["thresholds"]["box"] = threshold
        matrix, overlaps, op = box_confusion(rows, threshold, len(classes))
        result["box operating"] = op | {
            "mean matched IoU": float(np.mean(overlaps)) if overlaps else None,
            "false positives per image": op["FP"] / len(rows),
        }
        result["confusion"] = matrix
        result["overlaps"] = overlaps
        for entry in result["classes"]:
            i = entry["id"]
            tp = int(matrix[i, i])
            fp, fn = int(matrix[:, i].sum()) - tp, int(matrix[i, :].sum()) - tp
            op = operating_point(tp, fp, 0, fn)
            entry.update({key: op[key] for key in ("TP", "FP", "FN", "Precision", "Recall", "F1")})
    # The library uses the same 0–1 grid for recall and confidence.
    result["curves"] = {"Precision–Recall": (confidences, mean_precision),
                        "Confidence–F1": (confidences, f1_curve.mean(0))}
    if detailed:
        types = sorted({classes[int(i)]["code"] for i in ids if i in defects})
        result["defect code"] = {
            code: aggregate(ap[[classes[int(i)]["code"] == code and i in defects for i in ids]])
            for code in types
        }
        for dimension in ("item", "view"):
            result[dimension] = {}
            for group in sorted({getattr(r, dimension) for r in records}):
                subset = [row for row, r in zip(rows, records, strict=True) if getattr(r, dimension) == group]
                result[dimension][group] = aggregate(summarize_ap(subset)[0]) | {"images": len(subset)}
        verified = [row for row, record in zip(rows, records, strict=True)
                    if not record.detection_target_review_required]
        result["verified subset"] = (aggregate(summarize_ap(verified)[0]) | {"images": len(verified)}
                                     if verified else {"images": 0})
        result["AP by size"] = coco_sizes(rows, classes)
    return result

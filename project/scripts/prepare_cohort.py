"""Join the selected cohort to the original-coordinate MV releases."""
import argparse
from collections import Counter, defaultdict
import csv
from html import escape
import json
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def xyxy(row, fields):
    return [float(row[key]) for key in fields]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--class-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-root", type=Path)
    args = parser.parse_args()
    cohort = list(rows(args.cohort))
    selected = {row["image_id"]: row for row in cohort}
    if len(selected) != len(cohort):
        raise ValueError("Duplicate cohort image_id")
    mapping = json.loads(args.class_map.read_text())["classes"]
    classes = {(row["item"], row["code"]): row["id"] for row in mapping}
    canonical = {}
    for row in rows(args.release / "manifests/canonical.csv"):
        key = row["image_id"]
        if key not in selected:
            continue
        if key in canonical:
            raise ValueError(f"Duplicate canonical image: {key}")
        for field in ("source_relative_path", "product_id", "category", "view"):
            if row[field] != selected[key][field]:
                raise ValueError(f"{key}: inconsistent {field}")
        canonical[key] = row
    if canonical.keys() != selected.keys():
        raise ValueError("Missing canonical images")
    boxes = defaultdict(list)
    products = {}
    for filename in ("defect_boxes.csv", "product_boxes.csv"):
        for row in rows(args.release / "annotations" / filename):
            key = row["image_id"]
            if key not in selected:
                continue
            source = selected[key]
            if any(row[field] != source[field] for field in ("product_id", "category", "view")):
                raise ValueError(f"{key}: box identity mismatch")
            if row["coordinate_space"] != "ORIGINAL_XYXY_EXCLUSIVE":
                raise ValueError(f"{key}: wrong box coordinate space")
            box = xyxy(row, ("x0", "y0", "x1", "y1"))
            if filename == "defect_boxes.csv":
                if source["status"] != "NG" or source["defect_type"] != row["defect_type"]:
                    raise ValueError(f"{key}: inconsistent defect box label")
                boxes[key].append(box)
            elif row["selected_for_d2"].lower() == "true":
                if key in products:
                    raise ValueError(f"{key}: multiple selected product boxes")
                products[key] = (box, row)
    count = Counter()
    coverage = defaultdict(set)
    review = []
    for row in cohort:
        key = row["image_id"]
        ref = canonical[key]
        item, defect = row["category"], row["defect_type"]
        roi = xyxy(ref, ("crop_x0", "crop_y0", "crop_x1", "crop_y1"))
        flagged = ref["requires_evaluation_leakage_review"].lower() == "true"
        label = classes[(item, defect if row["status"] == "NG" else "OK")]
        region, product = products[key]
        normal = row["status"] == "OK"
        target_boxes = [region] if normal else boxes[key]
        if not target_boxes:
            raise ValueError(f"{key}: ground truth boxes missing")
        independent = product["independent_evaluation_verified"].lower() == "true"
        contained = all(roi[0] <= b[0] < b[2] <= roi[2] and roi[1] <= b[1] < b[3] <= roi[3]
                        for b in target_boxes)
        if normal:
            count["normal_independently_verified" if independent else "normal_pending"] += 1
            count["normal_source:" + product["source_type"]] += 1
        if not contained:
            count["target_outside_roi"] += 1
        if flagged:
            count["roi_review:" + row["split"]] += 1
            review.append((row, ref, roi, target_boxes))
        coverage[row["split"]].add(label)
        row.update(
            defect_class_id="" if normal else label,
            reference_crop_xyxy=json.dumps(roi),
            reference_crop_review_required=str(flagged).lower(),
            detection_target_review_required=str(normal and not independent).lower(),
            product_box_source=product["source_type"],
            annotations=json.dumps([{"class_id": label, "bbox": box} for box in target_boxes]),
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        output = csv.DictWriter(stream, fieldnames=list(cohort[0]))
        output.writeheader()
        output.writerows(cohort)
    temporary.replace(args.output)
    print(dict(count), {split: len(ids) for split, ids in coverage.items()})
    if args.image_root:
        make_gallery(args.output.parent / "roi_review_27", args.image_root, review)


def make_gallery(folder, image_root, review):
    from PIL import Image, ImageDraw
    folder.mkdir(exist_ok=True)
    cards = []
    for row, ref, roi, targets in review:
        key = row["image_id"]
        with Image.open(image_root / row["source_relative_path"]) as image:
            image = image.convert("RGB")
        image.save(folder / f"{key}-original.jpg", quality=92)
        draw = ImageDraw.Draw(image)
        draw.rectangle(roi, outline="cyan", width=4)
        for box in targets:
            draw.rectangle(box, outline="red", width=3)
        image.save(folder / f"{key}-overlay.jpg", quality=92)
        details = " · ".join(str(value) for value in (
            row["split"], row["product_id"], row["view"], ref["selected_policy"],
            ref["quality_status"], ref["crop_review_status"],
            "manual_annotation_assisted=" + ref["manual_annotation_assisted"],
            "mask_pixels=" + ref["original_positive_pixels"] + " → " + ref["cropped_positive_pixels"],
        ))
        cards.append(f'<article><h2>{escape(key)}</h2><p>{escape(details)}</p>'
                     f'<a href="{key}-original.jpg"><img src="{key}-original.jpg" alt="원본"></a> '
                     f'<a href="{key}-overlay.jpg"><img src="{key}-overlay.jpg" alt="좌표 표시"></a></article>')
    (folder / "index.html").write_text(
        '<!doctype html><html lang="ko"><meta charset="utf-8"><title>ROI 평가 누수 검토</title>'
        '<style>body{font:16px system-ui;margin:2rem}img{width:min(44vw,480px)}article{margin-bottom:2rem}</style>'
        '<h1>ROI 평가 누수 검토</h1><p>하늘색은 기존 crop, 빨간색은 정답 박스입니다. '
        '각 행은 기존 릴리스에서 독립 평가 누수 검토가 필요하다고 표시했습니다. '
        '이미지를 클릭하면 크게 볼 수 있습니다.</p>' + "".join(cards) + "</html>",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

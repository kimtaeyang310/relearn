"""Prepare independent normal-box review and publish an approved cohort for detection."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import tempfile
import sys

import numpy as np
from PIL import Image

from relearn.data.labels import ClassMap, valid_box
from relearn.data.manifest import load_config


ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT / "workspace"
BASE_CSV = WORKSPACE / "realiad_10items_30000_joined.csv"
COHORT_CSV = WORKSPACE / "realiad_10items_30000_seed42.csv"
REVIEW_CSV = WORKSPACE / "normal_box_review" / "proposals.csv"
SUMMARY_CSV = REVIEW_CSV.with_name("triage_summary.csv")
AUTO_CSV = REVIEW_CSV.with_name("automatic_candidates.csv")
APPROVED_CSV = WORKSPACE / "realiad_10items_30000_eval_verified.csv"
CONFIG = ROOT / "project/configs/data.47.eval.local.json"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8",
                                     dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def prioritize(queue):
    groups = defaultdict(list)
    for row in queue:
        split = "test" if row["split"] == "test" else "validation"
        groups[split, row["category"], row["view"]].append(row)

    for rows in groups.values():
        boxes = np.asarray([json.loads(row["proposal_bbox"]) for row in rows])
        extent = boxes[:, 2:] - boxes[:, :2]
        centers = (boxes[:, 2:] + boxes[:, :2]) / 2
        features = np.column_stack((extent, centers))
        quartiles = np.quantile(features, [0.25, 0.75], axis=0)
        spread = np.maximum(quartiles[1] - quartiles[0], 8)
        unusual = (features < quartiles[0] - 3 * spread) | (features > quartiles[1] + 3 * spread)
        for row, box, outliers in zip(rows, boxes, unusual):
            x0, y0, x1, y1 = box
            margins = (x0, y0, row["width"] - x1, row["height"] - y1)
            reasons = []
            if all(margin <= 2 for margin in margins):
                reasons.append("full_frame")
            elif any(margin <= 2 for margin in margins):
                reasons.append("near_frame_edge")
            if outliers[:2].any():
                reasons.append("unusual_size")
            if outliers[2:].any():
                reasons.append("unusual_center")
            row["review_priority"] = 1 if "full_frame" in reasons else 2 if reasons else 3
            row["review_reasons"] = "|".join(reasons)

    return sorted(queue, key=lambda row: (
        row["split"] == "test", row["review_priority"], row["category"], row["product_id"], row["view"],
    ))


def export_summary(queue):
    groups = defaultdict(Counter)
    for row in queue:
        counts = groups[row["split"], row["category"], row["view"]]
        counts["total"] += 1
        counts[f"priority_{row['review_priority']}"] += 1
        counts[row["automatic_status"]] += 1
        counts.update(reason for reason in row["review_reasons"].split("|") if reason)
    keys = ("total", "priority_1", "priority_2", "priority_3", "full_frame",
            "near_frame_edge", "unusual_size", "unusual_center",
            "foreground_agreement", "no_agreement", "not_run")
    write_csv(SUMMARY_CSV, [
        dict(split=split, category=category, view=view, **{key: counts[key] for key in keys})
        for (split, category, view), counts in sorted(groups.items())
    ])


def check_original_headers(queue, data_root):
    root = Path(data_root).resolve()
    for row in queue:
        path = (root / row["image_path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Review original escapes data root: {row['case_id']}")
        with Image.open(path) as image:
            if image.size != (row["width"], row["height"]):
                raise ValueError(f"Original size differs from canonical metadata: {row['case_id']}")


def generate_candidates(queue, data_root, mv_root):
    import cv2

    sys.path.insert(0, str(mv_root.resolve()))
    from mv_analysis.object_aware_crop import border_distance, box_iou, select_component

    cv2.setNumThreads(1)
    root = Path(data_root)

    def propose(row):
        with Image.open(root / row["image_path"]) as original:
            rgb = np.asarray(original.convert("RGB").resize((256, 256), Image.Resampling.BOX))
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        border = np.concatenate((mask[:10].ravel(), mask[-10:].ravel(), mask[:, :10].ravel(), mask[:, -10:].ravel()))
        if np.count_nonzero(border) > border.size / 2:
            mask = 255 - mask
        contour = select_component(mask > 0, fill_contours=True)
        neighbors = [select_component(border_distance(image, space)[0]) for space in ("RGB", "HSV", "GRAY")]
        agreements = [box_iou(contour["bbox"], item["bbox"]) for item in neighbors if item["quality"]]
        box = contour["bbox"] if contour["quality"] and sum(iou >= 0.8 for iou in agreements) >= 2 else None
        return dict(case_id=row["case_id"], image_path=row["image_path"],
                    automatic_bbox=json.dumps(box) if box else "",
                    automatic_status="foreground_agreement" if box else "no_agreement")

    candidates = [row for row in queue if "full_frame" in row["review_reasons"].split("|")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        write_csv(AUTO_CSV, list(pool.map(propose, candidates)))


def use_automatic_candidates(queue):
    records = read_csv(AUTO_CSV) if AUTO_CSV.exists() else []
    proposals = {row["case_id"]: row for row in records}
    if len(proposals) != len(records):
        raise ValueError("Duplicate automatic candidate")
    for row in queue:
        candidate = proposals.pop(row["case_id"], None)
        row["release_bbox"] = row["proposal_bbox"]
        row["automatic_status"] = candidate["automatic_status"] if candidate else "not_run"
        if candidate and candidate["image_path"] != row["image_path"]:
            raise ValueError(f"Automatic candidate path differs: {row['case_id']}")
        if candidate and candidate["automatic_bbox"]:
            box = valid_box(json.loads(candidate["automatic_bbox"]), row["width"], row["height"])
            row["proposal_bbox"] = json.dumps(box)
    if proposals:
        raise ValueError("Automatic candidates reference images outside the review queue")
    queue.sort(key=lambda row: (
        row["split"] == "test", row["review_priority"],
        row["automatic_status"] == "foreground_agreement",
    ))


def build_queue(base_rows):
    cohort = read_csv(COHORT_CSV)
    if len(cohort) != 30000 or len(base_rows) != len(cohort) or any(
        any(base.get(key) != value for key, value in selected.items())
        for selected, base in zip(cohort, base_rows)
    ):
        raise ValueError("Joined cohort differs from the selected CSV")
    normal_classes = ClassMap(ROOT / "project/configs/class_map_47.json").normal_ids
    selected = [r for r in base_rows if r["split"] in ("validation", "val", "test") and r["status"] == "OK"]
    ids = {row["image_id"] for row in selected}
    source_boxes = {}
    for source in read_csv(ROOT / "outputs/annotations/product_boxes.csv"):
        image_id = source["image_id"]
        if image_id in ids and source["selected_for_d2"].lower() == "true":
            if image_id in source_boxes or source["coordinate_space"] != "ORIGINAL_XYXY_EXCLUSIVE":
                raise ValueError(f"Ambiguous product box source: {image_id}")
            source_boxes[image_id] = source
    dimensions = {
        row["image_id"]: (int(row["original_width"]), int(row["original_height"]))
        for row in read_csv(ROOT / "outputs/manifests/canonical.csv") if row["image_id"] in ids
    }
    queue = []
    for row in selected:
        image_id = row["image_id"]
        width, height = dimensions[image_id]
        if (width, height) != (1024, 1024):
            raise ValueError(f"MV reviewer requires 1024×1024 originals: {image_id}")
        annotations = json.loads(row["annotations"])
        if len(annotations) != 1 or annotations[0]["class_id"] != normal_classes[row["category"]]:
            raise ValueError(f"Expected one normal-class proposal: {image_id}")
        proposal = valid_box(annotations[0]["bbox"], width, height)
        source = source_boxes[image_id]
        if proposal != [float(source[key]) for key in ("x0", "y0", "x1", "y1")] or any(
            source[key] != row[key] for key in ("category", "product_id", "view")
        ):
            raise ValueError(f"Joined proposal differs from the source annotation: {image_id}")
        queue.append(dict(
            case_id=image_id, image_path=row["source_relative_path"], category=row["category"],
            product_id=row["product_id"], view=row["view"], status=row["status"], split=row["split"],
            width=width, height=height, proposal_source=row["product_box_source"],
            proposal_bbox=json.dumps(proposal),
        ))
    if len(ids) != len(queue) or len({r["image_path"] for r in queue}) != len(queue):
        raise ValueError("Duplicate review image ID or path")
    return prioritize(queue)


def review_store(mv_root, data_root, queue):
    script = mv_root / "scripts/review_product_bboxes.py"
    spec = spec_from_file_location("mv_product_bbox_reviewer", script)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    store = module.ReviewStore(REVIEW_CSV, data_root)
    if read_csv(REVIEW_CSV) != [{key: str(value) for key, value in row.items()} for row in queue]:
        raise ValueError("Review proposals differ from the current base cohort")
    return module, store


def read_approvals(store):
    with store.write_lock():
        states = store.snapshot()
    return {path: event for path, event in states.items() if event["status"] == "VERIFIED_GT"}


def serve_pending(module, store, approvals, port):
    store.rows.sort(key=lambda row: row["image_path"] in approvals)
    with module.make_server(store, port) as server:
        print(f"Review: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def apply_approvals(rows, approvals):
    for row in rows:
        event = approvals.get(row["source_relative_path"])
        if event is None:
            continue
        annotation, = json.loads(row["annotations"])
        annotation["bbox"] = event["bbox"]
        row["annotations"] = json.dumps([annotation])
        row["detection_target_review_required"] = "false"
        row["product_box_source"] = "INDEPENDENT_HUMAN_REVIEW"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "propose", "serve", "status", "apply"))
    parser.add_argument("--mv-root", type=Path, default=ROOT.parent / "MV")
    parser.add_argument("--data-config", type=Path, default=ROOT / "project/configs/data.47.local.json")
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    rows = read_csv(BASE_CSV)
    queue = build_queue(rows)
    config = load_config(args.data_config)
    if args.action in ("prepare", "propose"):
        check_original_headers(queue, config["data_root"])
        if args.action == "propose":
            generate_candidates(queue, config["data_root"], args.mv_root)
        use_automatic_candidates(queue)
        write_csv(REVIEW_CSV, queue)
        export_summary(queue)
        print(REVIEW_CSV)
        print(SUMMARY_CSV)
        print("Review targets by split and priority:", dict(Counter(
            (row["split"], row["review_priority"]) for row in queue
        )))
        print("Automatic proposal status:", dict(Counter(row["automatic_status"] for row in queue)))
        return
    use_automatic_candidates(queue)
    module, store = review_store(args.mv_root, config["data_root"], queue)
    approvals = read_approvals(store)
    pending = Counter(row["split"] for row in queue if row["image_path"] not in approvals)
    print("Approved:", len(approvals), "Pending:", dict(pending))
    if args.action == "serve":
        serve_pending(module, store, approvals, args.port)
        return
    if args.action == "apply":
        if pending:
            parser.exit(2, "Approval is required for every normal Validation and Test image.\n")
        apply_approvals(rows, approvals)
        write_csv(APPROVED_CSV, rows)
        config["csv_path"] = str(APPROVED_CSV)
        temp_config = CONFIG.with_suffix(".tmp")
        temp_config.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp_config.replace(CONFIG)
        print(CONFIG)


if __name__ == "__main__":
    main()

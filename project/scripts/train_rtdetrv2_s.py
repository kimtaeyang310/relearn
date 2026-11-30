"""Run the pinned official RT-DETRv2-S engine with the Real-IAD input contract."""

import argparse
from collections import Counter
import csv
from itertools import islice
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import box_convert

from relearn.adapters.registry import build_dataset, build_loader
from relearn.data.manifest import Manifest, load_config, resolve_data_path


ROOT = Path(__file__).resolve().parents[2]
SPEC = json.loads((ROOT / "project/configs/models.json").read_text())["rtdetrv2_s"]
UPSTREAM_CONFIG = SPEC["upstream_config_candidate"]
LEGACY_FP16_MATCHER_RUNNER = "de937f598d932e58ca8669077caaf795ca57c8361a6e3622628a38e17a79acf9"
LEGACY_FP32_MATCHER_RUNNER = "be0f0919cd1969cab50781a3170f3ef483b4263a3de9d19e6d7f8641a6f94f52"
LEGACY_EPOCH_OVERRIDE_RUNNER = "5f82491d82dcce58d93a4f449805cb04971ff87e49a3130accdf0db05eaea642"


def fp32_matcher_inputs(_matcher, inputs):
    outputs, targets = inputs
    # Disabling autocast does not convert tensors already produced in FP16.
    return {**outputs, "pred_logits": outputs["pred_logits"].float(),
            "pred_boxes": outputs["pred_boxes"].float()}, targets


class FirstBatch:
    def __init__(self, loader):
        self.loader = loader

    def __len__(self):
        return 1

    def __iter__(self):
        return islice(self.loader, 1)


class ValidationSamples(Dataset):
    def __init__(self, adapter, indices):
        self.adapter = adapter
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.adapter.evaluation_sample(self.indices[index])


def collate_validation(samples):
    images, targets, geometries, records = zip(*samples)
    return torch.stack(images), targets, geometries, records


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def verify_cohort(manifest):
    config = manifest.config
    cohort_path = ROOT / "workspace/realiad_10items_30000_seed42.csv"
    with cohort_path.open(encoding="utf-8-sig", newline="") as stream:
        cohort = {row["image_id"]: row for row in csv.DictReader(stream)}
    if len(cohort) != 30000 or len(manifest.records) != len(cohort):
        raise ValueError("The selected 30,000-image cohort is required")
    for record in manifest.records:
        row = cohort.pop(record.image_id, None)
        if row is None or (
            record.split, record.product_label, record.image_label, record.item,
            record.product_id, record.view, record.image_path,
        ) != (
            config["split_values"][row["split"]], config["label_values"][row["product_label"]],
            config["label_values"][row["status"]], row["category"], row["product_id"], row["view"],
            resolve_data_path(row["source_relative_path"], config),
        ):
            raise ValueError(f"Selected cohort identity, split or label changed: {record.image_id}")


def restored_boxes(boxes, geometry):
    if not torch.isfinite(boxes).all():
        raise ValueError("Nonfinite validation boxes")
    return geometry.inverse_boxes(boxes.cpu().numpy())


@torch.inference_mode()
def validation_records(model, postprocessor, loader, device, *, check_roundtrip):
    model.eval()
    for images, targets, geometries, records in loader:
        canvas_sizes = torch.stack([target["size"] for target in targets]).to(device)
        outputs = model(images.to(device))
        predictions = postprocessor(outputs, canvas_sizes)
        for target, geometry, record, prediction in zip(targets, geometries, records, predictions):
            gt = np.asarray([annotation["bbox"] for annotation in record.annotations], dtype=np.float32)
            if check_roundtrip:
                xyxy = box_convert(target["boxes"], "cxcywh", "xyxy") * geometry.size
                np.testing.assert_allclose(restored_boxes(xyxy, geometry), gt, rtol=0, atol=0.002)
            boxes = restored_boxes(prediction["boxes"], geometry)
            labels = prediction["labels"].cpu().numpy()
            scores = prediction["scores"].cpu().numpy()
            if not np.isfinite(scores).all() or not ((0 <= labels) & (labels < 47)).all():
                raise ValueError("Invalid validation scores or class IDs")
            keep = np.flatnonzero((boxes[:, 2:] > boxes[:, :2]).all(axis=1))[:100]
            yield (
                {"image_id": record.image_id, "original_hw": (geometry.original_height, geometry.original_width)},
                gt, target["labels"].numpy(), boxes[keep], labels[keep], scores[keep],
            )


def run(args):
    short_check = args.smoke or args.resume_check
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or "RANK" in os.environ:
        raise ValueError("Use a single Python process without torchrun")
    upstream = args.upstream.resolve()
    if git(upstream, "rev-parse", "HEAD") != SPEC["commit"] or git(upstream, "status", "--porcelain"):
        raise ValueError(f"An unmodified upstream checkout at {SPEC['commit']} is required")

    manifest = Manifest.read(load_config(args.data_config))
    verify_cohort(manifest)
    if manifest.config.get("crop_to_roi", False) or manifest.config.get("diagnostic_unverified_detection_targets", False):
        raise ValueError("Use full frames and select unverified evaluation targets only via --diagnostic")
    if args.diagnostic:
        manifest.config["diagnostic_unverified_detection_targets"] = True
    train_loader = build_loader("rtdetrv2_s", manifest, "train", args.batch_size, args.workers)
    validation = build_dataset("rtdetrv2_s", manifest, "val")
    blocked = Counter(
        record.split for record in manifest.records
        if record.split in ("val", "test") and record.detection_target_review_required
    )
    for record in manifest.records:
        if not record.annotations:
            raise ValueError(f"Explicit original-frame detection boxes required: {record.image_id}")
    if not args.smoke and not args.diagnostic and blocked["val"]:
        raise ValueError(
            f"Official validation is blocked by {blocked['val']} unapproved normal targets "
            f"(Test: {blocked['test']}). See project/docs/DETECTION_BOX_REVIEW.md for the approval workflow."
        )
    indices = [index for index, record in enumerate(validation.source.records)
               if args.diagnostic or not record.detection_target_review_required]
    if short_check and args.diagnostic:
        sample_by_label = {}
        for index in indices:
            record = validation.source.records[index]
            if record.image_label == 1 or record.detection_target_review_required:
                sample_by_label.setdefault(record.image_label, index)
        if set(sample_by_label) != {0, 1}:
            raise ValueError("Diagnostic smoke requires an unverified normal image and a defect image")
        indices = list(sample_by_label.values())
    elif short_check:
        indices = [index for index in indices if validation.source.records[index].image_label == 1][:2]
    if not indices:
        raise ValueError("No eligible validation samples")
    val_loader = DataLoader(
        ValidationSamples(validation, indices), batch_size=args.batch_size,
        num_workers=args.workers, collate_fn=collate_validation,
    )
    class_names = {entry["name"]: class_id for class_id, entry in train_loader.dataset.source.classes.classes.items()}
    if len(class_names) != 47:
        raise ValueError("47 unique detection class names are required")

    sys.path.insert(0, str(args.mv_root.resolve()))
    package = upstream / "rtdetrv2_pytorch"
    sys.path.insert(0, str(package))
    from mv_analysis.experiments import PROTOCOL, ExperimentRecorder
    from mv_analysis.experiments.contracts import digest, file_sha256
    from mv_analysis.experiments.detection import coco_metrics
    from mv_analysis.experiments.training_storage import (
        prune_checkpoints, report_disk_stop, require_training_space, save_training_checkpoint, storage_exhausted,
    )
    from src.solver import TASKS
    from src.solver.det_engine import train_one_epoch
    from tools import train as official

    seed = int(manifest.config.get("seed", 42))
    evaluation_ids = {
        split: digest(sorted(record.image_id for record in manifest.select(short)))
        for split, short in (("validation", "val"), ("test", "test"))
    }
    output = (args.output or ROOT / "workspace" / (
        "rtdetrv2_diagnostic_runs" if args.diagnostic else "rtdetrv2_runs"
    )).resolve()
    evaluation_mode = "diagnostic_unverified_normal_boxes" if args.diagnostic else "independent_normal_boxes"
    if args.diagnostic:
        print(f"47-class diagnostic Validation: {len(validation)} images, "
              f"{blocked['val']} unverified normal boxes. Results are diagnostic only.", flush=True)
    storage_config = {}
    recorder = None
    train_executed = False
    base_solver = TASKS["detection"]
    variant_config = upstream / UPSTREAM_CONFIG

    class CommonInputSolver(base_solver):
        def fit(self):
            nonlocal recorder, train_executed
            cfg = self.cfg
            metadata = dict(
                experiment_id="rtdetrv2_s_realiad_47", model_name="RT-DETRv2", model_variant=SPEC["name"],
                model_family="detection", official_repo=SPEC["upstream"].removesuffix(".git"),
                official_commit=SPEC["commit"], project_commit=git(ROOT, "rev-parse", "HEAD"),
                manifest_sha256=manifest.digest, annotation_sha256=digest([
                    (r.image_id, r.annotations, r.detection_target_review_required) for r in manifest.records
                ]),
                class_mapping_sha256=file_sha256(manifest.config["class_map"]),
                evaluation_ids_sha256=evaluation_ids, evaluation_set_sha256=digest(evaluation_ids),
                split_version="realiad_10items_30000_seed42", crop_policy_version="original_full_letterbox_448",
                model_adapter_version=file_sha256(ROOT / "src/relearn/adapters/rtdetrv2_s.py"),
                seed=seed, device=cfg.device, batch_size=args.batch_size, epochs=1 if args.smoke else args.epochs,
                optimizer=cfg.yaml_cfg["optimizer"], scheduler=cfg.yaml_cfg["lr_scheduler"],
                learning_rate=cfg.yaml_cfg["optimizer"]["lr"], input_resolution=[448, 448],
                normalization="RGB [0,1]", checkpoint_path=str(args.resume.resolve()) if args.resume else None,
                checkpoint_sha256=file_sha256(args.resume) if args.resume else None, data_kind="REAL",
                comparison_track="COMMON_INPUT", nms_policy=PROTOCOL["nms_policy"],
                evaluation_mode=evaluation_mode, unverified_normal_boxes=dict(blocked),
                postprocessing={"nms": False, "top_queries": 300, "max_detections": 100, "minimum_score": None},
                initialization="random", amp=cfg.yaml_cfg["use_amp"],
                amp_initial_scale=cfg.yaml_cfg["scaler"]["init_scale"], smoke=args.smoke,
                upstream_config=UPSTREAM_CONFIG,
                runner_sha256=file_sha256(__file__),
                matcher_precision="fp32", resume_check=args.resume_check,
                reproduce_command=shlex.join([sys.executable, *sys.argv]),
                **storage_config,
            )
            identity_fields = {
                key: value for key, value in metadata.items()
                if key not in ("checkpoint_path", "checkpoint_sha256", "reproduce_command", "resume_check")
            }
            identity = digest(identity_fields)
            recorder = ExperimentRecorder.create(output, metadata).start()
            print(f"Run directory: {recorder.path}", flush=True)
            cfg.output_dir = str(recorder.path)
            self._setup()
            self.criterion.matcher.register_forward_pre_hook(fp32_matcher_inputs)
            self.optimizer, self.lr_scheduler = cfg.optimizer, cfg.lr_scheduler
            self.lr_warmup_scheduler = cfg.lr_warmup_scheduler
            best = None
            if args.resume:
                state = torch.load(args.resume, map_location="cpu", weights_only=True)
                if state["relearn_identity"] != identity:
                    config_path = args.resume.parent / "config.json"
                    source_run = json.loads((args.resume.parent / "run.json").read_text())
                    if file_sha256(config_path) != source_run["config_sha256"]:
                        raise ValueError("Recovery run config fingerprint mismatch")
                    source_config = json.loads(config_path.read_text())
                    source_runner = source_config["runner_sha256"]
                    if source_runner not in (
                        identity_fields["runner_sha256"], LEGACY_FP16_MATCHER_RUNNER,
                        LEGACY_FP32_MATCHER_RUNNER, LEGACY_EPOCH_OVERRIDE_RUNNER,
                    ):
                        raise ValueError("Checkpoint runner version is not supported for recovery")
                    recovery_fields = dict(identity_fields, epochs=source_config["epochs"], runner_sha256=source_runner,
                                           project_commit=source_config["project_commit"])
                    if source_runner == LEGACY_FP16_MATCHER_RUNNER:
                        del recovery_fields["matcher_precision"]
                    if state["relearn_identity"] != digest(recovery_fields):
                        raise ValueError("Checkpoint settings or data do not match this run")
                self.load_state_dict(state)
                torch.set_rng_state(state["cpu_rng"])
                torch.cuda.set_rng_state(state["cuda_rng"])
                best = state["previous_best"]
                previous_selection = args.resume.parent / f"selection_{self.last_epoch:04d}.json"
                if previous_selection.is_file():
                    best = json.loads(previous_selection.read_text())
                if best is not None and file_sha256(best["checkpoint"]["path"]) != best["checkpoint"]["sha256"]:
                    raise ValueError("Previous best checkpoint fingerprint mismatch")
                if not previous_selection.is_file():
                    # The prior run may have stopped after saving and before validation committed.
                    train_executed = True
                    best = self.select_checkpoint(self.last_epoch, args.resume.resolve(), best)
                if self.last_epoch + 1 >= args.epochs:
                    recorder.finalize("PARTIAL", training_executed=train_executed,
                                      evidence="Recovery checkpoint reached the requested epoch count")
                    return

            for epoch in range(self.last_epoch + 1, metadata["epochs"]):
                train_loader.generator.manual_seed(seed + epoch)
                if short_check:
                    torch.cuda.reset_peak_memory_stats()
                    updates = []
                    hook = self.optimizer.register_step_post_hook(lambda *_: updates.append(True))
                try:
                    stats = train_one_epoch(
                        self.model, self.criterion, FirstBatch(train_loader) if short_check else train_loader,
                        self.optimizer, self.device, epoch, max_norm=cfg.clip_max_norm, print_freq=cfg.print_freq,
                        ema=self.ema, scaler=self.scaler, lr_warmup_scheduler=self.lr_warmup_scheduler,
                    )
                finally:
                    if short_check:
                        hook.remove()
                train_executed = True
                if not self.optimizer.state or (short_check and len(updates) != 1):
                    raise RuntimeError("AdamW did not complete an optimizer update")
                recorder.log(epoch=epoch, step=0, phase="train", metrics=stats)
                self.last_epoch = epoch
                if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                    self.lr_scheduler.step()
                if not short_check:
                    checkpoint = recorder.path / f"epoch_{epoch:04d}.pt"
                    save_training_checkpoint(checkpoint, dict(
                        self.state_dict(), relearn_identity=identity, previous_best=best,
                        cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                    ), recorder.config)
                    recorder.checkpoint(checkpoint, epoch=epoch, role="latest_recovery")
                    prune_checkpoints(recorder, checkpoint, best)

                if short_check:
                    records = self.infer_validation(check_roundtrip=True)
                    torch.cuda.synchronize()
                    result = {
                        "train_batches": 1, "train_loss": stats["loss"], "optimizer_updated": True,
                        "epoch_index": epoch, "matcher_precision": "fp32",
                        "validation_predictions": [
                            {"image_id": item[0]["image_id"], "kept_boxes": len(item[3]),
                             "target_class_ids": item[2].tolist()} for item in records
                        ],
                        "validation_box_roundtrip": True, "blocked_evaluation_images": dict(blocked),
                        "evaluation_mode": evaluation_mode,
                        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                    }
                    if args.diagnostic:
                        result["diagnostic_coco_evaluator_checked"] = coco_metrics(records, class_names)["map50_95"] is not None
                        if not result["diagnostic_coco_evaluator_checked"]:
                            raise RuntimeError("Diagnostic COCO evaluator did not return mAP")
                    recorder.artifact("smoke.json", result)
                    print(json.dumps(result, indent=2))
                    recorder.finalize("PARTIAL", training_executed=True, evidence="One AdamW step and validation inference")
                    return

                best = self.select_checkpoint(epoch, checkpoint, best)
                prune_checkpoints(recorder, checkpoint, best)

            recorder.finalize(
                "PARTIAL" if args.diagnostic else "COMPLETED", training_executed=True,
                evidence="Full training and diagnostic validation" if args.diagnostic else "Full training and epoch validation",
            )

        def infer_validation(self, *, check_roundtrip=False):
            require_training_space(recorder.path, recorder.config, "validation")
            model = self.ema.module if self.ema else self.model
            return list(validation_records(model, self.postprocessor, val_loader, self.device,
                                           check_roundtrip=check_roundtrip))

        def select_checkpoint(self, epoch, checkpoint, best):
            metrics = coco_metrics(self.infer_validation(), class_names)
            score = metrics["map50_95"]
            if score is None:
                raise ValueError("Validation mAP is undefined")
            recorder.log(epoch=epoch, step=0, phase="validation", metrics={"map50_95": score})
            recorder.artifact(f"validation_{epoch:04d}.json", {
                **metrics, "evaluation_mode": evaluation_mode,
                "validation_images": len(val_loader.dataset), "unverified_normal_boxes": blocked["val"],
            })
            if best is None or score > best["score"]:
                best = {"score": score, "checkpoint": recorder.checkpoint(
                    checkpoint, epoch=epoch, role="best_validation"
                )}
            recorder.artifact(f"selection_{epoch:04d}.json", best)
            return best

    try:
        require_training_space(output, storage_config, "startup")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this process")
        TASKS["detection"] = CommonInputSolver
        official.main(argparse.Namespace(
            config=str(variant_config), resume=None, tuning=None, device="cuda", seed=seed,
            use_amp=True, output_dir=str(output), summary_dir=None, test_only=False,
            print_method="builtin", print_rank=0, local_rank=None,
            update=[
                "num_classes=47", "remap_mscoco_category=false", "eval_spatial_size=[448,448]",
                "PResNet.pretrained=false", "scaler.init_scale=256", f"epoches={1 if args.smoke else args.epochs}",
                "train_dataloader.dataset.transforms.ops=[]", "val_dataloader.dataset.transforms.ops=[]",
                "train_dataloader.collate_fn.scales=null",
            ],
        ))
    except BaseException as error:
        disk_stop = storage_exhausted(error)
        if recorder is not None and recorder.state["status"] == "RUNNING":
            try:
                status = "INTERRUPTED" if disk_stop or isinstance(error, KeyboardInterrupt) else "FAILED"
                recorder.finalize(status, training_executed=train_executed, evidence=str(error))
            except OSError as record_error:
                if not disk_stop or not storage_exhausted(record_error):
                    raise
        if not disk_stop:
            raise
        report_disk_stop(error)
    finally:
        TASKS["detection"] = base_solver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Run one Train batch and two Validation images")
    mode.add_argument("--train", action="store_true", help="Run the full Train and Validation splits")
    parser.add_argument("--diagnostic", action="store_true", help="Include unverified normal boxes in diagnostic evaluation")
    parser.add_argument("--upstream", type=Path, required=True, help="Pinned RT-DETR repository root")
    parser.add_argument("--mv-root", type=Path, default=ROOT.parent / "MV")
    parser.add_argument("--data-config", type=Path, default=ROOT / "project/configs/data.47.local.json")
    parser.add_argument("--output", type=Path, help="Override the mode-specific run directory")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--resume", type=Path, help="Explicitly resume from a local recovery checkpoint")
    parser.add_argument("--resume-check", action="store_true", help="Validate a recovery checkpoint with one batch")
    args = parser.parse_args()
    if args.epochs < 1 or (args.smoke and args.resume):
        parser.error("epochs must be positive and --resume requires --train")
    if args.resume_check and not args.resume:
        parser.error("--resume-check requires --train and --resume")
    try:
        run(args)
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

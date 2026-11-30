"""Train one model against the project's fixed Real-IAD training split."""
import argparse
from collections import Counter
from datetime import datetime
from functools import partial
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn

from relearn.adapters import build_loader
from relearn.data import Manifest, load_config
from training_storage import (
    disk_stop, register_checkpoint, require_training_space, save_training_checkpoint,
)
from training_report import evaluate_split, write_report

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("hvq_trans", "dinomaly_small", "yolo11s")


def upstream_path(model):
    path = ROOT / "workspace/third_party" / model
    if not (path / "models").is_dir():
        raise ValueError(f"공식 소스가 필요합니다. python3 project/scripts/fetch_upstreams.py --model {model}")
    sys.path.insert(0, str(path))
    return path


def hvq_model(loader):
    path = upstream_path("hvq_trans")
    sys.path.insert(0, str(path / "tools/distributed"))
    from models.HVQ_TR_switch import HVQ_TR_switch, build_position_embedding

    model = HVQ_TR_switch(channel=272, embed_dim=256)
    # EfficientNet's final feature layer has stride 16.
    model.feature_size = (28, 28)
    model.pos_embed = build_position_embedding("learned", model.feature_size, 256)
    item_ids = loader.dataset.item_ids or loader.dataset.source.classes.item_ids
    for name in ("quantize_list_1", "quantize_list_2", "quantize_list_3",
                 "quantize_list_4", "quantize_list_5", "output_proj_list"):
        setattr(model, name, getattr(model, name)[:len(item_ids)])

    def loss(batch, device, step):
        result = model({"image": batch["image"].to(device), "clslabel": batch["clslabel"]})
        return result["loss"], {"reconstruction": result["feature_loss"].detach(),
                                "latent": result["latent_loss"].detach()}

    return model, loss, item_ids


def dinomaly_model():
    path = upstream_path("dinomaly_small")
    # Upstream's encoder downloader uses a working-directory-relative cache.
    previous = Path.cwd()
    try:
        os.chdir(path)
        from models import vit_encoder
        from models.uad import ViTill
        from models.vision_transformer import Block, bMlp, LinearAttention2

        encoder = vit_encoder.load("dinov2reg_vit_small_14")
    finally:
        os.chdir(previous)
    from utils import global_cosine_hm_percent

    encoder.requires_grad_(False)
    bottleneck = nn.ModuleList([bMlp(384, 384 * 4, 384, drop=0.4)])
    decoder = nn.ModuleList([
        Block(dim=384, num_heads=6, mlp_ratio=4, qkv_bias=True,
              norm_layer=partial(nn.LayerNorm, eps=1e-8), attn_drop=0.,
              attn=LinearAttention2)
        for _ in range(8)
    ])
    for module in nn.ModuleList([bottleneck, decoder]).modules():
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.01, a=-0.03, b=0.03)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)
    model = ViTill(encoder=encoder, bottleneck=bottleneck, decoder=decoder,
                   target_layers=list(range(2, 10)), mask_neighbor_size=0,
                   fuse_layer_encoder=[[0, 1, 2, 3], [4, 5, 6, 7]],
                   fuse_layer_decoder=[[0, 1, 2, 3], [4, 5, 6, 7]])

    def loss(batch, device, step):
        encoded, decoded = model(batch[0].to(device))
        p = min(0.9 * step / 1000, 0.9)
        groups = [global_cosine_hm_percent([a], [b], p=p, factor=0.1)
                  for a, b in zip(encoded, decoded, strict=True)]
        return torch.stack(groups).mean(), {f"feature group {i}": value.detach()
                                             for i, value in enumerate(groups, 1)}

    return model, loss, None


def yolo_model(loader):
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils import DEFAULT_CFG

    classes = loader.dataset.source.classes.classes
    names = {key: entry["name"] for key, entry in classes.items()}
    model = DetectionModel("yolo11s.yaml", nc=len(names), verbose=False)
    model.args = DEFAULT_CFG
    model.names = names

    def loss(batch, device, step):
        targets = {key: batch[key].to(device) for key in ("batch_idx", "cls", "bboxes")}
        targets["img"] = batch["img"].to(device).float().div_(255)
        value, components = model.loss(targets)
        return value / len(targets["img"]), dict(zip(("box", "classification", "DFL"), components, strict=True))

    return model, loss, names


def optimizer_for(name, parameters, total_steps):
    if name == "dinomaly_small":
        from optimizers import StableAdamW
        from utils import WarmCosineScheduler

        optimizer = StableAdamW(parameters, lr=2e-3, betas=(0.9, 0.999),
                                weight_decay=1e-4, amsgrad=True, eps=1e-10)
        scheduler = WarmCosineScheduler(optimizer, base_value=2e-3, final_value=2e-4,
                                        total_iters=total_steps, warmup_iters=min(100, total_steps // 10))
    else:
        lr = 1e-4 if name == "hvq_trans" else 1e-3
        weight_decay = 1e-4 if name == "hvq_trans" else 5e-4
        optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps, eta_min=lr / 10)
    return optimizer, scheduler


def build_model(name, loader):
    if name == "hvq_trans":
        return hvq_model(loader)
    if name == "dinomaly_small":
        return dinomaly_model()
    return yolo_model(loader)


def dataset_stats(loader):
    records = loader.dataset.source.records
    boxes = Counter(
        label["class_id"] for record in records for label in record.annotations
    )
    class_images = Counter(
        class_id for record in records for class_id in {label["class_id"] for label in record.annotations}
    )
    return {
        "Train totals": {"Images": len(records), "Products": len({r.product_key for r in records})},
        "Item image counts": dict(sorted(Counter(r.item for r in records).items())),
        "View image counts": dict(sorted(Counter(r.view for r in records).items())),
        "Class annotated box counts": {str(k): v for k, v in sorted(boxes.items())},
        "Class annotated image counts": {str(k): v for k, v in sorted(class_images.items())},
    }


def codebook_usage(model, item_ids, device):
    usage = {}
    for item, index in item_ids.items():
        books = [getattr(model, f"quantize_list_{level}")[index] for level in range(1, 6)]
        usage[item] = slots = [torch.zeros(book.n_embed, dtype=torch.bool, device=device) for book in books]
        for book, seen in zip(books, slots, strict=True):
            def record(module, inputs, output, seen=seen):
                if module.training:
                    seen[output[2].flatten()] = True
            book.register_forward_hook(record)
    return usage


def validation_summary(name, metrics):
    if name == "yolo11s":
        summary = {key: metrics[key] for key in ("mAP50", "mAP75", "mAP50-95")}
    else:
        summary = {f"{level} {key}": metrics[level][key] for level in ("image", "product")
                   for key in ("AUROC", "AP")}
    return summary | {"evaluation loss": metrics.get("eval loss")}


def stop_nonfinite(output, epoch, batch, metric):
    message = f"에포크 {epoch}, 배치 {batch}에서 {metric}에 NaN 또는 Inf가 발생했습니다."
    (output / "failure.md").write_text(f"# 학습 중단\n\n{message}\n", encoding="utf-8")
    raise FloatingPointError(message)


def train(args, loader, device, manifest, output):
    require_training_space(output, manifest.config, "startup")
    output.mkdir(parents=True, exist_ok=False)
    model, loss_fn, labels = build_model(args.model, loader)
    model.to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    updates_per_epoch = math.ceil(len(loader) / args.accumulate)
    optimizer, scheduler = optimizer_for(args.model, parameters, updates_per_epoch * args.epochs)
    settings = vars(args) | {"config": str(args.config.resolve()), "output": str(output),
                            "csv_sha256": manifest.digest, "labels": labels,
                            "precision": "fp32"}
    settings["model_stats"] = {"Parameters": sum(p.numel() for p in model.parameters()),
                               "Trainable parameters": sum(p.numel() for p in parameters)}
    settings["dataset_stats"] = dataset_stats(loader)
    (output / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"{args.model}: {args.epochs} epochs, batch {args.batch_size}, "
          f"accumulate {args.accumulate}, output {output}", flush=True)

    step = 0
    train_losses = []
    history = []
    checkpoints = []
    best = None
    run_start = perf_counter()
    track_usage = codebook_usage(model, labels, device) if args.model == "hvq_trans" else {}
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.model == "hvq_trans":
            model.enc.eval()
        loader.dataset.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        window_size = 0
        epoch_loss = 0.0
        batch_samples = []
        components = Counter()
        clipped = 0
        gradient_norms = []
        for slots in track_usage.values():
            for slot in slots:
                slot.zero_()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        training_start = perf_counter()
        for index, batch in enumerate(loader, start=1):
            size = len(batch[0]) if args.model == "dinomaly_small" else len(
                batch["image" if args.model == "hvq_trans" else "img"]
            )
            loss, parts = loss_fn(batch, device, step)
            batch_loss = float(loss.detach())
            if not math.isfinite(batch_loss):
                stop_nonfinite(output, epoch, index, "학습 손실")
            (loss * size).backward()
            window_size += size
            epoch_loss += batch_loss * size
            components.update({key: float(value) * size for key, value in parts.items()})
            if index % args.accumulate == 0 or index == len(loader):
                for parameter in parameters:
                    if parameter.grad is not None:
                        parameter.grad.div_(window_size)
                norm = 0.1 if args.model != "yolo11s" else 10.0
                grad_norm = float(nn.utils.clip_grad_norm_(parameters, norm))
                if not math.isfinite(grad_norm):
                    stop_nonfinite(output, epoch, index, "그래디언트 노름")
                gradient_norms.append(grad_norm)
                clipped += grad_norm > norm
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                window_size = 0
                step += 1
            if index == 1 or index % 100 == 0 or index == len(loader):
                batch_samples.append((index, batch_loss))
                print(f"epoch {epoch}/{args.epochs}, batch {index}/{len(loader)}, loss {batch_loss:.5f}",
                      flush=True)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds = perf_counter() - training_start
        train_peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
        train_losses.append(epoch_loss / len(loader.dataset))
        print(f"epoch {epoch}/{args.epochs}, train loss {train_losses[-1]:.5f}", flush=True)
        item_usage = {item: float(torch.cat(slots).float().mean()) for item, slots in track_usage.items()}
        row = {"epoch": epoch, "loss": train_losses[-1], "batch samples": batch_samples,
               "components": {key: value / len(loader.dataset) for key, value in components.items()},
               "train seconds": train_seconds, "images/s": len(loader.dataset) / train_seconds,
               "peak train MiB": train_peak, "updates": len(gradient_norms), "clipped": clipped,
               "mean grad norm": float(np.mean(gradient_norms)), "max grad norm": max(gradient_norms),
               "lr": optimizer.param_groups[0]["lr"], "nonfinite": 0, "codebook usage": item_usage}
        history.append(row)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        val_start = perf_counter()
        detailed = epoch == args.epochs
        require_training_space(output, manifest.config, "validation")
        metrics = evaluate_split(args.model, model, manifest, device, output, settings, "val", detailed=detailed)
        thresholds = metrics["thresholds"]
        row.update({"val seconds": perf_counter() - val_start,
                    "run seconds": perf_counter() - run_start,
                    "peak val MiB": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
                    "validation": validation_summary(args.model, metrics), "thresholds": thresholds})
        metric_name = "mAP50-95" if args.model == "yolo11s" else "product AUROC"
        score = row["validation"][metric_name]
        checkpoint = output / f"epoch-{epoch:04d}.pt"
        save_training_checkpoint(checkpoint, {
            "epoch": epoch, "step": step, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "settings": settings, "train_loss_by_epoch": train_losses,
            "history": history, "thresholds": thresholds,
        }, manifest.config)
        record = {"epoch": epoch, "step": step, "file": checkpoint.name,
                  "validation": row["validation"], "thresholds": thresholds}
        checkpoints.append(record)
        if score is not None and math.isfinite(score) and (
            best is None or score > best["validation"][metric_name]
        ):
            best = record
        register_checkpoint(output, checkpoints, record, best, metric_name)
        settings["model_stats"]["Checkpoint MiB"] = checkpoint.stat().st_size / 2**20
        write_report(args.model, manifest, output, settings, epoch, train_losses, "val", metrics,
                     checkpoint.name, history=history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-data", action="store_true", help="Read a training batch and exit before model setup")
    mode.add_argument("--test-only", type=Path, metavar="CHECKPOINT", help="Evaluate the Test split with a local checkpoint")
    mode.add_argument("--val-only", type=Path, metavar="CHECKPOINT", help="Build a separate detailed validation report")
    args = parser.parse_args()
    if args.epochs < 1 or args.workers < 0:
        parser.error("--epochs >= 1 and --workers >= 0 required")
    args.accumulate = 16 // args.batch_size
    manifest = Manifest.read(load_config(args.config))
    seed = int(manifest.config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    loader = build_loader(args.model, manifest, "train", args.batch_size, args.workers)
    if args.check_data:
        next(iter(loader))
        print(f"{args.model}: {len(loader.dataset)} training images; first batch OK")
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA를 사용할 수 없습니다. CUDA PyTorch 환경에서 실행하고 torch.cuda.is_available()을 확인하세요.")
    checkpoint_path = args.test_only or args.val_only
    output = args.output or ROOT / "workspace/runtime/training" / (
        f"{args.model}-{datetime.now():%Y%m%d-%H%M%S}"
    )
    if checkpoint_path:
        output = checkpoint_path.parent
    try:
        if checkpoint_path:
            evaluate_checkpoint(args, loader, device, manifest, checkpoint_path, output, parser)
        else:
            train(args, loader, device, manifest, output)
    except (OSError, RuntimeError) as error:
        disk_stop(output, error)


def evaluate_checkpoint(args, loader, device, manifest, checkpoint_path, output, parser):
    require_training_space(output, manifest.config, "startup")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    settings = checkpoint["settings"]
    if settings["model"] != args.model or settings["csv_sha256"] != manifest.digest:
        parser.error("체크포인트와 모델 또는 CSV가 일치하지 않습니다.")
    model, _, labels = build_model(args.model, loader)
    if settings["labels"] != labels:
        parser.error("체크포인트와 품목 또는 클래스 매핑이 일치하지 않습니다.")
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    split = "test" if args.test_only else "val"
    if split == "val":
        output = output / "evaluation" / f"epoch-{checkpoint['epoch']}"
    output.mkdir(parents=True, exist_ok=True)
    thresholds = checkpoint.get("thresholds")
    required_thresholds = {"image", "product", "box" if args.model == "yolo11s" else "pixel"}
    if split == "test" and not required_thresholds.issubset(thresholds or {}):
        # Older and intermediate checkpoints may lack thresholds from a detailed validation.
        require_training_space(output, manifest.config, "validation")
        thresholds = evaluate_split(args.model, model, manifest, device, output, settings, "val")["thresholds"]
    require_training_space(output, manifest.config, f"{split} evaluation")
    metrics = evaluate_split(args.model, model, manifest, device, output, settings, split, thresholds=thresholds)
    write_report(args.model, manifest, output, settings, checkpoint["epoch"],
                 checkpoint["train_loss_by_epoch"], split, metrics, checkpoint_path.name,
                 history=checkpoint.get("history"))


if __name__ == "__main__":
    main()

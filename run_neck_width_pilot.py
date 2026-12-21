"""Paired pilot for selective YOLO11n neck-width slimming.

Both arms construct their architecture from a local YAML and load the same
COCO-pretrained yolo11n.pt weights. The neckwidth_transfer arm also copies
compatible channel subsets into resized layers. The neckwidth_prefix arm
uses the same transfer scope with contiguous prefix indices.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO
from ultralytics.models.yolo.detect.train import DetectionTrainer
import torch

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
DATA = r"D:\YOLO-Research\baseline\VOC\VOC_custom.yaml"
PRETRAINED = r"D:\YOLO-Research\yolo11n.pt"
TEACHER = Path(r"D:\YOLO-Research\baseline\VOC\baseline_50epoch\weights\best.pt")

MODELS_BY_ARM = {
    "base": MODELS / "yolo11n_voc_base.yaml",
    "neckwidth": MODELS / "yolo11n_neckwidth_p4_112_p5_224.yaml",
    "neckwidth_transfer": MODELS / "yolo11n_neckwidth_p4_112_p5_224.yaml",
    "neckwidth_prefix": MODELS / "yolo11n_neckwidth_p4_112_p5_224.yaml",
    "neckwidth_distill": MODELS / "yolo11n_neckwidth_p4_112_p5_224.yaml",
}


def branch_indices(old_widths, new_widths, *, align_branches=True):
    if not align_branches:
        return list(range(sum(new_widths)))
    indices = []
    offset = 0
    for old_width, new_width in zip(old_widths, new_widths, strict=True):
        indices.extend(range(offset, offset + new_width))
        offset += old_width
    return indices


@torch.no_grad()
def transfer_channels(model, weights, *, align_branches=True):
    """Transfer the same tensors using branch-aligned or contiguous indices."""
    def indices(old, new):
        return branch_indices(old, new, align_branches=align_branches)

    inputs = {
        "model.16.cv1.conv.weight": indices((128, 128), (112, 128)),
        "model.19.cv1.conv.weight": indices((64, 128), (64, 112)),
        "model.22.cv1.conv.weight": indices((128, 256), (112, 256)),
        "model.22.m.0.cv3.conv.weight": indices((64, 64), (56, 56)),
    }
    for i in (13, 19, 22):
        old = weights.model[i].c
        new = model.model[i].c
        inputs[f"model.{i}.cv2.conv.weight"] = indices((old,) * 3, (new,) * 3)

    source = weights.state_dict()
    class_lookup = {name: i for i, name in weights.names.items()}
    class_rows = [(i, class_lookup[name]) for i, name in model.names.items() if name in class_lookup]
    copied = 0
    for key, target in model.state_dict().items():
        if key not in source or int(key.split(".")[1]) < 11:
            continue
        value = source[key]
        if key.startswith("model.23.cv3.") and key.split(".")[4] == "2":
            for dst_row, src_row in class_rows:
                target[dst_row].copy_(value[src_row].reshape(-1)[:target[dst_row].numel()].reshape_as(target[dst_row]))
            continue
        if value.shape == target.shape and key not in inputs:
            continue
        if value.ndim != target.ndim or any(a < b for a, b in zip(value.shape, target.shape)):
            raise ValueError(f"Cannot migrate {key}: {value.shape} -> {target.shape}")
        layer = int(key.split(".")[1])
        if layer in (13, 19, 22) and key.startswith(f"model.{layer}.cv1."):
            old = weights.model[layer].c
            new = model.model[layer].c
            if value.ndim:
                value = value[indices((old, old), (new, new))]
        if key in inputs:
            value = value[:, inputs[key]]
        target.copy_(value[tuple(slice(0, size) for size in target.shape)])
        copied += 1
    rule = "branch-aligned" if align_branches else "prefix"
    print(f"CHANNEL_TRANSFER ({rule}): {copied} resized tensors, {len(class_rows)} class rows per scale")


class WidthTransferTrainer(DetectionTrainer):
    align_branches = True

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        if weights is None:
            raise ValueError("Channel transfer requires the original pretrained checkpoint.")
        transfer_channels(model, weights, align_branches=self.align_branches)
        return model


class WidthPrefixTrainer(WidthTransferTrainer):
    align_branches = False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=MODELS_BY_ARM, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--data", type=Path, default=Path(DATA))
    parser.add_argument("--teacher", type=Path, default=TEACHER)
    parser.add_argument("--project", type=Path, default=ROOT / "runs")
    args = parser.parse_args()

    distill = args.arm == "neckwidth_distill"
    if not args.data.is_file():
        parser.error(f"Dataset config does not exist: {args.data}")
    if distill and not args.teacher.is_file():
        parser.error(f"Teacher checkpoint does not exist: {args.teacher}")
    distill_args = {"distill_model": str(args.teacher.resolve()), "dis": 6.0} if distill else {}
    model = YOLO(str(MODELS_BY_ARM[args.arm]))
    trainers = {
        "neckwidth_transfer": WidthTransferTrainer,
        "neckwidth_distill": WidthTransferTrainer,
        "neckwidth_prefix": WidthPrefixTrainer,
    }
    model.train(
        trainer=trainers.get(args.arm),
        data=str(args.data.resolve()),
        pretrained=PRETRAINED,
        epochs=args.epochs,
        imgsz=640,
        batch=args.batch,
        device=args.device,
        workers=0,
        seed=args.seed,
        deterministic=True,
        optimizer="auto",
        project=str(args.project.resolve()),
        name=f"{args.arm}_e{args.epochs}_s{args.seed}",
        exist_ok=False,
        verbose=True,
        **distill_args,
    )


if __name__ == "__main__":
    main()

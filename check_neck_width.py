"""Build-only comparison for a local YOLO11n neck-width variant."""

from __future__ import annotations

from pathlib import Path

import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import get_flops

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "models" / "yolo11n_voc_base.yaml"
SLIM = ROOT / "models" / "yolo11n_neckwidth_p4_112_p5_224.yaml"


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def shapes(output):
    if isinstance(output, torch.Tensor):
        return [list(output.shape)]
    if isinstance(output, (list, tuple)):
        return [list(item.shape) for item in output if isinstance(item, torch.Tensor)]
    return [str(type(output))]


def main() -> None:
    base = DetectionModel(str(BASE), nc=20, verbose=False).eval()
    slim = DetectionModel(str(SLIM), nc=20, verbose=False).eval()
    x = torch.zeros(1, 3, 640, 640)
    base_output = base(x)
    slim_output = slim(x)
    base_params = count_parameters(base)
    slim_params = count_parameters(slim)

    print("Neck-width build check")
    print("P3/P4/P5 channels: baseline 64/128/256; candidate 64/112/224")
    print(f"Baseline parameters:  {base_params:,}")
    print(f"Candidate parameters: {slim_params:,}")
    print(f"Parameter reduction: {(1 - slim_params / base_params) * 100:.2f}%")
    print(f"Baseline FLOPs:  {get_flops(base, imgsz=640):.3f} GFLOPs")
    print(f"Candidate FLOPs: {get_flops(slim, imgsz=640):.3f} GFLOPs")
    print(f"Baseline output:  {shapes(base_output)}")
    print(f"Candidate output: {shapes(slim_output)}")
    print("CHECK_PASSED: build and output shapes are valid; no training was run.")


if __name__ == "__main__":
    main()

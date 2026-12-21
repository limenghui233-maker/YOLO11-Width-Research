import csv
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATA = "D:/YOLO-Research/baseline/VOC/VOC_custom.yaml"
PREFIX_RUNS = ROOT / "voc_prefix_e50_20261121_130204"
OUTPUT = ROOT / "voc_transfer_e50_test"


def main():
    checkpoints = {
        (0, "prefix"): PREFIX_RUNS / "neckwidth_prefix_e50_s0-3",
        (0, "aligned"): ROOT / "voc_full_runs/neckwidth_transfer_e50_s0",
        (42, "prefix"): PREFIX_RUNS / "neckwidth_prefix_e50_s42",
        (42, "aligned"): ROOT / "voc_full_runs/neckwidth_transfer_e50_s42",
    }
    for run in checkpoints.values():
        if not (run / "weights/last.pt").is_file():
            raise FileNotFoundError(run / "weights/last.pt")

    OUTPUT.mkdir(exist_ok=True)
    scores = {}
    with (OUTPUT / "comparison.csv").open("w", newline="", encoding="utf-8") as report:
        writer = csv.writer(report)
        writer.writerow(["seed", "init", "mAP50_pct", "mAP50_95_pct", "checkpoint"])
        for (seed, init), run in checkpoints.items():
            checkpoint = run / "weights/last.pt"
            print(f"Evaluating seed={seed}, init={init}", flush=True)
            metrics = YOLO(str(checkpoint)).val(
                data=DATA, split="test", imgsz=640, batch=8, device=0,
                workers=0, rect=False, project=str(OUTPUT), name=f"{init}_s{seed}",
            )
            scores[seed, init] = 100 * metrics.box.map
            writer.writerow([seed, init, 100 * metrics.box.map50, scores[seed, init], checkpoint])
            report.flush()

    deltas = [scores[seed, "aligned"] - scores[seed, "prefix"] for seed in (0, 42)]
    for seed, delta in zip((0, 42), deltas):
        print(f"Seed {seed}: aligned - prefix = {delta:+.2f} pp")
    print(f"Mean difference: {sum(deltas) / len(deltas):+.2f} pp")
    print(f"Saved: {OUTPUT / 'comparison.csv'}")


if __name__ == "__main__":
    main()

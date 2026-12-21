"""Prepare the fixed COCO subset from the official ZIP files."""
import json
import random
from pathlib import Path
from zipfile import ZipFile

source = Path("D:/YOLO-Research/datasets/COCO2017")
root = Path(__file__).resolve().parent / "coco_subset_seed42"

with ZipFile(source / "annotations_trainval2017.zip") as archive:
    train = json.loads(archive.read("annotations/instances_train2017.json"))
    val = json.loads(archive.read("annotations/instances_val2017.json"))

categories = sorted(train["categories"], key=lambda c: c["id"])
assert len(categories) == 80 and len(train["images"]) == 118287 and len(val["images"]) == 5000
classes = {c["id"]: i for i, c in enumerate(categories)}
selected = random.Random(42).sample(sorted(i["id"] for i in train["images"]), 12000)
splits = {"train": selected[:10000], "val": selected[10000:], "test": sorted(i["id"] for i in val["images"])}
for split, ids in splits.items():
    data, folder = (val, "val2017") if split == "test" else (train, "train2017")
    id_set = set(ids)
    images = {i["id"]: i for i in data["images"] if i["id"] in id_set}
    labels = {i: [] for i in ids}
    for ann in data["annotations"]:
        i = ann["image_id"]
        if i not in labels or ann["iscrowd"]:
            continue
        im = images[i]
        w, h = im["width"], im["height"]
        x, y, bw, bh = ann["bbox"]
        x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + bw, w), min(y + bh, h)
        if x2 > x1 and y2 > y1:
            box = ((x1 + x2) / (2*w), (y1 + y2) / (2*h), (x2-x1)/w, (y2-y1)/h)
            labels[i].append(str(classes[ann["category_id"]]) + " " + " ".join(f"{v:.8f}" for v in box))
    image_dir, label_dir = root / "images" / split, root / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(source / f"{folder}.zip") as archive:
        assert sum(n.lower().endswith(".jpg") for n in archive.namelist()) == len(data["images"])
        for i in ids:
            name = images[i]["file_name"]
            assert Path(name).name == name
            (image_dir / name).write_bytes(archive.read(f"{folder}/{name}"))
            (label_dir / Path(name).with_suffix(".txt")).write_text("\n".join(labels[i]), encoding="utf-8")
    print(split, len(ids), "images", sum(map(len, labels.values())), "boxes", flush=True)
(root / "split_ids.json").write_text(json.dumps(splits), encoding="utf-8")
config = dict(path=root.as_posix(), train="images/train", val="images/val", test="images/test",
              names=[c["name"] for c in categories])
(root / "coco_subset.yaml").write_text(json.dumps(config, indent=2), encoding="utf-8")

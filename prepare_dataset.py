import random
from pathlib import Path
from shutil import copy2, rmtree

ROOT = Path(__file__).resolve().parent
MAX_BG = 12


def split_list(items):
    n = len(items)
    t1, t2 = int(n * 0.7), int(n * 0.85)
    return items[:t1], items[t1:t2], items[t2:]


if __name__ == "__main__":
    images_dir = ROOT / "prepared_photos"
    labels_dir = ROOT / "raw_labels"
    output_dir = ROOT / "dataset"

    coins, backgrounds = [], []
    for photo in sorted(images_dir.iterdir()):
        if photo.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        label = labels_dir / f"{photo.stem}.txt"
        if not label.exists():
            continue
        if label.stat().st_size > 0:
            coins.append((photo, label))
        else:
            backgrounds.append((photo, label))

    random.seed(42)
    random.shuffle(coins)
    random.shuffle(backgrounds)
    backgrounds = backgrounds[:MAX_BG]

    c_tr, c_val, c_te = split_list(coins)
    b_tr, b_val, b_te = split_list(backgrounds)
    splits = {
        "train": c_tr + b_tr,
        "val": c_val + b_val,
        "test": c_te + b_te,
    }

    if output_dir.exists():
        rmtree(output_dir)

    for split_name, items in splits.items():
        img_out = output_dir / "images" / split_name
        lbl_out = output_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for photo, label in items:
            copy2(photo, img_out / photo.name)
            copy2(label, lbl_out / label.name)

    yaml_text = "train: images/train\nval: images/val\ntest: images/test\n\nnames:\n  0: coin\n"
    (output_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")

    for name, items in splits.items():
        print(f"{name}: {len(items)}")
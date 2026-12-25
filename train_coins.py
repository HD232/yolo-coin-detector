import os
from pathlib import Path
from shutil import copy2

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / "settings"))
    from ultralytics import YOLO

    settings = dict(
        data=str(ROOT / "dataset" / "data.yaml"),
        imgsz=640,
        batch=8,
        device="cpu",
        workers=0,
        project=str(ROOT / "runs"),
    )

    model = YOLO(ROOT / "weights" / "yolo26n.pt")
    model.train(**settings, epochs=80, patience=20, seed=42, name="coins_yolo26n")

    best = Path(model.trainer.best)
    copy2(best, ROOT / "weights" / "best.pt")

    metrics = YOLO(best).val(**settings, split="test", name="test")
    print(f"Test mAP50: {metrics.box.map50:.4f}")
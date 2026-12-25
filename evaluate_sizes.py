import os
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent


def calc_iou(b1, b2):
    inter = max(0.0, min(b1[2], b2[2]) - max(b1[0], b2[0])) * max(0.0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


if __name__ == "__main__":
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / "settings"))
    from ultralytics import YOLO

    model = YOLO(ROOT / "weights" / "best.pt")
    images_dir = ROOT / "dataset" / "images" / "test"
    labels_dir = ROOT / "dataset" / "labels" / "test"

    err_w, err_h = [], []
    total_gt = matched = fp = 0

    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        with Image.open(img_path) as source:
            img = source.convert("RGB")
        w_img, h_img = img.size

        gt_boxes = []
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 5:
                    _, cx, cy, bw, bh = map(float, parts)
                    gt_boxes.append([
                        (cx - bw / 2) * w_img,
                        (cy - bh / 2) * h_img,
                        (cx + bw / 2) * w_img,
                        (cy + bh / 2) * h_img,
                    ])

        total_gt += len(gt_boxes)
        res = model.predict(img, conf=0.25, imgsz=640, device="cpu", verbose=False)[0]
        pred_boxes = res.boxes.xyxy.cpu().numpy().tolist()

        used = set()
        for pbox in pred_boxes:
            best_iou, best_idx = 0.0, -1
            for i, gbox in enumerate(gt_boxes):
                if i not in used:
                    iou = calc_iou(pbox, gbox)
                    if iou > best_iou:
                        best_iou, best_idx = iou, i

            if best_iou >= 0.5:
                used.add(best_idx)
                matched += 1
                gbox = gt_boxes[best_idx]
                err_w.append(abs((pbox[2] - pbox[0]) - (gbox[2] - gbox[0])))
                err_h.append(abs((pbox[3] - pbox[1]) - (gbox[3] - gbox[1])))
            else:
                fp += 1

    mae_w = sum(err_w) / len(err_w) if err_w else 0.0
    mae_h = sum(err_h) / len(err_h) if err_h else 0.0

    print(f"Всего объектов в test: {total_gt}")
    print(f"Совпало: {matched}")
    print(f"Пропущено: {total_gt - matched}")
    print(f"Ложных срабатываний: {fp}")
    print(f"MAE ширины: {mae_w:.2f} px")
    print(f"MAE высоты: {mae_h:.2f} px")
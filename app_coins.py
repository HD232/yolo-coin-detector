import base64
from io import BytesIO
import os
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import uvicorn
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / "settings"))

from ultralytics import YOLO

model = YOLO(ROOT / "weights" / "best.pt")
app = FastAPI(title="Детектирование монет и подсчёт суммы")

SILVER = ((1, 20.5), (2, 23.0), (5, 25.0))
COLORS = {1: (180, 0, 150), 2: (0, 160, 0), 5: (220, 80, 0), 10: (0, 0, 230)}


def warp_a4(img):
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = img.shape[0] * img.shape[1] * 0.15

    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(cnt) < min_area:
            break
        approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
        if len(approx) != 4:
            continue
        pts = approx.reshape(4, 2).astype("float32")
        s, diff = pts.sum(axis=1), np.diff(pts, axis=1)
        rect = np.array([pts[s.argmin()], pts[diff.argmin()], pts[s.argmax()], pts[diff.argmax()]], dtype="float32")
        out_w, out_h = (1485, 1050) if np.linalg.norm(rect[1] - rect[0]) > np.linalg.norm(rect[3] - rect[0]) else (1050, 1485)
        dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype="float32")
        warped = cv2.warpPerspective(img, cv2.getPerspectiveTransform(rect, dst), (out_w, out_h))
        # Баланс белого по листу А4 убирает жёлтый оттенок лампы
        p = np.maximum(np.percentile(warped, 90, axis=(0, 1)), 1.0).astype(np.float32)
        return np.clip(warped * (p.mean() / p), 0, 255).astype(np.uint8), 0.2
    return None, None


def yellowness(img, x1, y1, x2, y2):
    dx, dy = (x2 - x1) * 0.25, (y2 - y1) * 0.25
    crop = img[max(0, int(y1 + dy)):min(img.shape[0], int(y2 - dy)),
               max(0, int(x1 + dx)):min(img.shape[1], int(x2 - dx))]
    if crop.size == 0:
        return 128.0
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    l_ch, b_ch = lab[:, :, 0], lab[:, :, 2]
    valid = (l_ch > 40) & (l_ch < 235)
    return float(np.median(b_ch[valid])) if valid.sum() >= 20 else float(np.median(b_ch))


def draw_label(img, box, text, color, k):
    x1, y1, x2, y2 = map(int, box)
    thick, font, t_thick, pad = max(4, int(2 * k)), max(0.8, 0.6 * k), max(2, int(2 * k)), max(6, int(6 * k))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, t_thick)
    lx1 = min(x1, max(0, img.shape[1] - tw - pad * 2))
    ly2 = y1 if y1 >= th + pad * 2 else y1 + th + pad * 2
    cv2.rectangle(img, (lx1, ly2 - th - pad * 2), (lx1 + tw + pad * 2, ly2), color, -1)
    cv2.putText(img, text, (lx1 + pad, ly2 - pad), cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255), t_thick, cv2.LINE_AA)


@app.get("/")
def home():
    return FileResponse(ROOT / "templates" / "coins.html")


@app.post("/detect")
def detect(
    photo: bytes = Body(media_type="application/octet-stream"),
    mode: Literal["a4", "coin10", "card"] = Query("a4"),
    card_px: float = Query(0.0, ge=0.0),
    confidence: float = Query(0.35, ge=0.01, le=1.0),
):
    try:
        with Image.open(BytesIO(photo), formats=("JPEG", "PNG")) as source:
            rgb_image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Не удалось открыть фото. Выберите JPG или PNG.") from None

    work_img = cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2BGR)
    scale = None

    if mode == "a4":
        work_img, scale = warp_a4(work_img)
        if work_img is None:
            raise HTTPException(400, "Лист А4 не найден. Все 4 угла листа должны быть видны на тёмном фоне.")
    elif mode == "card":
        if card_px <= 10:
            raise HTTPException(400, "Отметьте 2 точки по длинному краю банковской карты (85.6 мм).")
        scale = 85.6 / card_px

    result = model.predict(work_img, conf=confidence, imgsz=640, device="cpu", verbose=False)[0]
    raw_coins = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        w_px, h_px = x2 - x1, y2 - y1
        raw_coins.append({
            "box": (x1, y1, x2, y2), "w_px": w_px, "h_px": h_px,
            "d_px": min(w_px, h_px), "conf": float(box.conf[0]),
            "yellow": yellowness(work_img, x1, y1, x2, y2),
        })

    if not raw_coins:
        raise HTTPException(400, "Монеты на фото не найдены. Попробуйте снизить порог уверенности.")

    scores = [c["yellow"] for c in raw_coins]
    if max(scores) - min(scores) >= 11.0:
        yellow_thr = max((min(scores) + max(scores)) / 2.0, 130.0)
    elif mode == "coin10":
        yellow_thr = max(max(scores) - 8.0, 131.0)
    else:
        yellow_thr = 138.0

    if mode == "coin10":
        yellow_d = [c["d_px"] for c in raw_coins if c["yellow"] >= yellow_thr]
        if not yellow_d:
            raise HTTPException(400, f"Монета 10 ₽ не найдена (макс. жёлтизна: {max(scores):.1f}). Выберите другой режим.")
        scale = 22.0 / float(np.median(yellow_d))

    drawn = work_img.copy()
    k = max(drawn.shape[:2]) / 1000.0
    coins_out, total_sum = [], 0

    for i, c in enumerate(raw_coins, start=1):
        d_mm = c["d_px"] * scale
        is_10 = c["yellow"] >= yellow_thr and 20.8 <= d_mm <= 23.4
        value = 10 if is_10 else min(SILVER, key=lambda s: abs(s[1] - d_mm))[0]
        total_sum += value

        draw_label(drawn, c["box"], f"#{i}: {value} RUB", COLORS[value], k)
        coins_out.append({
            "id": i, "value_rub": value,
            "width_px": round(c["w_px"], 1), "height_px": round(c["h_px"], 1),
            "diameter_mm": round(d_mm, 1), "confidence": round(c["conf"], 3),
        })

    jpeg = BytesIO()
    Image.fromarray(cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB)).save(jpeg, format="JPEG")
    return {
        "mode": mode, "scale_mm_per_px": round(scale, 4),
        "count": len(coins_out), "total_sum_rub": total_sum,
        "coins": coins_out, "image": base64.b64encode(jpeg.getvalue()).decode("ascii"),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
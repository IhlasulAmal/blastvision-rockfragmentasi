from pathlib import Path
import csv
from collections import Counter
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "runs" / "bomb_smoke_cpu" / "weights" / "best.pt"
SOURCE = ROOT / "mendeley_dataset"
OUT = ROOT / "runs" / "mendeley_inference_best"
CSV_PATH = OUT / "predictions.csv"

assert MODEL_PATH.is_file(), MODEL_PATH
assert SOURCE.is_dir(), SOURCE
OUT.mkdir(parents=True, exist_ok=True)

images = sorted(p for p in SOURCE.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
assert images, f"No images in {SOURCE}"

model = YOLO(str(MODEL_PATH))
rows = []
for i, image in enumerate(images, 1):
    result = model.predict(
        source=str(image),
        imgsz=320,
        conf=0.25,
        device="cpu",
        save=False,
        verbose=False,
    )[0]
    boxes = result.boxes
    count = len(boxes) if boxes is not None else 0
    confs = boxes.conf.cpu().tolist() if boxes is not None and boxes.conf is not None else []
    classes = boxes.cls.cpu().tolist() if boxes is not None and boxes.cls is not None else []
    class_names = [str(model.names[int(c)]) for c in classes]
    annotated = result.plot()
    out_img = OUT / image.relative_to(SOURCE)
    out_img.parent.mkdir(parents=True, exist_ok=True)
    import cv2
    cv2.imwrite(str(out_img), annotated)
    rows.append({
        "image": str(image.relative_to(SOURCE)),
        "detections": count,
        "mean_confidence": round(sum(confs) / len(confs), 6) if confs else 0.0,
        "classes": ";".join(class_names),
        "output": str(out_img.relative_to(OUT)),
    })
    if i % 25 == 0 or i == len(images):
        print(f"processed {i}/{len(images)}")

with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

counts = Counter(row["detections"] for row in rows)
print("model:", MODEL_PATH)
print("images:", len(rows))
print("images_with_detection:", sum(v for k, v in counts.items() if int(k) > 0))
print("total_detections:", sum(int(row["detections"]) for row in rows))
print("csv:", CSV_PATH)
print("output_dir:", OUT)
print("INFERENCE_OK")
assert CSV_PATH.is_file() and CSV_PATH.stat().st_size > 0
assert any(OUT.rglob("*.jpg")) or any(OUT.rglob("*.png"))

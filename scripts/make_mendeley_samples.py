from pathlib import Path
import csv
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "mendeley_dataset"
PRED = ROOT / "runs" / "mendeley_inference_best"
CSV_PATH = PRED / "predictions.csv"
OUT = PRED / "samples"
OUT.mkdir(parents=True, exist_ok=True)

rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
nonzero = [r for r in rows if int(r["detections"]) > 0]
zero = [r for r in rows if int(r["detections"]) == 0]
selected = nonzero[:4] + zero[:2]
assert len(selected) == 6, f"Only {len(selected)} samples available"

cards = []
for idx, row in enumerate(selected, 1):
    rel = Path(row["image"])
    src = SOURCE / rel
    out_img = PRED / row["output"]
    image = cv2.imread(str(out_img))
    if image is None:
        image = cv2.imread(str(src))
    assert image is not None, src
    image = cv2.resize(image, (640, 480), interpolation=cv2.INTER_AREA)
    label = f"{idx}. {rel.name} | detections={row['detections']} | conf={row['mean_confidence']}"
    cv2.rectangle(image, (0, 0), (639, 34), (20, 20, 20), -1)
    cv2.putText(image, label[:78], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    sample_path = OUT / f"sample_{idx:02d}_{rel.stem}.jpg"
    cv2.imwrite(str(sample_path), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cards.append(image)

sheet = np.zeros((480 * 3, 640 * 2, 3), dtype=np.uint8)
for i, card in enumerate(cards):
    y, x = divmod(i, 2)
    sheet[y*480:(y+1)*480, x*640:(x+1)*640] = card
sheet_path = OUT / "mendeley_samples_contact_sheet.jpg"
cv2.imwrite(str(sheet_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])

print("selected_samples:")
for i, r in enumerate(selected, 1):
    print(f"{i}: {r['image']} detections={r['detections']} confidence={r['mean_confidence']}")
print("contact_sheet:", sheet_path)
print("sample_dir:", OUT)
print("SAMPLES_OK")
assert sheet_path.is_file() and sheet_path.stat().st_size > 0
assert len(list(OUT.glob("sample_*.jpg"))) == 6

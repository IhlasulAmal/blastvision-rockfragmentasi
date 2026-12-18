from pathlib import Path
from ultralytics import YOLO

ROOT = Path(r"E:\01_Projects\Bom\CV")
DATA = ROOT / "bomb_rock_seg.yaml"
RUNS = ROOT / "runs"
model = YOLO("yolo11n-seg.pt")
results = model.train(
    data=str(DATA),
    epochs=1,
    imgsz=320,
    batch=2,
    workers=0,
    device="cpu",
    fraction=0.02,
    project=str(RUNS),
    name="bomb_smoke_yolo11n_seg",
    exist_ok=True,
    verbose=False,
    plots=True,
)
print("SMOKE_TRAIN_DONE")
print("RUN", RUNS / "bomb_smoke_yolo11n_seg")

from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "hf_rock_segmentation" / "data.yaml"
OUT = ROOT / "runs" / "bomb_smoke_cpu"
assert DATA.is_file(), DATA
print("python dataset:", DATA)
print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())

model = YOLO("yolo11n-seg.pt")
model.train(
    data=str(DATA),
    epochs=1,
    imgsz=320,
    batch=2,
    workers=0,
    device="cpu",
    project=str(ROOT / "runs"),
    name="bomb_smoke_cpu",
    exist_ok=True,
    cache=False,
    verbose=True,
)
print("output:", OUT)
print("results_csv:", (OUT / "results.csv").is_file())
print("best_pt:", (OUT / "weights" / "best.pt").is_file())
assert (OUT / "results.csv").is_file()
assert (OUT / "weights" / "last.pt").is_file()
print("SMOKE_TEST_OK")

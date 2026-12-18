# BlastVision — Rock Fragmentation Analysis

Repository kode, notebook eksperimen, dan model segmentasi fragmentasi batuan pasca-peledakan (**BlastVision-M2M** / proyek BOMB).

## Arsitektur & Alur Sistem

![Rancangan Sistem YOLO26n Segmentation](docs/Rancangan_Sistem_YOLO26n_Segmentation.png)

## Struktur Repository

```text
blastvision-rockfragmentasi/
├── bomb_cv/                 # Modul CV & analisis fragmentasi (pipeline & SAM wrapper)
├── scripts/                 # Pipeline akhir, aplikasi video, inferensi, & utilitas dataset
├── notebooks/               # Notebook eksperimen, persiapan split 70/20/10, & training Kaggle/Colab
├── tests/                   # Unit test pytest untuk bomb_cv
├── weights/
│   └── yolo26n_seg_rock_best.pt   # Model final YOLO26n-Seg hasil training (6,25 MB)
├── docs/                    # Diagram arsitektur & flowchart sistem
├── requirements.txt
└── pytest.ini
```

## Instalasi Cepat

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
pip install ultralytics
```

## Menjalankan Pengujian & Pipeline

```bash
# Jalankan unit test modul bomb_cv
pytest

# Jalankan pipeline akhir (sesuaikan argumen input/model)
python scripts/blastvision_final_pipeline.py --help

# Jalankan aplikasi video
python scripts/blastvision_video_app.py --help
```

## Model & Dataset

- **Model Final YOLO26n-Seg:** tersedia langsung di `weights/yolo26n_seg_rock_best.pt` (siap pakai untuk inferensi).
- **Model Pretrained SAM (opsional untuk `bomb_cv/sam_fragmentation.py`):** unduh checkpoint resmi Meta AI `sam_vit_b_01ec64.pth` dari [Segment Anything (Meta AI)](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) dan simpan di `external/models/sam_vit_b_01ec64.pth`.
- **Dataset, Hasil Eksperimen, & Dokumen Paper:** disimpan di Google Drive proyek BOMB ([Data & Backup (2026-12)](https://drive.google.com/drive/folders/1kPOUl27hh5o3Qz2FFWpHlN6fTTpvFbXg)).

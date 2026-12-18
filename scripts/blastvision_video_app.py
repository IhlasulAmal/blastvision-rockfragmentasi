"""BlastVision-M2M untuk citra dan video dengan antarmuka Bahasa Indonesia.

File ini adalah aplikasi baru. File ``e2-blastvision-final.ipynb`` dan
``blastvision_final_pipeline.py`` tidak diubah.

Contoh menjalankan di Google Colab setelah dependensi dan Google Drive siap::

    !python blastvision_video_app.py \
        --model /content/drive/MyDrive/rock-fragmentation/output/yolo26seg/yolo26n_seg_rock/weights/best.pt \
        --output /content/drive/MyDrive/rock-fragmentation/output/yolo26seg/yolo26n_seg_rock/blastvision_video \
        --share

Video diproses sebagai sejumlah frame sampel. P80 video adalah median P80
per frame, bukan distribusi massa gabungan dan bukan hasil pelacakan objek.
"""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import pandas as pd

from blastvision_final_pipeline import (
    AnalysisConfig,
    MaterialScenario,
    build_psd,
    calculate_bond_energy_range,
    calculate_scale_mm_per_px,
    measure_instances,
    resize_image,
    run_analysis,
)

# Nilai preset diminta untuk penggunaan awal. Untuk keputusan lapangan,
# verifikasi kembali dengan hasil uji Bond pada sampel material yang sama.
INDEKS_KERJA_MATERIAL: dict[str, float] = {
    "bauksit": 8.70,
    "batu kapur": 11.35,
    "hematit": 12.84,
    "bijih besi": 12.84,
    "kuarsa": 13.57,
    "granit": 15.13,
    "kerikil": 16.06,
    "kalkopirit": 21.61,
    "tembaga": 21.61,
}

SUMBER_PRESET = (
    "Preset awal yang diberikan pengguna; wajib diverifikasi dengan sumber "
    "literatur atau uji Bond untuk penggunaan lapangan."
)
JENIS_UJI_PRESET = "Bond Work Index (nilai referensi/preset awal)"


def _angka_positif_atau_none(nilai: float | int | None) -> float | None:
    """Ubah nilai positif menjadi float; nol/kosong menjadi None."""

    if nilai is None:
        return None
    angka = float(nilai)
    return angka if math.isfinite(angka) and angka > 0 else None


def buat_konfigurasi(
    ambang_keyakinan: float,
    ambang_iou: float,
    luas_minimum_px2: float,
    margin_tepi_px: int,
) -> AnalysisConfig:
    """Bangun konfigurasi inferensi dari kontrol antarmuka."""

    konfigurasi = AnalysisConfig(
        confidence=float(ambang_keyakinan),
        iou=float(ambang_iou),
        imgsz=640,
        max_side=960,
        min_area_px2=float(luas_minimum_px2),
        border_margin_px=int(margin_tepi_px),
        expected_detection_cap=300,
    )
    konfigurasi.validate()
    return konfigurasi


def buat_skenario_material(nama_material: str) -> MaterialScenario:
    """Buat skenario Bond dari satu material preset yang dipilih manual."""

    kunci = str(nama_material or "").strip().lower()
    if kunci not in INDEKS_KERJA_MATERIAL:
        pilihan = ", ".join(INDEKS_KERJA_MATERIAL)
        raise ValueError(f"Material tidak tersedia. Pilih salah satu: {pilihan}.")
    wi = INDEKS_KERJA_MATERIAL[kunci]
    skenario = MaterialScenario(
        name=kunci,
        wi_low_kwh_t=wi,
        wi_baseline_kwh_t=wi,
        wi_high_kwh_t=wi,
        wi_source=SUMBER_PRESET,
        wi_test_type=JENIS_UJI_PRESET,
        process_stage="skenario_kominusi_sederhana",
        ton_basis="metric_tonne",
    )
    skenario.validate()
    return skenario


def _konteks_inferensi():
    try:
        import torch

        return torch.inference_mode()
    except ImportError:
        return nullcontext()


def _tulis_json(path: Path, data: dict[str, Any]) -> None:
    def aman(nilai: Any) -> Any:
        if isinstance(nilai, dict):
            return {str(k): aman(v) for k, v in nilai.items()}
        if isinstance(nilai, (list, tuple)):
            return [aman(v) for v in nilai]
        if isinstance(nilai, Path):
            return str(nilai)
        if isinstance(nilai, np.generic):
            return nilai.item()
        if isinstance(nilai, float) and not math.isfinite(nilai):
            return None
        return nilai

    path.write_text(
        json.dumps(aman(data), ensure_ascii=False, indent=2), encoding="utf-8"
    )

TERJEMAHAN_KOLOM = {
    "fragment_id": "id_fragmen",
    "confidence": "confidence",
    "bbox_xywh_px": "kotak_xywh_px",
    "area_px2": "luas_px2",
    "ecd_px": "ecd_px",
    "length_px": "panjang_px",
    "width_px": "lebar_px",
    "perimeter_px": "keliling_px",
    "area_mm2": "luas_mm2",
    "ecd_mm": "ecd_mm",
    "length_mm": "panjang_mm",
    "width_mm": "lebar_mm",
    "perimeter_mm": "keliling_mm",
    "aspect_ratio": "rasio_aspek",
    "circularity": "sirkularitas",
    "border_cut": "terpotong_tepi",
    "included_in_distribution": "masuk_distribusi",
    "rejection_reason": "alasan_penolakan",
}


def _terjemahkan_peringatan(teks: str) -> str:
    padanan = {
        "Physical calibration unavailable; outputs remain in pixels and Bond energy is disabled.": (
            "Kalibrasi fisik tidak tersedia; ukuran tetap dalam pixel dan "
            "perhitungan Bond dinonaktifkan."
        ),
        "Detection count reached the configured output-cap warning threshold.": (
            "Jumlah deteksi mencapai ambang peringatan batas keluaran."
        ),
        "Rejected fragments were excluded from the PSD according to QC rules.": (
            "Fragmen yang ditolak tidak dimasukkan ke PSD sesuai aturan kendali mutu."
        ),
        "P80 D3 is an image-derived proxy, not a mass-sieve measurement.": (
            "P80 berbobot D³ adalah proxy dari citra, bukan pengukuran massa hasil ayakan."
        ),
    }
    return padanan.get(teks, teks)


def _plot_psd_indonesia(
    curve_path: Path,
    ringkasan: dict[str, Any],
    output_path: Path,
) -> Path | None:
    """Buat ulang grafik PSD dengan judul dan label Bahasa Indonesia."""

    if not curve_path.is_file():
        return None
    kurva = pd.read_csv(curve_path)
    if kurva.empty:
        return None
    import matplotlib.pyplot as plt

    psd = ringkasan["psd"]
    unit = str(psd["unit"])
    kolom_ukuran = f"size_{unit}"
    fig, axis = plt.subplots(figsize=(9, 6))
    axis.plot(
        kurva[kolom_ukuran],
        kurva["cumulative_number_percent"],
        label="Basis jumlah",
    )
    axis.plot(
        kurva[kolom_ukuran],
        kurva["cumulative_area_percent"],
        label="Basis luas proyeksi",
    )
    axis.plot(
        kurva[kolom_ukuran],
        kurva["cumulative_D3_proxy_percent"],
        label="Proxy massa D³",
    )
    axis.axhline(80, color="black", linestyle="--", linewidth=1)
    p80 = psd.get(f"P80_image_D3_proxy_{unit}")
    if p80 is not None:
        axis.axvline(float(p80), color="tab:red", linestyle="--", linewidth=1)
        axis.scatter([float(p80)], [80], color="tab:red", zorder=5)
    axis.set_title("Distribusi Ukuran Partikel Proyeksi")
    axis.set_xlabel(f"Equivalent circular diameter ({unit})")
    axis.set_ylabel("Kumulatif lolos (%)")
    axis.set_ylim(0, 105)
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _format_energi(energi: dict[str, Any] | None) -> list[str]:
    if energi is None:
        return ["- Perhitungan Bond: **tidak diaktifkan**"]
    dasar = energi["baseline"]
    baris = [
        "### Skenario energi Bond",
        f"- Material pilihan: **{energi['material_scenario']['name']}**",
        f"- Work Index: **{dasar['wi_kwh_t']:.2f} kWh/t**",
        f"- F80 asumsi dari citra/video: **{energi['f80_assumed_from_image_mm']:.3f} mm**",
        f"- Target P80 produk: **{energi['target_product_p80_mm']:.3f} mm**",
        f"- Energi spesifik: **{dasar['specific_energy_kwh_t']:.4f} kWh/t**",
    ]
    if dasar["theoretical_power_kw"] is not None:
        baris.append(
            f"- Daya ekuivalen Bond: **{dasar['theoretical_power_kw']:.2f} kW**"
        )
    if dasar["estimated_input_power_kw"] is not None:
        baris.append(
            f"- Estimasi daya masukan: **{dasar['estimated_input_power_kw']:.2f} kW**"
        )
    if dasar["total_energy_kwh"] is not None:
        baris.append(
            f"- Estimasi energi selama waktu operasi: **{dasar['total_energy_kwh']:.2f} kWh**"
        )
    baris.append("- Status: **skenario bersyarat, bukan energi operasi terukur**")
    return baris


def _buat_ringkasan_gambar(
    hasil: dict[str, Any], konfigurasi: AnalysisConfig
) -> str:
    ringkasan = hasil["summary"]
    qc = ringkasan["quality_control"]
    psd = ringkasan["psd"]
    unit = psd.get("unit", "px")
    p80 = psd.get(f"P80_image_D3_proxy_{unit}")
    status_skala = (
        "tersedia berdasarkan lebar ROI"
        if ringkasan["scale_status"] != "unavailable"
        else "tidak tersedia"
    )
    kualitas = {
        "valid": "valid",
        "conditional": "bersyarat",
        "invalid": "tidak valid",
    }.get(ringkasan["result_quality"], ringkasan["result_quality"])
    baris = [
        "## Hasil analisis gambar",
        f"- Deteksi mentah: **{qc['raw_detection_count']}**",
        f"- Fragmen masuk distribusi: **{qc['accepted_fragment_count']}**",
        f"- Fragmen ditolak: **{qc['rejected_fragment_count']}**",
        f"- Status kalibrasi: **{status_skala}**",
        (
            f"- P80 proxy citra berbobot D³: **{p80:.3f} {unit}**"
            if p80 is not None
            else "- P80 proxy citra berbobot D³: **tidak tersedia**"
        ),
        f"- Ambang confidence: **{konfigurasi.confidence:.2f}**",
        f"- Ambang IoU: **{konfigurasi.iou:.2f}**",
        f"- Kualitas hasil: **{kualitas}**",
    ]
    if ringkasan["warnings"]:
        baris.extend(
            ["", "### Peringatan"]
            + [
                f"- {_terjemahkan_peringatan(peringatan)}"
                for peringatan in ringkasan["warnings"]
            ]
        )
    baris.extend([""] + _format_energi(hasil["energy"]))
    return "\n".join(baris)


def analisis_gambar_ui(
    path_gambar: str | None,
    lebar_roi_mm: float,
    ambang_keyakinan: float,
    ambang_iou: float,
    luas_minimum_px2: float,
    margin_tepi_px: int,
    hitung_bond: bool,
    nama_material: str,
    target_p80_mm: float,
    throughput_t_jam: float,
    efisiensi: float,
    waktu_operasi_jam: float,
    *,
    model: Any,
    output_root: Path,
    device: int | str,
    model_path: Path,
):
    """Adaptor Gradio untuk satu gambar."""

    if not path_gambar:
        return None, None, pd.DataFrame(), "Unggah gambar terlebih dahulu.", None
    try:
        konfigurasi = buat_konfigurasi(
            ambang_keyakinan, ambang_iou, luas_minimum_px2, margin_tepi_px
        )
        skenario = buat_skenario_material(nama_material) if hitung_bond else None
        target = float(target_p80_mm) if hitung_bond else None
        hasil = run_analysis(
            image_path=path_gambar,
            model=model,
            output_root=output_root,
            real_width_mm=_angka_positif_atau_none(lebar_roi_mm),
            config=konfigurasi,
            material_scenario=skenario,
            target_product_p80_mm=target,
            throughput_t_h=(
                _angka_positif_atau_none(throughput_t_jam) if hitung_bond else None
            ),
            efficiency=(
                _angka_positif_atau_none(efisiensi) if hitung_bond else None
            ),
            operating_hours=(
                _angka_positif_atau_none(waktu_operasi_jam) if hitung_bond else None
            ),
            device=device,
            model_path=model_path,
        )
        run_dir = Path(hasil["run_dir"])
        plot_indonesia = _plot_psd_indonesia(
            Path(hasil["psd_csv_path"]),
            hasil["summary"],
            run_dir / "distribusi_ukuran_partikel_indonesia.png",
        )
        tabel_indonesia = hasil["measurements"].rename(columns=TERJEMAHAN_KOLOM)
        path_tabel_indonesia = run_dir / "pengukuran_fragmen_indonesia.csv"
        tabel_indonesia.to_csv(path_tabel_indonesia, index=False)
        # run_analysis membuat ZIP sebelum dua artefak Indonesia ditambahkan.
        # Bangun ulang agar isi unduhan sama dengan yang tampil di antarmuka.
        with zipfile.ZipFile(
            hasil["archive_path"], "w", compression=zipfile.ZIP_DEFLATED
        ) as arsip:
            for path in sorted(run_dir.iterdir()):
                arsip.write(path, arcname=path.name)
        artefak = [
            str(path)
            for path in (
                path_tabel_indonesia,
                hasil["psd_csv_path"],
                hasil["summary_path"],
                hasil["energy_path"],
                hasil["archive_path"],
            )
            if path is not None
        ]
        return (
            str(hasil["overlay_path"]),
            str(plot_indonesia) if plot_indonesia else None,
            tabel_indonesia.head(500),
            _buat_ringkasan_gambar(hasil, konfigurasi),
            artefak,
        )
    except Exception as error:
        return None, None, pd.DataFrame(), f"## Analisis gagal\n\n`{error}`", None


def _plot_tren_video(data_frame: pd.DataFrame, output_path: Path, unit: str) -> None:
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(9, 5))
    nilai = pd.to_numeric(data_frame["p80_proxy"], errors="coerce")
    axis.plot(data_frame["waktu_detik"], nilai, marker="o", linewidth=1.5)
    if nilai.notna().any():
        median = float(nilai.median())
        axis.axhline(
            median,
            color="tab:red",
            linestyle="--",
            label=f"Median = {median:.3f} {unit}",
        )
        axis.legend()
    axis.set_title("Tren P80 Proxy per Frame Sampel")
    axis.set_xlabel("Waktu video (detik)")
    axis.set_ylabel(f"P80 proxy berbobot D³ ({unit})")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def analisis_video(
    path_video: str | Path,
    model: Any,
    output_root: str | Path,
    *,
    lebar_roi_mm: float | None,
    konfigurasi: AnalysisConfig,
    interval_sampel_detik: float,
    maksimum_frame: int,
    skenario_material: MaterialScenario | None,
    target_p80_mm: float | None,
    throughput_t_jam: float | None,
    efisiensi: float | None,
    waktu_operasi_jam: float | None,
    device: int | str,
    model_path: str | Path,
) -> dict[str, Any]:
    """Analisis frame sampel video dan buat video ringkasan beranotasi."""

    konfigurasi.validate()
    sumber = Path(path_video)
    if not sumber.is_file():
        raise FileNotFoundError(f"Video tidak ditemukan: {sumber}")
    interval = float(interval_sampel_detik)
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("Interval sampel harus lebih besar dari 0 detik.")
    batas_frame = int(maksimum_frame)
    if batas_frame <= 0:
        raise ValueError("Maksimum frame harus lebih besar dari 0.")

    output_root = Path(output_root)
    run_id = (
        datetime.now(timezone.utc).strftime("video_%Y%m%dT%H%M%SZ_")
        + uuid4().hex[:8]
    )
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    path_video_hasil = run_dir / "video_ringkasan_beranotasi.mp4"
    path_tabel_frame = run_dir / "ringkasan_per_frame.csv"
    path_pengukuran = run_dir / "pengukuran_fragmen_video.csv"
    path_plot = run_dir / "tren_p80_video.png"
    path_ringkasan = run_dir / "ringkasan_video.json"
    path_energi = run_dir / "skenario_energi_bond_video.json"

    capture = cv2.VideoCapture(str(sumber))
    if not capture.isOpened():
        raise ValueError("Video tidak dapat dibuka oleh OpenCV.")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        fps = 25.0
    jumlah_frame = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if jumlah_frame <= 0:
        capture.release()
        raise ValueError("Jumlah frame video tidak dapat dibaca.")
    langkah = max(1, int(round(fps * interval)))
    indeks_sampel = list(range(0, jumlah_frame, langkah))[:batas_frame]

    penulis = None
    baris_frame: list[dict[str, Any]] = []
    tabel_pengukuran: list[pd.DataFrame] = []
    unit = "mm" if _angka_positif_atau_none(lebar_roi_mm) is not None else "px"

    try:
        for urutan, indeks_frame in enumerate(indeks_sampel, start=1):
            capture.set(cv2.CAP_PROP_POS_FRAMES, indeks_frame)
            terbaca, frame = capture.read()
            if not terbaca or frame is None:
                continue
            frame_resize, _ = resize_image(frame, konfigurasi.max_side)
            skala = calculate_scale_mm_per_px(
                frame_resize.shape[1], _angka_positif_atau_none(lebar_roi_mm)
            )
            with _konteks_inferensi():
                prediksi = model.predict(
                    source=frame_resize,
                    imgsz=konfigurasi.imgsz,
                    conf=konfigurasi.confidence,
                    iou=konfigurasi.iou,
                    device=device,
                    batch=1,
                    save=False,
                    verbose=False,
                )[0]
            if hasattr(prediksi, "cpu"):
                prediksi = prediksi.cpu()
            pengukuran, overlay, qc = measure_instances(
                prediksi, frame_resize, skala, konfigurasi
            )
            _, metrik_psd = build_psd(pengukuran, calibrated=skala is not None)
            p80 = metrik_psd.get(f"P80_image_D3_proxy_{unit}")
            waktu = indeks_frame / fps
            cv2.putText(
                overlay,
                f"sampel={urutan} waktu={waktu:.2f}s",
                (16, min(68, overlay.shape[0] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            if penulis is None:
                tinggi, lebar = overlay.shape[:2]
                codec = cv2.VideoWriter_fourcc(*"mp4v")
                fps_hasil = min(5.0, max(1.0, 1.0 / interval))
                penulis = cv2.VideoWriter(
                    str(path_video_hasil), codec, fps_hasil, (lebar, tinggi)
                )
                if not penulis.isOpened():
                    raise RuntimeError("Gagal membuat video hasil berformat MP4.")
            penulis.write(overlay)

            baris_frame.append(
                {
                    "urutan_sampel": urutan,
                    "indeks_frame": indeks_frame,
                    "waktu_detik": waktu,
                    "deteksi_mentah": qc["raw_detection_count"],
                    "fragmen_diterima": qc["accepted_fragment_count"],
                    "fragmen_ditolak": qc["rejected_fragment_count"],
                    "p80_proxy": p80,
                    "satuan": unit,
                }
            )
            if not pengukuran.empty:
                salinan = pengukuran.copy()
                salinan.insert(0, "waktu_detik", waktu)
                salinan.insert(0, "indeks_frame", indeks_frame)
                tabel_pengukuran.append(salinan)
    finally:
        capture.release()
        if penulis is not None:
            penulis.release()

    if not baris_frame:
        raise RuntimeError("Tidak ada frame video yang berhasil dianalisis.")

    frame_df = pd.DataFrame(baris_frame)
    pengukuran_df = (
        pd.concat(tabel_pengukuran, ignore_index=True)
        if tabel_pengukuran
        else pd.DataFrame()
    )
    pengukuran_df = pengukuran_df.rename(columns=TERJEMAHAN_KOLOM)
    frame_df.to_csv(path_tabel_frame, index=False)
    pengukuran_df.to_csv(path_pengukuran, index=False)
    _plot_tren_video(frame_df, path_plot, unit)

    nilai_p80 = pd.to_numeric(frame_df["p80_proxy"], errors="coerce").dropna()
    p80_median = float(nilai_p80.median()) if not nilai_p80.empty else None
    energi = None
    if skenario_material is not None:
        if unit != "mm" or p80_median is None:
            raise ValueError(
                "Perhitungan Bond video memerlukan lebar ROI dan P80 frame yang valid."
            )
        if target_p80_mm is None:
            raise ValueError("Target P80 produk wajib diisi untuk perhitungan Bond.")
        energi = calculate_bond_energy_range(
            p80_median,
            float(target_p80_mm),
            skenario_material,
            throughput_t_h=throughput_t_jam,
            efficiency=efisiensi,
            operating_hours=waktu_operasi_jam,
        )
        energi["f80_video_method"] = "median_of_sampled_frame_p80_proxies"
        _tulis_json(path_energi, energi)

    ringkasan = {
        "run_id": run_id,
        "dibuat_utc": datetime.now(timezone.utc).isoformat(),
        "video_sumber": str(sumber),
        "model_path": str(model_path),
        "kebijakan_model": "best_model_beku_tanpa_perubahan_bobot",
        "konfigurasi": asdict(konfigurasi),
        "fps_sumber": fps,
        "jumlah_frame_sumber": jumlah_frame,
        "interval_sampel_detik": interval,
        "jumlah_frame_diminta": len(indeks_sampel),
        "jumlah_frame_berhasil": len(frame_df),
        "lebar_roi_mm": _angka_positif_atau_none(lebar_roi_mm),
        "satuan": unit,
        "p80_video_median": p80_median,
        "metode_p80_video": "median P80 proxy per frame sampel; bukan pelacakan objek",
        "status_energi": "skenario_dihitung" if energi is not None else "tidak_dihitung",
        "peringatan": [
            "Frame dapat memuat fragmen yang sama; hasil tidak dijumlahkan sebagai massa video.",
            "P80 video adalah median P80 per frame sampel.",
            "Ukuran fisik bergantung pada validitas lebar ROI dan geometri kamera.",
        ],
    }
    _tulis_json(path_ringkasan, ringkasan)

    path_zip = output_root / f"{run_id}.zip"
    with zipfile.ZipFile(path_zip, "w", compression=zipfile.ZIP_DEFLATED) as arsip:
        for artefak in sorted(run_dir.iterdir()):
            arsip.write(artefak, arcname=artefak.name)

    return {
        "video_path": path_video_hasil,
        "plot_path": path_plot,
        "frame_table": frame_df,
        "measurements_path": path_pengukuran,
        "frame_table_path": path_tabel_frame,
        "summary_path": path_ringkasan,
        "energy_path": path_energi if energi is not None else None,
        "archive_path": path_zip,
        "summary": ringkasan,
        "energy": energi,
    }


def _buat_ringkasan_video(hasil: dict[str, Any], konfigurasi: AnalysisConfig) -> str:
    data = hasil["summary"]
    p80 = data["p80_video_median"]
    baris = [
        "## Hasil analisis video",
        f"- Frame sumber: **{data['jumlah_frame_sumber']}** pada **{data['fps_sumber']:.2f} FPS**",
        f"- Frame sampel berhasil: **{data['jumlah_frame_berhasil']}**",
        f"- Interval sampel: **{data['interval_sampel_detik']:.2f} detik**",
        f"- Ambang confidence: **{konfigurasi.confidence:.2f}**",
        f"- Ambang IoU: **{konfigurasi.iou:.2f}**",
        (
            f"- Median P80 proxy per frame: **{p80:.3f} {data['satuan']}**"
            if p80 is not None
            else "- Median P80 proxy per frame: **tidak tersedia**"
        ),
        "- Metode: **median P80 frame sampel; bukan pelacakan objek**",
        "",
        "### Peringatan",
    ]
    baris.extend(f"- {teks}" for teks in data["peringatan"])
    baris.extend([""] + _format_energi(hasil["energy"]))
    return "\n".join(baris)


def analisis_video_ui(
    path_video: str | None,
    lebar_roi_mm: float,
    ambang_keyakinan: float,
    ambang_iou: float,
    luas_minimum_px2: float,
    margin_tepi_px: int,
    interval_sampel_detik: float,
    maksimum_frame: int,
    hitung_bond: bool,
    nama_material: str,
    target_p80_mm: float,
    throughput_t_jam: float,
    efisiensi: float,
    waktu_operasi_jam: float,
    *,
    model: Any,
    output_root: Path,
    device: int | str,
    model_path: Path,
):
    """Adaptor Gradio untuk video."""

    if not path_video:
        return None, None, pd.DataFrame(), "Unggah video terlebih dahulu.", None
    try:
        konfigurasi = buat_konfigurasi(
            ambang_keyakinan, ambang_iou, luas_minimum_px2, margin_tepi_px
        )
        skenario = buat_skenario_material(nama_material) if hitung_bond else None
        hasil = analisis_video(
            path_video=path_video,
            model=model,
            output_root=output_root,
            lebar_roi_mm=_angka_positif_atau_none(lebar_roi_mm),
            konfigurasi=konfigurasi,
            interval_sampel_detik=interval_sampel_detik,
            maksimum_frame=maksimum_frame,
            skenario_material=skenario,
            target_p80_mm=float(target_p80_mm) if hitung_bond else None,
            throughput_t_jam=(
                _angka_positif_atau_none(throughput_t_jam) if hitung_bond else None
            ),
            efisiensi=(
                _angka_positif_atau_none(efisiensi) if hitung_bond else None
            ),
            waktu_operasi_jam=(
                _angka_positif_atau_none(waktu_operasi_jam) if hitung_bond else None
            ),
            device=device,
            model_path=model_path,
        )
        artefak = [
            str(path)
            for path in (
                hasil["frame_table_path"],
                hasil["measurements_path"],
                hasil["summary_path"],
                hasil["energy_path"],
                hasil["archive_path"],
            )
            if path is not None
        ]
        return (
            str(hasil["video_path"]),
            str(hasil["plot_path"]),
            hasil["frame_table"],
            _buat_ringkasan_video(hasil, konfigurasi),
            artefak,
        )
    except Exception as error:
        return None, None, pd.DataFrame(), f"## Analisis gagal\n\n`{error}`", None


def buat_antarmuka(
    model: Any,
    model_path: str | Path,
    output_root: str | Path,
    device: int | str = 0,
):
    """Buat aplikasi Gradio untuk gambar dan video."""

    import gradio as gr

    model_path = Path(model_path)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    fungsi_gambar = lambda *nilai: analisis_gambar_ui(
        *nilai,
        model=model,
        output_root=output_root,
        device=device,
        model_path=model_path,
    )
    fungsi_video = lambda *nilai: analisis_video_ui(
        *nilai,
        model=model,
        output_root=output_root,
        device=device,
        model_path=model_path,
    )

    with gr.Blocks(title="BlastVision-M2M Gambar dan Video") as aplikasi:
        gr.Markdown(
            "# BlastVision-M2M — Analisis Gambar dan Video\n"
            "Model `best.pt` tetap beku. Sistem melakukan segmentasi fragmen, "
            "pengukuran proyeksi 2D, P80 proxy, dan skenario energi Bond."
        )

        with gr.Accordion("Pengaturan deteksi", open=True):
            gr.Markdown(
                "**Ambang confidence** menyaring prediksi yang kurang yakin. "
                "Nilai lebih tinggi menghasilkan lebih sedikit deteksi. "
                "**Ambang IoU** mengatur penghapusan deteksi yang saling bertumpuk."
            )
            with gr.Row():
                ambang_keyakinan = gr.Slider(
                    0.05,
                    0.95,
                    value=0.40,
                    step=0.05,
                    label="Ambang confidence",
                )
                ambang_iou = gr.Slider(
                    0.10,
                    0.90,
                    value=0.50,
                    step=0.05,
                    label="Ambang IoU",
                )
                luas_minimum = gr.Number(
                    value=2,
                    label="Luas mask minimum (pixel²)",
                    info="Mask yang lebih kecil akan ditolak.",
                )
                margin_tepi = gr.Slider(
                    0,
                    10,
                    value=1,
                    step=1,
                    label="Margin tepi (pixel)",
                    info="Fragmen yang menyentuh margin dianggap terpotong.",
                )

        lebar_roi = gr.Number(
            value=0,
            label="Lebar nyata seluruh ROI (mm)",
            info=(
                "Isi lebar fisik bidang gambar/video. Isi 0 bila belum ada "
                "kalibrasi; keluaran tetap dalam pixel dan Bond dinonaktifkan."
            ),
        )

        with gr.Accordion("Skenario energi Bond — opsional", open=False):
            hitung_bond = gr.Checkbox(value=False, label="Hitung skenario energi Bond")
            gr.Markdown(
                "**Cara mengisi:** (1) pilih material untuk mengambil Work Index; "
                "(2) isi target P80 produk yang lebih kecil daripada ukuran umpan; "
                "(3) throughput hanya diperlukan untuk menghitung daya; "
                "(4) gunakan efisiensi 1,0 untuk hasil teoretis atau masukkan "
                "efisiensi peralatan jika diketahui; (5) waktu operasi digunakan "
                "untuk memperkirakan energi total. Hasil tetap berupa skenario, "
                "bukan pengukuran listrik aktual."
            )
            nama_material = gr.Dropdown(
                choices=list(INDEKS_KERJA_MATERIAL),
                value="hematit",
                label="Material",
                info="Material dipilih manual; model tidak mengenali jenis batuan.",
            )
            tabel_material = pd.DataFrame(
                [
                    {"material": nama, "Work Index (kWh/t)": wi}
                    for nama, wi in INDEKS_KERJA_MATERIAL.items()
                ]
            )
            gr.Dataframe(
                value=tabel_material,
                label="Preset Work Index",
                interactive=False,
            )
            target_p80 = gr.Number(
                value=0.20,
                label="Target P80 produk (mm)",
                info=(
                    "Ukuran produk yang dituju setelah kominusi. Nilainya harus "
                    "lebih kecil daripada F80 asumsi dari citra/video."
                ),
            )
            with gr.Row():
                throughput = gr.Number(
                    value=100,
                    label="Throughput (t/jam)",
                    info="Kapasitas material per jam; dipakai untuk menghitung kW.",
                )
                efisiensi = gr.Number(
                    value=1.0,
                    label="Efisiensi (0–1)",
                    info="Gunakan 1,0 untuk daya teoretis jika efisiensi belum diketahui.",
                )
                waktu_operasi = gr.Number(
                    value=1,
                    label="Waktu operasi (jam)",
                    info="Dipakai untuk memperkirakan energi total dalam kWh.",
                )
            gr.Markdown(
                "Nilai preset merupakan nilai awal yang diminta. Untuk keputusan "
                "lapangan, ganti/verifikasi dengan hasil uji Bond atau sumber "
                "literatur untuk sampel yang sama."
            )

        input_bersama = [
            lebar_roi,
            ambang_keyakinan,
            ambang_iou,
            luas_minimum,
            margin_tepi,
        ]
        bond_bersama = [
            hitung_bond,
            nama_material,
            target_p80,
            throughput,
            efisiensi,
            waktu_operasi,
        ]

        with gr.Tabs():
            with gr.Tab("Analisis gambar"):
                with gr.Row():
                    input_gambar = gr.Image(
                        type="filepath", label="Gambar fragmen batuan"
                    )
                    output_overlay = gr.Image(label="Segmentasi dan kendali mutu")
                tombol_gambar = gr.Button("Analisis gambar", variant="primary")
                with gr.Row():
                    output_psd = gr.Image(label="Distribusi ukuran partikel")
                    ringkasan_gambar = gr.Markdown()
                tabel_gambar = gr.Dataframe(
                    label="Pengukuran fragmen", interactive=False
                )
                artefak_gambar = gr.Files(label="Unduh artefak gambar")
                tombol_gambar.click(
                    fn=fungsi_gambar,
                    inputs=[input_gambar] + input_bersama + bond_bersama,
                    outputs=[
                        output_overlay,
                        output_psd,
                        tabel_gambar,
                        ringkasan_gambar,
                        artefak_gambar,
                    ],
                )

            with gr.Tab("Analisis video"):
                gr.Markdown(
                    "Video dianalisis pada frame sampel agar penggunaan memori "
                    "terkendali. Video hasil berisi frame sampel beranotasi. "
                    "P80 video adalah median P80 per frame, bukan hasil pelacakan objek."
                )
                input_video = gr.Video(label="Video fragmen batuan", sources=["upload"])
                with gr.Row():
                    interval_sampel = gr.Number(
                        value=1.0,
                        label="Interval sampel (detik)",
                        info="Contoh 1,0 berarti sekitar satu frame dianalisis tiap detik.",
                    )
                    maksimum_frame = gr.Slider(
                        1,
                        300,
                        value=60,
                        step=1,
                        label="Maksimum frame yang dianalisis",
                    )
                tombol_video = gr.Button("Analisis video", variant="primary")
                with gr.Row():
                    output_video = gr.Video(label="Video ringkasan beranotasi")
                    output_tren = gr.Image(label="Tren P80 proxy video")
                ringkasan_video = gr.Markdown()
                tabel_video = gr.Dataframe(
                    label="Ringkasan per frame", interactive=False
                )
                artefak_video = gr.Files(label="Unduh artefak video")
                tombol_video.click(
                    fn=fungsi_video,
                    inputs=[input_video]
                    + input_bersama
                    + [interval_sampel, maksimum_frame]
                    + bond_bersama,
                    outputs=[
                        output_video,
                        output_tren,
                        tabel_video,
                        ringkasan_video,
                        artefak_video,
                    ],
                )

    return aplikasi


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BlastVision-M2M untuk gambar dan video"
    )
    parser.add_argument("--model", required=True, help="Path best.pt")
    parser.add_argument(
        "--output", required=True, help="Direktori penyimpanan hasil analisis"
    )
    parser.add_argument(
        "--device", default=None, help="Perangkat Ultralytics, misalnya 0 atau cpu"
    )
    parser.add_argument("--share", action="store_true", help="Aktifkan tautan Gradio")
    args = parser.parse_args()

    from ultralytics import YOLO

    model_path = Path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(f"Bobot model tidak ditemukan: {model_path}")
    if args.device is None:
        try:
            import torch

            device: int | str = 0 if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    else:
        device = int(args.device) if str(args.device).isdigit() else args.device

    model = YOLO(str(model_path))
    aplikasi = buat_antarmuka(model, model_path, args.output, device=device)
    aplikasi.launch(share=args.share, debug=False)


if __name__ == "__main__":
    main()

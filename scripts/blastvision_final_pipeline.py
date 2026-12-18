"""Final post-processing pipeline for the frozen BlastVision segmentation model.

The module does not train, fine-tune, or modify model weights. It converts
YOLO instance masks into auditable projected-size measurements, image-derived
PSD proxies, and optional Bond-energy scenarios with user-supplied Work Index
provenance.
"""

from __future__ import annotations

import json
import math
import zipfile
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import pandas as pd

QUANTILES = (0.20, 0.50, 0.80, 0.90)


@dataclass(frozen=True)
class AnalysisConfig:
    """Frozen-model inference and downstream measurement configuration."""

    confidence: float = 0.40
    iou: float = 0.50
    imgsz: int = 640
    max_side: int = 960
    min_area_px2: float = 2.0
    border_margin_px: int = 1
    expected_detection_cap: int = 300

    def validate(self) -> None:
        if not 0 < self.confidence <= 1:
            raise ValueError("confidence must be in (0, 1]")
        if not 0 < self.iou <= 1:
            raise ValueError("iou must be in (0, 1]")
        if self.imgsz <= 0 or self.max_side <= 0:
            raise ValueError("imgsz and max_side must be positive")
        if self.min_area_px2 <= 0:
            raise ValueError("min_area_px2 must be positive")
        if self.border_margin_px < 0:
            raise ValueError("border_margin_px cannot be negative")
        if self.expected_detection_cap <= 0:
            raise ValueError("expected_detection_cap must be positive")


@dataclass(frozen=True)
class MaterialScenario:
    """A manual, sourced material scenario; never inferred from the image."""

    name: str
    wi_low_kwh_t: float
    wi_baseline_kwh_t: float
    wi_high_kwh_t: float
    wi_source: str
    wi_test_type: str
    process_stage: str = "simplified_comminution_scenario"
    ton_basis: str = "metric_tonne"

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("material scenario name is required")
        values = (self.wi_low_kwh_t, self.wi_baseline_kwh_t, self.wi_high_kwh_t)
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError("all Work Index values must be positive and finite")
        if not self.wi_low_kwh_t <= self.wi_baseline_kwh_t <= self.wi_high_kwh_t:
            raise ValueError("Work Index values must satisfy low <= baseline <= high")
        if not self.wi_source.strip():
            raise ValueError("Work Index source is required")
        if not self.wi_test_type.strip():
            raise ValueError("Work Index test type is required")
        if not self.process_stage.strip() or not self.ton_basis.strip():
            raise ValueError("process stage and ton basis are required")


def _finite_positive(value: float | int | None) -> bool:
    return value is not None and math.isfinite(float(value)) and float(value) > 0


def resize_image(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Resize one image while preserving aspect ratio; return image and scale."""

    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("empty image")
    height, width = image.shape[:2]
    scale = min(1.0, float(max_side) / max(height, width))
    if scale == 1.0:
        return image.copy(), 1.0
    new_width = max(2, int(round(width * scale)))
    new_height = max(2, int(round(height * scale)))
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA), scale


def calculate_scale_mm_per_px(image_width_px: int, real_width_mm: float | None) -> float | None:
    """Return physical scale for a fixed, calibrated full-width field of view."""

    if image_width_px <= 0 or not _finite_positive(real_width_mm):
        return None
    return float(real_width_mm) / float(image_width_px)


def weighted_first_reach_quantile(
    values: np.ndarray | list[float],
    weights: np.ndarray | list[float],
    quantile: float,
) -> float | None:
    """Smallest observed value whose weighted empirical CDF reaches quantile."""

    if not 0 < quantile <= 1:
        raise ValueError("quantile must be in (0, 1]")
    value_array = np.asarray(values, dtype=float)
    weight_array = np.asarray(weights, dtype=float)
    if value_array.shape != weight_array.shape:
        raise ValueError("values and weights must have the same shape")
    valid = (
        np.isfinite(value_array)
        & np.isfinite(weight_array)
        & (value_array > 0)
        & (weight_array > 0)
    )
    value_array = value_array[valid]
    weight_array = weight_array[valid]
    if value_array.size == 0:
        return None
    order = np.argsort(value_array, kind="stable")
    ordered_values = value_array[order]
    ordered_weights = weight_array[order]
    cumulative = np.cumsum(ordered_weights) / ordered_weights.sum()
    index = min(int(np.searchsorted(cumulative, quantile, side="left")), len(ordered_values) - 1)
    return float(ordered_values[index])


def _quantile_fields(
    values: np.ndarray,
    weights: np.ndarray,
    symbol: str,
    basis: str,
    unit: str,
) -> dict[str, float | None]:
    return {
        f"{symbol}{int(quantile * 100)}_{basis}_{unit}": weighted_first_reach_quantile(
            values, weights, quantile
        )
        for quantile in QUANTILES
    }


def build_psd(
    measurements: pd.DataFrame,
    *,
    calibrated: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build number-, area-, and D^3-weighted projected-size distributions."""

    unit = "mm" if calibrated else "px"
    size_column = "ecd_mm" if calibrated else "ecd_px"
    area_column = "area_mm2" if calibrated else "area_px2"
    if measurements.empty or size_column not in measurements or area_column not in measurements:
        return pd.DataFrame(), {"unit": unit, "quantile_method": "weighted_empirical_first_reach"}

    accepted = measurements.loc[measurements["included_in_distribution"].astype(bool)].copy()
    accepted = accepted[
        np.isfinite(pd.to_numeric(accepted[size_column], errors="coerce"))
        & np.isfinite(pd.to_numeric(accepted[area_column], errors="coerce"))
        & (pd.to_numeric(accepted[size_column], errors="coerce") > 0)
        & (pd.to_numeric(accepted[area_column], errors="coerce") > 0)
    ]
    if accepted.empty:
        return pd.DataFrame(), {"unit": unit, "quantile_method": "weighted_empirical_first_reach"}

    sizes = accepted[size_column].to_numpy(dtype=float)
    areas = accepted[area_column].to_numpy(dtype=float)
    order = np.argsort(sizes, kind="stable")
    sizes = sizes[order]
    areas = areas[order]
    number_weights = np.ones_like(sizes)
    d3_weights = sizes**3

    curve = pd.DataFrame(
        {
            f"size_{unit}": sizes,
            "cumulative_number_percent": np.cumsum(number_weights) / number_weights.sum() * 100,
            "cumulative_area_percent": np.cumsum(areas) / areas.sum() * 100,
            "cumulative_D3_proxy_percent": np.cumsum(d3_weights) / d3_weights.sum() * 100,
        }
    )
    metrics: dict[str, Any] = {
        "unit": unit,
        "basis_note": "Projected ECD; D3 is an image-derived relative-mass proxy, not sieve mass.",
        "quantile_method": "weighted_empirical_first_reach",
        "included_fragment_count": int(len(sizes)),
        **_quantile_fields(sizes, number_weights, "D", "number", unit),
        **_quantile_fields(sizes, areas, "D", "area", unit),
        **_quantile_fields(sizes, d3_weights, "P", "image_D3_proxy", unit),
    }
    return curve, metrics


def calculate_bond_energy_range(
    f80_image_proxy_mm: float,
    target_p80_mm: float,
    scenario: MaterialScenario,
    *,
    throughput_t_h: float | None = None,
    efficiency: float | None = None,
    operating_hours: float | None = None,
) -> dict[str, Any]:
    """Calculate a sourced Bond-energy scenario range from an image F80 proxy."""

    scenario.validate()
    if not _finite_positive(f80_image_proxy_mm) or not _finite_positive(target_p80_mm):
        raise ValueError("F80 and target P80 must be positive")
    f80_mm = float(f80_image_proxy_mm)
    p80_mm = float(target_p80_mm)
    if p80_mm >= f80_mm:
        raise ValueError("target P80 must be smaller than assumed feed F80")
    if throughput_t_h is not None and float(throughput_t_h) < 0:
        raise ValueError("throughput cannot be negative")
    if efficiency is not None and not 0 < float(efficiency) <= 1:
        raise ValueError("efficiency must be in (0, 1]")
    if operating_hours is not None and float(operating_hours) < 0:
        raise ValueError("operating hours cannot be negative")

    f80_um = f80_mm * 1000.0
    p80_um = p80_mm * 1000.0
    throughput = float(throughput_t_h or 0.0)
    efficiency_value = float(efficiency) if efficiency is not None else 1.0
    hours = float(operating_hours or 0.0)

    def result_for(wi: float) -> dict[str, float | None]:
        specific = 10.0 * wi * (
            1.0 / math.sqrt(p80_um) - 1.0 / math.sqrt(f80_um)
        )
        theoretical_power = specific * throughput if throughput > 0 else None
        input_power = (
            theoretical_power / efficiency_value if theoretical_power is not None else None
        )
        total_energy = input_power * hours if input_power is not None and hours > 0 else None
        return {
            "wi_kwh_t": wi,
            "specific_energy_kwh_t": specific,
            "theoretical_power_kw": theoretical_power,
            "estimated_input_power_kw": input_power,
            "total_energy_kwh": total_energy,
        }

    return {
        "result_class": "scenario_estimate",
        "material_selection_method": "manual",
        "material_scenario": asdict(scenario),
        "f80_assumed_from_image_mm": f80_mm,
        "target_product_p80_mm": p80_mm,
        "f80_um": f80_um,
        "p80_um": p80_um,
        "throughput_t_h": throughput if throughput > 0 else None,
        "efficiency": efficiency_value if throughput > 0 else None,
        "operating_hours": hours if hours > 0 else None,
        "low": result_for(scenario.wi_low_kwh_t),
        "baseline": result_for(scenario.wi_baseline_kwh_t),
        "high": result_for(scenario.wi_high_kwh_t),
        "assumptions": [
            "F80 is an image-derived D3-weighted projected-size proxy.",
            "Material scenario and Work Index are supplied manually, not detected by CV.",
            "Bond result is a conditional scenario estimate, not measured plant energy.",
        ],
    }


def _numpy_confidences(result: Any, count: int) -> np.ndarray:
    if getattr(result, "boxes", None) is None or getattr(result.boxes, "conf", None) is None:
        return np.ones(count, dtype=float)
    confidence = result.boxes.conf
    if hasattr(confidence, "cpu"):
        confidence = confidence.cpu()
    if hasattr(confidence, "numpy"):
        confidence = confidence.numpy()
    values = np.asarray(confidence, dtype=float).reshape(-1)
    if len(values) < count:
        values = np.pad(values, (0, count - len(values)), constant_values=np.nan)
    return values


def measure_instances(
    result: Any,
    image_bgr: np.ndarray,
    mm_per_pixel: float | None,
    config: AnalysisConfig,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Measure YOLO polygons and create an accepted/rejected QC overlay."""

    config.validate()
    height, width = image_bgr.shape[:2]
    masks = getattr(result, "masks", None)
    polygons = list(getattr(masks, "xy", []) or []) if masks is not None else []
    confidences = _numpy_confidences(result, len(polygons))
    overlay = image_bgr.copy()
    tint = image_bgr.copy()
    rows: list[dict[str, Any]] = []
    invalid_polygon_count = 0

    for index, polygon in enumerate(polygons, start=1):
        contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        if len(contour) < 3:
            invalid_polygon_count += 1
            continue
        contour_int = np.rint(contour).astype(np.int32)
        area_px2 = float(cv2.contourArea(contour))
        perimeter_px = float(cv2.arcLength(contour, True))
        rect_width, rect_height = cv2.minAreaRect(contour)[1]
        length_px = float(max(rect_width, rect_height))
        width_px = float(min(rect_width, rect_height))
        ecd_px = 2.0 * math.sqrt(area_px2 / math.pi) if area_px2 > 0 else math.nan
        xs = contour[:, 0]
        ys = contour[:, 1]
        margin = config.border_margin_px
        border_cut = bool(
            xs.min() <= margin
            or ys.min() <= margin
            or xs.max() >= width - 1 - margin
            or ys.max() >= height - 1 - margin
        )
        reasons: list[str] = []
        if area_px2 < config.min_area_px2:
            reasons.append("below_minimum_area")
        if border_cut:
            reasons.append("border_cut")
        included = not reasons
        confidence = float(confidences[index - 1])

        area_mm2 = area_px2 * mm_per_pixel**2 if mm_per_pixel is not None else None
        ecd_mm = ecd_px * mm_per_pixel if mm_per_pixel is not None else None
        length_mm = length_px * mm_per_pixel if mm_per_pixel is not None else None
        width_mm = width_px * mm_per_pixel if mm_per_pixel is not None else None
        perimeter_mm = perimeter_px * mm_per_pixel if mm_per_pixel is not None else None
        circularity = (
            4.0 * math.pi * area_px2 / perimeter_px**2 if perimeter_px > 0 else None
        )
        aspect_ratio = length_px / width_px if width_px > 0 else None
        x, y, box_width, box_height = cv2.boundingRect(contour_int)

        rows.append(
            {
                "fragment_id": index,
                "confidence": confidence,
                "bbox_xywh_px": f"{x},{y},{box_width},{box_height}",
                "area_px2": area_px2,
                "ecd_px": ecd_px,
                "length_px": length_px,
                "width_px": width_px,
                "perimeter_px": perimeter_px,
                "area_mm2": area_mm2,
                "ecd_mm": ecd_mm,
                "length_mm": length_mm,
                "width_mm": width_mm,
                "perimeter_mm": perimeter_mm,
                "aspect_ratio": aspect_ratio,
                "circularity": circularity,
                "border_cut": border_cut,
                "included_in_distribution": included,
                "rejection_reason": ";".join(reasons),
            }
        )
        color = (40, 190, 40) if included else (30, 30, 220)
        cv2.fillPoly(tint, [contour_int], color)
        cv2.polylines(overlay, [contour_int], True, color, 2)
        moments = cv2.moments(contour)
        if moments["m00"]:
            center = (
                int(moments["m10"] / moments["m00"]),
                int(moments["m01"] / moments["m00"]),
            )
            cv2.putText(
                overlay,
                str(index),
                center,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    annotated = cv2.addWeighted(tint, 0.22, overlay, 0.78, 0)
    measurements = pd.DataFrame(rows)
    raw_count = len(polygons)
    accepted_count = (
        int(measurements["included_in_distribution"].sum()) if not measurements.empty else 0
    )
    qc = {
        "raw_detection_count": raw_count,
        "measured_fragment_count": int(len(measurements)),
        "accepted_fragment_count": accepted_count,
        "rejected_fragment_count": int(len(measurements) - accepted_count),
        "invalid_polygon_count": invalid_polygon_count,
        "possibly_output_limited": raw_count >= config.expected_detection_cap,
    }
    header = (
        f"detected={raw_count} accepted={accepted_count} "
        f"scale={'available' if mm_per_pixel is not None else 'unavailable'}"
    )
    cv2.rectangle(annotated, (8, 8), (min(width - 1, 620), 42), (15, 15, 15), -1)
    cv2.putText(
        annotated,
        header,
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return measurements, annotated, qc


def plot_psd(curve: pd.DataFrame, metrics: dict[str, Any], output_path: Path) -> Path | None:
    """Save cumulative PSD curves for all declared image-derived bases."""

    if curve.empty:
        return None
    import matplotlib.pyplot as plt

    unit = str(metrics["unit"])
    size_column = f"size_{unit}"
    figure, axis = plt.subplots(figsize=(9, 6))
    axis.plot(curve[size_column], curve["cumulative_number_percent"], label="Number basis")
    axis.plot(curve[size_column], curve["cumulative_area_percent"], label="Projected-area basis")
    axis.plot(curve[size_column], curve["cumulative_D3_proxy_percent"], label="D3 mass proxy")
    axis.axhline(80, color="black", linestyle="--", linewidth=1)
    p80 = metrics.get(f"P80_image_D3_proxy_{unit}")
    if p80 is not None:
        axis.axvline(float(p80), color="tab:red", linestyle="--", linewidth=1)
        axis.scatter([float(p80)], [80], color="tab:red", zorder=5)
    axis.set_title("Projected Particle Size Distribution")
    axis.set_xlabel(f"Equivalent circular diameter ({unit})")
    axis.set_ylabel("Cumulative passing (%)")
    axis.set_ylim(0, 105)
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output_path


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def format_markdown_summary(summary: dict[str, Any], energy: dict[str, Any] | None) -> str:
    """Return a compact Indonesian summary for the Colab/Gradio interface."""

    qc = summary["quality_control"]
    psd = summary["psd"]
    unit = psd.get("unit", "px")
    p80 = psd.get(f"P80_image_D3_proxy_{unit}")
    lines = [
        "## Hasil analisis",
        f"- Deteksi mentah: **{qc['raw_detection_count']}**",
        f"- Fragmen masuk distribusi: **{qc['accepted_fragment_count']}**",
        f"- Fragmen ditolak: **{qc['rejected_fragment_count']}**",
        f"- Status kalibrasi: **{summary['scale_status']}**",
        f"- P80 proxy citra D3: **{p80:.3f} {unit}**" if p80 is not None else "- P80 proxy citra D3: **tidak tersedia**",
        f"- Kualitas hasil: **{summary['result_quality']}**",
    ]
    if summary["warnings"]:
        lines.append("\n### Peringatan")
        lines.extend(f"- {warning}" for warning in summary["warnings"])
    if energy is not None:
        lines.extend(
            [
                "\n### Skenario energi Bond",
                f"- Material: **{energy['material_scenario']['name']}** (dipilih manual)",
                f"- F80 asumsi citra: **{energy['f80_assumed_from_image_mm']:.3f} mm**",
                f"- Target P80: **{energy['target_product_p80_mm']:.3f} mm**",
                f"- Energi spesifik baseline: **{energy['baseline']['specific_energy_kwh_t']:.4f} kWh/t**",
                f"- Rentang energi: **{energy['low']['specific_energy_kwh_t']:.4f}–{energy['high']['specific_energy_kwh_t']:.4f} kWh/t**",
                "- Klasifikasi hasil: **scenario estimate, bukan energi operasi terukur**",
            ]
        )
    return "\n".join(lines)


def run_analysis(
    image_path: str | Path,
    model: Any,
    output_root: str | Path,
    *,
    real_width_mm: float | None,
    config: AnalysisConfig | None = None,
    material_scenario: MaterialScenario | None = None,
    target_product_p80_mm: float | None = None,
    throughput_t_h: float | None = None,
    efficiency: float | None = None,
    operating_hours: float | None = None,
    device: int | str = 0,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run frozen-model inference and all auditable downstream calculations."""

    config = config or AnalysisConfig()
    config.validate()
    image_path = Path(image_path)
    output_root = Path(output_root)
    if not image_path.is_file():
        raise FileNotFoundError(f"image not found: {image_path}")
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"unreadable image: {image_path}")

    resized, resize_scale = resize_image(image, config.max_side)
    mm_per_pixel = calculate_scale_mm_per_px(resized.shape[1], real_width_mm)
    try:
        import torch

        inference_context = torch.inference_mode()
    except ImportError:
        inference_context = nullcontext()

    with inference_context:
        prediction = model.predict(
            source=resized,
            imgsz=config.imgsz,
            conf=config.confidence,
            iou=config.iou,
            device=device,
            batch=1,
            save=False,
            verbose=False,
        )[0]
    if hasattr(prediction, "cpu"):
        prediction = prediction.cpu()

    measurements, overlay, qc = measure_instances(
        prediction, resized, mm_per_pixel, config
    )
    calibrated = mm_per_pixel is not None
    curve, psd_metrics = build_psd(measurements, calibrated=calibrated)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    overlay_path = run_dir / "segmentation_qc_overlay.png"
    measurements_path = run_dir / "fragment_measurements.csv"
    psd_csv_path = run_dir / "particle_size_distribution.csv"
    psd_plot_path = run_dir / "particle_size_distribution.png"
    summary_path = run_dir / "analysis_summary.json"
    energy_path = run_dir / "bond_energy_scenario.json"

    cv2.imwrite(str(overlay_path), overlay)
    measurements.to_csv(measurements_path, index=False)
    curve.to_csv(psd_csv_path, index=False)
    plotted_path = plot_psd(curve, psd_metrics, psd_plot_path)

    warnings: list[str] = []
    if not calibrated:
        warnings.append("Physical calibration unavailable; outputs remain in pixels and Bond energy is disabled.")
    if qc["possibly_output_limited"]:
        warnings.append("Detection count reached the configured output-cap warning threshold.")
    if qc["rejected_fragment_count"]:
        warnings.append("Rejected fragments were excluded from the PSD according to QC rules.")
    if psd_metrics.get("included_fragment_count", 0):
        warnings.append("P80 D3 is an image-derived proxy, not a mass-sieve measurement.")

    energy: dict[str, Any] | None = None
    p80_proxy_mm = psd_metrics.get("P80_image_D3_proxy_mm") if calibrated else None
    energy_inputs_present = material_scenario is not None or _finite_positive(target_product_p80_mm)
    if energy_inputs_present:
        if material_scenario is None:
            raise ValueError("material scenario is required for Bond energy")
        if p80_proxy_mm is None:
            raise ValueError("calibrated image P80 proxy is required for Bond energy")
        if not _finite_positive(target_product_p80_mm):
            raise ValueError("target product P80 is required for Bond energy")
        energy = calculate_bond_energy_range(
            float(p80_proxy_mm),
            float(target_product_p80_mm),
            material_scenario,
            throughput_t_h=throughput_t_h,
            efficiency=efficiency,
            operating_hours=operating_hours,
        )
        _write_json(energy_path, energy)

    if qc["accepted_fragment_count"] == 0:
        result_quality = "invalid"
    elif warnings:
        result_quality = "conditional"
    else:
        result_quality = "valid"
    summary = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_image": str(image_path),
        "model_path": str(model_path) if model_path is not None else None,
        "model_policy": "frozen_best_model_no_training_or_weight_modification",
        "analysis_config": asdict(config),
        "original_shape_hw": list(image.shape[:2]),
        "analysis_shape_hw": list(resized.shape[:2]),
        "resize_scale": resize_scale,
        "real_width_mm": float(real_width_mm) if _finite_positive(real_width_mm) else None,
        "scale_mm_per_px": mm_per_pixel,
        "scale_status": "calibrated_full_width_assumption" if calibrated else "unavailable",
        "quality_control": qc,
        "psd": psd_metrics,
        "result_quality": result_quality,
        "warnings": warnings,
        "energy_status": "calculated_as_scenario" if energy is not None else "not_calculated",
    }
    _write_json(summary_path, summary)

    archive_path = output_root / f"{run_id}.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for artifact in sorted(run_dir.iterdir()):
            archive.write(artifact, arcname=artifact.name)

    return {
        "run_id": run_id,
        "run_dir": run_dir,
        "overlay_path": overlay_path,
        "measurements_path": measurements_path,
        "psd_csv_path": psd_csv_path,
        "psd_plot_path": plotted_path,
        "summary_path": summary_path,
        "energy_path": energy_path if energy is not None else None,
        "archive_path": archive_path,
        "measurements": measurements,
        "summary": summary,
        "energy": energy,
        "markdown": format_markdown_summary(summary, energy),
    }

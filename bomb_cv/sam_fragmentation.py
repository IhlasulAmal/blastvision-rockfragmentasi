"""SAM AutomaticMaskGenerator workflow adapted from SAM-Rock-Fragmentation."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PIXEL_LIMIT = 1200 * 1200
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def compute_p80(values: list[float] | np.ndarray) -> float | None:
    """Return the 0.80 linear quantile used by the reference repository."""
    if len(values) == 0:
        return None
    return float(np.quantile(np.asarray(values, dtype=float), 0.8))


def detect_red_marker(image_bgr: np.ndarray) -> dict[str, Any] | None:
    """Detect largest saturated red component as reference marker candidate."""
    b, g, r = cv2.split(image_bgr)
    red = ((r >= 180) & (r > g + 50) & (r > b + 50)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    if area <= 30:
        return None
    x, y, w, h = cv2.boundingRect(contour)
    moments = cv2.moments(contour)
    center = [None, None]
    if moments["m00"]:
        center = [moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]]
    return {
        "bbox_xywh": [int(x), int(y), int(w), int(h)],
        "area_px": area,
        "diameter_px": math.sqrt(4 * area / math.pi),
        "center_xy": center,
    }


def resize_for_sam(image_bgr: np.ndarray, pixel_limit: int = PIXEL_LIMIT) -> tuple[np.ndarray, float]:
    """Match reference workflow: limit image area while retaining scale factor."""
    height, width = image_bgr.shape[:2]
    pixels = width * height
    if pixels <= pixel_limit:
        return image_bgr, 1.0
    scale = math.sqrt(pixel_limit / pixels)
    resized = cv2.resize(image_bgr, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    return resized, scale


def mask_measurements(masks: list[dict[str, Any]], resize_scale: float = 1.0, marker_diameter_px: float | None = None, marker_diameter_mm: float | None = None) -> list[dict[str, Any]]:
    """Convert SAM masks into pixel and optional physical measurements."""
    rows: list[dict[str, Any]] = []
    area_scale = 1.0 / (resize_scale * resize_scale)
    for index, mask in enumerate(masks, start=1):
        area_resized = float(mask["area"])
        diameter_resized = math.sqrt(4 * area_resized / math.pi)
        area_original = area_resized * area_scale
        diameter_original = diameter_resized / resize_scale
        row: dict[str, Any] = {
            "fragment_id": index,
            "area_px2_resized": area_resized,
            "area_px2_original": area_original,
            "d_eq_px_resized": diameter_resized,
            "d_eq_px_original": diameter_original,
            "stability_score": float(mask.get("stability_score", 0.0)),
            "predicted_iou": float(mask.get("predicted_iou", 0.0)),
            "bbox_xywh_resized": [int(v) for v in mask.get("bbox", [0, 0, 0, 0])],
        }
        if marker_diameter_px and marker_diameter_mm:
            row["scale_mm_per_px"] = marker_diameter_mm / marker_diameter_px
            row["area_mm2"] = area_original * row["scale_mm_per_px"] ** 2
            row["d_eq_mm"] = diameter_original * row["scale_mm_per_px"]
        else:
            row["scale_mm_per_px"] = None
            row["area_mm2"] = None
            row["d_eq_mm"] = None
        rows.append(row)
    return rows


def list_image_paths(image_dir: str | Path) -> list[Path]:
    """List supported images recursively in deterministic order."""
    image_dir = Path(image_dir)
    return sorted(path for path in image_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def _load_generator(checkpoint: str | Path, model_type: str = "vit_b", points_per_side: int = 64, device: str = "cpu") -> Any:
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    sam = sam_model_registry[model_type](checkpoint=str(checkpoint))
    sam.to(device=device)
    return SamAutomaticMaskGenerator(sam, points_per_side=points_per_side)


def _overlay(image_bgr: np.ndarray, masks: list[dict[str, Any]], p80_area: float | None, marker: dict[str, Any] | None) -> np.ndarray:
    output = image_bgr.copy()
    rng = np.random.default_rng(42)
    for mask in sorted(masks, key=lambda item: item["area"], reverse=True):
        color = rng.integers(40, 230, size=3, dtype=np.uint8)
        binary = mask["segmentation"]
        tinted = np.zeros_like(output)
        tinted[binary] = color
        blended = cv2.addWeighted(output, 0.72, tinted, 0.28, 0)
        output[binary] = blended[binary]
        x, y, w, h = (int(v) for v in mask.get("bbox", [0, 0, 0, 0]))
        color_box = (0, 255, 0) if p80_area is None or mask["area"] <= p80_area else (255, 0, 0)
        cv2.rectangle(output, (x, y), (x + w, y + h), color_box, 1)
    if marker:
        x, y, w, h = marker["bbox_xywh"]
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 0, 255), 3)
        cv2.putText(output, "red scale marker", (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return output


def _process_image_with_generator(image_path: str | Path, output_dir: str | Path, generator: Any, *, marker_diameter_mm: float | None = None, model_type: str = "vit_b", points_per_side: int = 64, device: str = "cpu", pixel_limit: int = PIXEL_LIMIT) -> dict[str, Any]:
    """Run one image with an already-loaded generator."""

    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {image_path}")
    resized, resize_scale = resize_for_sam(image, pixel_limit)
    marker = detect_red_marker(resized)
    masks = generator.generate(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    marker_diameter_px = marker["diameter_px"] if marker else None
    rows = mask_measurements(masks, resize_scale, marker_diameter_px, marker_diameter_mm)
    area_values = [row["area_px2_original"] for row in rows]
    diameter_values = [row["d_eq_px_original"] for row in rows]
    physical_diameters = [row["d_eq_mm"] for row in rows if row["d_eq_mm"] is not None]
    summary = {
        "image_id": image_path.stem,
        "source_path": str(image_path),
        "method": "SAM AutomaticMaskGenerator adapted from Yairama/SAM-Rock-Fragmentation",
        "model_type": model_type,
        "points_per_side": points_per_side,
        "device": device,
        "pixel_limit": pixel_limit,
        "resize_scale": resize_scale,
        "mask_count": len(rows),
        "marker": marker,
        "marker_diameter_mm": marker_diameter_mm,
        "p80_area_px2": compute_p80(area_values),
        "p80_diameter_px": compute_p80(diameter_values),
        "p80_diameter_mm": compute_p80(physical_diameters),
        "physical_scale_status": "calibrated" if marker_diameter_px and marker_diameter_mm else "unavailable",
    }
    stem = image_path.stem
    cv2.imwrite(str(output_dir / f"sam_overlay_{stem}.png"), _overlay(resized, masks, summary["p80_area_px2"] * resize_scale * resize_scale if summary["p80_area_px2"] else None, marker))
    cv2.imwrite(str(output_dir / f"sam_input_{stem}.png"), resized)
    with (output_dir / f"sam_masks_{stem}.json").open("w", encoding="utf-8") as handle:
        json.dump([{key: value for key, value in mask.items() if key != "segmentation"} for mask in masks], handle, indent=2)
    with (output_dir / f"sam_measurements_{stem}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["fragment_id"])
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / f"sam_summary_{stem}.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    np.save(output_dir / f"sam_masks_{stem}.npy", np.asarray([mask["segmentation"] for mask in masks], dtype=bool))
    return summary


def process_image(image_path: str | Path, output_dir: str | Path, checkpoint: str | Path, *, marker_diameter_mm: float | None = None, model_type: str = "vit_b", points_per_side: int = 64, device: str = "cpu", pixel_limit: int = PIXEL_LIMIT) -> dict[str, Any]:
    """Run the reference SAM workflow for one Mendeley image."""
    generator = _load_generator(checkpoint, model_type=model_type, points_per_side=points_per_side, device=device)
    return _process_image_with_generator(image_path, output_dir, generator, marker_diameter_mm=marker_diameter_mm, model_type=model_type, points_per_side=points_per_side, device=device, pixel_limit=pixel_limit)


def process_directory(image_dir: str | Path, output_dir: str | Path, checkpoint: str | Path, *, limit: int | None = None, marker_diameter_mm: float | None = None, model_type: str = "vit_b", points_per_side: int = 64, device: str = "cpu", pixel_limit: int = PIXEL_LIMIT) -> list[dict[str, Any]]:
    """Process a deterministic subset or full image directory with one loaded SAM model."""
    paths = list_image_paths(image_dir)
    if limit is not None:
        paths = paths[:limit]
    generator = _load_generator(checkpoint, model_type=model_type, points_per_side=points_per_side, device=device)
    summaries = [_process_image_with_generator(path, output_dir, generator, marker_diameter_mm=marker_diameter_mm, model_type=model_type, points_per_side=points_per_side, device=device, pixel_limit=pixel_limit) for path in paths]
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with (Path(output_dir) / "sam_batch_summary.json").open("w", encoding="utf-8") as handle:
        json.dump({"processed": len(summaries), "summaries": summaries}, handle, indent=2)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="SAM Rock Fragmentation workflow for BOMB")
    parser.add_argument("image", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--marker-diameter-mm", type=float, default=None, help="Known physical diameter of red reference ball")
    parser.add_argument("--points-per-side", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pixel-limit", type=int, default=PIXEL_LIMIT)
    args = parser.parse_args()
    print(json.dumps(process_image(args.image, args.output_dir, args.checkpoint, marker_diameter_mm=args.marker_diameter_mm, points_per_side=args.points_per_side, device=args.device, pixel_limit=args.pixel_limit), indent=2))


if __name__ == "__main__":
    main()

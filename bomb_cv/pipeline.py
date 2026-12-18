"""Image and video rock-fragment measurement baseline for BOMB."""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class PipelineConfig:
    """Parameters for reproducible baseline execution."""

    marker_length_mm: float | None = None
    marker_red_threshold: int = 120
    rock_gray_threshold: int = 80
    min_area_px: int = 150
    morphology_kernel: int = 3
    use_watershed: bool = True
    watershed_peak_fraction: float = 0.35


def compute_d80_number(values: list[float]) -> float | None:
    """Return smallest observed value whose empirical CDF reaches 0.8."""
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = max(0, math.ceil(0.8 * len(ordered)) - 1)
    return ordered[index]


def _detect_marker(image: np.ndarray, config: PipelineConfig) -> tuple[np.ndarray, float | None]:
    b, g, r = cv2.split(image)
    marker = ((r >= config.marker_red_threshold) & (r > g + 40) & (r > b + 40)).astype(np.uint8) * 255
    components, labels, stats, _ = cv2.connectedComponentsWithStats(marker)
    if components <= 1:
        return marker, None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    marker = np.where(labels == largest, 255, 0).astype(np.uint8)
    marker_length_px = float(max(stats[largest, cv2.CC_STAT_WIDTH], stats[largest, cv2.CC_STAT_HEIGHT]))
    return marker, marker_length_px


def _segment(image: np.ndarray, marker: np.ndarray, config: PipelineConfig) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.where(gray >= config.rock_gray_threshold, 255, 0).astype(np.uint8)
    mask[marker > 0] = 0
    kernel_size = max(1, int(config.morphology_kernel))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    components, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    cleaned = np.zeros_like(mask)
    for label in range(1, components):
        if stats[label, cv2.CC_STAT_AREA] >= config.min_area_px:
            cleaned[labels == label] = 255
    return cleaned


def _instance_labels(mask: np.ndarray, config: PipelineConfig) -> np.ndarray:
    if not config.use_watershed or not np.any(mask):
        _, labels = cv2.connectedComponents(mask)
        return labels.astype(np.int32)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    peak_threshold = float(distance.max()) * config.watershed_peak_fraction
    local_max = distance >= (cv2.dilate(distance, np.ones((3, 3), dtype=np.uint8)) - 1e-6)
    peaks = np.where(local_max & (distance >= peak_threshold), 255, 0).astype(np.uint8)
    _, markers = cv2.connectedComponents(peaks)
    markers = markers.astype(np.int32) + 1
    markers[mask == 0] = 0
    color = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    labels = cv2.watershed(color, markers)
    labels[labels <= 1] = 0
    return labels.astype(np.int32)


def _scale_info(marker_length_px: float | None, config: PipelineConfig) -> tuple[str, float | None]:
    if marker_length_px and config.marker_length_mm:
        return "detected", float(config.marker_length_mm) / marker_length_px
    return "missing", None


def _fragment_rows(labels: np.ndarray, scale_status: str, scale_mm_per_px: float | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label in sorted(int(item) for item in np.unique(labels) if item > 0):
        ys, xs = np.where(labels == label)
        area_px = int(len(xs))
        d_eq_px = 2.0 * math.sqrt(area_px / math.pi)
        d_eq_mm = d_eq_px * scale_mm_per_px if scale_mm_per_px else None
        rows.append(
            {
                "fragment_id": label,
                "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)],
                "area_px2": area_px,
                "d_eq_px": round(d_eq_px, 6),
                "scale_mm_per_px": scale_mm_per_px,
                "d_eq_mm": round(d_eq_mm, 6) if d_eq_mm is not None else None,
                "scale_status": scale_status,
                "included_in_distribution": True,
            }
        )
    return rows


def _annotate_frame(image: np.ndarray, marker: np.ndarray, labels: np.ndarray, rows: list[dict[str, Any]], d80: float | None) -> np.ndarray:
    annotated = image.copy()
    marker_components, _, marker_stats, _ = cv2.connectedComponentsWithStats(marker)
    if marker_components > 1:
        index = 1 + int(np.argmax(marker_stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h = (int(marker_stats[index, column]) for column in range(1, 5))
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(annotated, "scale marker", (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    for row in rows:
        ys, xs = np.where(labels == row["fragment_id"])
        if len(xs):
            overlay_color = np.zeros_like(annotated)
            overlay_color[ys, xs] = (255, 80, 0)
            annotated = cv2.addWeighted(annotated, 0.78, overlay_color, 0.22, 0)
    for row in rows:
        x1, y1, x2, y2 = row["bbox_xyxy"]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        size = "n/a" if row["d_eq_mm"] is None else f'{row["d_eq_mm"]:.1f} mm'
        cv2.putText(annotated, f'{row["fragment_id"]}: {size}', (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    d80_text = "n/a" if d80 is None else f"{d80:.1f} mm"
    cv2.putText(annotated, f"fragments: {len(rows)}  D80_number: {d80_text}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return annotated


def process_frame(frame: np.ndarray, config: PipelineConfig | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Process one BGR frame; return annotation and machine-readable measurements."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("empty frame")
    config = config or PipelineConfig()
    marker, marker_length_px = _detect_marker(frame, config)
    mask = _segment(frame, marker, config)
    labels = _instance_labels(mask, config)
    scale_status, scale_mm_per_px = _scale_info(marker_length_px, config)
    rows = _fragment_rows(labels, scale_status, scale_mm_per_px)
    sizes_mm = [row["d_eq_mm"] for row in rows if row["d_eq_mm"] is not None]
    d80 = compute_d80_number(sizes_mm)
    result = {
        "fragment_count": len(rows),
        "marker_length_px": marker_length_px,
        "marker_length_mm": config.marker_length_mm,
        "scale_mm_per_px": scale_mm_per_px,
        "scale_status": scale_status,
        "d80_number_mm": d80,
        "fragments": rows,
    }
    return _annotate_frame(frame, marker, labels, rows, d80), result


def _write_overlay(image: np.ndarray, labels: np.ndarray, path: Path) -> None:
    overlay = image.copy()
    for label in sorted(int(item) for item in np.unique(labels) if item > 0):
        ys, xs = np.where(labels == label)
        if len(xs) == 0:
            continue
        color = (int((label * 67) % 255), int((label * 131) % 255), int((label * 197) % 255))
        overlay[ys, xs] = (0.55 * overlay[ys, xs] + 0.45 * np.array(color)).astype(np.uint8)
        moments = cv2.moments((labels == label).astype(np.uint8))
        if moments["m00"]:
            center = (round(moments["m10"] / moments["m00"]), round(moments["m01"] / moments["m00"]))
            cv2.putText(overlay, str(label), center, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(str(path), overlay)


def run_image(image_path: str | Path, output_dir: str | Path, config: PipelineConfig | None = None) -> dict:
    """Run baseline on one image and write inspectable artifacts."""
    config = config or PipelineConfig()
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {image_path}")

    marker, marker_length_px = _detect_marker(image, config)
    mask = _segment(image, marker, config)
    labels = _instance_labels(mask, config)
    scale_status, scale_mm_per_px = _scale_info(marker_length_px, config)
    rows = _fragment_rows(labels, scale_status, scale_mm_per_px)
    for row in rows:
        row["image_id"] = image_path.stem
    sizes_mm = [row["d_eq_mm"] for row in rows if row["d_eq_mm"] is not None]
    summary = {
        "image_id": image_path.stem,
        "image_path": str(image_path),
        "fragment_count": len(rows),
        "marker_length_px": marker_length_px,
        "marker_length_mm": config.marker_length_mm,
        "scale_mm_per_px": scale_mm_per_px,
        "scale_status": scale_status,
        "d80_number_mm": compute_d80_number(sizes_mm),
        "config": asdict(config),
    }
    cv2.imwrite(str(output_dir / f"mask_{image_path.stem}.png"), mask)
    instances = np.where(labels > 0, (labels * 37) % 255, 0).astype(np.uint8)
    cv2.imwrite(str(output_dir / f"instances_{image_path.stem}.png"), instances)
    _write_overlay(image, labels, output_dir / f"overlay_{image_path.stem}.png")
    with (output_dir / f"fragment_measurements_{image_path.stem}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["image_id", "fragment_id"])
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / f"summary_{image_path.stem}.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def process_video(source: str | Path | int, output_path: str | Path, config: PipelineConfig | None = None, *, show: bool = False, max_frames: int | None = None) -> dict[str, Any]:
    """Process video/webcam frames and save annotated video plus JSONL measurements."""
    config = config or PipelineConfig()
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise ValueError(f"Cannot open video source: {source}")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise ValueError("video source has invalid dimensions")
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise ValueError(f"Cannot open video output: {output_path}")
    jsonl_path = output_path.with_suffix(".jsonl")
    frames_processed = 0
    total_fragments = 0
    start = time.perf_counter()
    try:
        with jsonl_path.open("w", encoding="utf-8") as handle:
            while max_frames is None or frames_processed < max_frames:
                ok, frame = capture.read()
                if not ok:
                    break
                annotated, result = process_frame(frame, config)
                result["frame_index"] = frames_processed
                result["timestamp_s"] = round(frames_processed / fps, 6)
                handle.write(json.dumps(result) + "\n")
                writer.write(annotated)
                total_fragments += result["fragment_count"]
                frames_processed += 1
                if show:
                    cv2.imshow("BOMB rock measurement", annotated)
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break
    finally:
        capture.release()
        writer.release()
        if show:
            cv2.destroyAllWindows()
    elapsed = time.perf_counter() - start
    return {
        "source": str(source),
        "output_path": str(output_path),
        "jsonl_path": str(jsonl_path),
        "frames_processed": frames_processed,
        "total_fragment_detections": total_fragments,
        "processing_fps": frames_processed / elapsed if elapsed else 0.0,
    }


def process_manifest(manifest_path: str | Path, output_dir: str | Path) -> list[dict]:
    """Run one-image processing for every manifest row."""
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict] = []
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            image_path = Path(row["image_path"])
            marker_length_text = row.get("marker_length_mm", "")
            marker_length_mm = float(marker_length_text) if marker_length_text else None
            config = PipelineConfig(marker_length_mm=marker_length_mm)
            summary = run_image(image_path, output_dir, config)
            summary["image_id"] = row.get("image_id", summary["image_id"])
            summaries.append(summary)
    metrics = {
        "processed": len(summaries),
        "scale_detected": sum(item["scale_status"] == "detected" for item in summaries),
        "fragment_count_total": sum(item["fragment_count"] for item in summaries),
        "summaries": summaries,
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    return summaries


def main() -> None:
    """CLI for manifest, image, video, and webcam processing."""
    import argparse

    parser = argparse.ArgumentParser(description="Run BOMB rock measurement baseline")
    parser.add_argument("source", type=str, help="CSV manifest, image path, video path, or webcam index")
    parser.add_argument("output", type=Path, help="output directory for image/manifest or video file for video/webcam")
    parser.add_argument("--marker-length-mm", type=float, default=None)
    parser.add_argument("--show", action="store_true", help="show live annotated window for video/webcam")
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()
    config = PipelineConfig(marker_length_mm=args.marker_length_mm)
    source_path = Path(args.source)
    if source_path.suffix.lower() == ".csv":
        process_manifest(source_path, args.output)
    elif args.source.isdigit() or source_path.suffix.lower() in {".avi", ".mp4", ".mov", ".mkv", ".wmv"}:
        source: str | int = int(args.source) if args.source.isdigit() else args.source
        summary = process_video(source, args.output, config, show=args.show, max_frames=args.max_frames)
        print(json.dumps(summary, indent=2))
    else:
        summary = run_image(source_path, args.output, config)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

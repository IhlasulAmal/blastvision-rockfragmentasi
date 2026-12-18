from pathlib import Path

import cv2
import numpy as np

from bomb_cv.pipeline import (
    PipelineConfig,
    compute_d80_number,
    process_frame,
    process_manifest,
    process_video,
    run_image,
)
import json
import pytest



def make_fixture(path: Path, touching: bool = False) -> None:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    if touching:
        cv2.circle(image, (130, 120), 35, (170, 170, 170), -1)
        cv2.circle(image, (185, 120), 35, (170, 170, 170), -1)
    else:
        cv2.circle(image, (100, 120), 28, (170, 170, 170), -1)
        cv2.circle(image, (220, 120), 45, (170, 170, 170), -1)
    cv2.rectangle(image, (10, 10), (30, 30), (0, 0, 255), -1)
    assert cv2.imwrite(str(path), image)


def test_compute_d80_number_uses_smallest_value_at_eighty_percent():
    assert compute_d80_number([10.0, 20.0, 30.0, 40.0, 50.0]) == 40.0


def test_run_image_writes_calibrated_measurements(tmp_path: Path):
    image_path = tmp_path / "sample.png"
    output_dir = tmp_path / "run"
    make_fixture(image_path)

    result = run_image(
        image_path,
        output_dir,
        PipelineConfig(marker_length_mm=10.0, use_watershed=False),
    )

    assert result["scale_status"] == "detected"
    assert result["fragment_count"] == 2
    assert result["d80_number_mm"] is not None
    assert (output_dir / "mask_sample.png").exists()
    assert (output_dir / "overlay_sample.png").exists()
    assert (output_dir / "fragment_measurements_sample.csv").exists()
    assert (output_dir / "summary_sample.json").exists()


def test_watershed_splits_touching_objects(tmp_path: Path):
    image_path = tmp_path / "touching.png"
    output_dir = tmp_path / "run"
    make_fixture(image_path, touching=True)

    result = run_image(
        image_path,
        output_dir,
        PipelineConfig(marker_length_mm=10.0, use_watershed=True),
    )

    assert result["fragment_count"] >= 2
    assert (output_dir / "instances_touching.png").exists()


def test_process_manifest_writes_batch_summary(tmp_path: Path):
    image_path = tmp_path / "sample.png"
    manifest_path = tmp_path / "manifest.csv"
    output_dir = tmp_path / "batch"
    make_fixture(image_path)
    manifest_path.write_text(
        "image_id,image_path,marker_length_mm\n"
        f"sample,{image_path},10\n",
        encoding="utf-8",
    )

    summaries = process_manifest(manifest_path, output_dir)

    assert len(summaries) == 1
    assert json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))["processed"] == 1


def test_process_frame_returns_boxes_masks_and_sizes(tmp_path: Path):
    image_path = tmp_path / "frame.png"
    make_fixture(image_path)
    frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    annotated, result = process_frame(frame, PipelineConfig(marker_length_mm=10.0))

    assert annotated.shape == frame.shape
    assert result["fragment_count"] == 2
    assert len(result["fragments"]) == 2
    assert all(len(fragment["bbox_xyxy"]) == 4 for fragment in result["fragments"])
    assert all(fragment["d_eq_mm"] > 0 for fragment in result["fragments"])


def test_process_video_writes_annotated_video_and_jsonl(tmp_path: Path):
    image_path = tmp_path / "frame.png"
    video_path = tmp_path / "input.avi"
    output_path = tmp_path / "output.avi"
    make_fixture(image_path)
    frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (320, 240))
    for _ in range(2):
        writer.write(frame)
    writer.release()

    summary = process_video(video_path, output_path, PipelineConfig(marker_length_mm=10.0))

    assert summary["frames_processed"] == 2
    assert output_path.stat().st_size > 0
    assert (tmp_path / "output.jsonl").read_text(encoding="utf-8").count("frame_index") == 2


def test_process_frame_rejects_invalid_input():
    with pytest.raises(ValueError, match="empty"):
        process_frame(None, PipelineConfig())


def test_missing_scale_keeps_physical_measurements_empty(tmp_path: Path):
    image_path = tmp_path / "no_marker.png"
    output_dir = tmp_path / "run"
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    cv2.circle(image, (80, 60), 25, (170, 170, 170), -1)
    assert cv2.imwrite(str(image_path), image)

    result = run_image(image_path, output_dir, PipelineConfig())

    assert result["scale_status"] == "missing"
    assert result["d80_number_mm"] is None
    assert result["fragment_count"] == 1

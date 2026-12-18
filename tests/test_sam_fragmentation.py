from pathlib import Path

import cv2
import numpy as np

from bomb_cv.sam_fragmentation import (
    _overlay,
    compute_p80,
    detect_red_marker,
    list_image_paths,
    mask_measurements,
)


def test_compute_p80_returns_eightieth_quantile():
    assert compute_p80([1, 2, 3, 4, 5]) == 4.2


def test_marker_diameter_uses_red_component_area():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.circle(image, (50, 50), 20, (0, 0, 255), -1)

    result = detect_red_marker(image)

    assert result is not None
    assert 38 < result["diameter_px"] < 42
    assert result["area_px"] > 1000


def test_mask_measurements_scale_area_and_diameter():
    mask = np.zeros((100, 100), dtype=bool)
    mask[25:75, 25:75] = True

    rows = mask_measurements([{"segmentation": mask, "area": int(mask.sum()), "stability_score": 0.99}], resize_scale=0.5)

    assert len(rows) == 1
    assert rows[0]["area_px2_original"] == 10000
    assert rows[0]["d_eq_px_original"] > 100


def test_list_image_paths_excludes_non_images():
    paths = list_image_paths(Path("data/processed/mendeley_v1"))

    assert len(paths) == 226
    assert all(path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"} for path in paths)


def test_overlay_preserves_original_image_background():
    image = np.full((20, 20, 3), 120, dtype=np.uint8)
    mask = np.zeros((20, 20), dtype=bool)
    mask[5:15, 5:15] = True

    overlay = _overlay(image, [{"segmentation": mask, "area": 100, "bbox": [5, 5, 10, 10]}], None, None)

    assert float(overlay.mean()) > 80
    assert tuple(overlay[0, 0]) == (120, 120, 120)

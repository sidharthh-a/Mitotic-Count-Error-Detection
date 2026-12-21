"""Augmentation geometry, label rules and sampling-ratio tests."""

from __future__ import annotations

import numpy as np
import pytest

from midogcx.data.dataset import (
    TrainingItem,
    _clip_boxes,
    jittered_origin,
    positive_crop_items,
    positive_enriched_indices,
    transform_boxes,
)


def test_hflip_mirrors_boxes():
    boxes, w, h = transform_boxes(np.array([[10.0, 20.0, 30.0, 40.0]]), 100, 50, True, False, 0)
    assert (w, h) == (100, 50)
    assert boxes[0].tolist() == [70.0, 20.0, 90.0, 40.0]


def test_vflip_mirrors_boxes():
    boxes, _w, _h = transform_boxes(np.array([[10.0, 20.0, 30.0, 40.0]]), 100, 50, False, True, 0)
    assert boxes[0].tolist() == [10.0, 10.0, 30.0, 30.0]


def test_rot90_maps_points_and_swaps_canvas():
    boxes, w, h = transform_boxes(np.array([[10.0, 20.0, 30.0, 40.0]]), 100, 50, False, False, 1)
    assert (w, h) == (50, 100)
    # (x, y) -> (y, W - x): corners (10,20)->(20,90) and (30,40)->(40,70)
    assert boxes[0].tolist() == [20.0, 70.0, 40.0, 90.0]


def test_four_rotations_are_identity():
    boxes, w, h = transform_boxes(np.array([[10.0, 20.0, 30.0, 40.0]]), 100, 50, False, False, 4)
    assert (w, h) == (100, 50)
    assert np.allclose(boxes[0], [10.0, 20.0, 30.0, 40.0])


def test_box_centres_follow_the_same_transform_as_points():
    rng = np.random.default_rng(0)
    boxes = np.array([[10.0, 20.0, 30.0, 40.0], [60.0, 5.0, 80.0, 25.0]])
    centres = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)
    out, w, h = transform_boxes(boxes, 100, 50, True, True, 1)
    out_centres = np.stack([(out[:, 0] + out[:, 2]) / 2, (out[:, 1] + out[:, 3]) / 2], axis=1)

    # Apply the same operations to the centres manually.
    expected = centres.copy()
    expected[:, 0] = expected[:, 1]
    expected[:, 1] = 100 - centres[:, 0]  # rot90 with original width 100
    expected[:, 0] = 50 - expected[:, 0]  # hflip with new width 50
    expected[:, 1] = 100 - expected[:, 1]  # vflip with new height 100
    assert np.allclose(out_centres, expected)
    assert (w, h) == (50, 100)


def test_clip_boxes_drops_degenerate_and_clips():
    # Third box is 0.5 px wide -> degenerate; second is clipped to a 1 px sliver and also
    # dropped because it cannot support a meaningful detection target.
    boxes = np.array([
        [-5.0, -5.0, 20.0, 20.0],
        [99.0, 99.0, 130.0, 130.0],
        [10.0, 10.0, 10.5, 10.5],
        [50.0, 50.0, 70.0, 70.0],
    ])
    out = _clip_boxes(boxes, 100, 100)
    assert out.shape == (2, 4)
    assert out[0].tolist() == [0.0, 0.0, 20.0, 20.0]
    assert out[1].tolist() == [50.0, 50.0, 70.0, 70.0]


def _items(n_pos: int, n_neg: int) -> list[TrainingItem]:
    items = [
        TrainingItem(region_id=f"p{i}", slide_id=1, x=0, y=0, width=512, height=512, has_positive=True)
        for i in range(n_pos)
    ]
    items += [
        TrainingItem(region_id=f"n{i}", slide_id=1, x=0, y=0, width=512, height=512, has_positive=False)
        for i in range(n_neg)
    ]
    return items


def test_positive_enriched_sampling_respects_ratio():
    items = _items(4, 36)
    rng = np.random.default_rng(0)
    idx = positive_enriched_indices(items, n_samples=100, fraction_positive=0.5, rng=rng)
    assert len(idx) == 100
    n_pos = sum(1 for i in idx if items[i].has_positive)
    assert 45 <= n_pos <= 55


def test_positive_enriched_sampling_is_reproducible():
    items = _items(4, 36)
    a = positive_enriched_indices(items, 50, 0.5, np.random.default_rng(7))
    b = positive_enriched_indices(items, 50, 0.5, np.random.default_rng(7))
    assert a == b


def test_sampling_without_positives_falls_back_to_random():
    items = _items(0, 5)
    idx = positive_enriched_indices(items, 10, 0.5, np.random.default_rng(0))
    assert len(idx) == 10


def test_invalid_fraction_rejected():
    with pytest.raises(ValueError):
        positive_enriched_indices(_items(1, 1), 10, 1.5, np.random.default_rng(0))


def test_positive_crop_items_cover_each_positive_and_keep_jitter_bounds(synthetic_metadata):
    from midogcx.data.metadata import build_index

    manifest, annotations = synthetic_metadata
    index = build_index(manifest, annotations)
    geometry = {10: (1000, 800), 20: (1000, 800)}
    crops = positive_crop_items(index, [10, 20], geometry, patch_size=512, jitter_px=128)
    assert len(crops) == 3  # slide 10 has 1 positive, slide 20 has 2
    assert all(c.has_positive and c.jitter_px == 128 for c in crops)
    for crop in crops:
        width, height = geometry[crop.slide_id]
        assert 0 <= crop.x_min <= crop.x <= crop.x_max <= width - crop.width
        assert 0 <= crop.y_min <= crop.y <= crop.y_max <= height - crop.height
        labels = index.annotations_in_box(
            crop.slide_id, crop.x, crop.y, crop.width, crop.height
        )
        assert len(labels["positive_boxes"]) >= 1


def test_jittered_origin_is_deterministic_and_stays_in_bounds():
    item = TrainingItem(
        region_id="crop", slide_id=1, x=100, y=80, width=512, height=512,
        has_positive=True, n_positives=1, jitter_px=128,
        x_min=20, x_max=180, y_min=10, y_max=150,
    )
    a = jittered_origin(item, idx=3, epoch=1, seed=7)
    b = jittered_origin(item, idx=3, epoch=1, seed=7)
    assert a == b
    assert 20 <= a[0] <= 180 and 10 <= a[1] <= 150
    origins = {
        jittered_origin(item, idx=3, epoch=epoch, seed=7) for epoch in range(1, 12)
    }
    assert len(origins) > 1


def test_fixed_region_has_no_jitter():
    item = TrainingItem(
        region_id="r", slide_id=1, x=10, y=20, width=512, height=512, has_positive=False
    )
    assert jittered_origin(item, idx=0, epoch=9, seed=0) == (10, 20)


def test_dataset_uses_jittered_origin_for_positive_crop(synthetic_metadata, tmp_path):
    from PIL import Image

    from midogcx.data.dataset import MitosisRegionDataset
    from midogcx.data.metadata import build_index

    manifest, annotations = synthetic_metadata
    index = build_index(manifest, annotations)
    (tmp_path / "010.tiff").write_bytes(b"")
    Image.new("RGB", (1000, 800), (180, 140, 190)).save(tmp_path / "010.tiff")
    crops = positive_crop_items(index, [10], {10: (1000, 800)}, patch_size=512, jitter_px=128)
    dataset = MitosisRegionDataset(crops, index=index, data_root=tmp_path, augment_data=False, seed=3)
    dataset.set_epoch(1)
    image, target = dataset[0]
    assert tuple(image.shape) == (3, 512, 512)
    assert len(target["boxes"]) >= 1
    assert all(0 <= v <= 512 for v in target["boxes"][0].tolist())

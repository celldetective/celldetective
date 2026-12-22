import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt
from celldetective.extra_properties import (
    intensity_center_of_mass_displacement_edge,
    intensity_radial_gradient,
)
from celldetective.measure import measure_features
import pandas as pd


def create_circular_mask(h, w, center=None, radius=None):
    if center is None:
        center = (int(w / 2), int(h / 2))
    if radius is None:
        radius = min(center[0], center[1], w - center[0], h - center[1])

    Y, X = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((X - center[0]) ** 2 + (Y - center[1]) ** 2)
    mask = dist_from_center <= radius
    return mask


@pytest.mark.parametrize("shape", [(1, 1), (1, 4), (2, 2)])
def test_a_mask_without_inside_has_no_gradient_and_keeps_the_others(shape):
    image = np.random.default_rng(0).uniform(1, 2, (40, 40, 1))
    label = np.zeros((40, 40), dtype=int)
    label[2 : 2 + shape[0], 2 : 2 + shape[1]] = 1
    label[15:30, 15:30] = 2

    table = measure_features(
        image, label, features=["area", "intensity_radial_gradient"], channels=["first"]
    )

    gradient = table[[c for c in table if "radial" in c]]
    assert table["area"].tolist() == [shape[0] * shape[1], 225]
    assert gradient.shape[1] == 3
    assert gradient.iloc[0].isna().all()
    assert gradient.iloc[1].notna().all()


CELL = (slice(10, 35),) * 2  # the bounding box of the square cell


def _square_cell():
    """The mask of a 25 px square cell in a wide frame."""
    mask = np.zeros((45, 45), dtype=bool)
    mask[CELL] = True
    return mask


@pytest.mark.parametrize("region", [(slice(None),) * 2, CELL], ids=["wide", "cropped"])
def test_gradient_of_a_cell_that_touches_its_crop(region):
    mask = _square_cell()
    image = 100 - distance_transform_edt(mask)  # brighter by 1 per px to the edge

    slope, _, r2 = intensity_radial_gradient(mask[region], image[region])

    assert slope == pytest.approx(1)
    assert r2 == pytest.approx(1)


def test_edge_displacement_does_not_depend_on_the_crop():
    mask = _square_cell()
    image = mask.astype(float)
    image[18:22, 24:28] = 1000  # at the centre, out of the edge band
    image[10:35, 10] = 5  # along one side, in it

    wide = intensity_center_of_mass_displacement_edge(mask, image)
    cropped = intensity_center_of_mass_displacement_edge(mask[CELL], image[CELL])

    np.testing.assert_allclose(cropped, wide)
    # Toward the bright side, not the bright centre.
    assert cropped[2] < 0


@pytest.mark.parametrize("n_channels", [1, 2])
@pytest.mark.parametrize("turns", range(4), ids=["top", "left", "bottom", "right"])
def test_the_border_of_the_image_is_not_an_edge_of_the_cell(turns, n_channels):
    # A disk in a frame, then the same frame with half of the disk out of the image.
    frame = np.pad(create_circular_mask(41, 41, radius=20), 10)
    image = 100 - distance_transform_edt(frame)
    label, image = (np.rot90(a[30:], turns) for a in (frame.astype(int), image))

    table = measure_features(
        np.stack([image] * n_channels, axis=-1),
        label,
        features=["intensity_radial_gradient"],
        channels=["first", "second"][:n_channels],
    )

    assert table["first_radial_intensity_slope"].iloc[0] == pytest.approx(1, abs=0.01)
    assert table["first_radial_intensity_r2"].iloc[0] == pytest.approx(1, abs=0.01)


def test_edge_displacement_ignores_the_side_cut_by_the_image():
    mask = _square_cell()[CELL]
    image = mask.astype(float)
    image[10:15, 0] = 1000  # on the left side, far from the others
    cut = ((False, False), (True, False))

    edge = intensity_center_of_mass_displacement_edge(mask, image.copy())
    inside = intensity_center_of_mass_displacement_edge(mask, image.copy(), cut_sides=cut)

    assert edge[2] < -5  # toward the bright spot
    assert inside[2] > 0  # it is not at the edge, and that side has no band


def test_a_cell_that_fills_the_image_has_no_edge():
    mask = np.ones((20, 20), dtype=bool)
    image = np.random.default_rng(0).uniform(1, 2, mask.shape)
    cut = ((True, True), (True, True))

    assert np.isnan(intensity_radial_gradient(mask, image, cut_sides=cut)).all()
    assert np.isnan(
        intensity_center_of_mass_displacement_edge(mask, image, cut_sides=cut)
    ).all()


def test_intensity_radial_gradient_positive_slope():
    """
    Test that intensity_radial_gradient correctly identifies a positive slope
    (intensity increases towards the edge).
    """
    # Create valid mask
    mask = create_circular_mask(100, 100, radius=40)

    # Distance transform: 0 at edge, max at center
    dist = distance_transform_edt(mask)
    if dist.max() == 0:
        pytest.fail("Mask is empty or invalid")

    max_dist = dist.max()

    # Construct intensity that increases towards the edge
    # dist_from_center ~ (max_dist - dist)
    # We want intensity ~ dist_from_center
    # expected x in polyfit is (max_dist - dist)
    # so if y = (max_dist - dist), slope should be 1.0
    intensity = (max_dist - dist) * mask

    slope, intercept, r2 = intensity_radial_gradient(mask, intensity)

    # We expect positive slope close to 1
    assert slope > 0.9, f"Slope {slope} should be close to 1 (positive gradient)"
    assert r2 > 0.9, f"R2 {r2} should be high for perfect linear gradient"


def test_intensity_radial_gradient_negative_slope():
    """
    Test that intensity_radial_gradient correctly identifies a negative slope
    (intensity decreases towards the edge, i.e., brighter at center).
    """
    mask = create_circular_mask(100, 100, radius=40)
    dist = distance_transform_edt(mask)

    # Construct intensity that is higher at center
    # y = dist
    # x = max_dist - dist
    # y = max_dist - x
    # slope should be -1
    intensity = dist * mask

    slope, intercept, r2 = intensity_radial_gradient(mask, intensity)

    # We expect negative slope close to -1
    assert slope < -0.9, f"Slope {slope} should be close to -1 (negative gradient)"
    assert r2 > 0.9, f"R2 {r2} should be high for perfect linear gradient"


def test_intensity_radial_gradient_flat():
    """
    Test that intensity_radial_gradient identifies a flat intensity profile (slope ~ 0).
    """
    mask = create_circular_mask(100, 100, radius=40)

    # Constant intensity
    intensity = np.ones_like(mask, dtype=float) * 0.5
    intensity = intensity * mask

    slope, intercept, r2 = intensity_radial_gradient(mask, intensity)

    assert np.isclose(
        slope, 0, atol=1e-10
    ), f"Slope {slope} should be approx 0 for flat intensity"


def test_intensity_radial_gradient_nan_handling():
    """
    Test that NaNs in intensity image are handled (interpolated) and don't crash.
    """
    mask = create_circular_mask(50, 50, radius=20)
    dist = distance_transform_edt(mask)
    intensity = dist * mask

    # Introduce some NaNs inside the mask
    intensity_with_nans = intensity.copy()
    intensity_with_nans[25, 25] = np.nan  # Center pixel
    intensity_with_nans[25, 26] = np.nan

    slope, intercept, r2 = intensity_radial_gradient(mask, intensity_with_nans)

    # Should still give a valid result similar to clean version (negative slope)
    assert not np.isnan(slope)
    assert slope < -0.5


def test_intensity_radial_gradient_integration():
    """
    Test that intensity_radial_gradient works when called through measure_features.
    """
    # Create synthetic image and label
    mask = create_circular_mask(100, 100, radius=40)
    label = mask.astype(int)

    # Positive gradient (brighter at edge)
    dist = distance_transform_edt(mask)
    max_dist = dist.max()
    intensity = (max_dist - dist) * mask

    # Create image with 1 channel
    img = intensity[:, :, np.newaxis]

    # measure_features expects a list of feature names
    # "intensity_radial_gradient" should be in extra_properties and picked up dynamically
    features = ["intensity_radial_gradient", "area"]
    channels = ["ch0"]

    df = measure_features(img, label, features=features, channels=channels)

    # Check if the columns exist
    # observed renaming:
    # intensity_radial_gradient-0 -> ch0_radial_intensity_slope (slope)
    # intensity_radial_gradient-1 -> ch0_radial_intensity_intercept (intercept)
    # intensity_radial_gradient-2 -> ch0_radial_intensity_r2 (r2)

    slope_col = "ch0_radial_intensity_slope"
    r2_col = "ch0_radial_intensity_r2"

    expected_cols = [slope_col, "ch0_radial_intensity_intercept", r2_col]

    for col in expected_cols:
        assert (
            col in df.columns
        ), f"Column {col} missing from output DataFrame. Columns found: {df.columns.tolist()}"

    # Check values
    slope = df[slope_col].iloc[0]
    r2 = df[r2_col].iloc[0]

    assert (
        slope > 0.9
    ), f"Integration test slope {slope} should be positive and close to 1"
    assert r2 > 0.9, f"Integration test R2 {r2} should be high"

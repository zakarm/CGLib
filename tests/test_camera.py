import numpy as np
import pytest
from conftest import CAMERA

from cglib import Camera


def test_project_matches_the_distortion_formula():
    x, y = 0.3, -0.2
    k1, k2, p1, p2, _ = CAMERA.distortion
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2**2
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    expected = [800 * xd + 470, 805 * yd + 365]
    np.testing.assert_allclose(CAMERA.project([[2 * x, 2 * y, 2]]), [expected], atol=1e-9)


def test_rays_undo_project_up_to_the_image_corners():
    pixels = np.array([[0, 0], [959, 0], [0, 719], [959, 719], [480, 360]], dtype=float)
    np.testing.assert_allclose(CAMERA.project(CAMERA.rays(pixels)), pixels, atol=1e-4)


def test_undistort_points_gives_pinhole_positions():
    point = np.array([[0.3, -0.2, 1.0]])
    pixel = CAMERA.undistort_points(CAMERA.project(point))
    np.testing.assert_allclose(pixel, [[800 * 0.3 + 470, 805 * -0.2 + 365]], atol=1e-4)


def test_resized_keeps_the_pixel_grid_aligned():
    half = CAMERA.resized(480, 360)
    points = np.array([[0.3, -0.2, 1.0], [-0.4, 0.1, 1.0]])
    expected = (CAMERA.project(points) + 0.5) / 2 - 0.5
    np.testing.assert_allclose(half.project(points), expected, atol=1e-9)


def test_field_of_view():
    camera = Camera(200, 100, [[100, 0, 99.5], [0, 50, 49.5], [0, 0, 1]])
    assert camera.field_of_view == pytest.approx((90.0, 90.0))


def test_save_and_load(tmp_path):
    CAMERA.save(tmp_path / "camera.json")
    loaded = Camera.load(tmp_path / "camera.json")
    assert loaded.size == CAMERA.size
    np.testing.assert_array_equal(loaded.matrix, CAMERA.matrix)
    np.testing.assert_array_equal(loaded.distortion, CAMERA.distortion)


def test_load_rejects_other_files(tmp_path):
    (tmp_path / "other.json").write_text('{"width": 3}')
    with pytest.raises(ValueError, match="not a CGLib camera file"):
        Camera.load(tmp_path / "other.json")


@pytest.mark.parametrize(
    "arguments",
    [
        (0, 10, np.eye(3)),
        (10, 10, np.eye(2)),
        (10, 10, np.zeros((3, 3))),
        (10, 10, np.eye(3), [1, 2, 3]),
        (10, 10, np.eye(3), [np.nan] * 5),
    ],
)
def test_rejects_wrong_parameters(arguments):
    with pytest.raises(ValueError):
        Camera(*arguments)


def test_rejects_points_behind_the_camera():
    with pytest.raises(ValueError, match="in front"):
        CAMERA.project([[0, 0, -1]])


def test_parameters_cannot_change():
    with pytest.raises(ValueError, match="read-only"):
        CAMERA.matrix[0, 0] = 1


def test_load_names_missing_fields(tmp_path):
    (tmp_path / "camera.json").write_text('{"format": 1, "width": 3, "height": 3}')
    with pytest.raises(ValueError, match="has no distortion, matrix"):
        Camera.load(tmp_path / "camera.json")


def test_rejects_points_with_a_wrong_shape():
    with pytest.raises(ValueError, match="shape"):
        CAMERA.rays([1, 2])

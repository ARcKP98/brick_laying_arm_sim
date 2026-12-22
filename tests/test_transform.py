import numpy as np
import pytest
from transform import rotation_x, rotation_y, rotation_z


def test_rotation_x():
    vector = np.array([0, 1, 0])
    theta = np.pi / 2

    result = rotation_x(theta) @ vector
    expected = np.array([0, 0, 1])

    np.testing.assert_allclose(
        result, expected, atol=1e-10
    )


def test_rotation_y():
    vector = np.array([0, 0, 1])
    theta = np.pi / 2

    result = rotation_y(theta) @ vector
    expected = np.array([1, 0, 0])

    np.testing.assert_allclose(
        result, expected, atol=1e-10
    )

def test_rotation_z():
    vector = np.array([1, 0, 0])
    theta = np.pi / 2

    result = rotation_z(theta) @ vector
    expected = np.array([0, 1, 0])

    np.testing.assert_allclose(
        result, expected, atol=1e-10
    )

@pytest.mark.parametrize(
    "rotation", [rotation_x, rotation_y, rotation_z]
)
def test_rotation_identity(rotation):
    np.testing.assert_allclose(
        rotation(0), np.eye(3), atol=1e-10
    )

@pytest.mark.parametrize(
    "rotation", [rotation_x, rotation_y, rotation_z]
)
def test_rotation_orthogonality(rotation):
    R = rotation(np.pi / 4)

    np.testing.assert_allclose(
        R.T @ R, np.eye(3), atol=1e-10
    )

@pytest.mark.parametrize(
    "rotation", [rotation_x, rotation_y, rotation_z]
)
def test_rotation_determinant(rotation):
    R = rotation(np.pi / 4)

    np.testing.assert_allclose(
        np.linalg.det(R), 1, atol=1e-10
    )
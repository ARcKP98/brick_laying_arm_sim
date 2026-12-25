import numpy as np
import pytest
from kinematics import forward_kinematics, forward_kinematics_matrix, inverse_kinematics


def test_fk():
    L1 = 1
    L2 = 1
    theta1 = 0
    theta2 = np.pi / 2

    result = forward_kinematics(L1, L2, theta1, theta2)
    expected = np.array([1,1])

    np.testing.assert_allclose(
        result, expected, atol=1e-10
    )

def test_fk_matrix():
    theta1 = np.pi / 4
    theta2 = np.pi / 3

    result = forward_kinematics_matrix(
        1, 1, theta1, theta2
    )

    expected = forward_kinematics(
       1, 1, theta1, theta2
    )

    np.testing.assert_allclose(
        result, expected, atol=1e-10
    )

@pytest.mark.parametrize(
    "x, y",
    [
        (1, 1),
        (0, 1),
        (-1, 1),
        (2, 0),
        (0.5, 0.5)
    ]
)
def test_ik(x, y):
    solutions = inverse_kinematics(x, y, 1, 1)

    assert len(solutions) == 2

    for theta1, theta2 in solutions:
        result = forward_kinematics(1, 1, theta1, theta2)
        expected = np.array([x, y])

        np.testing.assert_allclose(
            result, expected, atol=1e-10
        )

def test_ik_unreachable():
    with pytest.raises(ValueError):
        inverse_kinematics(3, 0, 1, 1)

def test_ik_inner_unreachable():
    with pytest.raises(ValueError):
        inverse_kinematics(0.5, 0, 2, 1)
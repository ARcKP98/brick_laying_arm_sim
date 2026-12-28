import numpy as np

from wall_generator import (
    generate_wall_positions,
    generate_wall_poses,
    generate_world_wall_poses
)

from transform import homogeneous_function, rotation_z


def test_wall_positions():
    result = generate_wall_positions(2, 3)

    expected = np.array([
        [0.105, 0, 0.025],
        [0.325, 0, 0.025],
        [0.545, 0, 0.025],
        [0.215, 0, 0.075],
        [0.435, 0, 0.075],
        [0.655, 0, 0.075]
    ])

    assert result.shape == (6, 3)

    np.testing.assert_allclose(
        result, expected, atol=1e-10
    )

def test_wall_poses():
    poses = generate_wall_poses(2, 3)

    assert poses.shape == (6, 4, 4)

    expected = np.array([
        [1, 0, 0, 0.105],
        [0, 1, 0, 0],
        [0, 0, 1, 0.025],
        [0, 0, 0, 1]
    ])

    np.testing.assert_allclose(
        poses[0], expected, atol=1e-10
    )

def test_world_wall_poses():
    T_world_wall = homogeneous_function(
        rotation_z(np.pi / 2),
        np.array([0.5, 0.3, 0])
    )

    poses = generate_world_wall_poses(
        2, 3, T_world_wall
    )

    assert poses.shape == (6, 4, 4)

    expected = np.array([
        [0, -1, 0, 0.5],
        [1,  0, 0, 0.405],
        [0,  0, 1, 0.025],
        [0,  0, 0, 1]
    ])

    np.testing.assert_allclose(
        poses[0], expected, atol=1e-10
    )
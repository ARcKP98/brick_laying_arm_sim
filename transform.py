import numpy as np


def rotation_x(theta):
    c = np.cos(theta)
    s = np.sin(theta)

    return np.array(
        [
            [1, 0, 0],
            [0, c, -s],
            [0, s, c]
        ]
    )


def rotation_y(theta):
    c = np.cos(theta)
    s = np.sin(theta)

    return np.array(
        [
            [c, 0, s],
            [0, 1, 0],
            [-s, 0, c]
        ]
    )


def rotation_z(theta):
    c = np.cos(theta)
    s = np.sin(theta)

    return np.array(
        [
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1]
        ]
    )

def homogeneous_function(rotation, translation):
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = translation

    return T


def transform_point(T, point):
    point_h = np.append(point, 1)
    transformed = np.matmul(T, point_h)

    return transformed[:3]

def compose_transforms(T1, T2):
    return np.matmul(T1, T2)

def inverse_transform(T):
    rotation = T[:3, :3]
    translation = T[:3, 3]
    inverse_rotation = rotation.T
    inverse_translation = -np.matmul(inverse_rotation, translation)

    return homogeneous_function(inverse_rotation, inverse_translation)



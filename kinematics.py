import numpy as np
from transform import (
    rotation_z,
    homogeneous_function,
    compose_transforms
)

def forward_kinematics(L1, L2, theta1, theta2):
    x = L1 * np.cos(theta1) + L2 * np.cos(theta1 + theta2)
    y = L1 * np.sin(theta1) + L2 * np.sin(theta1 + theta2)

    return np.array([x, y])

# Forward kinematics but with matrices to move beyong the 2D

def forward_kinematics_matrix(L1, L2, theta1, theta2):
    r1 = homogeneous_function(rotation_z(theta1), np.zeros(3))
    t1 = homogeneous_function(np.eye(3), np.array([L1, 0, 0]))
    # combined rotation and translation
    T1 = compose_transforms(r1, t1)

    # link 2
    r2 = homogeneous_function(rotation_z(theta2), np.zeros(3))
    t2 = homogeneous_function(np.eye(3), np.array([L2, 0, 0]))
    T2 = compose_transforms(r2, t2)

    # combine links
    T = compose_transforms(T1, T2)

    return T[:2, 3]

def inverse_kinematics(x, y, L1, L2):
    # Assume the link length is positive
    c2 = (x**2 + y**2 - L1**2 - L2**2) / (2 * L1 * L2)
    # Tolerance for reachability
    tolerance = 1e-10

    if c2 < -1 - tolerance or c2 > 1 + tolerance:
        raise ValueError("Target is unreachable")

    c2 = np.clip(c2, -1, 1)
    # possible joint configuration
    theta2_pos = np.arccos(c2)
    theta2_neg = -np.arccos(c2)

    theta1_neg = np.arctan2(y,x) - np.arctan2(L2*np.sin(theta2_neg), L1+L2*np.cos(theta2_neg))
    theta1_pos = np.arctan2(y,x) - np.arctan2(L2*np.sin(theta2_pos), L1+L2*np.cos(theta2_pos))

    return [(theta1_pos, theta2_pos), (theta1_neg, theta2_neg)]
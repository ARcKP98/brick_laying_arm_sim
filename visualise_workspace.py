import numpy as np
import matplotlib.pyplot as plt
from kinematics import forward_kinematics

L1 = 1.0
L2 = 0.6

angles = np.linspace(-np.pi, np.pi, 100)


positions = []

for theta1 in angles:
    for theta2 in angles:
        point = forward_kinematics(
            theta1=theta1,
            theta2=theta2,
            L1=L1,
            L2=L2
        )

        positions.append(point)

positions = np.array(positions)


plt.scatter(
    positions[:, 0],
    positions[:, 1],
    s=1
)

plt.xlabel("X position (m)")
plt.ylabel("Y position (m)")
plt.title("Two-link robot reachable workspace")
plt.axis("equal")
plt.grid(True)
plt.show()
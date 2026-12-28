import numpy as np
from transform import homogeneous_function, compose_transforms, rotation_z

# Brick size is roughly 210 × 100 × 50 mm
def generate_wall_positions(rows, columns):
    brick_length = 0.21
    brick_height = 0.05
    gap = 0.01

    positions = []

    for row in range(rows):
        for col in range(columns ):
            if row % 2 != 0:
                x = (brick_length / 2) + col*(brick_length + gap) + ((brick_length + gap) / 2)
                y = 0
                z = brick_height / 2 + (row * brick_height)
            else:
                x = (brick_length / 2) + col*(brick_length + gap)
                y = 0
                z = brick_height / 2 + (row * brick_height)

            positions.append([x, y, z])


    return np.array(positions)


# positions = generate_wall_positions(2, 3)
# print(positions)

def generate_wall_poses(rows, columns):
    positions = generate_wall_positions(rows, columns)

    poses = []

    # Identity matrix since I am assuming that each brick is 
    # aligned with the wall's local coordinate frame
    I = np.eye(3)

    for pos in positions:
        T = homogeneous_function(I, pos)
        poses.append(T)

    return np.array(poses)

# poses = generate_wall_poses(2, 3)

# print(poses.shape)
# print(poses[0])

def generate_world_wall_poses(rows, columns, T_world_wall):
    local_poses = generate_wall_poses(rows, columns)

    world_poses = []
    for pos in local_poses:
         world = compose_transforms(T_world_wall, pos)
         world_poses.append(world)

    return np.array(world_poses)

# T_world_wall = homogeneous_function(
#     rotation_z(np.pi / 2),
#     np.array([0.5, 0.3, 0])
# )

# poses = generate_world_wall_poses(2, 3, T_world_wall)

# print(poses[0].round(6))
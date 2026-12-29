import numpy as np
import pybullet as p
import pybullet_data
import time

from transform import homogeneous_function, rotation_z
from wall_generator import generate_world_wall_poses

p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.8) # realistic gravity
planeId = p.loadURDF("plane.urdf")
robot_id = p.loadURDF("kuka_iiwa/model.urdf", useFixedBase=True)

T_world_wall = homogeneous_function(rotation_z(np.pi / 2), 
                                    np.array([0.6, -0.3, 0]))

poses = generate_world_wall_poses(2, 3, T_world_wall)
brick_shape = p.createVisualShape(
    shapeType=p.GEOM_BOX,
    halfExtents=[0.105, 0.05, 0.025],
    rgbaColor=[0.72, 0.35, 0.12, 0.7]
)

for pose in poses:
    position = pose[:3, 3]
    yaw = np.arctan2(pose[1, 0], pose[0,0])
    orientation = p.getQuaternionFromEuler(
        [0, 0, yaw]
    )

    p.createMultiBody(
        baseCollisionShapeIndex = -1,
        baseMass = 0,
        baseVisualShapeIndex = brick_shape,
        basePosition = position.tolist(),
        baseOrientation = orientation
    )

while p.isConnected():
    p.stepSimulation()
    time.sleep(1 / 240)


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

# Brick wall marker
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

# the actual bricks
brick_half_extents = [0.105, 0.05, 0.025]

brick_collision = p.createCollisionShape(
    shapeType=p.GEOM_BOX,
    halfExtents=brick_half_extents
)

brick_visual = p.createVisualShape(
    shapeType=p.GEOM_BOX,
    halfExtents=brick_half_extents,
    rgbaColor=[0.7, 0.2, 0.1, 1]
)

brick_position = np.array([0.45, -0.35, 0.025])

brick_id = p.createMultiBody(
    baseMass=1.0,
    baseCollisionShapeIndex=brick_collision,
    baseVisualShapeIndex=brick_visual,
    basePosition=brick_position.tolist()
)

target_position = brick_position + np.array([0, 0, 0.25])

num_joints = p.getNumJoints(robot_id)
print("Number of joints:",num_joints)

for i in range(num_joints):
    joint_info = p.getJointInfo(robot_id, i)
    print(i, joint_info[1].decode("utf-8"))

# preffered joint configuration
end_effector_index = 6
joint_angles = p.calculateInverseKinematics(
    robot_id,
    end_effector_index,
    target_position.tolist(),
    maxNumIterations = 100,
    residualThreshold = 1e-4
)

p.setJointMotorControlArray(
    bodyUniqueId = robot_id,
    jointIndices = list(range(num_joints)),
    controlMode = p.POSITION_CONTROL, # joint configuration
    targetPositions = joint_angles,
    forces = [200] * num_joints
)

# print(joint_angles)

link_state = p.getLinkState(
    robot_id,
    end_effector_index,
    computeForwardKinematics=True
)

actual_position = np.array([link_state[4]])

step = 0

while p.isConnected():
    p.stepSimulation()
    time.sleep(1 / 240)

    step += 1

    if step == 480:
        link_state = p.getLinkState(
            robot_id,
            end_effector_index,
            computeForwardKinematics=True
        )

        actual_position = np.array(link_state[4])

        error_vector = target_position - actual_position
        position_error = np.linalg.norm(error_vector)

        print("Target position:", target_position)
        print("Actual position:", actual_position)
        print("Error vector:", error_vector)
        print(f"Position error: {position_error * 1000:.3f} mm")
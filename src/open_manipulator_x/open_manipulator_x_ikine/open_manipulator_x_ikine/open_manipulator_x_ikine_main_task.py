import rclpy
from rclpy.node import Node
import numpy as np
from std_msgs.msg import Float64MultiArray
from geometry_msgs.msg import PoseStamped
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from lxml import etree
import time
from std_msgs.msg import String
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
import math
from std_msgs.msg import Float64MultiArray
from dataclasses import dataclass



'''
ros2 topic pub /end_effector_goal_pose geometry_msgs/msg/PoseStamped \
'header:
  stamp:
    sec: 0
    nanosec: 0
  frame_id: "base_link"
pose:
  position:
    x: 0.287
    y: 0.0
    z: 0.193
  orientation:
    x: 0.0
    y: 0.0
    z: 0.0
    w: 1.0'a


'''

@dataclass
class Block:
    x: float
    y: float
    z: float
    count: int




class open_manipulator_x_ikine_main_task(Node):
    def __init__(self):
        super().__init__('open_manipulator_x_ikine_main_task')

        self.subscription = self.create_subscription(
            PoseStamped,
            '/end_effector_goal_pose',
            self.goal_pose_callback,
            10
        )

        self.angles_publisher = self.create_publisher(Float64MultiArray, '/goal_joint_angles', 10)
        self.gripper_action_publisher = self.create_publisher(String, '/gripper_action', 10)

        # Parse URDF to get joint and link information
        self.joints = self.parse_urdf('/home/fayo/open_manipulator_x_turtlebot3/src/open_manipulator_x/open_manipulator_x_description/urdf/open_manipulator_x_robot.urdf.xacro')
        self.relevant_joints = self.joints[1:6]  # Focus on joints 2 to 6
        self.num_joints = len(self.relevant_joints)

        self.block_height = 0.023
        self.base_z = 0.065

        self.move_to_position([0.25, 0.0, 0.193])

        self.blocks_positions = {
            "e": Block(0.112, 0.125, 0.065, 1),
            "d": Block(0.14, 0.082, 0.065, 1),
            "c": Block(0.16, 0.03, 0.065, 1),
            "b": Block(0.14, -0.032, 0.065, 1),
            "a": Block(0.135, -0.095, 0.065, 1),
            "j": Block(0.211, 0.132, 0.065, 1),
            "i": Block(0.242, 0.086, 0.065, 1),
            "h": Block(0.25, 0.025, 0.065, 1),
            "g": Block(0.232, -0.036, 0.065, 0),
            "f": Block(0.221, -0.085, 0.065, 1),
        }

        self.destination = self.blocks_positions["g"]
        self.process_blocks()








    def process_blocks(self):
        while True:
            print("Available blocks to move:")
            for block_id, block in self.blocks_positions.items():
                if block.count > 0:
                    print(f"Block '{block_id}': Position ({block.x}, {block.y}, {block.z}), Count: {block.count}")

            selected_block = input("Enter the block ID to move (or 'exit' to quit): ").strip().lower()
            if selected_block == 'exit':
                break
            if selected_block not in self.blocks_positions or self.blocks_positions[selected_block].count <= 0:
                print(f"Invalid selection. Please try again.")
                continue

            source_block = self.blocks_positions[selected_block]
            destination_block = self.destination

            # Move the block
            self.move_block((source_block.x, source_block.y, source_block.z),
                            (destination_block.x, destination_block.y, destination_block.z))

            # Update counts and Z-coordinate
            source_block.count -= 1
            destination_block.z += self.block_height
            destination_block.count += 1

            print(f"Updated blocks:")
            for block_id, block in self.blocks_positions.items():
                print(f"Block '{block_id}': Position ({block.x}, {block.y}, {block.z}), Count: {block.count}")







    



    def parse_urdf(self, urdf_path):
        with open(urdf_path, 'r') as file:
            urdf_data = file.read()
        parsed_urdf = etree.fromstring(urdf_data.encode())
        joints = []

        for joint in parsed_urdf.findall('.//joint'):
            name = joint.get('name')
            joint_type = joint.get('type')
            origin = joint.find('origin')
            if origin is not None:
                xyz = list(map(float, origin.get('xyz', '0 0 0').split()))
                rpy = list(map(float, origin.get('rpy', '0 0 0').split()))
            else:
                xyz = [0.0, 0.0, 0.0]
                rpy = [0.0, 0.0, 0.0]
            axis = joint.find('axis')
            axis_xyz = list(map(float, axis.get('xyz', '0 0 0').split())) if axis is not None else [0.0, 0.0, 0.0]
            joints.append({
                'name': name,
                'type': joint_type,
                'xyz': xyz,
                'rpy': rpy,
                'axis': axis_xyz
            })
        return joints






    
    def goal_pose_callback(self, msg):
        """
        Callback to process the desired end-effector pose with orientation parallel to the XY plane.
        """
        # Extract position (x, y, z)
        x = msg.pose.position.x
        y = msg.pose.position.y + 0.01
        z = msg.pose.position.z
        target_position = np.array([x, y, z])

        # Set orientation parallel to the XY plane
        roll = 0.0      # No rotation around the X-axis
        pitch = 0.0  # 90 degrees to align parallel to the XY plane
        yaw = 0.0       # No rotation around the Z-axis

        # Combine target position and orientation (roll, pitch, yaw)
        target_pose = np.array([x, y, z, roll, pitch, yaw])

        try:
            # Calculate inverse kinematics for the target pose
            joint_angles = self.calculate_inverse_kinematics(target_pose)
            self.get_logger().info(f"Calculated joint angles: {joint_angles}")

            # Publish the calculated joint angles
            angles_msg = Float64MultiArray()
            angles_msg.data = [float(angle) for angle in joint_angles]
            self.angles_publisher.publish(angles_msg)

        except ValueError as e:
            self.get_logger().error(f"Error in inverse kinematics: {e}")






    


    def calculate_forward_kinematics(self, joint_angles):
        """
        Calculate the forward kinematics based on joint angles and joint parameters from the URDF.
        """
        transforms = []
        t = np.eye(4)  # Start with the identity matrix for the base frame

        for i, joint in enumerate(self.relevant_joints):
            # Extract joint parameters
            xyz = joint['xyz']
            rpy = joint['rpy']
            axis = joint['axis']
            theta = joint_angles[i] if joint['type'] == 'revolute' else 0.0

            # Compute the translation matrix
            translation = np.eye(4)
            translation[:3, 3] = xyz

            # Compute the rotation matrix from roll-pitch-yaw
            rx = np.array([
                [1, 0, 0],
                [0, np.cos(rpy[0]), -np.sin(rpy[0])],
                [0, np.sin(rpy[0]), np.cos(rpy[0])]
            ])
            ry = np.array([
                [np.cos(rpy[1]), 0, np.sin(rpy[1])],
                [0, 1, 0],
                [-np.sin(rpy[1]), 0, np.cos(rpy[1])]
            ])
            rz = np.array([
                [np.cos(rpy[2]), -np.sin(rpy[2]), 0],
                [np.sin(rpy[2]), np.cos(rpy[2]), 0],
                [0, 0, 1]
            ])
            rotation = rz @ ry @ rx

            # Combine translation and rotation for the joint's origin transformation
            joint_transform = np.eye(4)
            joint_transform[:3, :3] = rotation
            joint_transform[:3, 3] = xyz

            # Apply the joint rotation based on its axis
            if joint['type'] == 'revolute':
                # Create a rotation matrix about the specified joint axis
                axis_rotation = np.eye(4)
                axis_normalized = axis / np.linalg.norm(axis)  # Ensure the axis is a unit vector
                if np.allclose(axis_normalized, [0, 0, 1]):  # Z-axis rotation
                    axis_rotation[:3, :3] = np.array([
                        [np.cos(theta), -np.sin(theta), 0],
                        [np.sin(theta), np.cos(theta), 0],
                        [0, 0, 1]
                    ])
                elif np.allclose(axis_normalized, [0, 1, 0]):  # Y-axis rotation
                    axis_rotation[:3, :3] = np.array([
                        [np.cos(theta), 0, np.sin(theta)],
                        [0, 1, 0],
                        [-np.sin(theta), 0, np.cos(theta)]
                    ])
                elif np.allclose(axis_normalized, [1, 0, 0]):  # X-axis rotation
                    axis_rotation[:3, :3] = np.array([
                        [1, 0, 0],
                        [0, np.cos(theta), -np.sin(theta)],
                        [0, np.sin(theta), np.cos(theta)]
                    ])
                joint_transform = joint_transform @ axis_rotation

            # Combine with the previous transformation
            t = t @ joint_transform
            transforms.append(t)

        # Debugging: Print all transforms
        for i, transform in enumerate(transforms):
            #print(f"Transform for Joint {i + 1}: \n{transform}\n")
            pass
        #print(f"End-effector position: {transforms[-1][:3, 3]}")

        return transforms

    
    





    def calculate_inverse_kinematics(self, target_position):
        def objective_function(joint_angles):
            # Calculate the forward kinematics and compute the distance to the target position
            transforms = self.calculate_forward_kinematics(joint_angles)
            end_effector_position = transforms[-1][:3, 3]
            return np.linalg.norm(end_effector_position - target_position)

        initial_guess = [0.1] * self.num_joints  # Start with a small non-zero initial guess

        # Define joint limits for each joint
        joint_limits = [
            (-2.827, 2.827),  # Joint 1
            (-1.791, 1.571),  # Joint 2
            (-1.571, 1.571),  # Joint 3
            (-1.791, 2.042),  # Joint 4
            (0.0, 0.05)       # Gripper (prismatic joint)
        ]

        # Bounds for the optimizer
        bounds = tuple(joint_limits)

        # Minimize the objective function to find the best joint angles
        result = minimize(
            objective_function,
            initial_guess,
            bounds=bounds,
            method='trust-constr',  # Use Trust-Constr optimizer
            options={
                'verbose': 1,  # Enable detailed output
                'xtol': 1e-6,  # Tolerance for termination
            }
        )

        if result.success:
            return result.x
        else:
            raise ValueError(f"Inverse kinematics solution not found: {result.message}")








    def move_to_position(self,target_position):
        try:
            joint_angles = self.calculate_inverse_kinematics(target_position)
            self.get_logger().info(f"Calculated joint angles: {joint_angles}")

            angles_msg = Float64MultiArray()
            angles_msg.data = [float(angle) for angle in joint_angles]
            self.angles_publisher.publish(angles_msg)
            
        except ValueError as e:
            self.get_logger().error(f"Error in inverse kinematics: {e}")








    def gripper_action(self, action):
        """
        Publish a gripper action (e.g., 'open' or 'close').
        """
        if action not in ['open', 'close']:
            self.get_logger().error(f"Invalid action: {action}")
            return

        msg = String()
        msg.data = action
        self.gripper_action_publisher.publish(msg)
        self.get_logger().info(f"Published gripper action: {action}")

        time.sleep(5.0)







    def move_block(self, source, destination):
        above_source = (source[0], source[1], source[2] + 0.1)
        above_destination = (destination[0], destination[1], destination[2] + 0.1)

        self.move_to_position(above_source)
        time.sleep(2.0)

        self.move_to_position(source)
        time.sleep(3.0)

        self.gripper_action("close")
        time.sleep(1.0)

        self.move_to_position(above_source)
        time.sleep(3.0)

        self.move_to_position(above_destination)
        time.sleep(3.0)

        self.move_to_position(destination)
        time.sleep(3.0)

        self.gripper_action("open")
        time.sleep(3.0)

        self.move_to_position(above_destination)
        time.sleep(3.0)







    def move_to_position(self, pose):
        """
        Move the manipulator to a specific pose using IK.
        pose: [x, y, z, roll, pitch, yaw]
        """
        try:
            # Solve inverse kinematics
            joint_angles = self.calculate_inverse_kinematics(pose)
            self.get_logger().info(f"Moving to pose {pose[:3]} with angles {joint_angles}")

            # Publish the joint angles
            angles_msg = Float64MultiArray()
            angles_msg.data = [float(angle) for angle in joint_angles]
            self.angles_publisher.publish(angles_msg)
        except ValueError as e:
            self.get_logger().error(f"Failed to move to pose {pose[:3]}: {e}")


    
    





def main(args=None):
    rclpy.init(args=args)
    ikine = open_manipulator_x_ikine_main_task()
    rclpy.spin(ikine)
    ikine.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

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

class open_manipulator_x_ikine(Node):
    def __init__(self):
        super().__init__('open_manipulator_x_ikine')


        # Define a QoS profile for laser scan subscription
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,  # Best effort reliability, no guarantee of message delivery
            history=HistoryPolicy.KEEP_LAST,  # Keep the last n messages in the history
            depth=10  # Set the queue depth to 10 messages for the subscription
        )


        self.subscription = self.create_subscription(
            PoseStamped,
            '/end_effector_goal_pose',
            self.goal_pose_callback,
            10
        )


        # Create a subscription to receive odometry data from the 'odom' topic
        self.subscription = self.create_subscription(
            Odometry,  # Message type for odometry data
            'odom',  # Topic name for robot odometry
            self.odom_callback,  # Callback function to process the odometry data
            qos_profile  # QoS setting (message queue size)
        )


        # Create a subscription to receive odometry data from the 'odom' topic
        self.subscription = self.create_subscription(
            Float64MultiArray, 
            '/object_coordinates', 
            self.define_source_positions,  
            qos_profile 
        )

        
        self.pose = []
        # Publisher for sending velocity commands to the robot
        self.cmd_vel_publisher = self.create_publisher(Twist, 'cmd_vel', 10)


        self.angles_publisher = self.create_publisher(Float64MultiArray, '/goal_joint_angles', 10)
        self.gripper_action_publisher = self.create_publisher(String, '/gripper_action', 10)
        # Parse URDF to get joint and link information
        self.joints = self.parse_urdf('/home/fayo/open_manipulator_x_turtlebot3/src/open_manipulator_x/open_manipulator_x_description/urdf/open_manipulator_x_robot.urdf.xacro')
        self.relevant_joints = self.joints[1:6]  # Focus on joints 2 to 6
        self.num_joints = len(self.relevant_joints)

        # Initialize Home position
        self.move_to_position([0.0,0.0,0.1,0.0,-np.pi/2,0.0])
        time.sleep(3.0)

        self.start_flag = 0
        # Define Source and Destination Positions
        self.destination_positions = self.define_destination_positions()
        self.source_positions = self.define_source_positions()

        

        # build jenga tower once initialized 
        self.build_jenga_tower()


        


    





    # Callback for Odometry data to update robot's pose
    def odom_callback(self, msg):
        
        

        # Extract robot pose and velocity from Odometry message
        pose = msg.pose.pose
        vel = msg.twist.twist
        
        # Extract x, y coordinates from the pose
        x = pose.position.x
        y = pose.position.y

        # Convert quaternion to Euler angles (yaw, pitch, roll)
        self.quat = pose.orientation
        euler = self.quaternion_to_euler(self.quat)
        theta = euler[2]  # Convert from radians to degrees

    
        # Store the robot's pose and velocities
        self.pose = [x, y, theta]
        





    # Helper function to convert quaternion to Euler angles (roll, pitch, yaw)
    def quaternion_to_euler(self, quat):
        # Extract the x, y, z, w components of the quaternion
        x, y, z, w = quat.x, quat.y, quat.z, quat.w

        # Calculate roll (rotation around the X-axis)
        sinr_cosp = 2 * (w * x + y * z)  # Sine of half the roll angle
        cosr_cosp = 1 - 2 * (x * x + y * y)  # Cosine of half the roll angle
        roll = math.atan2(sinr_cosp, cosr_cosp)  # Compute the roll angle using atan2

        # Calculate pitch (rotation around the Y-axis)
        sinp = 2 * (w * y - z * x)  # Sine of half the pitch angle
        pitch = math.asin(sinp) if abs(sinp) <= 1 else math.copysign(math.pi / 2, sinp)  # Pitch is limited to [-pi/2, pi/2] range

        # Calculate yaw (rotation around the Z-axis)
        siny_cosp = 2 * (w * z + x * y)  # Sine of half the yaw angle
        cosy_cosp = 1 - 2 * (y * y + z * z)  # Cosine of half the yaw angle
        yaw = math.atan2(siny_cosp, cosy_cosp)  # Compute the yaw angle using atan2

        # Return the roll, pitch, and yaw angles
        return roll, pitch, yaw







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
        y = msg.pose.position.y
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

        return transforms

    
    






    def calculate_inverse_kinematics(self, target_pose):
        """
        Solve for the inverse kinematics given a target pose (position and orientation).
        target_pose: [x, y, z, roll, pitch, yaw]
        """
        target_position = np.array(target_pose[:3])  # Extract position (x, y, z)
        rpy = target_pose[3:]  # Extract roll, pitch, yaw

        # Convert RPY to a rotation matrix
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
        target_orientation = rz @ ry @ rx  # Combine rotations

        def objective_function(joint_angles):
            # Forward kinematics to get the current end-effector pose
            transforms = self.calculate_forward_kinematics(joint_angles)
            fk_position = transforms[-1][:3, 3]  # Extract position
            fk_orientation = transforms[-1][:3, :3]  # Extract rotation matrix

            # Position error
            position_error = np.linalg.norm(fk_position - target_position)

            # Orientation error using Frobenius norm
            orientation_error = np.linalg.norm(fk_orientation - target_orientation, ord='fro')

            # Combine errors
            return position_error + orientation_error

        # Initial guess for joint angles
        initial_guess = [0.0] * self.num_joints

        # Joint limits
        joint_limits = [
            (-2.827, 2.827),  # Joint 1
            (-1.791, 1.571),  # Joint 2
            (-1.571, 1.571),  # Joint 3
            (-1.791, 2.042),  # Joint 4
            (0.0, 0.05)       # Gripper (prismatic joint)
        ]
        bounds = tuple(joint_limits)

        # Solve IK
        result = minimize(
            objective_function,
            initial_guess,
            bounds=bounds,
            method='SLSQP',
            options={'ftol': 1e-6, 'disp': False}
        )

        if result.success:
            return result.x  # Joint angles
        else:
            raise ValueError(f"Inverse kinematics solution not found: {result.message}")








    def plot_coordinate_frames(self, ax, transforms):
        for i, t in enumerate(transforms):
            origin = t[:3, 3]
            x_axis = t[:3, 0] * 0.05
            y_axis = t[:3, 1] * 0.05
            z_axis = t[:3, 2] * 0.05

            ax.quiver(*origin, *x_axis, color='r')
            ax.quiver(*origin, *y_axis, color='g')
            ax.quiver(*origin, *z_axis, color='b')
            ax.text(*origin, f'Joint {i + 1}', fontsize=8)





    def animate_manipulator(self, joint_angles, target_position):
        transforms = self.calculate_forward_kinematics(joint_angles)
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        def update(frame):
            ax.clear()
            ax.set_xlim([-0.5, 0.5])
            ax.set_ylim([-0.5, 0.5])
            ax.set_zlim([-0.1, 0.5])
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_title('Manipulator Animation')

            self.plot_coordinate_frames(ax, transforms[:frame + 1])

            # Plot the target position
            ax.scatter(target_position[0], target_position[1], target_position[2], color='purple', label='Target')
            ax.legend()

        ani = FuncAnimation(fig, update, frames=len(transforms), interval=500, repeat=False)
        plt.show()







    def define_source_positions(self):
        """
        Define positions for the source blocks arranged in a pyramid shape,
        where picking starts from the center of the pyramid and proceeds outward.
        """
        x_start = 0.05  # Center X-coordinate for the source
        y_start = 0.0   # Y-coordinate (fixed for all blocks)
        z_start = 0.275  # Height of the source table
        roll = 0.0      # No rotation around the X-axis
        pitch = -np.pi / 2  # 90 degrees to align parallel to the XY plane
        yaw = 0.0       # No rotation around the Z-axis

        block_length = 0.045  # Length of a block
        block_width = 0.05    # Width of a block
        block_height = 0.017  # Height of a block

        num_blocks_per_row = 4  # Initial number of blocks in the base row
        positions = []


        num_blocks_per_layer = 4  # Initial number of blocks in the base layer

        for layer in range(2):  # Start from the bottom-most row)
            for i in range(5):  # Decrease blocks per layer as we go up
                x_offset = x_start + i * block_length  # Position blocks in the X-direction
                y_offset = y_start  # Y remains constant for all blocks

                # Add position and orientation for each block
                positions.append((x_offset, y_offset, z_start, roll, pitch, yaw))
            z_start += block_height
        
        return positions
        
            





    def define_destination_positions(self):
        """
        Define positions for the destination blocks arranged in a pyramid shape.
        """
        x_base = 0.0  # Base X-coordinate of the tower
        y_base = 0.1  # Base Y-coordinate of the tower
        z_base = 0.29  # Base height of the tower (table or ground)

        block_length = 0.045  # Length of a block
        block_width = 0.05    # Width of a block
        block_height = 0.017  # Height of a block

        roll = np.pi / 2  # Align blocks perpendicular to the XY plane
        pitch = 0.0       # No rotation around the Y-axis
        yaw = 0.0
        positions = []

        num_blocks_per_layer = 4  # Initial number of blocks in the base layer

        for layer in range(num_blocks_per_layer):  # Number of layers
            # Adjust the starting Y-coordinate to center each layer
            y_start = y_base + (layer * block_length / 2)
            
            for i in range(num_blocks_per_layer - layer):  # Decrease blocks per layer
                x_offset = x_base
                y_offset = y_start + i * block_length  # Position blocks in the Y-direction

                # Add position and orientation for the current block
                positions.append((x_offset, y_offset, z_base - layer * block_height, roll, pitch, yaw))

        return positions





    def build_jenga_tower(self):
        """
        Build the Jenga tower by moving blocks from the source to the destination.
        """
        for i, dest in enumerate(self.destination_positions):
            # Ensure we have enough source blocks
            if i >= len(self.source_positions):
                self.get_logger().error("Not enough blocks in the source!")
                break

            source = self.source_positions[i]
            self.move_block(source, dest)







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
        """
        Move a block from the source to the destination.
        """
        # Extract orientation components
        Sroll, Spitch, Syaw = source[3:]
        Droll, Dpitch, Dyaw = destination[3:]

        # Define above-source and above-destination positions
        above_source = (source[0]-0.03, source[1], source[2] - 0.11, Sroll, Spitch, Syaw)
        above_destination = (destination[0], destination[1], destination[2] - 0.09, Droll, Dpitch, Dyaw)

        # Move to above the source position
        self.move_to_position(above_source)
        time.sleep(5.0)
        # Move to the source position
        self.move_to_position(source)
        time.sleep(5.0)
        # Pick the block
        self.gripper_action("close")
        time.sleep(2.0)
        # Move back above the source position
        self.move_to_position(above_source)
        time.sleep(5.0)
        # Move to above the destination position
        self.move_to_position(above_destination)
        time.sleep(5.0)
        # Move to the destination position
        self.move_to_position(destination)
        time.sleep(5.0)
        # Release the block
        self.gripper_action("open")
        time.sleep(5.0)
        # Move back above the destination position
        self.move_to_position(above_destination)
        time.sleep(5.0)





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
    ikine = open_manipulator_x_ikine()
    rclpy.spin(ikine)
    ikine.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

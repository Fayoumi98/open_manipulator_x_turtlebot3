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
    w: 1.0'

'''

class open_manipulator_x_ikine(Node):
    def __init__(self):
        super().__init__('open_manipulator_x_ikine')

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


        # Define Source and Destination Positions
        self.source_positions = self.define_source_positions()
        self.destination_positions = self.define_destination_positions()

        # build jenga tower once initialized 
        self.build_jenga_tower()

        


        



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
        x = msg.pose.position.x
        y = msg.pose.position.y
        z = msg.pose.position.z

        target_position = np.array([x, y, z])

        try:
            joint_angles = self.calculate_inverse_kinematics(target_position)
            self.get_logger().info(f"Calculated joint angles: {joint_angles}")

            angles_msg = Float64MultiArray()
            angles_msg.data = [float(angle) for angle in joint_angles]
            self.angles_publisher.publish(angles_msg)

            #self.animate_manipulator(joint_angles, target_position)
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
                'verbose': 0,  # Enable detailed output
                'xtol': 1e-6,  # Tolerance for termination
            }
        )

        '''
        result = minimize(
            objective_function,
            initial_guess,
            bounds=bounds,
            method='trust-constr',  # Use Trust-Constr optimizer
            options={
                'verbose': 3,  # Enable detailed output
                'xtol': 1e-6,  # Tolerance for termination
            }
        )
        '''

        if result.success:
            return result.x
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
        Define evenly spaced positions for the source blocks.
        """
        x_start = 0.15  # Starting X-coordinate
        y_start = 0.0  # Starting Y-coordinate
        z_start = 0.3   # Height of the source table

        positions = []
        for i in range(5):  # Number of rows
            for j in range(3):  # Blocks per row
                #positions.append((x_start + j * 0.1, y_start + i * 0.05, z_start))
                positions.append((x_start, y_start, z_start))

        return positions





    def define_destination_positions(self):
        """
        Define positions for the Jenga tower.
        """
        x_base = 0.2  # Base X-coordinate of the tower
        y_base = 0.3  # Base Y-coordinate of the tower
        z_base = 0.3  # Base height of the tower

        block_length = 0.075  # Length of a block
        block_width = 0.025   # Width of a block
        block_height = 0.015  # Height of a block

        positions = []
        for layer in range(10):  # Number of layers
            for i in range(3):  # Blocks per layer
                if layer % 2 == 0:
                    # Horizontal layer (X-aligned)
                    positions.append((x_base + i * block_length, y_base, z_base + layer * block_height))
                else:
                    # Vertical layer (Y-aligned)
                    positions.append((x_base, y_base + i * block_width, z_base + layer * block_height))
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
        # Move above the source position
        above_source = (source[0], source[1], source[2] - 0.05)
        self.move_to_position(above_source)
        time.sleep(10.0)
        # Move to the source position and pick the block
        self.move_to_position(source)

        time.sleep(5.0)
        self.gripper_action("close")  # Close the gripper to pick the block

        # Move above the source position
        above_source = (source[0], source[1], source[2] - 0.05)
        self.move_to_position(above_source)
        time.sleep(5.0)

        # Move above the destination position
        above_destination = (destination[0], destination[1], destination[2] - 0.05)
        self.move_to_position(above_destination)
        time.sleep(10.0)

        # Move to the destination position and place the block
        self.move_to_position(destination)
        time.sleep(5.0)

        self.gripper_action("open")  # Open the gripper to release the block
        time.sleep(5.0)

        # Move above the destination position
        above_destination = (destination[0], destination[1], destination[2] - 0.05)
        self.move_to_position(above_destination)
        time.sleep(5.0)







    def move_to_position(self, position):
        """
        Move the manipulator to a specific position using IK.
        """
        try:
            joint_angles = self.calculate_inverse_kinematics(position)
            self.get_logger().info(f"Moving to position {position} with angles {joint_angles}")
            angles_msg = Float64MultiArray()
            angles_msg.data = [float(angle) for angle in joint_angles]
            self.angles_publisher.publish(angles_msg)
        except ValueError as e:
            self.get_logger().error(f"Failed to move to position {position}: {e}")










def main(args=None):
    rclpy.init(args=args)
    ikine = open_manipulator_x_ikine()
    rclpy.spin(ikine)
    ikine.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

import rclpy
from rclpy.node import Node
import numpy as np
from std_msgs.msg import Float64MultiArray
from geometry_msgs.msg import PoseStamped
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from lxml import etree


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

        # Parse URDF to get joint and link information
        self.joints = self.parse_urdf('/home/fayo/open_manipulator_x_turtlebot3/src/open_manipulator_x/open_manipulator_x_description/urdf/open_manipulator_x_robot.urdf.xacro')
        self.relevant_joints = self.joints[1:6]  # Focus on joints 2 to 6
        self.num_joints = len(self.relevant_joints)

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

        # Debugging: Print all transforms
        for i, transform in enumerate(transforms):
            print(f"Transform for Joint {i + 1}: \n{transform}\n")
        print(f"End-effector position: {transforms[-1][:3, 3]}")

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
                'verbose': 3,  # Enable detailed output
                'xtol': 1e-6,  # Tolerance for termination
            }
        )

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








def main(args=None):
    rclpy.init(args=args)
    ikine = open_manipulator_x_ikine()
    rclpy.spin(ikine)
    ikine.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

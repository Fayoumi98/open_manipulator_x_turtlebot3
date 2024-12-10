import rclpy
from rclpy.node import Node
import numpy as np
from std_msgs.msg import Float64MultiArray, String
from geometry_msgs.msg import PoseStamped
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from lxml import etree
import time
from std_msgs.msg import Int32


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

        # Subscriptions
        self.subscription = self.create_subscription(
            Float64MultiArray,
            '/object_coordinates',
            self.object_coordinates_callback,
            10
        )

        

        self.angles_publisher = self.create_publisher(Float64MultiArray, '/goal_joint_angles', 10)
        self.gripper_action_publisher = self.create_publisher(String, '/gripper_action', 10)
        self.publisher_ = self.create_publisher(Int32, '/cu_cmd', 10) 

        # Parse URDF to get joint and link information
        self.joints = self.parse_urdf('/home/fayo/open_manipulator_x_turtlebot3/src/open_manipulator_x/open_manipulator_x_description/urdf/open_manipulator_x_robot.urdf.xacro')
        self.relevant_joints = self.joints[1:6]  # Focus on joints 2 to 6
        self.num_joints = len(self.relevant_joints)

        # Predefined stacking positions for each color
        self.color_destinations = {
            "Red": (0.0, -0.1, 0.30),
            "Green": (0.0, 0.1, 0.30),
            "Yellow": (0.35, -0.2, 0.05),
            "Blue": (0.35, -0.2, 0.1),
        }

        # Initialize Home position
        self.send_cu_cmd(0)
        self.move_to_position([0.0,0.1,0.1])
        time.sleep(3.0)

        self.pre_grasp_height = 0.15  # Height above the object for pre-grasp

        self.count_r = 0
        self.count_g = 0
        self.count_b = 0
        self.z_increment = 0.015  
        self.send_cu_cmd(0)
      



    def object_coordinates_callback(self, msg):
        """
        Callback to process object coordinates and execute sorting operations.
        """
        if not msg.data:
            self.get_logger().warning("Received empty data on /object_coordinates.")
            return

        data = msg.data
        z_base = 0.30

        self.get_logger().info(f"Received data: {data}")


        for i in range(0, len(data), 4):  # Each object has (x, y, z, color_id)
            x, y, z, color_id = data[i], data[i+1], z_base, int(data[i+2])
            if(x<=0.1):
                return
            color = self.map_color_id_to_name(color_id)
            if color:
                source = (x, y, z)
                destination = list(self.color_destinations[color])  # Convert to list for modification
                
                if color == "Red":
                    destination[2] = z_base - self.count_r * self.z_increment
                    self.get_logger().info(f"Processing {color} object at ({x}, {y}, {destination[2]})")
                    self.count_r += 1  # Increment the Red counter
                
                elif color == "Green":
                    destination[2] = z_base - self.count_g * self.z_increment
                    self.get_logger().info(f"Processing {color} object at ({x}, {y}, {destination[2]})")
                    self.count_g += 1  # Increment the Green counter
                else:
                    self.send_cu_cmd(1)
                    self.get_logger().info(f"Processing {color} object at ({x}, {y}, {z})")
                
                # Update the destination tuple
                self.color_destinations[color] = tuple(destination)
                
                # Move the block
                self.move_block(source, tuple(destination))
                self.send_cu_cmd(0)

            else:
                self.get_logger().warning(f"Invalid color ID: {color_id}")





    def map_color_id_to_name(self, color_id):
        """
        Map a numerical color ID to a color name.
        """
        color_map = {0: "Red", 1: "Green", 2: "Yellow", 3: "Blue"}
        return color_map.get(color_id)






    def move_block(self, source, destination):
        """
        Move a block from the source to the destination.
        """
        above_source = (source[0], source[1], source[2] - self.pre_grasp_height)
        above_destination = (destination[0], destination[1], destination[2] - self.pre_grasp_height)

        # Execute pick-and-place sequence
        self.move_to_position(above_source)
        time.sleep(5.0)
        self.move_to_position(source)
        time.sleep(5.0)
        self.gripper_action("close")
        time.sleep(3.0)
        self.move_to_position(above_source)
        time.sleep(5.0)
        self.move_to_position(above_destination)
        time.sleep(5.0)
        self.move_to_position(destination)
        time.sleep(5.0)
        self.gripper_action("open")
        time.sleep(3.0)
        self.move_to_position(above_destination)
        time.sleep(5.0)





    def move_to_position(self, position):
        """
        Move the manipulator to a specific position using inverse kinematics.
        """
        try:
            joint_angles = self.calculate_inverse_kinematics(position)
            self.get_logger().info(f"Moving to position {position} with joint angles {joint_angles}")

            angles_msg = Float64MultiArray()
            angles_msg.data = [float(angle) for angle in joint_angles]
            self.angles_publisher.publish(angles_msg)
            time.sleep(1.5)  # Simulate motion time
        except ValueError as e:
            self.get_logger().error(f"Failed to move to position {position}: {e}")






    def gripper_action(self, action):
        """
        Publish a gripper action command.
        """
        if action not in ['open', 'close']:
            self.get_logger().error(f"Invalid gripper action: {action}")
            return

        msg = String()
        msg.data = action
        self.gripper_action_publisher.publish(msg)
        self.get_logger().info(f"Gripper action: {action}")
        time.sleep(1.0)  # Simulate gripper action time



        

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



    def send_cu_cmd(self,cmd):
        msg = Int32()
        msg.data = cmd
        self.publisher_.publish(msg)
        self.get_logger().info(f'Publishing CU CMD: {msg.data}')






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
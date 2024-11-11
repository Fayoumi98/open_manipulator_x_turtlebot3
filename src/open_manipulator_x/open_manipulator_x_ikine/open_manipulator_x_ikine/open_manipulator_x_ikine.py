import rclpy
from rclpy.node import Node
import numpy as np
from std_msgs.msg import Float64MultiArray
from std_msgs.msg import Int32
from geometry_msgs.msg import PoseStamped
from scipy.optimize import minimize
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
    x: 1.0
    y: 2.0
    z: 3.0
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

        # Link lengths
        self.L1 = 0.077  # Length of first link
        self.L2 = 0.128  # Length of second link
        self.L3 = 0.024  # Length of third link
        self.L4 = 0.124  # Length of fourth link
        self.L5 = 0.126  # Length of fifth link (end-effector)

        self.DH_PARAMS = [
          (0.0, 0.077, np.pi/2),  # Link 1: (a1, d1, alpha1)
          (0.128, 0.0, 0),          # Link 2: (a2, d2, alpha2)
          (0.024, 0.0, 0),          # Link 3: (a3, d3, alpha3)
          (0.124, 0.0, 0),          # Link 4: (a4, d4, alpha4)
          (0.126, 0.0, 0)           # Link 5: (a5, d5, alpha5)
      ]


    def goal_pose_callback(self, msg):
        self.angles_msg = Float64MultiArray()

        x = msg.pose.position.x
        y = msg.pose.position.y
        z = msg.pose.position.z

        target_position = np.array([x, y, z])
        try:
            joint_angles = self.calculate_inverse_kinematics(target_position)
            print("Calculated joint angles:", joint_angles)
            for i in range(len(joint_angles)):
                self.angles_msg.data.append(float(joint_angles[i]))
            self.angles_publisher.publish(self.angles_msg)
        except ValueError as e:
            print(e)






    def forward_kinematics(self, joint_angles):
        """Calculate forward kinematics based on joint angles."""
        n = len(self.DH_PARAMS)
        t = np.eye(4)  # Initialize transformation matrix to identity
        
        for i in range(n):
            a, d, alpha = self.DH_PARAMS[i]
            theta = joint_angles[i]
            
            # Compute transformation for this joint
            t_i = np.array([[np.cos(theta), -np.sin(theta) * np.cos(alpha), np.sin(theta) * np.sin(alpha), a * np.cos(theta)],
                            [np.sin(theta), np.cos(theta) * np.cos(alpha), -np.cos(theta) * np.sin(alpha), a * np.sin(theta)],
                            [0, np.sin(alpha), np.cos(alpha), d],
                            [0, 0, 0, 1]])
            t = np.dot(t, t_i)  # Accumulate transformations
        
        return t

    def objective_function(self, joint_angles, target_position):
        """Objective function to minimize: distance between current and target position."""
        end_effector_pose = self.forward_kinematics(joint_angles)
        end_effector_position = end_effector_pose[:3, 3]
        error = np.linalg.norm(end_effector_position - target_position)
        return error

    def calculate_inverse_kinematics(self,target_position):
        """Calculate inverse kinematics using numerical optimization."""
        initial_guess = np.zeros(len(self.DH_PARAMS))  # Initial guess for joint angles
        result = minimize(self.objective_function, initial_guess, args=(target_position,), bounds=[(-np.pi, np.pi)] * len(self.DH_PARAMS))
        
        if result.success:
            return result.x  # Return optimized joint angles
        else:
            raise ValueError("IK solution not found")




def main(args=None):
    rclpy.init(args=args)
    ikine = open_manipulator_x_ikine()
    rclpy.spin(ikine)
    ikine.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

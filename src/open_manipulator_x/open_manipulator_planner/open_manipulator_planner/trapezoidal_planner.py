import rclpy
from rclpy.node import Node
import numpy as np
from open_manipulator_msgs.srv import SetJointPosition
from open_manipulator_msgs.srv import SetKinematicsPose
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray




'''

ros2 topic pub /goal_end_effector_pose std_msgs/msg/Float64MultiArray "{data: [0.3, 0.2, 0.1, 0.0, 1.57, 0.0]}"


'''





class TrapezoidalPlanner(Node):
    def __init__(self):
        super().__init__('trapezoidal_planner')

        # Initialize service client
        self.client = self.create_client(SetKinematicsPose, '/goal_task_space_path')

        # Wait for the service to be available
        while not self.client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Service not available, waiting again...')

        # Motion parameters
        self.v_max = 0.2       # Maximum velocity
        self.a_max = 0.1       # Maximum acceleration

        # Subscribers
        self.create_subscription(Float64MultiArray, '/goal_end_effector_pose', self.planner_callback, 10)

    def planner_callback(self, msg):
        # Extract goal end-effector pose
        if len(msg.data) < 6:
            self.get_logger().error('Invalid goal pose data. Expected 6 elements (x, y, z, roll, pitch, yaw).')
            return

        goal_pose = {
            'x': msg.data[0],
            'y': msg.data[1],
            'z': msg.data[2],
            'roll': msg.data[3],
            'pitch': msg.data[4],
            'yaw': msg.data[5]
        }

        # Define path time (adjust as needed)
        path_time = 10.0

        # Send the final pose to the service
        self.send_request(goal_pose, path_time)

    def send_request(self, pose, path_time):
        request = SetKinematicsPose.Request()
        request.planning_group = 'open_manipulator_x'
        request.end_effector_name = 'gripper'
        request.kinematics_pose.pose.position.x = pose['x']
        request.kinematics_pose.pose.position.y = pose['y']
        request.kinematics_pose.pose.position.z = pose['z']

        # Convert roll-pitch-yaw to quaternion
        quaternion = self.euler_to_quaternion(pose['roll'], pose['pitch'], pose['yaw'])
        request.kinematics_pose.pose.orientation.x = quaternion['x']
        request.kinematics_pose.pose.orientation.y = quaternion['y']
        request.kinematics_pose.pose.orientation.z = quaternion['z']
        request.kinematics_pose.pose.orientation.w = quaternion['w']
        request.path_time = path_time

        # Call the service
        future = self.client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        if future.result() is not None and future.result().is_planned:
            self.get_logger().info('Service call successful, trajectory planned.')
        else:
            self.get_logger().error('Service call failed or path not planned.')

    def euler_to_quaternion(self, roll, pitch, yaw):
        # Converts roll-pitch-yaw to quaternion
        qx = np.sin(roll / 2) * np.cos(pitch / 2) * np.cos(yaw / 2) - np.cos(roll / 2) * np.sin(pitch / 2) * np.sin(yaw / 2)
        qy = np.cos(roll / 2) * np.sin(pitch / 2) * np.cos(yaw / 2) + np.sin(roll / 2) * np.cos(pitch / 2) * np.sin(yaw / 2)
        qz = np.cos(roll / 2) * np.cos(pitch / 2) * np.sin(yaw / 2) - np.sin(roll / 2) * np.sin(pitch / 2) * np.cos(yaw / 2)
        qw = np.cos(roll / 2) * np.cos(pitch / 2) * np.cos(yaw / 2) + np.sin(roll / 2) * np.sin(pitch / 2) * np.sin(yaw / 2)
        return {'x': qx, 'y': qy, 'z': qz, 'w': qw} 


    




def main(args=None):
    rclpy.init(args=args)
    planner = TrapezoidalPlanner()
    rclpy.spin(planner)
    planner.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

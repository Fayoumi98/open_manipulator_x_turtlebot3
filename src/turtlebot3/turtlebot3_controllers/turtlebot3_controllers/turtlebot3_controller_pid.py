import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Path
from rclpy.qos import QoSProfile
import numpy as np

class turtlebot3_controller_pid(Node):
    def __init__(self):
        super().__init__('turtlebot3_controller_pid')
        
        # Parameters for PID controller
        self.kp_linear = 1.0
        self.ki_linear = 0.1
        self.kd_linear = 0.1
        self.kp_angular = 1.0
        self.ki_angular = 0.1
        self.kd_angular = 0.1
        
        # Current state variables
        self.path = []
        self.current_goal_index = 0
        self.prev_error_linear = 0
        self.prev_error_angular = 0
        self.integral_linear = 0
        self.integral_angular = 0

        # Subscriber for path
        self.create_subscription(
            Path,
            'a_star_path',  # Topic from your planner
            self.path_callback,
            QoSProfile(depth=10)
        )

        # Publisher for velocity commands
        self.velocity_publisher = self.create_publisher(Twist, '/cmd_vel', 10)

        self.get_logger().info("PathFollowerNode Initialized")

    def path_callback(self, msg):
        self.path = msg.poses
        if self.path:
            self.get_logger().info(f"Received path with {len(self.path)} waypoints.")
            self.follow_path()

    def follow_path(self):
        if not self.path:
            self.get_logger().info("No path available.")
            return

        # Get the next goal point in the path
        goal = self.path[self.current_goal_index]
        x_goal = goal.pose.position.x
        y_goal = goal.pose.position.y
        theta_goal = self.get_yaw_from_quaternion(goal.pose.orientation)

        # Get the robot's current position and orientation (odometry data needed here)
        x_robot, y_robot, theta_robot = self.get_robot_state()

        # Compute error in x, y, and orientation
        dx = x_goal - x_robot
        dy = y_goal - y_robot
        distance_to_goal = np.sqrt(dx**2 + dy**2)

        # PID controller for linear velocity
        linear_velocity = self.pid_controller(distance_to_goal, self.prev_error_linear, self.integral_linear, self.kp_linear, self.ki_linear, self.kd_linear)
        self.prev_error_linear = distance_to_goal
        self.integral_linear += distance_to_goal

        # Compute angular error (angle to goal)
        angle_to_goal = np.arctan2(dy, dx)
        angular_error = angle_to_goal - theta_robot

        # Normalize angular error between -pi and pi
        angular_error = np.arctan2(np.sin(angular_error), np.cos(angular_error))

        # PID controller for angular velocity
        angular_velocity = self.pid_controller(angular_error, self.prev_error_angular, self.integral_angular, self.kp_angular, self.ki_angular, self.kd_angular)
        self.prev_error_angular = angular_error
        self.integral_angular += angular_error

        # Create the Twist message to publish to /cmd_vel
        twist = Twist()
        twist.linear.x = linear_velocity
        twist.angular.z = angular_velocity

        # Publish the control message
        self.velocity_publisher.publish(twist)

        # If the robot is close enough to the goal, move to the next waypoint
        if distance_to_goal < 0.1:  # Threshold for goal reached (in meters)
            self.current_goal_index += 1
            if self.current_goal_index >= len(self.path):
                self.get_logger().info("Path following complete.")
                self.stop_robot()

    def pid_controller(self, error, prev_error, integral, kp, ki, kd):
        """
        Simple PID controller.
        """
        derivative = error - prev_error
        return kp * error + ki * integral + kd * derivative

    def get_robot_state(self):
        # Get robot state (pose and orientation) from odometry data (you need to implement this with actual Odometry data)
        # For example, retrieve from '/odom' or another topic.
        # Placeholder values for now
        x_robot = 0.0
        y_robot = 0.0
        theta_robot = 0.0  # The robot's orientation (yaw angle in radians)
        return x_robot, y_robot, theta_robot

    def get_yaw_from_quaternion(self, orientation):
        """
        Converts quaternion to yaw (z-axis rotation).
        """
        qx = orientation.x
        qy = orientation.y
        qz = orientation.z
        qw = orientation.w
        siny_cosp = 2.0 * (qw * qz + qx * qy)
        cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
        return np.arctan2(siny_cosp, cosy_cosp)

    def stop_robot(self):
        # Stop the robot when the path is complete
        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        self.velocity_publisher.publish(twist)
        self.get_logger().info("Robot stopped.")

def main(args=None):
    rclpy.init(args=args)
    path_follower_node = turtlebot3_controller_pid()
    rclpy.spin(path_follower_node)
    path_follower_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

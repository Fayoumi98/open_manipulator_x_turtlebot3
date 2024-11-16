import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
import math
import numpy as np
from nav_msgs.msg import Path
from rclpy.qos import QoSProfile
import matplotlib.pyplot as plt



class turtlebot3_controller_pure_pursuit(Node):
    def __init__(self):

        super().__init__('pure_pursuit_controller')

        # Subscriber to the odometry topic
        self.odom_subscriber = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10
        )

        # Publisher for the velocity commands
        self.cmd_vel_publisher = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )

        # Subscriber for path
        self.create_subscription(
            Path,
            'a_star_path',  # Topic from your planner
            self.path_callback,
            QoSProfile(depth=10)
        )

        # Parameters for the Pure Pursuit algorithm
        self.lookahead_distance = 0.5  # Distance to look ahead along the path
        self.max_linear_velocity = 0.22  # Maximum linear velocity (m/s)
        self.max_angular_velocity = 1.84  # Maximum angular velocity (rad/s)

        # Path waypoints (example path)
        self.path = []
        self.current_pose = None  # Current pose of the robot
        self.goal_tolerance = 0.05  # Distance to goal to consider the path complete
        self.goal_reached = False

        self.get_logger().info("Pure Pursuit Controller Node Initialized.")


        # Store the actual path
        self.actual_path = []
        self.desired_path = []








    def odom_callback(self, msg):
        # Extract the robot's position and orientation from the Odometry message
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        quat = msg.pose.pose.orientation
        yaw = self.quaternion_to_yaw(quat)

        # Update the current pose
        self.current_pose = (x, y, yaw)

        

        # Call the path tracking algorithm
        if not self.goal_reached and len(self.path) > 0:
            # Store the actual path
            self.actual_path.append([x, y])
            self.pure_pursuit()
        
        
        if self.goal_reached:
            self.plot_comparison()
        
        









    def path_callback(self, msg):
        self.path = [[pose.pose.position.x, pose.pose.position.y] for pose in msg.poses]
        self.desired_path = [[pose.pose.position.x, pose.pose.position.y] for pose in msg.poses]

        if self.path:
            self.get_logger().info(f"Received path with {len(self.path)} waypoints.")









    def pure_pursuit(self):
        # Ensure the current pose is available
        if self.current_pose is None:
            return

        robot_x, robot_y, robot_yaw = self.current_pose

        # Select the current point on the trajectory as the goal
        if self.path:
            goal_x, goal_y = self.path[0]
            distance_to_goal = math.sqrt((goal_x - robot_x) ** 2 + (goal_y - robot_y) ** 2)

            # Check if the robot has reached the goal
            if distance_to_goal < self.goal_tolerance:
                self.path.pop(0)  # Move to the next point
                if not self.path:
                    self.goal_reached = True
                    self.cmd_vel_publisher.publish(Twist())  # Stop the robot
                    self.get_logger().info("Goal reached!")
                    
                    return

            # Transform the goal point to the robot's coordinate frame
            dx = goal_x - robot_x
            dy = goal_y - robot_y
            local_x = math.cos(robot_yaw) * dx + math.sin(robot_yaw) * dy
            local_y = -math.sin(robot_yaw) * dx + math.cos(robot_yaw) * dy

            # Compute control commands
            angle_to_goal = math.atan2(local_y, local_x)
            angular_velocity = self.max_angular_velocity * angle_to_goal
            linear_velocity = self.max_linear_velocity if abs(angle_to_goal) < math.pi / 4 else 0.0

            # Publish the control commands
            cmd_vel = Twist()
            cmd_vel.linear.x = linear_velocity
            cmd_vel.angular.z = angular_velocity
            self.cmd_vel_publisher.publish(cmd_vel)









    def quaternion_to_yaw(self, quat):
        """
        Converts a quaternion to a yaw angle (z-axis rotation).
        """
        siny_cosp = 2.0 * (quat.w * quat.z + quat.x * quat.y)
        cosy_cosp = 1.0 - 2.0 * (quat.y ** 2 + quat.z ** 2)
        return math.atan2(siny_cosp, cosy_cosp)

        
        




    def plot_comparison(self):
        # Clear the previous plot to avoid duplicate legends
        plt.clf()

        # Extract coordinates for actual and desired paths
        x_actual = [point[0] for point in self.actual_path]
        y_actual = [point[1] for point in self.actual_path]

        x_desired = [point[0] for point in self.desired_path]
        y_desired = [point[1] for point in self.desired_path]

        # Plot start, goal, and paths
        plt.plot(x_desired[0], y_desired[0], 'go', markersize=10, label="Start")  # Green dot for start
        plt.plot(x_desired[-1], y_desired[-1], 'ro', markersize=10, label="Goal")  # Red dot for goal
        plt.plot(x_desired, y_desired, 'g-', label="Desired Path")  # Green line for desired path
        plt.plot(x_actual, y_actual, 'b-', label="Actual Path")  # Blue line for actual path

        # Add titles, labels, legend, and grid
        plt.title("Comparison of Actual and Desired Paths")
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.legend(loc="upper left")
        plt.grid(True)

        # Use non-blocking display or save to file
        plt.show(block=False)
        plt.pause(0.001)  # Or save as file: plt.savefig("path_comparison.png")





def main(args=None):
    rclpy.init(args=args)
    path_follower_node = turtlebot3_controller_pure_pursuit()
    rclpy.spin(path_follower_node)
    path_follower_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

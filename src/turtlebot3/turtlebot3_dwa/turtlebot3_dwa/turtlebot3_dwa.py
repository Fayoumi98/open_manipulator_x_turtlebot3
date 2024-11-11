import rclpy
from rclpy.node import Node
import numpy as np
from geometry_msgs.msg import PoseStamped
from sklearn.cluster import DBSCAN
import rclpy.time
from sensor_msgs.msg import LaserScan
from matplotlib import pyplot as plt
from visualization_msgs.msg import Marker, MarkerArray
from nav_msgs.msg import Odometry
import math
from geometry_msgs.msg import Quaternion
from scipy.spatial.transform import Rotation as R
from rclpy.clock import Clock
from geometry_msgs.msg import Point
from geometry_msgs.msg import Twist
from builtin_interfaces.msg import Duration
from std_msgs.msg import ColorRGBA
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy


 

# Define the main node class for controlling the robot
class turtlebot3_dwa(Node):
    def __init__(self):
        # Initialize the ROS node
        super().__init__('turtlebot3_dwa')

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10  # Use an appropriate depth based on your needs
        )
        
        # Subscription to receive the goal pose (turtlebot3/goal_pose topic)
        self.subscription = self.create_subscription(
            PoseStamped,
            'turtlebot3/goal_pose',
            self.goal_pose_callback,
            10
        )

        # Subscription to receive laser scan data
        self.subscription = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            qos_profile
        )

        # Subscription to receive odometry data
        self.subscription = self.create_subscription(
            Odometry,
            'odom',  # Odometry topic name
            self.odom_callback,
            10
        )

        
        self.trajectory_marker_publisher = self.create_publisher(MarkerArray, '/trajectory_markers', 10)


        self.cmd_vel_publisher = self.create_publisher(Twist, 'cmd_vel', 10)

        self.robot_R = 0.15

        
        self.current_time = self.get_clock().now().nanoseconds*10**-9
        self.previous_time = 0

        # Flag to ensure that the lidar callback is only called once
        self.callback_called = False

        # Publisher to send markers for obstacles visualization
        self.marker_publisher = self.create_publisher(MarkerArray, '/obstacles_markers', 10)
        self.trajectory_marker_publisher = self.create_publisher(MarkerArray, '/trajectory_markers', 10)
        self.goal_pose_publisher = self.create_publisher(Marker, '/goal_pose_marker', 10)


        # Radius of obstacles for clustering
        self.obstacle_radius = 0.3

        # Pose initialization: [x(m), y(m), yaw (deg), velocity (m/s), angular velocity (rad/s)]
        self.pose = []

        # Goal Pose [x(m), y(m)] (used in the DWA planner)
        self.goal_pose = [0, 0]

        # Kinematic parameters of the robot 
        # (linear velocity, angular velocity, linear acceleration, angular acceleration , linear velocity increments, angular velocity increments)
        self.kinematics = [0.1, 1.84, 0.5, 3.2, 0.01, 0.1]

        # Evaluation Parameters for DWA
        # [heading weight, distance weight, velocity weight, prediction time]
        self.eval_params = [0.2, 0.5, 0.4, 0.5]

        self.obstacles = []

        # Create a clock instance
        self.clock = rclpy.time.Time()

        self.wait_for_next_goal = True






    def goal_pose_callback(self,msg):

        self.goal_pose[0] = msg.pose.position.x
        self.goal_pose[1] = msg.pose.position.y

        self.wait_for_next_goal = False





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

        # Extract linear and angular velocities
        v = vel.linear.x
        w = vel.angular.z

        # Store the robot's pose and velocities
        self.pose = [x, y, theta, v, w]

        # Publish obstacles for visualization
        self.publish_marker_array(self.obstacles)
        if self.wait_for_next_goal == False:
            u, trajDB = self.DynamicWindowApproach()

            # Create a new Twist message
            msg = Twist()

            if abs(self.pose[0] - self.goal_pose[0]) > 0.05 and abs(self.pose[1] - self.goal_pose[1]) > 0.05:
                # Set linear velocity (in meters per second)
                msg.linear.x = float(u[0])*10

                # Set angular velocity (in radians per second)
                msg.angular.z = float(u[1])*10

                # Log the velocity values
                self.get_logger().info(f"Publishing: Linear: {msg.linear.x}, Angular: {msg.angular.z}")
            else:
                # Set linear velocity (in meters per second)
                msg.linear.x = 0.0

                # Set angular velocity (in radians per second)
                msg.angular.z = 0.0

                # Log the velocity values
                self.get_logger().info(f"Goal Succeded - Goal :  {self.goal_pose}")

                self.wait_for_next_goal = True

            # Publish velocity command
            self.cmd_vel_publisher.publish(msg)

        # Publish velocity command
        self.pubblish_goal_pose()






    def DynamicWindowApproach(self):
        goal = self.goal_pose
        evalDB = []
        trajDB = []

        dt = (self.get_clock().now().nanoseconds - self.previous_time) * 10**-9
        self.previous_time = self.get_clock().now().nanoseconds
        
        
        # Calculate Dynamic Window
        Vs = [0, self.kinematics[0], -self.kinematics[0], self.kinematics[1]]

        Vd = [self.pose[3] - self.kinematics[2] * dt,
              self.pose[3] + self.kinematics[2] * dt,
              self.pose[4] - self.kinematics[3] * dt,
              self.pose[4] + self.kinematics[3] * dt]
        
        Vtmp = np.vstack([Vs, Vd])

        Vr = np.array([max(Vtmp[:, 0]), min(Vtmp[:, 1]), max(Vtmp[:, 2]), min(Vtmp[:, 3])])



        for vt in np.arange(Vr[0], Vr[1], self.kinematics[4]):
            for ot in np.arange(Vr[2], Vr[3], self.kinematics[5]):

                # Generate trajectory for current speed (vt) and angular speed (ot)
                xt, traj = self.GenerateTrajectory(vt, ot, dt)

                # Calculate evaluation scores for heading, distance, and velocity
                heading = self.calc_heading_eval(xt, goal)
                dist = self.calc_dist_eval(xt)
                vel = abs(vt)
                
                # Store the evaluations and trajectory
                evalDB.append([vt, ot, heading, dist, vel])
                trajDB.append(traj)

        # After generating all possible trajectories, visualize them
        self.publish_trajectory_markers(trajDB)


        if not evalDB:
            return [0, 0], trajDB

        normalized_evalDB = self.normalize_eval(evalDB)
        feval = [np.dot(self.eval_params[:3], db[2:5]) for db in normalized_evalDB]
        u = evalDB[np.argmax(feval)][:2]
        
        return u, trajDB






    def GenerateTrajectory(self, vt, ot, dt):

        u = np.array([vt, ot])
        traj = np.array([self.pose])

        time = 0

        while time < self.eval_params[3]:
            x = self.f(traj[-1], u, dt)
            traj = np.vstack([traj, x])
            time += 0.01

        return x, traj






    def f(self, x, u, dt):
        x_new = [x[0] + u[0] * dt * math.cos(x[2]),
                 x[1] + u[0] * dt * math.sin(x[2]),
                 x[2] + u[1] * dt,
                 u[0],
                 u[1]]
        return x_new






    def calc_heading_eval(self, x, goal):
        # Calculates heading evaluation score based on alignment with the goal

        theta = x[2]
        goalTheta = math.atan2(self.goal_pose[1] - x[1], self.goal_pose[0] - x[0]) 
        
        if goalTheta>theta:
            targetTheta=goalTheta-theta
        else:
            targetTheta=theta-goalTheta

        
        heading = math.pi - targetTheta

        return heading






    def calc_dist_eval(self, x):
        # Calculates heading evaluation score based on alignment with the goal

        dist = min([np.linalg.norm(np.array(ob) - x[:2]) for ob in self.obstacles] or [float('inf')])

        return dist






    def normalize_eval(self, evalDB):
        evalDB = np.array(evalDB)
        for i in range(2, 5):
            evalDB[:, i] /= np.sum(evalDB[:, i]) or 1
        return evalDB.tolist()


















    # Callback for LaserScan data to process lidar data
    def scan_callback(self, msg):
        if self.callback_called:
            return  # Skip processing if the callback has been already called
        
        # Convert the LaserScan ranges (polar coordinates) into Cartesian coordinates
        ranges = np.array(msg.ranges)
        angles = np.linspace(msg.angle_min, msg.angle_max, len(ranges))

        # Remove invalid ranges (NaN and Inf values)
        valid_indices = np.isfinite(ranges)
        ranges = ranges[valid_indices]
        angles = angles[valid_indices]

        # Convert polar to Cartesian coordinates
        x_coords = ranges * np.cos(angles)
        y_coords = ranges * np.sin(angles)
        points = np.vstack((x_coords, y_coords)).T

        # Cluster the points using a simple DBSCAN clustering method
        clusters, centroids = self.cluster_lidar_data(points)

        # Log cluster and centroid information
        for i, (cluster, centroid) in enumerate(zip(clusters, centroids)):
            self.get_logger().info(f"Cluster {i+1}: Centroid = {centroid}")
        
        for obstacle in centroids:
            if abs(obstacle[0]) > 0.1 and abs(obstacle[0]) > 0.1 and abs(obstacle[0]) < 3.0 and abs(obstacle[0]) :
                self.obstacles.append(obstacle)
        
        
        self.callback_called = True  # Set flag to indicate that the callback has been called






    # Helper function to convert quaternion to Euler angles (roll, pitch, yaw)
    def quaternion_to_euler(self, quat):
        x, y, z, w = quat.x, quat.y, quat.z, quat.w

        # Roll, pitch, and yaw calculations based on the quaternion values
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        sinp = 2 * (w * y - z * x)
        pitch = math.asin(sinp) if abs(sinp) <= 1 else math.copysign(math.pi / 2, sinp)

        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        return roll, pitch, yaw






    # Function to cluster lidar data and calculate centroids
    def cluster_lidar_data(self, points, epsilon=0.5, min_points=2):
        clusters = []
        visited = np.zeros(len(points), dtype=bool)

        # DBSCAN-like clustering logic
        for i, point in enumerate(points):
            if visited[i]:
                continue
            neighbors = []
            for j, other_point in enumerate(points):
                if np.linalg.norm(point - other_point) <= epsilon:
                    neighbors.append(j)

            visited[i] = True
            if len(neighbors) >= min_points:
                cluster = neighbors
                clusters.append(cluster)
                visited[neighbors] = True

        # Compute the centroid for each cluster
        centroids = []
        for cluster in clusters:
            cluster_points = points[cluster]
            centroid = np.mean(cluster_points, axis=0)
            centroids.append(centroid)

        centroids = np.array(centroids)

        return clusters, centroids






    # Function to publish markers to visualize the obstacles in RViz
    def publish_marker_array(self, centroids):
        marker_array = MarkerArray()

        # Create and append markers for each centroid
        for i, centroid in enumerate(centroids):
            marker = self.create_marker(centroid, i)
            marker_array.markers.append(marker)

        # Publish the array of markers
        self.marker_publisher.publish(marker_array)






    # Function to create a marker for each centroid
    def create_marker(self, centroid, index):
        marker = Marker()
        marker.header.frame_id = "odom"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "lidar_clusters"
        marker.id = index
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = centroid[0]
        marker.pose.position.y = centroid[1]
        marker.pose.position.z = 0.0
        marker.scale.x = 0.3
        marker.scale.y = 0.3
        marker.scale.z = 0.1
        marker.color.a = 1.0  # Set opacity
        marker.color.r = 0.0
        marker.color.g = 0.0
        marker.color.b = 1.0  # Blue color

        return marker





    # Function to publish trajectory markers for visualization in RViz
    def publish_trajectory_markers(self, trajectories):
        marker_array = MarkerArray()

        # Create markers for each trajectory in trajectories
        for i, traj in enumerate(trajectories):
            marker = Marker()
            marker.header.frame_id = "odom"
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.scale.x = 0.02  # Set thickness of line
            marker.color.r = 0.0
            marker.color.g = 1.0
            marker.color.b = 0.0
            marker.color.a = 0.5
            marker.id = i
            marker.ns = "trajectory"

            # Set lifetime for automatic removal (if needed)
            marker.lifetime = Duration(sec=2)  # Lasts 2 seconds

            # Add points to the line strip
            for point in traj:
                p = Point()
                p.x = point[0]
                p.y = point[1]
                p.z = 0.0
                marker.points.append(p)

            marker_array.markers.append(marker)

        # Save the marker array to clear it later and publish
        self.last_marker_array = marker_array
        self.trajectory_marker_publisher.publish(marker_array)






    def pubblish_goal_pose(self):

        # Create a goal pose marker
        goal_marker = Marker()

        # Setup the marker
        goal_marker.header.frame_id = "odom" 
        goal_marker.type = Marker.SPHERE  # Using a sphere to represent the goal
        goal_marker.action = Marker.ADD
        goal_marker.scale.x = 0.2  # Size of the goal marker
        goal_marker.scale.y = 0.2
        goal_marker.scale.z = 0.2
        goal_marker.color.a = 1.0 
        goal_marker.color.r = 1.0
        goal_marker.color.g = 1.0
        goal_marker.color.b = 0.0  

        goal_marker.lifetime = Duration(sec=0)  # Infinite lifetime, stays until manually deleted

        # Set the position of the goal pose marker
        goal_marker.pose.position = Point(x=float(self.goal_pose[0]), y=float(self.goal_pose[1]), z=0.0)

        # Publish the goal pose marker
        self.goal_pose_publisher.publish(goal_marker)






# Main function to initialize the node and start the ROS loop
def main(args=None):
    rclpy.init(args=args)
    dwa = turtlebot3_dwa()
    rclpy.spin(dwa)
    dwa.destroy_node()  # Destroy the node after spinning
    rclpy.shutdown()  # Shutdown ROS2

if __name__ == '__main__':
    main()

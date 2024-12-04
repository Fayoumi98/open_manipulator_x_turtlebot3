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
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import Int32
from matplotlib.animation import FuncAnimation
from sensor_msgs.msg import JointState
from nav_msgs.msg import Path

 

# Define the main node class for controlling the robot
class turtlebot3_dwa_controller(Node):
    def __init__(self):

        # Initialize the ROS node
        super().__init__('turtlebot3_dwa_controller')  # Initialize the node with the name 'turtlebot3_dwa'

        # Define a QoS profile for laser scan subscription
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,  # Best effort reliability, no guarantee of message delivery
            history=HistoryPolicy.KEEP_LAST,  # Keep the last n messages in the history
            depth=10  # Set the queue depth to 10 messages for the subscription
        )

        # Create a subscription to receive laser scan data from the '/scan' topic
        self.subscription = self.create_subscription(
            LaserScan,  # Message type for laser scan data
            '/scan',  # Topic name
            self.scan_callback,  # Callback function to process the scan data
            qos_profile  # QoS profile defined earlier for message delivery settings
        )

        # Create a subscription to receive odometry data from the 'odom' topic
        self.subscription = self.create_subscription(
            Odometry,  # Message type for odometry data
            'odom',  # Topic name for robot odometry
            self.odom_callback,  # Callback function to process the odometry data
            qos_profile  # QoS setting (message queue size)
        )

        # Create a subscription to the 'joint_states' topic
        self.subscription = self.create_subscription(
            JointState,  # Message type
            '/joint_states',  # Topic name
            self.joint_state_callback,  # Callback function
            qos_profile  # QoS setting (queue size)
        )


        # Subscribe to the path topic
        self.path_subscriber = self.create_subscription(
            Path,
            '/planned_path',  # Topic for the path
            self.path_callback,
            10
        )


        # Create publishers to send trajectory markers for visualization
        self.trajectory_marker_publisher = self.create_publisher(MarkerArray, '/trajectory_markers', 10)

        # Publisher for sending velocity commands to the robot
        self.cmd_vel_publisher = self.create_publisher(Twist, 'cmd_vel', 10)

        # Set the robot radius (e.g., for collision detection)
        self.robot_R = 0.2

        # Initialize time tracking variables for timestamp management
        self.current_time = self.get_clock().now().nanoseconds * 10**-9  # Current time in seconds
        self.previous_time = 0  # Time from previous iteration, initialized to 0

        # Publisher for visualizing obstacles as markers
        self.marker_publisher = self.create_publisher(MarkerArray, '/obstacles_markers', 10)

        # Publisher for visualizing the goal pose as a marker
        self.goal_pose_publisher = self.create_publisher(Marker, '/goal_pose_marker', 10)

        # Publisher for visualizing the goal pose as a marker
        self.mapping_state_flag_publisher = self.create_publisher(Int32, '/mapping_state_flag', 10)

        # Initialize the robot's pose, including position (x, y), orientation (yaw), and velocity parameters
        self.pose = [0,0,0,0,0]

        # Declare ROS parameters with default values (obstacle radius, goal pose, kinematics, etc.)
        self.declare_parameter('obstacle_radius', 0.1)
        self.declare_parameter('kinematics', [0.22, 1.84, 0.5, 3.2, 0.01, 0.1])
        self.declare_parameter('eval_params', [0.2, 0.5, 0.4, 0.5])
        self.declare_parameter('velocity_gain', 1.0)

        # Retrieve the parameter values set earlier
        self.obstacle_radius = self.get_parameter('obstacle_radius').get_parameter_value().double_value
        self.kinematics = self.get_parameter('kinematics').get_parameter_value().double_array_value
        self.eval_params = self.get_parameter('eval_params').get_parameter_value().double_array_value
        self.velocity_gain = self.get_parameter('velocity_gain').get_parameter_value().double_value
 
        # List to store obstacle data
        self.obstacles = []

        # Create a clock instance for time-related functionality
        self.clock = rclpy.time.Time()

        # Create an exploration flag
        self.exploration_done_flag = False

        # Current goal
        self.goal_pose_list = []
        self.goal_pose = []
        self.goal_pose_idx = 0

        self.v = 0
        self.omega = 0
        


        # Create a timer to periodically run the DWA algorithm
        self.timer = self.create_timer(0.1, self.run_dwa)  # 0.1 seconds, adjust as needed





    # Callback for Odometry data to update robot's pose
    def odom_callback(self, msg):
        
        

        # Extract robot pose and velocity from Odometry message
        pose = msg.pose.pose
        vel = msg.twist.twist
        
        # Extract x, y coordinates from the pose
        x = pose.position.x
        y = pose.position.y

        self.trajectory.append([x, y])
        
        # Convert quaternion to Euler angles (yaw, pitch, roll)
        self.quat = pose.orientation
        euler = self.quaternion_to_euler(self.quat)
        theta = euler[2]  # Convert from radians to degrees

        

        # Extract linear and angular velocities
        v = self.v
        w = self.omega

        prev_x = self.pose[0]
        prev_y = self.pose[1]

        # Calculate the distance traveled since the last update
        distance = math.sqrt((x - prev_x) ** 2 + (y - prev_y) ** 2)
        self.total_distance += distance
        

        # Log the distance traveled
        #self.get_logger().info(f"Total distance traveled: {self.total_distance:.2f} meters")

        # Store the robot's pose and velocities
        self.pose = [x, y, theta, v, w]
        




    def path_callback(self, msg):
        """
        Callback to handle the received path.
        """
        self.path = [(pose.pose.position.x, pose.pose.position.y) for pose in msg.poses]
        self.goal_pose_idx = 0  # Reset to the first goal
        self.get_logger().info(f"Received new path with {len(self.path)} waypoints.")






    def joint_state_callback(self,msg):
        wheelbase = 0.14
        v_l = msg.velocity[0]
        v_r = msg.velocity[1]
        self.v = (v_l + v_r) / 2  # Linear velocity
        self.omega = (v_r - v_l) / wheelbase  # Angular velocity
        #self.get_logger().info(f"Linear: {self.v}, Angular: {self.omega}")
        




    def run_dwa(self):

        if(self.goal_pose_idx < len(self.goal_pose_list)):
            # Create a new Twist message
            msg = Twist()

            # Set Current goal
            self.goal_pose = self.goal_pose_list[self.goal_pose_idx]

            self.publish_marker_array(self.obstacles)
            u, trajDB = self.DynamicWindowApproach()

            # Check if the goal has been reached
            goal_tolerance = 0.3  # Allowable distance to the goal
            distance_to_goal = math.sqrt((self.pose[0] - self.goal_pose[0])**2 + (self.pose[1] - self.goal_pose[1])**2)

            if distance_to_goal > goal_tolerance:

                # Set linear velocity (in meters per second)
                msg.linear.x = float(u[0])

                # Set angular velocity (in radians per second)
                msg.angular.z = float(u[1])

                # Log the velocity values
                #self.get_logger().info(f"Publishing: Linear: {msg.linear.x}, Angular: {msg.angular.z}")
            

            else:
                if(self.goal_pose_idx == (len(self.goal_pose_list))-1):
                    flag = Int32()
                    flag.data = 1
                    self.mapping_state_flag_publisher.publish(flag)
                    self.end_time = self.get_clock().now().nanoseconds* 10**-9
                    self.get_logger().info(f"Mapping Done !!!")

                    # Set linear velocity (in meters per second)
                    msg.linear.x = 0.0

                    # Set angular velocity (in radians per second)
                    msg.angular.z = 0.0

                    # Log the velocity values
                    self.get_logger().info(f"Goal Succeded - Goal :  {self.goal_pose}")

                    #self.plot_trajectory()
                    self.plot_velocity_profiles()
                    self.plot_trajectory_and_obstacles()


                self.goal_pose_idx += 1

                # Set linear velocity (in meters per second)
                msg.linear.x = 0.0

                # Set angular velocity (in radians per second)
                msg.angular.z = 0.0

                # Log the velocity values
                self.get_logger().info(f"Goal Succeded - Goal :  {self.goal_pose}")


            # Publish velocity command
            #self.cmd_vel_publisher.publish(msg)

            # Publish velocity command
            self.pubblish_goal_pose()
            





    def DynamicWindowApproach(self):
        # Store the current goal pose
        goal = self.goal_pose
        
        # Initialize evaluation and trajectory databases
        evalDB = []  # List to store evaluations for each trajectory
        trajDB = []  # List to store the generated trajectories
        
        # Calculate the time difference between the current and previous time
        dt = (self.get_clock().now().nanoseconds - self.previous_time) * 10**-9
        self.previous_time = self.get_clock().now().nanoseconds  # Update the previous time
        
        
        # Store the velocities in the lists
        self.linear_velocities.append(self.pose[3])
        self.angular_velocities.append(self.pose[4])
        self.x_positions.append(self.pose[0])
        self.y_positions.append(self.pose[1])
        self.distances.append(self.total_distance)

        # Calculate Dynamic Window
        # Vs defines the linear velocities (min, max), based on kinematics parameters
        Vs = [0, self.kinematics[0], -self.kinematics[0], self.kinematics[1]]

        # Vd defines the angular velocities (min, max) based on current pose and kinematics parameters
        Vd = [self.pose[3] - self.kinematics[2] * dt,  # min linear velocity
            self.pose[3] + self.kinematics[2] * dt,  # max linear velocity
            self.pose[4] - self.kinematics[3] * dt,  # min angular velocity
            self.pose[4] + self.kinematics[3] * dt]  # max angular velocity
        
        # Stack Vs and Vd to form a 2D array and calculate the final dynamic window (Vr)
        Vtmp = np.vstack([Vs, Vd])  # Stack velocity bounds
        Vr = np.array([max(Vtmp[:, 0]), min(Vtmp[:, 1]), max(Vtmp[:, 2]), min(Vtmp[:, 3])])  # Final dynamic window

        # Iterate over possible linear velocities (vt) and angular velocities (ot)
        for vt in np.arange(Vr[0], Vr[1], self.kinematics[4]):
            for ot in np.arange(Vr[2], Vr[3], self.kinematics[5]):

                # Generate a trajectory for each combination of vt and ot (linear and angular velocity)
                xt, traj = self.GenerateTrajectory(vt, ot, dt)

                # Calculate evaluation scores for heading, distance, and velocity
                heading = self.calc_heading_eval(xt, goal)  # Evaluate heading error
                dist = self.calc_dist_eval(xt)  # Evaluate distance to goal
                vel = abs(vt)  # Take absolute value of linear velocity as speed
                
                # Store the evaluation results and trajectory in the databases
                if not self.check_collision(traj):
                    trajDB.append(traj)
                
                evalDB.append([vt, ot, heading, dist, vel])

        # After generating all possible trajectories, visualize them
        self.publish_trajectory_markers(trajDB)

        # If no evaluations exist, return a default velocity control and empty trajectory database
        if not evalDB:
            return [0, 0], trajDB

        # Normalize the evaluation database for consistent scoring
        normalized_evalDB = self.normalize_eval(evalDB)

        # Calculate the evaluation function based on weighted sum of heading, distance, and velocity
        feval = [np.dot(self.eval_params[:3], db[2:5]) for db in normalized_evalDB]
        
        # Select the velocity and angular velocity corresponding to the best evaluation
        u = evalDB[np.argmax(feval)][:2]
        
        # Return the optimal velocity and the trajectory database
        return u, trajDB






    def GenerateTrajectory(self, vt, ot, dt):
        # Initialize the control inputs (vt: linear velocity, ot: angular velocity)
        u = np.array([vt, ot])
        
        # Initialize the trajectory with the current pose
        traj = np.array([self.pose])
        
        # Set the initial time
        time = 0

        # Generate the trajectory for the specified duration (eval_params[3] gives the max time)
        while time < self.eval_params[3]:
            # Use the function 'f' to calculate the next state based on the current pose, control inputs, and time step
            x = self.f(traj[-1], u, dt)
            
            # Append the new state to the trajectory
            traj = np.vstack([traj, x])
            
            # Increment the time by 0.01 seconds (or an appropriate time step)
            time += 0.01

        # Return the last state and the full trajectory
        return x, traj







    def f(self, x, u, dt):
        # Calculate the new state based on the current state (x), control inputs (u), and time step (dt)
        # x[0] is the position in x-axis, x[1] is the position in y-axis, x[2] is the orientation (yaw)
        # u[0] is the linear velocity, u[1] is the angular velocity

        x_new = [x[0] + u[0] * dt * math.cos(x[2]),  # Update x position
                x[1] + u[0] * dt * math.sin(x[2]),  # Update y position
                x[2] + u[1] * dt,                    # Update orientation (yaw)
                u[0],                                # Maintain the linear velocity
                u[1]]                                # Maintain the angular velocity
        
        return x_new  # Return the new state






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
        # Calculates the distance evaluation score by finding the minimum distance
        # from the current pose (x) to the obstacles in the environment.
        
        # The distance from the robot's current position (x[:2]) to each obstacle's position
        # is computed using the Euclidean norm (np.linalg.norm).
        # If there are no obstacles, the function returns 'inf' as a fallback.

        # Calculate the minimum distance to obstacles, factoring in the robot and obstacle radii
        dist = min([np.linalg.norm(np.array(ob) - x[:2]) - (self.robot_R + self.obstacle_radius) 
                    for ob in self.obstacles] or [float('inf')])

        # Return the adjusted distance to an obstacle
        return max(dist, 0)  # Ensure the distance is non-negative




    def check_collision(self, traj):
        # Check if any point in the trajectory is too close to an obstacle
        for point in traj:
            for ob in self.obstacles:
                distance = np.linalg.norm(np.array(ob) - point[:2])
                if distance < (self.robot_R + self.obstacle_radius):  # Collision threshold
                    return True  # Collision detected
        return False  # No collision






    def normalize_eval(self, evalDB):
        # Normalizes the evaluation database (evalDB) to scale the evaluation parameters
        
        # Convert the evaluation database into a NumPy array for easy manipulation
        evalDB = np.array(evalDB)
        
        # Normalize columns 2, 3, and 4 (heading, distance, velocity) by dividing each column
        # by the sum of its respective values. If the sum is 0, the value is replaced by 1
        # to avoid division by zero.
        for i in range(2, 5):
            column_sum = np.sum(evalDB[:, i])
            if column_sum == 0:
                column_sum = 1  # Avoid division by zero
            evalDB[:, i] /= column_sum

        # Return the normalized evaluation database as a list
        return evalDB.tolist()




    # Callback for LaserScan data to process lidar data
    def scan_callback(self, msg):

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

        # Initialize a list to store global frame obstacle positions
        obstacle_list = []

        # Transform each point to the global frame
        for obstacle in centroids:
            dist = math.sqrt(obstacle[0]**2 + obstacle[1]**2)

            if dist > 0.2 and dist < 2.0:
                # Apply the transformation from the robot's frame to the global frame
                x_global = self.pose[0] + obstacle[0] * math.cos(self.pose[2]) - obstacle[1] * math.sin(self.pose[2])
                y_global = self.pose[1] + obstacle[0] * math.sin(self.pose[2]) + obstacle[1] * math.cos(self.pose[2])
                
                # Append the transformed point to the obstacle list
                obstacle_list.append([x_global, y_global])
                self.map.append([x_global, y_global])

        # Update the obstacles list with transformed points
        self.obstacles = obstacle_list
        #self.local_obstacles_callback()
        self.publish_marker_array(self.obstacles)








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





    # Function to cluster lidar data and calculate centroids
    def cluster_lidar_data(self, points, epsilon=0.5, min_points=2):
        # Initialize list to store the clusters and a boolean array to track visited points
        clusters = []
        visited = np.zeros(len(points), dtype=bool)

        # DBSCAN-like clustering logic
        for i, point in enumerate(points):
            # Skip points that have already been visited
            if visited[i]:
                continue
            neighbors = []

            # Find all points that are within 'epsilon' distance from the current point
            for j, other_point in enumerate(points):
                if np.linalg.norm(point - other_point) <= epsilon:
                    neighbors.append(j)

            # Mark the current point as visited
            visited[i] = True

            # If enough neighbors are found, consider it a valid cluster
            if len(neighbors) >= min_points:
                cluster = neighbors
                clusters.append(cluster)
                visited[neighbors] = True  # Mark all neighbors as visited

        # Compute the centroid for each cluster
        centroids = []
        for cluster in clusters:
            # Extract points belonging to the current cluster
            cluster_points = points[cluster]
            # Calculate the centroid by averaging the points in the cluster
            centroid = np.mean(cluster_points, axis=0)
            centroids.append(centroid)

        # Convert the list of centroids to a numpy array and return the clusters and centroids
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
    dwa = turtlebot3_dwa_controller()
    rclpy.spin(dwa)
    dwa.destroy_node()  # Destroy the node after spinning
    rclpy.shutdown()  # Shutdown ROS2

if __name__ == '__main__':
    main()
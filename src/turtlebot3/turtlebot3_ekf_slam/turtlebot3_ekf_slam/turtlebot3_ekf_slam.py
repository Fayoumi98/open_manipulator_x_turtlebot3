import rclpy
from rclpy.node import Node
import numpy as np
from geometry_msgs.msg import PoseStamped
import rclpy.time
from sensor_msgs.msg import LaserScan
from matplotlib import pyplot as plt
from visualization_msgs.msg import Marker, MarkerArray
from nav_msgs.msg import Odometry
import math
from geometry_msgs.msg import Quaternion
from scipy.spatial.transform import Rotation as R
from geometry_msgs.msg import Point
from geometry_msgs.msg import Twist
from builtin_interfaces.msg import Duration
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy


 

# Define the main node class for controlling the robot
class turtlebot3_ekf_slam(Node):
    def __init__(self):

        # Initialize the ROS node
        super().__init__('turtlebot3_ekf_slam')  # Initialize the node with the name 'turtlebot3_dwa'

        # Define a QoS profile for laser scan subscription
        qos_profile_scan = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,  # Best effort reliability, no guarantee of message delivery
            history=HistoryPolicy.KEEP_LAST,  # Keep the last n messages in the history
            depth=10  # Set the queue depth to 10 messages for the subscription
        )
        
        qos_profile_odom = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)


        # Create a subscription to receive laser scan data from the '/scan' topic
        self.laser_subscription = self.create_subscription(
            LaserScan,  # Message type for laser scan data
            '/scan',  # Topic name
            self.scan_callback,  # Callback function to process the scan data
            qos_profile_scan  # QoS profile defined earlier for message delivery settings
        )

        # Create a subscription to receive odometry data from the 'odom' topic
        self.odom_subscription = self.create_subscription(
            Odometry,  # Message type for odometry data
            'odom',  # Topic name for robot odometry
            self.odom_callback,  # Callback function to process the odometry data
            qos_profile_odom
        )

        # Create publishers to send trajectory markers for visualization
        self.trajectory_marker_publisher = self.create_publisher(MarkerArray, '/trajectory_markers', 10)

        # Publisher for sending velocity commands to the robot
        self.cmd_vel_publisher = self.create_publisher(Twist, 'cmd_vel', 10)

        # Set the robot radius (e.g., for collision detection)
        self.robot_R = 0.15

        # Initialize time tracking variables for timestamp management
        self.current_time = self.get_clock().now().nanoseconds * 10**-9  # Current time in seconds
        self.previous_time = 0  # Time from previous iteration, initialized to 0

        # Flag to ensure lidar callback is only processed once
        self.callback_called = False

        # New publishers for robot pose and landmarks map
        self.robot_pose_publisher = self.create_publisher(PoseStamped, '/robot_ekf_pose', 10)
        self.map_publisher = self.create_publisher(MarkerArray, '/map_landmarks', 10)

        # Initialize the robot's pose, including position (x, y), orientation (yaw), and velocity parameters
        self.pose = []


        # List to store obstacle data
        self.obstacles = []

        # Create a clock instance for time-related functionality
        self.clock = rclpy.time.Time()
        
        self.u = np.array([[0.0],    # Linear velocity v (m/s)
                           [0.0]])   # Angular velocity w (rad/s)

        # State size [x,y,yaw]
        self.STATE_SIZE = 3  
        # LM state size [x,y]
        self.LM_SIZE = 2  
        # Threshold of Mahalanobis distance for data association.
        self.M_DIST_TH = 5.99


        self.xEst = np.zeros((3, 1))
        self.PEst = np.eye(self.STATE_SIZE)
        self.xDR = np.zeros((self.STATE_SIZE, 1))  # Dead reckoning

        # EKF state covariance: initial uncertainty in the robot's state (x, y, yaw)
        self.Cx = np.diag([0.5, 0.5, np.deg2rad(60.0)]) ** 2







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

        self.u = np.array([[v],    # Linear velocity v (m/s)
                      [w]])   # Angular velocity w (rad/s)
        
        self.ekf_slam()
        #self.get_logger().info(f"Number of LM {self.calc_n_lm(self.xEst)}")










    def ekf_slam(self):
        # Calculate the time difference between the current and previous time
        dt = (self.get_clock().now().nanoseconds - self.previous_time) * 10**-9
        self.previous_time = self.get_clock().now().nanoseconds  # Update the previous time

        
        # Prediction Step
        self.xEst,self.PEst = self.predict(self.xEst, self.PEst, self.u, dt)
        initP = np.eye(2)

        # Update Step
        self.xEst,self.PEst = self.update(self.xEst, self.PEst, self.obstacles, initP)

        #self.get_logger().info(f"LM Size after update: {self.calc_n_lm(self.xEst)}")
        #self.get_logger().info(f"Robot pose : x= {self.xEst[0, 0]}, y= {self.xEst[1, 0]} , theta= {self.xEst[2, 0]}")


        # After updating the EKF state, publish the map and robot pose
        self.publish_robot_pose()
        self.publish_map()

        






    def predict(self, xEst, PEst, u, dt):
        """
        Performs the prediction step of EKF SLAM

        :param xEst: nx1 state vector
        :param PEst: nxn covariance matrix
        :param u:    2x1 control vector
        :returns:    predicted state vector, predicted covariance, jacobian of control vector, transition fx
        """
        G, Fx = self.jacob_motion(xEst, u, dt)
        xEst[0:self.STATE_SIZE] = self.motion_model(xEst[0:self.STATE_SIZE], u, dt)
        #self.get_logger().info(f"Robot pose : x= {xEst[0, 0]}, y= {xEst[1, 0]} , theta= {xEst[2, 0]}")
        #self.get_logger().info(f"Robot pose : x= {self.xEst}")
        # Fx is an an identity matrix of size (STATE_SIZE)
        # sigma = G*sigma*G.T + Noise
        PEst = G.T @ PEst @ G + Fx.T @ self.Cx @ Fx
        return xEst, PEst
        





    def motion_model(self, x, u, DT):
        """
        Computes the motion model based on current state and input function
        for a differential-drive robot with a flipped y-axis orientation.

        :param x: 3x1 pose estimation [x, y, theta]
        :param u: 2x1 control input [v; w] (linear velocity, angular velocity)
        :returns: the resulting state after the control function is applied
        """
        # Motion model matrices with flipped y-axis adjustments
        F = np.array([[1.0, 0, 0],
                      [0, 1.0, 0],
                      [0, 0, 1.0]])


        B = np.array([[DT * math.cos(x[2, 0]), 0],
                  [DT * math.sin(x[2, 0]), 0],
                  [0.0, DT]])

        # Compute the next state
        x_new = (F @ x) + (B @ u)

        self.get_logger().info(f"Output : {x_new}")
        return x_new
        

    

    






    def jacob_motion(self, x, u, DT):
        """
        Computes the Jacobian of the motion model for the robot.

        :param x: 3x1 pose estimation [x, y, theta]
        :param u: 2x1 control input [v; w] (linear velocity, angular velocity)
        :returns: Jacobian matrices (G, Fx)
        """
        # Jacobian matrix Fx (3,2*N_LM)
        Fx = np.hstack((np.eye(self.STATE_SIZE), np.zeros(
            (self.STATE_SIZE, self.LM_SIZE * self.calc_n_lm(x)))))

        #self.get_logger().info(f"Fx shape: {Fx.shape}")

        # Derivative with respect to state variables x, y, theta
        jF = np.array([[0.0, 0.0, -DT * u[0, 0] * math.sin(x[2, 0])],
                    [0.0, 0.0, DT * u[0, 0] * math.cos(x[2, 0])],
                    [0.0, 0.0, 0.0]], dtype=float)

        # The full Jacobian G for the state vector, incorporating Fx and jF
        G = np.eye(len(x)) + Fx.T @ jF @ Fx

        return G, Fx






    def calc_n_lm(self, x):
        n = int((len(x) - self.STATE_SIZE) / self.LM_SIZE)
        #self.get_logger().info(f"n landmarks: {n}")
        return n






    def update(self, xEst, PEst, z, initP):
        """
        Performs the update step of EKF SLAM

        :param xEst:  nx1 the predicted pose of the system and the pose of the landmarks
        :param PEst:  nxn the predicted covariance
        :param z:     the measurements read at new position
        :param initP: 2x2 an identity matrix acting as the initial covariance
        :returns:     the updated state and covariance for the system
        """
        for obs in z:
            minid = self.search_correspond_landmark_id(xEst, PEst, obs)  # Associate with known landmarks

            nLM = self.calc_n_lm(xEst)  # Number of landmarks

            if minid == nLM:  # New landmark
                # Extend state and covariance matrix with new landmark in Cartesian
                xAug = np.vstack((xEst, obs.reshape(2, 1)))
                PAug = np.vstack((np.hstack((PEst, np.zeros((len(xEst), self.LM_SIZE)))),
                                np.hstack((np.zeros((self.LM_SIZE, len(xEst))), initP))))
                xEst, PEst = xAug, PAug
            else:
                # For known landmarks, calculate innovation and update
                lm = self.get_LM_Pos_from_state(xEst, minid)
                y, S, H = self.calc_innovation(lm, xEst, PEst, obs, minid)
                K = PEst @ H.T @ np.linalg.inv(S)  # Kalman gain
                xEst = xEst + (K @ y)
                PEst = (np.eye(len(xEst)) - K @ H) @ PEst

        xEst[2] = self.pi_2_pi(xEst[2])  # Normalize angle
        return xEst, PEst
        


    
    def search_correspond_landmark_id(self, xAug, PAug, zi):
        """
        Landmark association with Mahalanobis distance
        """

        nLM = self.calc_n_lm(xAug)

        min_dist = []

        for i in range(nLM):
            lm = self.get_landmark_position_from_state(xAug, i)
            y, S, H = self.calc_innovation(lm, xAug, PAug, zi, i)
            min_dist.append(y.T @ np.linalg.inv(S) @ y)

        min_dist.append(self.M_DIST_TH)  # new landmark

        min_id = min_dist.index(min(min_dist))

        return min_id






    def get_landmark_position_from_state(self, x, ind):
        lm = x[self.STATE_SIZE + self.LM_SIZE * ind: self.STATE_SIZE + self.LM_SIZE * (ind + 1), :]
        return lm



    def calc_innovation(self, lm, xEst, PEst, obs, LMid):
        delta = lm - xEst[0:2]
        y = obs.reshape(2, 1) - delta  # Innovation is Cartesian difference
        H = np.eye(2, len(xEst))  # Adjust Jacobian for Cartesian
        S = H @ PEst @ H.T + self.Cx[0:2, 0:2]  # Measurement covariance
        return y, S, H






    def jacob_h(self, q, delta, x, i):
        sq = math.sqrt(q)
        G = np.array([[-sq * delta[0, 0], - sq * delta[1, 0], 0, sq * delta[0, 0], sq * delta[1, 0]],
                    [delta[1, 0], - delta[0, 0], - q, - delta[1, 0], delta[0, 0]]])

        G = G / q
        nLM = self.calc_n_lm(x)
        F1 = np.hstack((np.eye(3), np.zeros((3, 2 * nLM))))
        F2 = np.hstack((np.zeros((2, 3)), np.zeros((2, 2 * (i - 1))),
                        np.eye(2), np.zeros((2, 2 * nLM - 2 * i))))

        F = np.vstack((F1, F2))

        H = G @ F

        return H








    def angle_mod(self, x, zero_2_2pi=False, degree=False):
        """
        Angle modulo operation
        Default angle modulo range is [-pi, pi)

        Parameters
        ----------
        x : float or array_like
            A angle or an array of angles. This array is flattened for
            the calculation. When an angle is provided, a float angle is returned.
        zero_2_2pi : bool, optional
            Change angle modulo range to [0, 2pi)
            Default is False.
        degree : bool, optional
            If True, then the given angles are assumed to be in degrees.
            Default is False.

        Returns
        -------
        ret : float or ndarray
            an angle or an array of modulated angle.

        Examples
        --------
        >>> angle_mod(-4.0)
        2.28318531

        >>> angle_mod([-4.0])
        np.array(2.28318531)

        >>> angle_mod([-150.0, 190.0, 350], degree=True)
        array([-150., -170.,  -10.])

        >>> angle_mod(-60.0, zero_2_2pi=True, degree=True)
        array([300.])

        """
        if isinstance(x, float):
            is_float = True
        else:
            is_float = False

        x = np.asarray(x).flatten()
        if degree:
            x = np.deg2rad(x)

        if zero_2_2pi:
            mod_angle = x % (2 * np.pi)
        else:
            mod_angle = (x + np.pi) % (2 * np.pi) - np.pi

        if degree:
            mod_angle = np.rad2deg(mod_angle)

        if is_float:
            return mod_angle.item()
        else:
            return mod_angle


    def pi_2_pi(self, angle):
        return self.angle_mod(angle)





    def calc_LM_Pos(self, x, z):
        """
        Calculates the pose in the world coordinate frame of a landmark in Cartesian coordinates.
        :param x: Robot state [x, y, theta]
        :param z: Measurement in Cartesian [x, y]
        :returns: Landmark position [lx, ly]
        """
        # Directly set the landmark position from the Cartesian coordinates
        lx = x[0, 0] + z[0] * math.cos(x[2, 0])
        ly = x[1, 0] + z[1] * math.sin(x[2, 0])
        return np.array([[lx], [ly]])
    






    def get_LM_Pos_from_state(self, x, ind):
        """
        Returns the position of a given landmark

        :param x:   The state containing all landmark positions
        :param ind: landmark id
        :returns:   The position of the landmark
        """
        lm = x[self.STATE_SIZE + self.LM_SIZE * ind: self.STATE_SIZE + self.LM_SIZE * (ind + 1), :]

        return lm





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
        #for i, (cluster, centroid) in enumerate(zip(clusters, centroids)):
        #    self.get_logger().info(f"Cluster {i+1}: Centroid = {centroid}")
        
        obstacle_list = []

        
        #self.get_logger().info(f"Obstacle list :")
        # Assuming 'centroids' is a list of obstacles in local frame
        for obstacle in centroids:
            # Check the obstacle condition
            if abs(obstacle[0]) > 0.1 and abs(obstacle[1]) > 0.1 and abs(obstacle[0]) < 10.0 and abs(obstacle[1]) < 10.0:
                obstacle_list.append([obstacle[0] ,obstacle[1]])
                # Debugging output
                #self.get_logger().info(f"Obstacle list : {obstacle[0]} ,{obstacle[1]}")
                
                #self.get_logger().info(f"x_global =  {x_global} y_global =  {y_global} x_local =  { obstacle[0]}  y_local =  { obstacle[1]}")
        
        self.obstacles = np.vstack(obstacle_list)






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
    def cluster_lidar_data(self, points, epsilon=0.3, min_points=3):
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






    def publish_robot_pose(self):
        # Publish estimated robot pose as PoseStamped
        pose_msg = PoseStamped()
        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = 'odom'
        
        pose_msg.pose.position.x = self.xEst[0, 0]
        pose_msg.pose.position.y = self.xEst[1, 0]
        yaw = self.xEst[2, 0]
        
        quaternion = R.from_euler('z', yaw).as_quat()
        pose_msg.pose.orientation.x = quaternion[0]
        pose_msg.pose.orientation.y = quaternion[1]
        pose_msg.pose.orientation.z = quaternion[2]
        pose_msg.pose.orientation.w = quaternion[3]
        
        self.robot_pose_publisher.publish(pose_msg)




    def publish_map(self):
        # First, clear old markers by setting action to DELETE
        delete_marker_array = MarkerArray()
        for i in range(self.calc_n_lm(self.xEst)):
            marker = Marker()
            marker.header.frame_id = 'odom'
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns = 'map'
            marker.id = i
            marker.action = Marker.DELETE  # Set action to DELETE to remove old markers
            delete_marker_array.markers.append(marker)

        # Publish the DELETE marker array
        self.map_publisher.publish(delete_marker_array)

        # Then, publish the new landmarks with ADD action
        marker_array = MarkerArray()
        for i in range(self.calc_n_lm(self.xEst)):
            landmark = self.get_LM_Pos_from_state(self.xEst, i)
            marker = Marker()
            marker.header.frame_id = 'odom'
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns = 'map'
            marker.id = i
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD  # Keep ADD for new markers
            marker.pose.position.x = landmark[0, 0]
            marker.pose.position.y = landmark[1, 0]
            marker.pose.position.z = 0.0
            marker.scale.x = 0.2
            marker.scale.y = 0.2
            marker.scale.z = 0.2
            marker.color.a = 1.0
            marker.color.r = 1.0
            marker.color.g = 0.0
            marker.color.b = 0.0

            marker_array.markers.append(marker)
        
        # Publish the new marker array
        self.map_publisher.publish(marker_array)



# Main function to initialize the node and start the ROS loop
def main(args=None):
    rclpy.init(args=args)
    ekf = turtlebot3_ekf_slam()
    rclpy.spin(ekf)
    ekf.destroy_node()  # Destroy the node after spinning
    rclpy.shutdown()  # Shutdown ROS2

if __name__ == '__main__':
    main()

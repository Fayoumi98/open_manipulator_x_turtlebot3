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
from std_msgs.msg import Int32
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Header
from scipy.ndimage import label
from scipy.ndimage.measurements import find_objects

 

# Define the main node class for controlling the robot
class turtlebot3_map_generator(Node):
    def __init__(self):

        # Initialize the ROS node
        super().__init__('turtlebot3_map_generator') 

        # Subscriber to the '/obstacles_markers' topic
        self.marker_subscriber = self.create_subscription(
            MarkerArray,
            '/obstacles_markers',
            self.local_obstacles_callback,
            10
        )

        # Create a subscription to receive odometry data from the 'odom' topic
        self.odm_subscription = self.create_subscription(
            Odometry,  # Message type for odometry data
            'odom',  # Topic name for robot odometry
            self.odom_callback,  # Callback function to process the odometry data
            10  # QoS setting (message queue size)
        )


        # Publisher for the global map
        self.global_map_publisher = self.create_publisher(
            MarkerArray,
            '/global_map',
            10
        )

        self.mapping_state_flag_subscription = self.create_subscription(
            Int32,
            'mapping_state_flag',
            self.mapping_state_flag_callback,
            10)
        

        self.planning_state_flag_publisher = self.create_publisher(Int32, '/turtlebot3/planning_flag', 10)
        
        
        self.grid_map_publisher = self.create_publisher(OccupancyGrid, 'grid_map', 10)
        
        # Define map properties
        self.resolution = 0.05  # 5 cm per cell
        self.width = 300        # 110 cells wide
        self.height = 300         # 110 cells tall
        self.origin_x = 1.0   # Origin x position in world frame
        self.origin_y = 1.0    # Origin y position in world frame
        
        self.mapping_state_flag = True
        

        self.get_logger().info("Mapping Started..")

        self.obstacles = []
        self.pose = []
        self.map = []

        



    def mapping_state_flag_callback(self,msg):
        if(msg.data == 1):
            self.mapping_state_flag = False
            self.get_logger().info(f"MAPPING DONE")
            self.get_logger().info(f"MAP: {self.map}")
            self.publish_grid_map()
            flag = Int32()
            flag.data = 1
            self.planning_state_flag_publisher.publish(flag)








    def local_obstacles_callback(self, msg):

        if self.mapping_state_flag:
            # Iterate through the markers and extract obstacles
            for marker in msg.markers:
                ox = marker.pose.position.x
                oy = marker.pose.position.y
                obstacle = [ox, oy]

                # Check if the obstacle already exists in the map
                # Tolerance to account for floating point comparison
                tolerance = 0.001
                found = False

                # Check if this obstacle is already in the map
                for existing_obstacle in self.map:
                    dist = math.sqrt((existing_obstacle[0] - ox) ** 2 + (existing_obstacle[1] - oy) ** 2)
                    if dist < tolerance:  # If the obstacle is within the tolerance distance, consider it as already present
                        found = True
                        break

                # If obstacle is not found, append to the map
                if not found:
                    self.map.append(obstacle)

            # Print the updated map of obstacles
            #print("Updated Obstacles Map:", self.map)

            





    def mark_circular_obstacle(self, grid, obs_x, obs_y, radius):
        # Convert obstacle position and radius to grid coordinates
        # Swap the x and y values to rotate the coordinate system by 90 degrees
        center_x = int((obs_y + (self.width * self.resolution) / 2) / self.resolution)  # Swap x and y
        center_y = int((obs_x + (self.height * self.resolution) / 2) / self.resolution)  # Swap x and y
        radius_cells = int(radius / self.resolution)

        # Define the bounding box around the circle
        start_x = max(0, center_x - radius_cells)
        start_y = max(0, center_y - radius_cells)
        end_x = min(self.width - 1, center_x + radius_cells)
        end_y = min(self.height - 1, center_y + radius_cells)

        # Mark cells within the radius as occupied
        for x in range(start_x, end_x + 1):
            for y in range(start_y, end_y + 1):
                # Calculate distance from the center
                distance = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
                if distance <= radius_cells:
                    grid[x, y] = 100  # Set cell to occupied

        

        


    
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

        #self.publish_global_map()

        self.publish_grid_map()





    def publish_grid_map(self):
        # Initialize grid map as free space
        grid = np.zeros((self.width, self.height), dtype=int)  # 0 for free space

        # Calculate the bounds for free space
        free_space_start_x = 130
        free_space_end_x = 230
        free_space_start_y = 135
        free_space_end_y = 230
        if self.mapping_state_flag == False:
            # Clear the inside of the boundary (mark as free space)
            grid[0:300, 0:free_space_start_y] = 1


        # Define the inflation radius in meters
        inflation_radius = 0.043  # Adjust this value to inflate obstacles

        # Map obstacle poses to grid
        for ob in self.map:
            obs_x = ob[0]
            obs_y = ob[1]
            self.mark_circular_obstacle(grid, obs_x, obs_y, inflation_radius)

        # Optimization step: Post-process the map to create rectangular obstacles
        optimized_grid = self.optimize_grid(grid)

        # Create OccupancyGrid message
        grid_msg = OccupancyGrid()
        grid_msg.header = Header()
        grid_msg.header.stamp = self.get_clock().now().to_msg()
        grid_msg.header.frame_id = 'odom'

        # Set grid map metadata
        grid_msg.info.resolution = self.resolution
        grid_msg.info.width = self.width
        grid_msg.info.height = self.height
        grid_msg.info.origin.position.x = -self.width * self.resolution / 2
        grid_msg.info.origin.position.y = -self.height * self.resolution / 2
        grid_msg.info.origin.orientation.w = 1.0

        # Flatten optimized grid to a 1D list
        grid_msg.data = optimized_grid.flatten().tolist()

        # Publish the grid map
        self.grid_map_publisher.publish(grid_msg)
        self.get_logger().info("Published optimized grid map with rectangular obstacles.")





    def optimize_grid(self, grid):
        """
        Optimize the grid map by replacing clusters with bounding rectangles.
        """
        # Label connected components in the grid
        labeled_grid, num_features = label(grid)

        # Initialize an empty grid for the optimized result
        optimized_grid = np.zeros_like(grid)

        # Iterate over each labeled region
        for i in range(1, num_features + 1):
            # Get the bounding box for the region
            slice_x, slice_y = find_objects(labeled_grid == i)[0]
            start_x, end_x = slice_x.start, slice_x.stop
            start_y, end_y = slice_y.start, slice_y.stop

            # Fill the bounding rectangle in the optimized grid
            optimized_grid[start_x:end_x, start_y:end_y] = 100  # Mark as occupied

        return optimized_grid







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








# Main function to initialize the node and start the ROS loop
def main(args=None):
    rclpy.init(args=args)
    mapper = turtlebot3_map_generator()
    rclpy.spin(mapper)
    mapper.destroy_node()  # Destroy the node after spinning
    rclpy.shutdown()  # Shutdown ROS2

if __name__ == '__main__':
    main()

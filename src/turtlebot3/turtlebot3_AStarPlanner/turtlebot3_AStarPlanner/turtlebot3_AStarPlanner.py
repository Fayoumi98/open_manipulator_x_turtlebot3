import rclpy
from rclpy.node import Node
import numpy as np
import heapq
from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped, PointStamped, Pose
from nav_msgs.msg import Odometry
from std_msgs.msg import Header
from rclpy.qos import QoSProfile
from std_msgs.msg import Int32
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline





class turtlebot3_AStarPlanner(Node):
    def __init__(self):
        super().__init__('turtlebot3_astar_planner')
        self.map = None
        self.start = None
        self.start_flag = False
        self.resolution = 0.05  # Grid cell size (m)
        self.expansion_queue = []
        self.path = None

        # Hardcoded goal position in world coordinates (example: x=1.0, y=1.0)
        self.start_point = [0.0, 0.0]
        self.goal_world = [-0.5,4.5]  # Goal in world coordinates
        self.goal = None  # To store goal in grid coordinates

        # Subscribers
        self.create_subscription(OccupancyGrid, 'grid_map', self.grid_map_callback, QoSProfile(depth=10))
        self.create_subscription(Odometry, 'odom', self.odom_callback, QoSProfile(depth=10))

        self.mapping_state_flag_subscription = self.create_subscription(
            Int32,
            '/turtlebot3/planning_flag',
            self.planning_state_flag_callback,
            10)

        # Publishers
        self.expansion_publisher = self.create_publisher(PointStamped, 'a_star_expansion', 10)
        self.path_publisher = self.create_publisher(Path, 'a_star_path', 10)

        self.get_logger().info("A* Planner Node Initialized")







    def planning_state_flag_callback(self,msg):
        if msg.data == 1:
            self.start_flag = True
        else:
            self.start_flag = False



    def grid_map_callback(self, msg):
        
        self.map = np.array(msg.data).reshape((msg.info.height, msg.info.width))
        #self.get_logger().info(f"Received grid map: {msg.info.width} x {msg.info.height}")
        if self.start_flag:
            self.goal = self.world_to_grid(*self.goal_world)  # Convert goal to grid
            self.plan_path()
            #self.plot_grid()









    def odom_callback(self, msg):
        
        if self.start_flag:
            x = msg.pose.pose.position.x
            y = msg.pose.pose.position.y
            self.start = self.world_to_grid(0.0, 0.0)  # Convert robot position to grid
            self.get_logger().info(f"Robot start position in grid: {self.start}")
            
            self.plan_path()









    def world_to_grid(self, x, y):
        # Converts world coordinates to grid coordinates
        grid_x = int((x + (self.map.shape[1] * self.resolution) / 2) / self.resolution)
        grid_y = int((y + (self.map.shape[0] * self.resolution) / 2) / self.resolution)
        return grid_x, grid_y







    def plan_path(self):
        if self.map is None or self.start is None or self.goal is None:
            self.get_logger().info("Map, start or goal not set.")
            return

        self.get_logger().info("Planning path using A*...")
        start, goal = self.start, self.goal
        rows, cols = self.map.shape
        distance = np.full((rows, cols), np.inf)
        distance[start] = 0

        def heuristic(a, b):
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

        queue = []
        heapq.heappush(queue, (0, start))
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        parent = np.zeros((rows, cols, 2), dtype=int)

        while queue:
            _, current = heapq.heappop(queue)
            self.publish_expansion_point(current)

            if current == goal:
                break

            for direction in directions:
                neighbor = (current[0] + direction[0], current[1] + direction[1])

                if 0 <= neighbor[0] < rows and 0 <= neighbor[1] < cols and self.map[neighbor] == 0:
                    new_cost = distance[current] + 1
                    if new_cost < distance[neighbor]:
                        distance[neighbor] = new_cost
                        priority = new_cost + heuristic(neighbor, goal)
                        parent[neighbor[0], neighbor[1]] = current
                        heapq.heappush(queue, (priority, neighbor))

        self.start_flag = False
        
        raw_path = self.reconstruct_path(start, goal, parent)
        self.path = self.smooth_path(raw_path)  # Apply smoothing
        self.publish_path(self.path)









    def publish_expansion_point(self, point):
        point_msg = PointStamped()
        point_msg.header = Header()
        point_msg.header.stamp = self.get_clock().now().to_msg()
        point_msg.header.frame_id = "odom"
        point_msg.point.x = (point[1] - (self.map.shape[1] / 2)) * self.resolution
        point_msg.point.y = (point[0] - (self.map.shape[0] / 2)) * self.resolution
        point_msg.point.z = 0.0
        self.expansion_publisher.publish(point_msg)









    def reconstruct_path(self, start, goal, parent):
        path = []
        current = goal
        while current != start:
            path.append(current)
            current = tuple(parent[current[0], current[1]])
        path.append(start)
        path.reverse()
        return path









    def publish_path(self, path):
        path_msg = Path()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = "odom"

        for grid_pos in path:
            pose = PoseStamped()
            pose.header = path_msg.header
            pose.pose.position.x = (grid_pos[1] - (self.map.shape[1] / 2)) * self.resolution
            pose.pose.position.y = (grid_pos[0] - (self.map.shape[0] / 2)) * self.resolution
            pose.pose.position.z = 0.0
            path_msg.poses.append(pose)

        self.path_publisher.publish(path_msg)
        self.get_logger().info(f"Published path with {len(path)} steps.")





    def plot_grid(self):
        start = self.start_point
        goal = self.goal
        raw_path = self.reconstruct_path(self.start, self.goal, self.map)  # Original path
        smoothed_path = self.smooth_path(raw_path)

        # Create a figure for the grid
        plt.figure(figsize=(8, 8))
        cmap = plt.cm.binary  # Black and white colormap
        plt.imshow(self.map, cmap=cmap, origin='lower', extent=[0, self.map.shape[1], 0, self.map.shape[0]])

        # Plot start and goal
        plt.plot(start[1], start[0], 'go', markersize=10, label="Start")
        plt.plot(goal[1], goal[0], 'ro', markersize=10, label="Goal")

        # Plot raw and smoothed paths
        if raw_path:
            raw_x, raw_y = zip(*raw_path)
            plt.plot(raw_y, raw_x, 'r--', label="Raw Path")  # Dashed red line

        if smoothed_path:
            smooth_x, smooth_y = zip(*smoothed_path)
            plt.plot(smooth_y, smooth_x, 'b-', label="Smoothed Path")  # Solid blue line

        plt.legend()
        plt.grid(True)
        plt.show()




    def smooth_path(self, path):
        """
        Smooths the A* path using cubic spline interpolation.
        """
        if len(path) < 3:  # Not enough points to smooth
            return path

        # Extract x and y coordinates from the path
        path_x, path_y = zip(*path)

        # Generate a parameter for interpolation
        t = np.linspace(0, 1, len(path))

        # Create cubic splines for x and y coordinates
        spline_x = CubicSpline(t, path_x, bc_type='clamped')
        spline_y = CubicSpline(t, path_y, bc_type='clamped')

        # Generate smooth path points
        t_smooth = np.linspace(0, 1, len(path) * 5)  # Adjust the resolution factor
        smooth_x = spline_x(t_smooth)
        smooth_y = spline_y(t_smooth)

        # Combine smooth x and y into a single path
        smooth_path = [(x, y) for x, y in zip(smooth_x, smooth_y)]
        return smooth_path





def main(args=None):
    rclpy.init(args=args)
    a_star_planner = turtlebot3_AStarPlanner()
    rclpy.spin(a_star_planner)
    a_star_planner.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

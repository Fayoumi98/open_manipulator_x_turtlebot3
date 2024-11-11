# open_manipulator_x_turtlebot3
# TurtleBot3 Dynamic Window Approach (DWA) Navigation
# Open Manipulator X Polynomial Plannar & Inverse Kinematics

This ROS2 package implements a Dynamic Window Approach (DWA) controller for TurtleBot3 to navigate to a target goal while avoiding obstacles. The controller leverages sensor data from Lidar, Odometry, and custom goal messages to dynamically compute an optimal path. This project includes visualization of trajectories and obstacles in RViz.

## Table of Contents
- [Installation](#installation)
- [Dependencies](#dependencies)
- [Usage](#usage)
- [Code Overview](#code-overview)
- [Function Descriptions](#function-descriptions)
- [Notes](#notes)
- [Contributions](#contributions)

## Installation

1. **Clone the repository**
    ```bash
    git clone https://github.com/yourusername/turtlebot3_dwa.git
    cd turtlebot3_dwa
    ```

2. **Install ROS2** if you haven't already. Follow the instructions in the [official ROS2 installation guide](https://docs.ros.org/en/foxy/Installation.html).

3. **Install additional dependencies**:
    - `numpy`
    - `scipy`
    - `sklearn`
    - `matplotlib`
   
    ```bash
    pip install numpy scipy scikit-learn matplotlib
    ```

## Dependencies

- **ROS2 (Foxy or newer)**: Required for creating and managing nodes.
- **sensor_msgs**, **geometry_msgs**, **nav_msgs**, **visualization_msgs**: ROS message types used for subscribing and publishing.
- **NumPy**, **SciPy**, **Scikit-learn**: Libraries for mathematical operations, spatial transformations, and clustering.
- **matplotlib**: For optional offline visualization.

## Usage

1. **Build the package**:
    ```bash
    colcon build
    ```

2. **Run the node**:
    ```bash
    ros2 run turtlebot3_dwa turtlebot3_dwa
    ```

3. **RViz Visualization**:
   - Launch RViz and add the `/trajectory_markers`, `/obstacles_markers`, and `/goal_pose_marker` topics to visualize the robot's path, obstacles, and target goal.

## Code Overview

### Main Components

- **Goal Subscription** (`turtlebot3/goal_pose`): Receives target goals for the TurtleBot3.
- **LaserScan Subscription** (`/scan`): Processes Lidar data to identify obstacles.
- **Odometry Subscription** (`odom`): Receives odometry data to track the robot's position and orientation.
- **Trajectory and Marker Publishers**: Publishes visualization markers for trajectories and obstacles in RViz.
- **DWA Algorithm**: The `DynamicWindowApproach` function computes velocities that direct the robot toward the goal while avoiding collisions.

## Function Descriptions

- **`DynamicWindowApproach`**: Calculates the optimal linear and angular velocities based on the robot's current state, goal location, and obstacles.
- **`GenerateTrajectory`**: Generates a trajectory for a specific velocity and angular velocity pair.
- **`f`**: Updates the robot's state using kinematic equations.
- **`calc_heading_eval`**: Calculates the alignment score of a trajectory with respect to the goal.
- **`calc_dist_eval`**: Evaluates a trajectory based on its distance from detected obstacles.
- **`normalize_eval`**: Normalizes the evaluation metrics to ensure balanced scoring.
- **`odom_callback`**: Updates the robot's position and velocity from odometry data.
- **`scan_callback`**: Processes LaserScan data, identifies clusters, and calculates their centroids.
- **`quaternion_to_euler`**: Converts quaternion data to Euler angles.
- **`cluster_lidar_data`**: Uses DBSCAN clustering to identify obstacles based on Lidar data.
- **`publish_marker_array`** and **`create_marker`**: Publish markers in RViz for obstacle visualization.
- **`publish_trajectory_markers`**: Publishes the generated trajectories as markers.
- **`pubblish_goal_pose`**: Publishes a marker for the goal pose.

## Notes

- **Dynamic Window Approach (DWA)**: This is a popular algorithm for local path planning. The algorithm evaluates multiple trajectories in real-time and selects the one that optimally balances heading, distance to obstacles, and velocity.
- **DBSCAN Clustering**: The lidar data is clustered using the DBSCAN algorithm to detect obstacles. The centroids of these clusters are then treated as obstacles in the DWA algorithm.
- **RViz Visualization**: This package includes visualizations for trajectories, obstacles, and goal positions. Ensure RViz is set up with the necessary topics to view these elements.

## Contributions

Contributions are welcome! Feel free to submit a pull request or open an issue for suggestions or bugs.



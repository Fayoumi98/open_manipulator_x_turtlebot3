from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, ExecuteProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
import os
from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument



def generate_launch_description():
    
    
    # Run the turtlebot3_dwa node with the parameters defined earlier
    turtlebot3_ekf_slam = Node(
        package='turtlebot3_ekf_slam',  # ROS package for DWA algorithm
        executable='turtlebot3_ekf_slam',  # Executable for the DWA algorithm
        name='turtlebot3_ekf_slam',  # Node name
        output='screen',  # Output logs to the screen
        parameters=[
            ],
    )

    # Return a LaunchDescription containing all the nodes to launch
    return LaunchDescription([
        turtlebot3_ekf_slam,
    ])

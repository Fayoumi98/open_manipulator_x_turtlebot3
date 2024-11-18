from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, ExecuteProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
import os
from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument



def generate_launch_description():

    # Define the parameters here
    parameters = {
        'obstacle_radius': 0.01,
        'kinematics': [0.1, 1.84, 0.5, 3.2, 0.01, 0.1],
        'eval_params': [0.3, 0.5, 0.2, 0.5],
        'velocity_gain': 5.0,
    }
    

    # Declare parameters with default values
    DeclareLaunchArgument('obstacle_radius', default_value='0.3', description='Radius of obstacles for clustering'),
    DeclareLaunchArgument('kinematics', default_value='[0.1, 1.84, 0.5, 3.2, 0.01, 0.1]', description='Kinematic parameters [linear vel, angular vel, linear accel, angular accel, linear increment, angular increment]'),
    DeclareLaunchArgument('eval_params', default_value='[0.2, 0.5, 0.4, 0.5]', description='Evaluation Parameters for DWA [heading, distance, velocity, prediction time]'),
    DeclareLaunchArgument('velocity_gain', default_value='10.0', description='Gain factor for velocity'),



    # Launch RViz2 with a specified configuration file
    rviz2 = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', os.path.join(get_package_share_directory('turtlebot3_dwa'), 'config', 'default.rviz')]
    )

    # Run the turtlebot3_dwa node
    turtlebot3_dwa = Node(
        package='turtlebot3_dwa',
        executable='turtlebot3_dwa',
        name='turtlebot3_dwa',
        output='screen',
        parameters=[
                {'obstacle_radius': parameters['obstacle_radius'], 
                 'kinematics': parameters['kinematics'], 
                 'eval_params': parameters['eval_params'], 
                 'velocity_gain': parameters['velocity_gain']
                }
            ],
    )

    # Run the turtlebot3_dwa node with the parameters defined earlier
    turtlebot3_map_generator = Node(
        package='turtlebot3_dwa',  # ROS package for DWA algorithm
        executable='turtlebot3_map_generator',  # Executable for the DWA algorithm
        name='turtlebot3_map_generator',  # Node name
        output='screen',  # Output logs to the screen
    )

    return LaunchDescription([
        rviz2,
        turtlebot3_dwa,
        turtlebot3_map_generator,

    ])


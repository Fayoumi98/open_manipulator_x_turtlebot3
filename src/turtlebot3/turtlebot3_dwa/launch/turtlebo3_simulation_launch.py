from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, ExecuteProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
import os
from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument



def generate_launch_description():
    
    # Define the parameters to pass to the nodes
    parameters = {
        'obstacle_radius': 0.3,  # The radius of obstacles to be considered
        'kinematics': [0.22, 2.84, 0.5, 3.2, 0.01, 0.1],  # Kinematic parameters for the robot
        'eval_params': [0.5996, 0.3549, 0.6718, 0.5],  # Evaluation parameters for decision making
        'velocity_gain': 1.0,  # Gain for controlling robot's velocity
    }

    # Get the path to the turtlebot3_gazebo launch file from the package share directory
    turtlebot3_gazebo_launch_path = os.path.join(
        get_package_share_directory('turtlebot3_gazebo'),  # Get package directory
        'launch',  # Specify the launch directory
        'turtlebot3_dqn_stage2.launch.py'  # Launch file for turtlebot3_gazebo with DQN in stage 4
    )

    # Include the turtlebot3_gazebo launch file in the launch description
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(turtlebot3_gazebo_launch_path)  # Source the launch file
    )

    # Launch RViz2 with a specified configuration file for visualization
    rviz2 = Node(
        package='rviz2',  # ROS package for RViz
        executable='rviz2',  # RViz executable
        name='rviz2',  # Name of the node
        output='screen',  # Output logs to the screen
        arguments=['-d', os.path.join(get_package_share_directory('turtlebot3_dwa'), 'config', 'default.rviz')]  # RViz configuration file
    )

    # Run the turtlebot3_dwa node with the parameters defined earlier
    turtlebot3_dwa = Node(
        package='turtlebot3_dwa',  # ROS package for DWA algorithm
        executable='turtlebot3_dwa',  # Executable for the DWA algorithm
        name='turtlebot3_dwa',  # Node name
        output='screen',  # Output logs to the screen
        parameters=[  # Pass the defined parameters to the node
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


    

    # Return a LaunchDescription containing all the nodes to launch
    return LaunchDescription([
        gazebo_launch,  # Launch the gazebo simulation with DQN
        rviz2,  # Launch RViz2 for visualization
        turtlebot3_dwa,  # Launch the turtlebot3 DWA node
        turtlebot3_map_generator, # Launch the turtlebot3 map generator node
    ])

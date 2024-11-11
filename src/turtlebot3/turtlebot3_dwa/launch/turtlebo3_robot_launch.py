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
        'obstacle_radius': 0.3,
        'goal_pose': [0.0, 0.0],
        'kinematics': [0.1, 1.84, 0.5, 3.2, 0.01, 0.1],
        'eval_params': [0.2, 0.5, 0.4, 0.5],
        'velocity_gain': 10.0,
    }
    

    # Declare parameters with default values
    DeclareLaunchArgument('obstacle_radius', default_value='0.3', description='Radius of obstacles for clustering'),
    DeclareLaunchArgument('goal_pose', default_value='[0.0, 0.0]', description='Goal Pose [x, y]'),
    DeclareLaunchArgument('kinematics', default_value='[0.1, 1.84, 0.5, 3.2, 0.01, 0.1]', description='Kinematic parameters [linear vel, angular vel, linear accel, angular accel, linear increment, angular increment]'),
    DeclareLaunchArgument('eval_params', default_value='[0.2, 0.5, 0.4, 0.5]', description='Evaluation Parameters for DWA [heading, distance, velocity, prediction time]'),
    DeclareLaunchArgument('velocity_gain', default_value='10.0', description='Gain factor for velocity'),

    # Get the path to the turtlebot3_gazebo launch file
    turtlebot3_gazebo_launch_path = os.path.join(
        get_package_share_directory('turtlebot3_gazebo'),
        'launch',
        'turtlebot3_dqn_stage4.launch.py'
    )

    # Launch turtlebot3_gazebo with DQN in stage 4
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(turtlebot3_gazebo_launch_path)
    )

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
                 'goal_pose': parameters['goal_pose'], 
                 'kinematics': parameters['kinematics'], 
                 'eval_params': parameters['eval_params'], 
                 'velocity_gain': parameters['velocity_gain']
                }
            ],
    )

    return LaunchDescription([
        gazebo_launch,
        rviz2,
        turtlebot3_dwa,
    ])


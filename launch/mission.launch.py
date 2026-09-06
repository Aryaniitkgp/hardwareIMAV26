from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    args = [
        DeclareLaunchArgument('video_device', default_value='/dev/video0'),
        DeclareLaunchArgument('dictionary', default_value='DICT_5X5_50'),
        DeclareLaunchArgument('takeoff_altitude', default_value='2.0'),
        DeclareLaunchArgument('detect_timeout', default_value='30.0'),
    ]

    detector = Node(
        package='lend',
        executable='aruco_detector',
        name='aruco_detector',
        output='screen',
        parameters=[{
            'video_device': LaunchConfiguration('video_device'),
            'dictionary': LaunchConfiguration('dictionary'),
        }],
    )

    mission = Node(
        package='lend',
        executable='mission_node',
        name='mission_node',
        output='screen',
        emulate_tty=True,
        parameters=[{
            'takeoff_altitude': LaunchConfiguration('takeoff_altitude'),
            'detect_timeout': LaunchConfiguration('detect_timeout'),
        }],
    )

    return LaunchDescription(args + [detector, mission])

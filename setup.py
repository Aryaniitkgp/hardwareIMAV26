from setuptools import setup

package_name = 'lend'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/mission.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ark-jetson-orin-2',
    maintainer_email='ark@example.com',
    description='Arm, takeoff, hover, detect a downward ArUco marker, land.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'mission_node = lend.mission_node:main',
            'aruco_detector = lend.aruco_detector:main',
        ],
    },
)

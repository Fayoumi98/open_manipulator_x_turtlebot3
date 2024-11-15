from setuptools import find_packages, setup

package_name = 'turtlebot3_controllers'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='fayo',
    maintainer_email='omarselfayoumi@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
        'turtlebot3_controller_pid = turtlebot3_controllers.turtlebot3_controller_pid:main',
        'turtlebot3_controller_pure_pursuit = turtlebot3_controllers.turtlebot3_controller_pure_pursuit:main',
        ],
    },
)

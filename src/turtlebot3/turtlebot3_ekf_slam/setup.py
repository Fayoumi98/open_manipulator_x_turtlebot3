from setuptools import find_packages, setup
from glob import glob
import os

package_name = 'turtlebot3_ekf_slam'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
    	# Launch files
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        # Config files (for RViz)
        (os.path.join('share', package_name, 'config'), glob('config/*.rviz')),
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
        'turtlebot3_ekf_slam = turtlebot3_ekf_slam.turtlebot3_ekf_slam:main',
        ],
    },
)

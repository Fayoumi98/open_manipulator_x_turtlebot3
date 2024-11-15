from setuptools import find_packages, setup
from glob import glob
import os

package_name = 'turtlebot3_dwa'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        # Launch files
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        # Config files (for RViz)
        (os.path.join('share', package_name, 'config'), glob('config/*.rviz')),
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
            'turtlebot3_dwa = turtlebot3_dwa.turtlebot3_dwa:main',
            'turtlebot3_map_generator = turtlebot3_dwa.turtlebot3_map_generator:main',
        ],
    },
)


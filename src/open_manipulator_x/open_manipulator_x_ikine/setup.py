from setuptools import find_packages, setup

package_name = 'open_manipulator_x_ikine'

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
        'open_manipulator_x_ikine = open_manipulator_x_ikine.open_manipulator_x_ikine:main',
        'open_manipulator_x_ikine_pyramid = open_manipulator_x_ikine.open_manipulator_x_ikine_pyramid:main',
        'open_manipulator_x_ikine_tower = open_manipulator_x_ikine.open_manipulator_x_ikine_tower:main',
        'open_manipulator_x_ikine_main_task = open_manipulator_x_ikine.open_manipulator_x_ikine_main_task:main',
        ],
    },
)

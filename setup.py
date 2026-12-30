from setuptools import find_packages, setup

package_name = 'franka_ik_pipeline'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='nithin',
    maintainer_email='nithinkarthikeyan01@gmail.com',
    description='ROS 2 Humble pick-and-place and differential IK pipeline for a simulated Franka FR3 in MuJoCo using Pinocchio and Pink.',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'joint_state_reader = franka_ik_pipeline.joint_state_reader:main',
            'gear_frame_tf = franka_ik_pipeline.gear_frame_tf:main',
            'solve_dls_ik = franka_ik_pipeline.solve_dls_ik:main',
            'pick_and_place = franka_ik_pipeline.pick_and_place:main',
        ],
    },
)
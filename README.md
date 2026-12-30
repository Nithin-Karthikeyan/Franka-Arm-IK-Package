# `franka_ik_pipeline`

A ROS 2 Humble manipulation package for a simulated **Franka FR3** arm in MuJoCo, using **Pinocchio** for rigid-body kinematics/dynamics, **Pink** (QP-based differential IK with `daqp`), and `tf2_ros` for coordinate frame transforms.

This package is designed to run on top of an existing [`dfki-ric/mujoco_ros2_control`](https://github.com/dfki-ric/mujoco_ros2_control) workspace.

---

## Features & Nodes

The package is structured as a progressive pipeline from basic ROS 2 control plumbing to a Pink-based pick-and-place state machine:

| Executable / Script | File | Description |
| :--- | :--- | :--- |
| `joint_state_reader` | `franka_ik_pipeline/joint_state_reader.py` | Subscribes to `/joint_states` and sends a single test joint trajectory (`fr3_joint1 - 0.3 rad`) to `/fr3_joint_trajectory_controller/joint_trajectory`. |
| `gear_frame_tf` | `franka_ik_pipeline/gear_frame_tf.py` | Subscribes to `/gears_large_pose_broadcaster/pose` and `/camera/depth/points`, transforming both into the `fr3_link0` base frame via `tf2_ros`. |
| `DLS.py` *(standalone)* | `franka_ik_pipeline/DLS.py` | Minimal NumPy Damped Least-Squares (DLS) IK loop using Pinocchio's analytical Jacobian (`computeFrameJacobian`). |
| `solve_dls_ik` | `franka_ik_pipeline/solve_dls_ik.py` | ROS 2 node using Pinocchio + Pink (`FrameTask`, `PostureTask`, `ConfigurationLimit`, `daqp`) to hover `+0.3 m` above the large gear in `fr3_link0`. |
| `pick_and_place` | `franka_ik_pipeline/pick_and_place.py` | `GearIKNode` state machine driving both the arm and gripper controllers (`HOVER` → `OPEN_GRIPPER` → `DESCEND`). |

> **Current Status:** `pick_and_place` implements `HOVER`, `OPEN_GRIPPER` (handling the `fr3_finger_joint1` mimic gripper), and `DESCEND`. The remaining transitions (`GRASP`, `LIFT`, `PLACE`) are defined in `self.states` and ready to be wired up.

---

## Repository Structure

```text
franka_ik_pipeline/
├── franka_ik_pipeline/
│   ├── __init__.py
│   ├── DLS.py                 # Standalone NumPy DLS IK sandbox
│   ├── gear_frame_tf.py       # TF2 world/camera -> fr3_link0 check node
│   ├── joint_state_reader.py  # Basic JointState & trajectory test node
│   ├── solve_dls_ik.py        # Pink QP-IK hover node
│   └── pick_and_place.py      # Arm + gripper state machine
├── models/
│   └── fr3.urdf
├── patches/
│   └── mujoco_kp_fix.patch    # Actuator kp gain fix for DFKI's FR3 model
├── test/
├── package.xml
├── setup.cfg
└── setup.py
```

---

## Prerequisites & Setup

### 1. Set up the base MuJoCo workspace (`dfki-ric/mujoco_ros2_control`)
First, create your `~/mujoco_ws` workspace and follow the installation and build instructions in the [DFKI `mujoco_ros2_control` GitHub repository](https://github.com/dfki-ric/mujoco_ros2_control) (use the ROS 2 Humble-compatible branch if running on Ubuntu 22.04).

### 2. Clone this package into `~/mujoco_ws/src`
```bash
cd ~/mujoco_ws/src
git clone git@github.com:Nithin-Karthikeyan/Franka-Arm-IK-Package.git
```

### 3. Apply the MuJoCo actuator gain patch
In DFKI's auto-generated Franka MJCF macros, the default position feedback gain (`kp`) is set equal to each joint's effort limit (`12.0` on wrist joints `fr3_joint5`–`7`), which causes gravity sag and large steady-state tracking errors (notably on `fr3_joint6`).

The included patch (`patches/mujoco_kp_fix.patch`) scales `kp` by `10x` and ensures the actuator actually uses `${kp}` instead of `${effort}`:

```bash
cd ~/mujoco_ws/src/mujoco_ros2_control
git apply ~/mujoco_ws/src/franka_ik_pipeline/patches/mujoco_kp_fix.patch
```

### 4. Install Python dependencies
Make sure `pinocchio`, `pink`, and the `daqp` QP solver are available in your Python environment:
```bash
pip install numpy pin pin-pink daqp
```
*(Alternatively, on Humble you can install Pinocchio via `sudo apt install ros-humble-pinocchio`.)*

### 5. Build and source the workspace
```bash
cd ~/mujoco_ws
colcon build --packages-select mujoco_ros2_control_examples franka_ik_pipeline
source install/setup.bash
```
*(If building `mujoco_ros2_control` for the first time with colcon, use `--cmake-args -DMUJOCO_BUILD_TESTS=OFF -DMUJOCO_BUILD_EXAMPLES=ON` to skip Google Benchmark while keeping GLFW enabled.)*

---

## Usage

### 1. Launch the Franka FR3 MuJoCo simulation
In **Terminal 1**:
```bash
source ~/mujoco_ws/install/setup.bash
ros2 launch mujoco_ros2_control_examples franka.launch.py
```

### 2. Ensure `/tmp/fr3.urdf` exists
The IK scripts load the Pinocchio model from `/tmp/fr3.urdf` (`URDF_PATH = "/tmp/fr3.urdf"`). Make sure that URDF matches your active Franka description before launching the IK nodes.

### 3. Run the pipeline nodes
In **Terminal 2**:
```bash
source ~/mujoco_ws/install/setup.bash

# Main pick-and-place state machine (HOVER -> OPEN_GRIPPER -> DESCEND)
ros2 run franka_ik_pipeline pick_and_place

# Or run the individual stage nodes:
ros2 run franka_ik_pipeline joint_state_reader
ros2 run franka_ik_pipeline gear_frame_tf
ros2 run franka_ik_pipeline solve_dls_ik
```

To run the standalone NumPy Damped Least-Squares script (no ROS node required):
```bash
python3 ~/mujoco_ws/src/franka_ik_pipeline/franka_ik_pipeline/DLS.py
```

---

## Key ROS 2 Interfaces

- **Subscribed Topics:**
  - `/joint_states` (`sensor_msgs/JointState`) — live arm and finger joint positions
  - `/gears_large_pose_broadcaster/pose` (`geometry_msgs/PoseStamped`) — target gear pose in `world`
  - `/camera/depth/points` (`sensor_msgs/PointCloud2`) — RGB-D point cloud (used in `gear_frame_tf`)
- **Published Topics:**
  - `/fr3_joint_trajectory_controller/joint_trajectory` (`trajectory_msgs/JointTrajectory`) — 7-DOF arm commands (`fr3_joint1`–`fr3_joint7`)
  - `/fr3_franka_hand_joint_trajectory_controller/joint_trajectory` (`trajectory_msgs/JointTrajectory`) — gripper command (`fr3_finger_joint1`)
- **TF Frames:**
  - `world` → `fr3_link0` (robot base) → `fr3_hand_tcp` (end-effector frame)

---

## Troubleshooting & Notes

- **Wrist sag / orientation tilt:** If `fr3_joint6` lags significantly behind its target angle, verify that `patches/mujoco_kp_fix.patch` was applied and `mujoco_ros2_control_examples` was rebuilt. Check `/tmp/mujoco/franka.xml` to confirm `pos_actuator_joint6` shows `kp="120.0"` instead of `kp="12.0"`.

---

## License

This project is licensed under the **Apache License 2.0** — see the [LICENSE](LICENSE) file for details.

Copyright (c) 2026 Nithin Karthikeyan. You are free to use, modify, distribute, and contribute to this project, provided you include the original copyright notice and credit.
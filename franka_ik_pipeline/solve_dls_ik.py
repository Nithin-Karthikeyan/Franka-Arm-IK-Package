#!/usr/bin/env python3
import numpy as np
import pinocchio as pin
import pink
from pink.tasks import FrameTask, PostureTask
from pink.limits import ConfigurationLimit

import rclpy
from rclpy.node import Node
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
import tf2_ros
import tf2_geometry_msgs  # noqa: F401 (registers PoseStamped transform support)


URDF_PATH = "/tmp/fr3.urdf"
EE_FRAME = "fr3_hand_tcp"
BASE_FRAME = "fr3_link0"

ARM_JOINTS = [
    "fr3_joint1",
    "fr3_joint2",
    "fr3_joint3",
    "fr3_joint4",
    "fr3_joint5",
    "fr3_joint6",
    "fr3_joint7",
]


class GearIKNode(Node):
    def __init__(self):
        super().__init__("gear_ik_node")

        # --- Pinocchio Setup ---
        self.model = pin.buildModelFromUrdf(URDF_PATH)
        self.data = self.model.createData()
        self.ee_id = self.model.getFrameId(EE_FRAME)

        # --- State ---
        self.current_q = None          # shape: (7,) in ARM_JOINTS order
        self.latest_gear_pose = None   # PoseStamped
        self.command_sent = False      # send one move first so we don't spam the controller

        # --- TF2 ---
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # --- Subscribers & Publisher ---
        self.joint_sub = self.create_subscription(
            JointState, "/joint_states", self.joint_state_callback, 10
        )
        self.gear_sub = self.create_subscription(
            PoseStamped, "/gears_large_pose_broadcaster/pose", self.gear_callback, 10
        )
        self.traj_pub = self.create_publisher(
            JointTrajectory,
            "/fr3_joint_trajectory_controller/joint_trajectory",
            10,
        )

        self.timer = self.create_timer(1.0, self.timer_callback)
        self.get_logger().info("Gear IK node ready. Waiting for /joint_states and gear pose...")

    def joint_state_callback(self, msg: JointState):
        # /joint_states order isn't guaranteed, so map by name
        name_to_pos = dict(zip(msg.name, msg.position))
        if all(j in name_to_pos for j in ARM_JOINTS):
            self.current_q = np.array([name_to_pos[j] for j in ARM_JOINTS], dtype=float)

    def gear_callback(self, msg: PoseStamped):
        self.latest_gear_pose = msg

    # def solve_dls_ik(self, q_arm_init: np.ndarray, x_target: np.ndarray) -> np.ndarray:
    #     """
    #     Inputs:
    #       q_arm_init: shape (7,) current arm joint angles
    #       x_target:   shape (3,) target [x, y, z] in fr3_link0
    #     Returns:
    #       q_arm_sol:  shape (7,) solved joint angles
    #     """
    #     q = pin.neutral(self.model)
    #     q[:7] = q_arm_init.copy()

    #     alpha = 0.2
    #     lam = 0.05
    #     tol = 1e-3
    #     max_iters = 200

    #     for i in range(max_iters):
    #         # Forward kinematics for joint config `q`, then update all link/frame poses
    #         pin.forwardKinematics(self.model, self.data, q)
    #         pin.updateFramePlacements(self.model, self.data)

    #         # Current EE 3D position (shape: (3,))
    #         x_current = self.data.oMf[self.ee_id].translation

    #         # Full 6x(nv) Jacobian in world-aligned frame (rows 0:3 = linear, 3:6 = angular)
    #         J_full = pin.computeFrameJacobian(
    #             self.model, self.data, q, self.ee_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
    #         )


    #         # 1. Compute position error `err` (shape: (3,)) and check convergence (np.linalg.norm)
    #         err = x_target - x_current
    #         err_norm = np.linalg.norm(err)
    #         if err_norm <= tol:
    #             self.get_logger().info(f"Converged at {err_norm} at iter {i}")
    #             break

    #         # 2: Slice `J_full` to get the 3x(nv) linear Jacobian (and decide whether to zero out finger cols if nv == 9)
    #         J = J_full[:3, :7]

    #         # 3: Solve for `dq` using DLS (tip: np.linalg.solve is cleaner than np.linalg.inv)
    #         # Line 1: Build the known 3x3 matrix A = (J J^T + λ² I)
    #         A = J @ J.T + (lam**2) * np.eye(3)
    #         # Line 2:
    #         #   y  = np.linalg.solve(A, err)   <-- finds the 3x1 vector y such that A @ y == err
    #         #   dq = J.T @ y                   <-- multiplies J^T by y to get the 7x1 joint step
    #         dq = J.T @ np.linalg.solve(A, err)

    #         # 4: Update `q` with step size `alpha` (use q = q + alpha * dq)
    #         q[:7] += alpha * dq
            
    #         # 5: Print `i` and error norm so you can watch convergence
    #         self.get_logger().info(f"Iteration: {i} | Error Norm: {err_norm}")

    #     return q[:7]

    def solve_dls_ik(self, q_arm_init: np.ndarray, x_target: np.ndarray) -> np.ndarray:
        """
        Replaces solve_dls_ik using Pink (QP-based differential IK).
        Locks TCP position AND orientation pointing straight down (-Z in fr3_link0).
        """
        # 1. Start Configuration at live robot joints
        q = pin.neutral(self.model)
        q[:7] = q_arm_init.copy()
        q = np.clip(q, self.model.lowerPositionLimit, self.model.upperPositionLimit)
        configuration = pink.Configuration(self.model, self.data, q)

        # 2. Define Tasks
        ee_task = FrameTask(
            EE_FRAME,
            position_cost=1.0,       # track (x, y, z)
            orientation_cost=1.0,    # lock gripper orientation (0.0 = position-only)
            lm_damping=1e-2,         # Levenberg-Marquardt damping (same role as lambda!)
        )
        posture_task = PostureTask(
            cost=1e-2,               # gentle pull toward a natural elbow pose
        )

        # Target SE(3) pose: position = x_target, orientation = pointing straight down
        # 180 deg flip about X-axis maps gripper +Z to base -Z
        R_down = np.diag([1.0, -1.0, -1.0])
        target_se3 = pin.SE3(R_down, x_target)
        ee_task.set_target(target_se3)

        # Preferred neutral/home posture for the 7 arm joints
        q_posture = pin.neutral(self.model)
        q_posture[:7] = np.array([0.0, -0.4, 0.0, -2.0, 0.0, 1.6, 0.8])
        posture_task.set_target(q_posture)

        # 3. Joint limits from URDF (stops joint4 from slamming past limits)
        limits = [ConfigurationLimit(self.model)]

        # 4. Iterative QP Loop
        dt = 0.05
        max_iters = 200
        tol = 1e-3

        for i in range(max_iters):
            # Compute 6D error norm to check convergence (top 3 = pos, bottom 3 = rot)
            err = ee_task.compute_error(configuration)
            pos_err = np.linalg.norm(err[:3])
            rot_err = np.linalg.norm(err[3:])

            if pos_err <= tol and rot_err <= 1e-2:
                self.get_logger().info(
                    f"Pink converged at iter {i} | pos_err={pos_err:.4f} m, rot_err={rot_err:.4f} rad"
                )
                break

            # Solve QP for joint velocity v, then integrate configuration forward by dt
            v = pink.solve_ik(
                configuration,
                [ee_task, posture_task],
                dt=dt,
                solver="daqp",
                limits=limits,
            )
            # Zero out finger velocities so gripper stays put
            v[7:] = 0.0
            configuration.integrate_inplace(v, dt)

        return configuration.q[:7].copy()

    def publish_trajectory(self, q_target: np.ndarray, duration_sec: int = 3):
        traj = JointTrajectory()
        traj.joint_names = ARM_JOINTS

        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in q_target]
        pt.time_from_start = Duration(sec=duration_sec, nanosec=0)

        traj.points.append(pt)
        self.traj_pub.publish(traj)

    def timer_callback(self):
        if self.command_sent or self.current_q is None or self.latest_gear_pose is None:
            return

        # 1. Transform gear pose into fr3_link0
        try:
            pose_base = self.tf_buffer.transform(
                self.latest_gear_pose,
                BASE_FRAME,
                timeout=rclpy.duration.Duration(seconds=0.2),
            )
        except tf2_ros.TransformException as ex:
            self.get_logger().warn(f"TF lookup failed: {ex}")
            return

        # 2. Add a safe hover offset above the gear (+0.15 m in z)
        p = pose_base.pose.position
        x_target = np.array([p.x, p.y, p.z + 0.3], dtype=float)

        # 3. Solve IK starting from the live robot joint angles
        q_target = self.solve_dls_ik(self.current_q, x_target)

        # 4. Double-check final FK error before moving the arm
        q_check = pin.neutral(self.model)
        q_check[:7] = q_target
        pin.forwardKinematics(self.model, self.data, q_check)
        pin.updateFramePlacements(self.model, self.data)
        final_err = np.linalg.norm(x_target - self.data.oMf[self.ee_id].translation)

        self.get_logger().info(f"Target: {x_target.round(3)} | Final IK err: {final_err:.4f} m")
        self.get_logger().info(f"Sending q_target: {np.round(q_target, 3)}")

        self.publish_trajectory(q_target, duration_sec=3)
        self.command_sent = True


def main(args=None):
    rclpy.init(args=args)
    node = GearIKNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
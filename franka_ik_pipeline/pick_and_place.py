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

FINGER_JOINTS = [
    "fr3_finger_joint1",
]

MAX_GRIPPER_WIDTH = 0.08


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
        self.hand_pub = self.create_publisher(
            JointTrajectory, 
            '/fr3_franka_hand_joint_trajectory_controller/joint_trajectory', 
            10,
        )

        self.timer = self.create_timer(1.0, self.timer_callback)
        self.get_logger().info("Gear IK node ready. Waiting for /joint_states and gear pose...")
        self.states = ["HOVER", "DESCEND", "GRASP", "LIFT", "PLACE"]
        self.state = "HOVER"
        self.gripper_open_sent = False
        self.current_gripper_width = None
        self.current_finger_q = None
        self.descend_sent = None

        self.grasp_sent = False
        self.grasp_start_time = None
        self.current_finger_vel = None

        self.lift_sent = False

    def joint_state_callback(self, msg: JointState):
        # /joint_states order isn't guaranteed, so map by name
        name_to_pos = dict(zip(msg.name, msg.position))
        if all(j in name_to_pos for j in ARM_JOINTS):
            self.current_q = np.array(
                [name_to_pos[j] for j in ARM_JOINTS], 
                dtype=float
            )
        if all(j in name_to_pos for j in FINGER_JOINTS):
            self.current_finger_q = np.array(
                [name_to_pos[j] for j in FINGER_JOINTS], 
                dtype=float
            )
            self.current_gripper_width = float(self.current_finger_q[0] * 2) 

        name_to_vel = dict(zip(msg.name, msg.velocity))
        if all(j in name_to_vel for j in FINGER_JOINTS):
            self.current_finger_vel = float(name_to_vel[FINGER_JOINTS[0]])


    def gear_callback(self, msg: PoseStamped):
        self.latest_gear_pose = msg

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

    def arm_fk(self, q_target: np.ndarray, x_target: np.ndarray):
        q_check = pin.neutral(self.model)
        q_check[:7] = q_target
        if self.current_finger_q is not None:
            q_check[7:] = self.current_finger_q
        pin.forwardKinematics(self.model, self.data, q_check)
        pin.updateFramePlacements(self.model, self.data)
        final_err = np.linalg.norm(x_target - self.data.oMf[self.ee_id].translation)
        self.get_logger().info(f"Target: {x_target.round(3)} | Final IK err: {final_err:.4f} m")
        self.get_logger().info(f"Sending q_target: {np.round(q_target, 3)}")
        self.publish_trajectory(q_target, duration_sec=3)

    def get_ee_position(self) -> np.ndarray:
        q_curr = pin.neutral(self.model)
        q_curr[:7] = self.current_q
        if self.current_finger_q is not None:
            q_curr[7:] = self.current_finger_q
        pin.forwardKinematics(self.model, self.data, q_curr)
        pin.updateFramePlacements(self.model, self.data)
        return self.data.oMf[self.ee_id].translation.copy()
        

    def publish_trajectory(self, q_target: np.ndarray, duration_sec: int = 3):
        traj = JointTrajectory()
        traj.joint_names = ARM_JOINTS

        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in q_target]
        pt.time_from_start = Duration(sec=duration_sec, nanosec=0)

        traj.points.append(pt)
        self.traj_pub.publish(traj)

    def publish_finger_trajectory(self, width_per_finger: float, duration_sec: int = 3):
        traj = JointTrajectory() # Needs joint_names and points field. 
        traj.joint_names = FINGER_JOINTS

        pt = JointTrajectoryPoint()
        pt.positions = [width_per_finger]
        pt.time_from_start = Duration(sec=duration_sec, nanosec=0)

        traj.points.append(pt)
        self.hand_pub.publish(traj)

    def timer_callback(self):
        if self.current_q is None or self.latest_gear_pose is None:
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

        p = pose_base.pose.position # Large gear position in base frame

        if self.state == "HOVER":
            # 2. Add a safe hover offset above the gear (+0.3 m in z)
            x_target = np.array([p.x, p.y, p.z + 0.3], dtype=float)
            # 3. Solve IK starting from the live robot joint angles
            q_target = self.solve_dls_ik(self.current_q, x_target)
            self.arm_fk(q_target, x_target)
            self.state = "OPEN_GRIPPER"
            # Need to add check to see if arm is in open position

        elif self.state == "OPEN_GRIPPER":
            if self.current_gripper_width is None:
                return  # wait for /joint_states

            if np.isclose(self.current_gripper_width, MAX_GRIPPER_WIDTH, atol=1e-3):
                self.get_logger().info("Gripper open. Moving to DESCEND.")
                self.state = "DESCEND"
                self.gripper_open_sent = False
            elif not self.gripper_open_sent:
                self.get_logger().info("Opening gripper...")
                self.publish_finger_trajectory(MAX_GRIPPER_WIDTH / 2.0)
                self.gripper_open_sent = True
        elif self.state == "DESCEND":
            if not self.descend_sent:
                self.descend_target = np.array([p.x+0.01, p.y, p.z + 0.02], dtype=float)
                q_target = self.solve_dls_ik(self.current_q, self.descend_target)
                self.arm_fk(q_target, self.descend_target)
                self.descend_sent = True
            else:
                ee_pos = self.get_ee_position()
                dist = np.linalg.norm(ee_pos - self.descend_target)
                self.get_logger().info(f"Descending... dist to target: {dist:.4f} m")

                if dist < 0.02:  # 2 cm tolerance
                    self.get_logger().info("Descent complete. Closing gripper.")
                    self.descend_sent = False
                    self.state = "GRASP"
        elif self.state == "GRASP":
            if self.grasp_sent is False:
                self.publish_finger_trajectory(0.0, duration_sec=2)  # adjust to gear width if needed
                self.grasp_start_time = self.get_clock().now()
                self.grasp_sent = True
                return
            elapsed = (self.get_clock().now() - self.grasp_start_time).nanoseconds * 1e-9

            if elapsed < 0.2:
                return
            
            if self.current_finger_vel is None or self.current_gripper_width is None:
                return

            # Stopped moving (either clamped on the gear or fully closed)
            if abs(self.current_finger_vel) < 1e-3 or elapsed > 2.5:
                self.grasp_sent = False
                if self.current_gripper_width > 0.005:
                    self.get_logger().info(
                        f"Grasp confirmed! Gear width: {self.current_gripper_width:.4f} m"
                    )
                    self.state = "LIFT"
                else:
                    self.get_logger().warn("Gripper closed completely — likely missed the gear.")
                    self.state = "LIFT"
        elif self.state == "LIFT":
            if self.lift_sent is False:
                # Take initial pose of the gear and hover 0.3m above it.
                self.lift_target = np.array([p.x, p.y, p.z + 0.3], dtype=float)
                # 3. Solve IK starting from the live robot joint angles
                q_target = self.solve_dls_ik(self.current_q, self.lift_target)
                self.arm_fk(q_target, self.lift_target)
                self.lift_sent = True
            else:
                ee_pos = self.get_ee_position()
                dist = np.linalg.norm(ee_pos - self.lift_target)
                self.get_logger().info(f"Lifting... dist to target: {dist:.4f} m")

                if dist < 0.02:  # 2 cm tolerance
                    self.get_logger().info("Lift complete. Holding Object...")
                    self.lift_sent = False
                    self.state = None
        else:
            self.get_logger().warn("Loop complete")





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
#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from copy import deepcopy



class myNode(Node):
    def __init__(self):
        super().__init__('my_node')

        # State variables
        self.latest_msg = None
        self.joint_names = [f'fr3_joint{i}' for i in range(1,8)]

        # Subscriber
        self.joint_state_sub = self.create_subscription(
            JointState, 
            '/joint_states', 
            self.joint_callback, 
            10
        )

        # Publisher
        self.joint_traj_pub = self.create_publisher(JointTrajectory, '/fr3_joint_trajectory_controller/joint_trajectory', 10)

        # Timer (period in seconds)
        self.timer = self.create_timer(1.0, self.timer_callback)

        self.get_logger().info('Node started.')

        self.sent_cmd = False
        self.joint_pos = None
        self.point = None

    def joint_callback(self, msg):
        self.latest_msg = msg
        self.name_to_pos = dict(zip(msg.name, msg.position)) # Maps joint name to pos -> name:pos
        if not all(name in self.name_to_pos for name in self.joint_names):
            print("Wrong")
            return
        self.joint_pos = [self.name_to_pos[name] for name in self.joint_names]
        

    def timer_callback(self):
        if self.joint_pos is None:
            self.get_logger().warn(f"Joint Positions not obtained from simulation yet")
            return
        # self.get_logger().info(f"{self.joint_names}")
        # self.get_logger().info(f"{self.name_to_pos}")
        self.get_logger().info(f"{self.joint_pos}")

        if self.sent_cmd is False:
            target_pos = deepcopy(self.joint_pos)
            target_pos[0] -= 0.3
            # target_pos[1] -= 0.1

            dur = Duration(sec=3, nanosec=0)
            pt = JointTrajectoryPoint()
            pt.positions = target_pos
            pt.time_from_start = dur

            traj = JointTrajectory()
            traj.joint_names = self.joint_names
            traj.points = [pt]

            self.joint_traj_pub.publish(traj)

            self.get_logger().info("Sent the Command")
            self.sent_cmd = True
        self.get_logger().info(f"{self.joint_pos}")

        
        
        





def main(args=None):
    rclpy.init(args=args)
    node = myNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
import tf2_ros
import tf2_geometry_msgs

from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2


class GearFrameNode(Node):
    def __init__(self):
        super().__init__('gear_frame_node')

        self.target_frame = 'fr3_link0'   # verify with view_frames or tf2_echo
        self.latest_gear_pose = None

        # TF2 listener
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Subscribe to ground-truth gear pose (includes header.frame_id)
        self.gear_sub = self.create_subscription(
            PoseStamped,
            '/gears_large_pose_broadcaster/pose',
            self.gear_callback,
            10,
        )

        self.camera_sub = self.create_subscription(
            PointCloud2, 
            '/camera/depth/points', 
            self.camera_callback, 
            10
        )

        self.timer = self.create_timer(1.0, self.timer_callback)
        self.get_logger().info('Gear frame node started.')

        self.latest_gear_pose = None
        self.latest_point = None

    def gear_callback(self, msg: PoseStamped):
        self.latest_gear_pose = msg

    def camera_callback(self, msg):
        points = point_cloud2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True) 
        if len(points) == 0:
            self.get_logger().warn("points length is 0")
            return
        first_pt = points[0]
        if first_pt is None:
            self.get_logger().warn("Point data not coming")
            return
        pt_msg = PointStamped()
        pt_msg.header = msg.header
        pt_msg.point.x = float(first_pt[0]) # has to be converted to float since first_pt contains np.float32 as its datatype.
        pt_msg.point.y = float(first_pt[1])
        pt_msg.point.z = float(first_pt[2])
        self.latest_point = pt_msg


    def timer_callback(self):
        if self.latest_gear_pose is None or self.latest_point is None:
            return

        msg = self.latest_gear_pose
        cam_pt = self.latest_point
        try:
            pose_in_base = self.tf_buffer.transform(
                msg,
                self.target_frame,
                timeout=rclpy.duration.Duration(seconds=0.2),
            )
            point_in_base = self.tf_buffer.transform(
                cam_pt,
                self.target_frame,
                timeout=rclpy.duration.Duration(seconds=0.2),
            )
        except tf2_ros.TransformException as ex:
            self.get_logger().warn(f'TF transform failed: {ex}')
            return

        src_p = msg.pose.position
        dst_p = pose_in_base.pose.position
        self.get_logger().info(
            f'Gear [{msg.header.frame_id}] ({src_p.x:.3f}, {src_p.y:.3f}, {src_p.z:.3f}) -> '
            f'[{self.target_frame}] ({dst_p.x:.3f}, {dst_p.y:.3f}, {dst_p.z:.3f})'
        )

        cp = cam_pt.point
        bp = point_in_base.point
        self.get_logger().info(
            f'Cam  [{cam_pt.header.frame_id}] ({cp.x:.3f}, {cp.y:.3f}, {cp.z:.3f}) -> '
            f'[{self.target_frame}] ({bp.x:.3f}, {bp.y:.3f}, {bp.z:.3f})'
        )

def main(args=None):
    rclpy.init(args=args)
    node = GearFrameNode()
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
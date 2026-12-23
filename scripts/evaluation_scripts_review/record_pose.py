"""Record the Gazebo ground-truth pose at ~5 Hz to a JSONL file (evaluation only; never given to the agent)."""
import json
import math
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node


class Rec(Node):
    def __init__(self, path):
        super().__init__("rap_pose_recorder")
        self.f = open(path, "a")
        self.last = 0.0
        self.create_subscription(PoseStamped, "/gz/go2robot/pose", self.cb, 10)

    def cb(self, m):
        now = time.time()
        if now - self.last < 0.2:
            return
        self.last = now
        p, q = m.pose.position, m.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.f.write(json.dumps({"wall": now, "x": p.x, "y": p.y, "z": p.z, "yaw": yaw, "qx": q.x, "qy": q.y, "qz": q.z, "qw": q.w}) + "\n")
        self.f.flush()


def main():
    rclpy.init()
    node = Rec(sys.argv[1])
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, Exception):
        pass


if __name__ == "__main__":
    main()

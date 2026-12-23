"""Capture the perception benchmark frames with the Go2 front camera in the house sim.

For each viewpoint the robot is teleported (gz set_pose) and, after it settles, saves:
  <name>.png            front camera, 1280x720 (what the agent sees)
  <name>.gtdepth.npy    ground-truth depth aligned with it, 640x360 (sim launched with gt_depth:=true)
  <name>.lidardepth.npy depth from the Mid-360 projected into the camera (/go2robot/agent/depth)
  <name>.json           ground-truth pose (offline evaluation only)
Usage: python3 capture_go2.py <out_dir> [viewpoints.json]
"""
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from PIL import Image as PILImage
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

RGB = "/go2robot/go2_control/frontvideo/image_rect_color"
GTD = "/gt/front_depth"
LID = "/go2robot/agent/depth"
POSE = "/gz/go2robot/pose"

# Room, position (two per room), 8 headings each. Positions checked free of furniture.
VIEWPOINTS = [
    ("hall", 0.0, 1.5), ("hall", -1.2, 0.3),
    ("living", 0.6, -3.6), ("living", 2.6, -3.0),
    ("kitchen", 7.0, -1.6), ("kitchen", 7.2, -2.6),
    ("dining", 4.9, 0.9), ("dining", 5.3, -0.6),
    ("bedroom", -6.2, 0.3), ("bedroom", -4.4, 0.7),
    ("second", -5.8, -3.0), ("second", -4.3, -2.6),
    ("gym", 3.0, 1.2), ("gym", 2.0, 2.1),
]


def img_array(m, dtype, channels):
    a = np.frombuffer(bytes(m.data), dtype=dtype)
    per_row = m.step // np.dtype(dtype).itemsize
    a = a.reshape(m.height, per_row)[:, : m.width * channels]
    return a.reshape(m.height, m.width, channels) if channels > 1 else a


class Cap(Node):
    def __init__(self):
        super().__init__("frame_capture")
        self.last = {}
        for topic, typ in ((RGB, Image), (GTD, Image), (LID, Image)):
            self.create_subscription(typ, topic, lambda m, t=topic: self.last.__setitem__(t, (time.monotonic(), m)), qos_profile_sensor_data)
        self.create_subscription(PoseStamped, POSE, lambda m: self.last.__setitem__(POSE, (time.monotonic(), m)), 10)

    def spin_for(self, s):
        end = time.monotonic() + s
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def fresh(self, after, timeout=30):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if all(t in self.last and self.last[t][0] > after for t in (RGB, GTD, LID, POSE)):
                return True
        return False


def teleport(x, y, yaw):
    qz, qw = math.sin(yaw / 2), math.cos(yaw / 2)
    req = f'name: "go2robot", position: {{x: {x}, y: {y}, z: 0.30}}, orientation: {{x: 0, y: 0, z: {qz}, w: {qw}}}'
    subprocess.run(["gz", "service", "-s", "/world/default/set_pose", "--reqtype", "gz.msgs.Pose", "--reptype",
                    "gz.msgs.Boolean", "--timeout", "3000", "--req", req], check=False, capture_output=True)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    bridge = subprocess.Popen(["ros2", "run", "ros_gz_bridge", "parameter_bridge", f"{GTD}@sensor_msgs/msg/Image[gz.msgs.Image"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rclpy.init()
    node = Cap()
    counts = {}
    try:
        for room, x, y in VIEWPOINTS:
            counts[room] = counts.get(room, 0)
            for k in range(8):
                yaw = math.radians(45 * k)
                teleport(x, y, yaw)
                node.spin_for(3.5)  # fall and stand, lidar window refills
                t0 = time.monotonic()
                if not node.fresh(t0):
                    print(f"{room} ({x},{y}) heading {45*k}: no fresh data", flush=True)
                    continue
                name = f"{room}_{counts[room]:02d}"
                counts[room] += 1
                rgb = node.last[RGB][1]
                arr = img_array(rgb, np.uint8, 3 if rgb.encoding in ("rgb8", "bgr8") else 4)[:, :, :3]
                if rgb.encoding.startswith("bgr"):
                    arr = arr[:, :, ::-1]
                PILImage.fromarray(np.ascontiguousarray(arr)).save(os.path.join(out, f"{name}.png"))
                g = node.last[GTD][1]
                np.save(os.path.join(out, f"{name}.gtdepth.npy"), img_array(g, np.float32, 1).astype(np.float32))
                ld = node.last[LID][1]
                np.save(os.path.join(out, f"{name}.lidardepth.npy"), img_array(ld, np.float32, 1).astype(np.float32))
                p, q = node.last[POSE][1].pose.position, node.last[POSE][1].pose.orientation
                yaw_true = math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
                meta = {"name": name, "room": room, "viewpoint": [x, y, 45 * k], "rgb_size": [rgb.width, rgb.height],
                        "gtdepth_size": [g.width, g.height], "lidardepth_size": [ld.width, ld.height],
                        "pose": {"x": p.x, "y": p.y, "z": p.z, "qx": q.x, "qy": q.y, "qz": q.z, "qw": q.w, "yaw_deg": yaw_true}}
                json.dump(meta, open(os.path.join(out, f"{name}.json"), "w"), indent=1)
                gd = img_array(g, np.float32, 1)
                near = float(np.nanmin(np.where(np.isfinite(gd) & (gd > 0), gd, np.nan)))
                print(f"saved {name}: x={p.x:.2f} y={p.y:.2f} z={p.z:.3f} yaw={yaw_true:.0f} nearest={near:.2f} m", flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()
        bridge.terminate()


if __name__ == "__main__":
    main()

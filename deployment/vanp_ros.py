"""VANP navigation node.

Every 1 / sampling_frequency_hz seconds (the frame rate the model was trained on) the policy sees the last `obs_len`
camera frames and the current waypoint in the robot frame, and predicts `pred_len` future positions. A pure pursuit
controller tracks the prediction (anchored in the odom frame) at a high rate until the next prediction arrives.

Visualization topics:
  /vanp/attention                   : Grad-CAM of the current frame w.r.t. the agreement between the pretext visual
                                      context and the predicted trajectory (what the robot is paying attention to)
  /vanp/projected_trajectory_image  : the predicted trajectory projected on the camera image
  best_pose_predicted / goal_pose   : the prediction and the current waypoint in the odom frame (RViz)

Example:
  python deployment/vanp_ros.py --conf deployment/conf/vanp.yaml --robot jackal
  python deployment/vanp_ros.py --checkpoint VANP/checkpoint/vanp_e60_clean.pth --robot spot
"""

import argparse
import copy
import os
import sys
import threading
from collections import deque

import cv2
import numpy as np
import rospy
import torch
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from omegaconf import OmegaConf
from PIL import Image as PILImage
from sensor_msgs.msg import CameraInfo, CompressedImage, Image

# Graceful tf.transformations fallback if ROS tf is not compiled for the current virtualenv
try:
    from tf.transformations import euler_from_quaternion, quaternion_from_euler
except ImportError:
    import math

    def euler_from_quaternion(q):
        x, y, z, w = q
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = np.arctan2(siny_cosp, cosy_cosp)
        sinp = 2 * (w * y - z * x)
        pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = np.arctan2(sinr_cosp, cosr_cosp)
        return roll, pitch, yaw

    def quaternion_from_euler(ai, aj, ak):
        ai, aj, ak = ai / 2.0, aj / 2.0, ak / 2.0
        ci, si = math.cos(ai), math.sin(ai)
        cj, sj = math.cos(aj), math.sin(aj)
        ck, sk = math.cos(ak), math.sin(ak)
        return np.array([
            si * cj * ck - ci * sj * sk,
            ci * sj * ck + si * cj * sk,
            ci * cj * sk - si * sj * ck,
            ci * cj * ck + si * sj * sk,
        ])

# Graceful CvBridge fallback if ROS python cv_bridge is not compiled for the current virtualenv
try:
    from cv_bridge import CvBridge
except ImportError:
    class CvBridge:
        """Pure-Python fallback for sensor_msgs.msg.Image conversion when cv_bridge is unavailable."""
        def cv2_to_imgmsg(self, cv_image: np.ndarray, encoding: str = "bgr8") -> Image:
            msg = Image()
            msg.header.stamp = rospy.Time.now()
            msg.height, msg.width = cv_image.shape[:2]
            msg.encoding = encoding
            msg.is_bigendian = 0
            msg.step = cv_image.shape[1] * cv_image.shape[2]
            msg.data = cv_image.tobytes()
            return msg

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from VANP.model.builder import build_models
from VANP.model.dataloader import build_eval_transform, goal_features, to_ego_frame


def _log_info(msg):
    if hasattr(rospy, "core") and rospy.core.is_initialized():
        rospy.loginfo(msg)
    else:
        print(f"[INFO] {msg}")


def _log_warn(msg):
    if hasattr(rospy, "core") and rospy.core.is_initialized():
        rospy.logwarn(msg)
    else:
        print(f"[WARN] {msg}")


def load_checkpoint(path: str, device):
    """Returns (end_to_end_model, pretext_model, training config, action mean, action std)

    Supports:
      1. Public checkpoint with embedded config and action_stats.
      2. Policy-only weights, setting pretext_model to None.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    run_config = os.path.join(os.path.dirname(path), "config.yaml")

    # 1. Resolve configuration
    if isinstance(checkpoint, dict) and checkpoint.get("config") is not None:
        cfg = OmegaConf.create(checkpoint["config"])
    elif os.path.exists(run_config):
        cfg = OmegaConf.load(run_config)
    else:
        _log_warn("The checkpoint has no config; using VANP/conf/config_pretext.yaml")
        cfg = OmegaConf.load(os.path.join(REPO_ROOT, "VANP", "conf", "config_pretext.yaml"))

    if cfg.model.action_type != "xy":
        raise ValueError("Only checkpoints predicting positions (action_type 'xy') can be deployed")

    # 2. Build model architecture
    model, pretext_model = build_models(copy.deepcopy(cfg), device, log=_log_info)

    # 3. Load weights
    if isinstance(checkpoint, dict) and "e2e_model" in checkpoint:
        model.load_state_dict(checkpoint["e2e_model"])
        if "pretext_model" in checkpoint and pretext_model is not None:
            pretext_model.load_state_dict(checkpoint["pretext_model"])
        else:
            pretext_model = None
    elif isinstance(checkpoint, dict):
        # Pure policy state dict (e.g., VANP_policy_only.pth)
        model.load_state_dict(checkpoint)
        pretext_model = None
    else:
        raise ValueError(f"Unrecognized checkpoint format: {type(checkpoint)}")

    # 4. Resolve action statistics
    if isinstance(checkpoint, dict) and "action_stats" in checkpoint:
        mean, std = checkpoint["action_stats"]["mean"], checkpoint["action_stats"]["std"]
    else:
        _log_warn("The checkpoint has no action statistics; using canonical defaults")
        mean, std = torch.tensor([4.986, 0.453]), torch.tensor([4.680, 2.510])

    return (
        model.eval(),
        pretext_model.eval() if pretext_model is not None else None,
        cfg,
        torch.as_tensor(mean, device=device),
        torch.as_tensor(std, device=device),
    )


def ego_to_world(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """(N, 2) robot-frame positions -> odom frame, given the robot pose (x, y, yaw)"""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return points @ np.array([[c, s], [-s, c]]) + pose[:2]


def project_trajectory_on_image(image: np.ndarray, path: np.ndarray, K: np.ndarray, T_cam_base: np.ndarray):
    """Draws a (N, 2) robot-frame path (x forward, y left, on the ground) on a BGR image"""
    points = np.vstack([np.zeros((1, 2)), path])  # start the line under the robot
    base = np.c_[points, np.zeros(len(points)), np.ones(len(points))]
    cam = (T_cam_base @ base.T)[:3]
    cam = cam[:, cam[2] > 0.1]  # in front of the camera
    if cam.shape[1] < 2:
        return image
    pixels = (K @ (cam / cam[2]))[:2].T.round().astype(np.int32)
    n = len(pixels)
    for i in range(n - 1):
        # green (near) -> red (far)
        color = (0, int(255 * (1 - i / n)), int(255 * i / n))
        cv2.line(image, tuple(pixels[i]), tuple(pixels[i + 1]), color, 4, cv2.LINE_AA)
    for i, p in enumerate(pixels[1:], 1):
        cv2.circle(image, tuple(p), 5, (0, int(255 * (1 - i / n)), int(255 * i / n)), -1, cv2.LINE_AA)
    return image


def make_path(points: np.ndarray, frame_id: str) -> Path:
    path = Path()
    path.header.stamp, path.header.frame_id = rospy.Time.now(), frame_id
    steps = np.diff(points, axis=0)
    headings = np.arctan2(*np.vstack([steps, steps[-1:]]).T[::-1])
    for (x, y), yaw in zip(points, headings):
        pose = PoseStamped()
        pose.header = path.header
        pose.pose.position.x, pose.pose.position.y = float(x), float(y)
        q = quaternion_from_euler(0.0, 0.0, yaw)
        pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z, pose.pose.orientation.w = q
        path.poses.append(pose)
    return path


class VANPControlNode:
    def __init__(self, config_file: str, robot_name: str = "jackal", checkpoint_override: str = None):
        robot_cfg = os.path.join(os.path.dirname(config_file), "robots", f"{robot_name}.yaml")
        self.cfg = OmegaConf.merge(OmegaConf.load(config_file), OmegaConf.load(robot_cfg))
        deploy, topics = self.cfg.deployment, self.cfg.ros

        ckpt_path = checkpoint_override or deploy.checkpoint
        self.device = torch.device(deploy.device if torch.cuda.is_available() else "cpu")
        self.model, self.pretext_model, model_cfg, self.action_mean, self.action_std = load_checkpoint(
            ckpt_path, self.device
        )
        self.obs_len = model_cfg.model.obs_len
        self.hz = model_cfg.dataset.sampling_frequency_hz
        self.spacing = model_cfg.dataset.metric_waypoint_spacing
        self.goal_max_dist = model_cfg.dataset.goal_max_dist
        self.transform = build_eval_transform(model_cfg.dataset.resize)

        self.waypoints = [np.array(wp["pose"][:2], dtype=np.float64) for wp in deploy.waypoints]
        self.waypoint_idx = 0
        self.frame_id = deploy.odom_frame
        self.T_cam_base = np.array(self.cfg.platform.T_cam_base, dtype=np.float64)

        # state shared with the callbacks and the controller thread
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.controller_thread = threading.Thread(target=self.pure_pursuit, daemon=True)
        self.frames = deque(maxlen=self.obs_len)  # model inputs at the training frame rate
        self.last_frame_time = None
        self.latest_image = None  # BGR, for the visualizations
        self.pose = None  # (x, y, yaw) in the odom frame
        self.target_path = None  # (N, 2) predicted positions in the odom frame
        self.K, self.camera_size = None, None
        self.attention = None
        self.br = CvBridge()

        self.cmd_vel_pub = rospy.Publisher(topics.publishers.cmd_vel, Twist, queue_size=1)
        self.path_pub = rospy.Publisher(topics.publishers.best_pose_predicted, Path, queue_size=1)
        self.goal_pub = rospy.Publisher(topics.publishers.goal_pose, Odometry, queue_size=1)
        self.attention_pub = rospy.Publisher(topics.publishers.vanp_attention, Image, queue_size=1)
        self.projected_pub = rospy.Publisher(topics.publishers.vanp_projected_trajectory_image, Image, queue_size=1)
        rospy.Subscriber(topics.subscribers.image_compressed, CompressedImage, self.image_callback, queue_size=1,
                         buff_size=2**24)
        rospy.Subscriber(topics.subscribers.camera_info, CameraInfo, self.camera_info_callback, queue_size=1)
        rospy.Subscriber(topics.subscribers.odom, Odometry, self.odom_callback, queue_size=1)

    # ------------------------------------------------------------------ callbacks

    def image_callback(self, msg: CompressedImage):
        image = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        stamp = msg.header.stamp.to_sec() or rospy.get_time()
        with self.lock:
            self.latest_image = image
            # keep the spacing between observations the model was trained with
            if self.last_frame_time is not None and stamp - self.last_frame_time < 1.0 / self.hz:
                return
            self.last_frame_time = stamp
        frame = self.transform(PILImage.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
        with self.lock:
            self.frames.append(frame)

    def camera_info_callback(self, msg: CameraInfo):
        if self.K is None:
            self.K = np.array(msg.K, dtype=np.float64).reshape(3, 3)
            self.camera_size = (msg.width, msg.height)
            rospy.loginfo("Camera intrinsics received.")

    def odom_callback(self, msg: Odometry):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])[2]
        self.pose = np.array([p.x, p.y, yaw])

    # ------------------------------------------------------------------ model

    def current_goal(self, pose: np.ndarray):
        """Advances through the waypoints; returns the active one or None when the last one is reached"""
        while self.waypoint_idx < len(self.waypoints):
            goal = self.waypoints[self.waypoint_idx]
            if np.linalg.norm(goal - pose[:2]) > self.cfg.deployment.goal_tolerance:
                return goal
            rospy.loginfo(f"Reached waypoint {self.waypoint_idx}.")
            self.waypoint_idx += 1
        return None

    def infer(self, frames: list, goal: np.ndarray, pose: np.ndarray):
        """Returns the predicted (pred_len, 2) robot-frame positions in meters and the (h, w) attention map"""
        local_goal = to_ego_frame(goal, pose[:2], pose[2], self.spacing)
        distance = np.linalg.norm(local_goal)
        if distance > self.goal_max_dist and distance > 1e-6:  # far waypoints: keep the goal input in the training range
            local_goal = local_goal * self.goal_max_dist / distance
        goal_input = goal_features(local_goal, self.goal_max_dist).unsqueeze(0).to(self.device)
        frames = [f.unsqueeze(0).to(self.device) for f in frames]

        with torch.no_grad():
            pred, _ = self.model(frames, goal_input)

        cam = None
        if self.pretext_model is not None:
            with torch.no_grad():
                # same normalization as during training (Learner.normalize_actions)
                actions = torch.cat([(pred[..., :2] - self.action_mean) / self.action_std, pred[..., 2:]], dim=-1)
            cam = self.pretext_model.gradcam(frames, actions)[0].float().cpu().numpy()

        return pred[0, :, :2].float().cpu().numpy() / self.spacing, cam

    # ------------------------------------------------------------------ visualization

    def publish_attention(self, image: np.ndarray, cam: np.ndarray):
        if cam is None:
            return
        ema = self.cfg.deployment.attention_ema
        self.attention = cam if self.attention is None or ema <= 0 else ema * self.attention + (1 - ema) * cam
        h, w = image.shape[:2]
        heat = cv2.applyColorMap((cv2.resize(self.attention, (w, h)) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        alpha = self.cfg.deployment.attention_alpha
        self.attention_pub.publish(self.br.cv2_to_imgmsg(cv2.addWeighted(image, 1 - alpha, heat, alpha, 0), "bgr8"))

    def publish_projected_trajectory(self, image: np.ndarray, path: np.ndarray):
        if self.K is None:
            return
        # the intrinsics are given for the camera_info resolution
        h, w = image.shape[:2]
        K = np.diag([w / self.camera_size[0], h / self.camera_size[1], 1.0]) @ self.K
        image = project_trajectory_on_image(image.copy(), path, K, self.T_cam_base)
        self.projected_pub.publish(self.br.cv2_to_imgmsg(image, "bgr8"))

    def publish_goal(self, goal: np.ndarray):
        msg = Odometry()
        msg.header.stamp, msg.header.frame_id = rospy.Time.now(), self.frame_id
        msg.pose.pose.position.x, msg.pose.pose.position.y = float(goal[0]), float(goal[1])
        msg.pose.pose.orientation.w = 1.0
        self.goal_pub.publish(msg)

    # ------------------------------------------------------------------ control

    def pure_pursuit(self):
        """Tracks the latest odom-anchored prediction"""
        pp = self.cfg.pure_pursuit
        max_v, max_w = self.cfg.platform.max_v, self.cfg.platform.max_w
        rate = rospy.Rate(pp.rate)
        while not rospy.is_shutdown() and not self.stop_event.is_set():
            path, pose = self.target_path, self.pose
            if path is None or pose is None:
                rate.sleep()
                continue
            # first point ahead of the closest one that is at least the lookahead distance away
            distances = np.linalg.norm(path - pose[:2], axis=1)
            ahead = np.nonzero(distances[np.argmin(distances):] >= pp.lookahead_dist)[0]
            target = path[np.argmin(distances) + ahead[0]] if len(ahead) else path[-1]
            dx, dy = to_ego_frame(target, pose[:2], pose[2])

            twist = Twist()
            distance = np.hypot(dx, dy)
            if distance > 0.05:
                angle = np.arctan2(dy, dx)
                # slow down in sharp turns (turn in place at 90 degrees) to track curves faithfully
                v = pp.Kp_v * distance * np.clip(np.cos(angle), 0.0, 1.0)
                twist.linear.x = float(np.clip(v, 0.0, max_v))
                twist.angular.z = float(np.clip(pp.Kp_w * angle, -max_w, max_w))
            self.cmd_vel_pub.publish(twist)
            rate.sleep()

    def control_loop(self):
        self.controller_thread.start()
        rate = rospy.Rate(self.hz)
        while not rospy.is_shutdown():
            with self.lock:
                frames, image = list(self.frames), self.latest_image
            pose = self.pose
            if len(frames) < self.obs_len or pose is None:
                rospy.loginfo_throttle(5, "Waiting for camera frames and odometry...")
                rate.sleep()
                continue

            goal = self.current_goal(pose)
            if goal is None:
                rospy.loginfo("Goal reached!")
                self.stop_robot()
                break
            self.publish_goal(goal)

            start = rospy.get_time()
            local_path, cam = self.infer(frames, goal, pose)
            rospy.logdebug(f"Inference time: {rospy.get_time() - start:.3f} s")
            self.target_path = ego_to_world(local_path, pose)
            self.path_pub.publish(make_path(self.target_path, self.frame_id))
            self.publish_attention(image, cam)
            self.publish_projected_trajectory(image, local_path)
            rate.sleep()

    def stop_robot(self):
        self.stop_event.set()
        if self.controller_thread.is_alive():
            self.controller_thread.join(timeout=1.0)  # so it cannot publish after the stop command
        self.cmd_vel_pub.publish(Twist())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conf", default="deployment/conf/vanp.yaml")
    parser.add_argument("--robot", default="jackal", help="robot specs in deployment/conf/robots/<robot>.yaml")
    parser.add_argument("--checkpoint", default=None, help="override checkpoint path specified in yaml")
    args = parser.parse_args()

    rospy.init_node("vanp_navigation", anonymous=True)
    node = VANPControlNode(args.conf, args.robot, checkpoint_override=args.checkpoint)
    rospy.on_shutdown(node.stop_robot)
    node.control_loop()


if __name__ == "__main__":
    main()

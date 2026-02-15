#!/usr/bin/env python3
"""
SemSLAM Semantic Mapper — ROS2 Node.

Captures keyframes during robot exploration and annotates them with
Moondream2 scene captions and CLIP embeddings, stored in a SQLite + FAISS
anchor database.

Subscriptions:
    <camera_topic>           sensor_msgs/Image          latest RGB frame
    TF: <map_frame> → <base_frame>                      robot pose in map

Publications:
    /semslam/semantic_anchors  visualization_msgs/MarkerArray  RViz2 overlay
    /semslam/status            std_msgs/String                  status text

Parameters (see config/semslam_params.yaml):
    camera_topic        topic for RGB images
    base_frame          robot base link TF frame
    map_frame           SLAM map frame
    distance_threshold  meters of travel to trigger a keyframe   [default 0.5]
    angle_threshold     radians of rotation to trigger a keyframe [default 0.524]
    similarity_threshold CLIP cosine above which a frame is skipped [default 0.85]
    db_path             path to semantic_map.db
    images_dir          directory for saved keyframe JPEGs
"""

import math
import os
import queue
import threading
import time
import traceback

import numpy as np
from cv_bridge import CvBridge
from PIL import Image as PILImage

import rclpy
from rclpy.node import Node
from rclpy.time import Time

import tf2_ros
from tf2_ros import TransformException

from geometry_msgs.msg import Vector3
from sensor_msgs.msg import Image
from std_msgs.msg import ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray


class SemanticMapperNode(Node):

    def __init__(self):
        super().__init__("semantic_mapper")

        # ── Parameters ──────────────────────────────────────────────────────
        self.declare_parameter("camera_topic",
                               "/cpr_a200_0000/sensors/camera_0/color/image_raw")
        self.declare_parameter("base_frame",    "cpr_a200_0000/base_link")
        self.declare_parameter("map_frame",     "map")
        self.declare_parameter("distance_threshold",   0.5)    # metres
        self.declare_parameter("angle_threshold",      0.524)  # ~30 deg
        self.declare_parameter("similarity_threshold", 0.85)   # CLIP cosine skip
        self.declare_parameter("db_path",
                               os.path.expanduser("~/.semslam/semantic_map.db"))
        self.declare_parameter("images_dir",
                               os.path.expanduser("~/.semslam/keyframes"))
        self.declare_parameter("vlm_device", "auto")  # 'cpu', 'cuda', or 'auto'

        self._camera_topic = self.get_parameter("camera_topic").value
        self._base_frame   = self.get_parameter("base_frame").value
        self._map_frame    = self.get_parameter("map_frame").value
        self._dist_thresh  = self.get_parameter("distance_threshold").value
        self._angle_thresh = self.get_parameter("angle_threshold").value
        self._sim_thresh   = self.get_parameter("similarity_threshold").value
        self._db_path      = self.get_parameter("db_path").value
        self._images_dir   = self.get_parameter("images_dir").value
        self._vlm_device   = self.get_parameter("vlm_device").value

        os.makedirs(os.path.dirname(os.path.abspath(self._db_path)), exist_ok=True)
        os.makedirs(self._images_dir, exist_ok=True)

        # ── TF ──────────────────────────────────────────────────────────────
        self._tf_buffer   = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        # ── State ────────────────────────────────────────────────────────────
        self._bridge            = CvBridge()
        self._latest_image_msg  = None          # most recent camera frame
        self._last_pose         = None          # (x, y, yaw) in map frame
        self._last_image_embed  = None          # CLIP embed of last captured KF
        self._anchor_count      = 0
        self._capture_queue: queue.Queue = queue.Queue(maxsize=5)
        self._shutdown_event    = threading.Event()

        # VLM and DB are loaded in a background thread to avoid blocking ROS2 init
        self._annotator = None
        self._db        = None

        # ── Publishers ───────────────────────────────────────────────────────
        self._marker_pub = self.create_publisher(
            MarkerArray, "/semslam/semantic_anchors", 10
        )
        self._status_pub = self.create_publisher(String, "/semslam/status", 10)

        # ── Subscribers ──────────────────────────────────────────────────────
        self._image_sub = self.create_subscription(
            Image, self._camera_topic, self._image_callback, 10
        )

        # ── Timers ───────────────────────────────────────────────────────────
        # Check whether to capture a new keyframe every 0.5 s
        self._check_timer = self.create_timer(0.5, self._check_keyframe)
        # Re-broadcast all markers every 5 s so RViz2 never loses them
        self._marker_timer = self.create_timer(5.0, self._republish_all_markers)

        # ── Background threads ───────────────────────────────────────────────
        self._worker_thread = threading.Thread(
            target=self._annotation_worker, daemon=True
        )
        threading.Thread(target=self._lazy_init, daemon=True).start()

        self.get_logger().info(
            f"SemanticMapper initialising — camera: {self._camera_topic}"
        )
        self.get_logger().info(
            "Loading VLM models in background (first run downloads ~2 GB)..."
        )

    # ── Initialisation ───────────────────────────────────────────────────────

    def _lazy_init(self):
        """Load VLM models and anchor database in a background thread."""
        try:
            from semslam.mapping.vlm_annotator import VLMAnnotator
            from semslam.mapping.anchor_database import AnchorDatabase

            device = None if self._vlm_device == "auto" else self._vlm_device
            self._annotator = VLMAnnotator(device=device)
            self._db = AnchorDatabase(self._db_path)
            self._anchor_count = self._db.count()

            self.get_logger().info(
                f"VLM ready — {self._anchor_count} anchors in existing DB"
            )
            self._publish_status("Ready — VLM loaded. Drive the robot to start mapping.")

            # Publish any anchors that existed before this run
            self._republish_all_markers()

            # Now start the annotation worker
            self._worker_thread.start()

        except Exception:
            self.get_logger().error("Failed to initialise VLM:")
            self.get_logger().error(traceback.format_exc())

    # ── ROS callbacks ────────────────────────────────────────────────────────

    def _image_callback(self, msg: Image):
        """Cache the most recent camera frame (non-blocking)."""
        self._latest_image_msg = msg

    def _check_keyframe(self):
        """
        Timer callback at 0.5 Hz.
        Decides whether the robot has moved far enough to warrant a new keyframe.
        """
        if self._annotator is None or self._db is None:
            return   # still loading
        if self._latest_image_msg is None:
            return   # no image yet

        pose = self._get_current_pose()
        if pose is None:
            return   # TF not yet available

        if self._last_pose is None:
            # First keyframe immediately on start
            self._enqueue_keyframe(pose, self._latest_image_msg)
            self._last_pose = pose
            return

        dist, angle = self._pose_delta(pose, self._last_pose)
        if dist >= self._dist_thresh or angle >= self._angle_thresh:
            if self._capture_queue.full():
                self.get_logger().warn(
                    "Capture queue full — VLM is falling behind. Dropping frame."
                )
                return
            self._enqueue_keyframe(pose, self._latest_image_msg)
            self._last_pose = pose

    # ── TF helpers ──────────────────────────────────────────────────────────

    def _get_current_pose(self):
        """Return (x, y, yaw) in map frame, or None if TF unavailable."""
        try:
            t = self._tf_buffer.lookup_transform(
                self._map_frame, self._base_frame, Time()
            )
        except TransformException:
            return None

        x = t.transform.translation.x
        y = t.transform.translation.y
        q = t.transform.rotation
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )
        return (x, y, yaw)

    @staticmethod
    def _pose_delta(a, b):
        """Returns (distance_m, angle_rad) between two (x, y, yaw) poses."""
        dist = math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)
        raw_diff = abs(a[2] - b[2])
        angle = min(raw_diff, 2 * math.pi - raw_diff)   # wrap to [0, π]
        return dist, angle

    # ── Keyframe capture ─────────────────────────────────────────────────────

    def _enqueue_keyframe(self, pose, image_msg: Image):
        try:
            self._capture_queue.put_nowait((pose, image_msg, time.time()))
        except queue.Full:
            pass

    # ── Annotation worker (background thread) ────────────────────────────────

    def _annotation_worker(self):
        self.get_logger().info("Annotation worker started")
        while not self._shutdown_event.is_set():
            try:
                item = self._capture_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            pose, image_msg, timestamp = item
            try:
                self._process_keyframe(pose, image_msg, timestamp)
            except Exception:
                self.get_logger().error("Keyframe processing error:")
                self.get_logger().error(traceback.format_exc())
        self.get_logger().info("Annotation worker stopped")

    def _process_keyframe(self, pose, image_msg: Image, timestamp: float):
        """Full VLM annotation pipeline for one keyframe (runs in worker thread)."""

        # Convert ROS Image → PIL
        try:
            cv_image = self._bridge.imgmsg_to_cv2(image_msg, desired_encoding="rgb8")
        except Exception as exc:
            self.get_logger().error(f"CvBridge error: {exc}")
            return
        pil_image = PILImage.fromarray(cv_image)

        # ── CLIP similarity check ─────────────────────────────────────────
        image_embed = self._annotator.embed_image(pil_image)
        if self._last_image_embed is not None:
            sim = self._annotator.cosine_similarity(image_embed, self._last_image_embed)
            if sim > self._sim_thresh:
                self.get_logger().debug(
                    f"Skipping keyframe — CLIP similarity {sim:.3f} > {self._sim_thresh}"
                )
                return

        # ── Save keyframe JPEG ────────────────────────────────────────────
        img_filename = os.path.join(
            self._images_dir, f"kf_{int(timestamp * 1000)}.jpg"
        )
        pil_image.save(img_filename, quality=85)

        # ── Moondream2 caption (slow: ~1–3 s on GPU) ─────────────────────
        self._publish_status(
            f"Annotating keyframe @ ({pose[0]:.1f}, {pose[1]:.1f})…"
        )
        caption    = self._annotator.caption(pil_image)
        text_embed = self._annotator.embed_text(caption)

        # ── Store in database ─────────────────────────────────────────────
        anchor_id = self._db.add_anchor(
            x=pose[0], y=pose[1], theta=pose[2],
            caption=caption,
            text_embed=text_embed,
            image_embed=image_embed,
            timestamp=timestamp,
            image_path=img_filename,
        )
        self._db.save()

        self._last_image_embed = image_embed
        self._anchor_count += 1

        self.get_logger().info(
            f"Anchor #{self._anchor_count} (id={anchor_id})"
            f" @ ({pose[0]:.2f}, {pose[1]:.2f}): {caption[:80]}…"
        )

        self._publish_anchor_marker(anchor_id, pose, caption)
        self._publish_status(
            f"#{self._anchor_count} @ ({pose[0]:.1f}, {pose[1]:.1f}): {caption[:60]}"
        )

    # ── RViz2 marker helpers ─────────────────────────────────────────────────

    def _make_sphere(self, uid: int, pose, ns: str) -> Marker:
        m = Marker()
        m.header.frame_id = self._map_frame
        m.header.stamp    = self.get_clock().now().to_msg()
        m.ns              = ns
        m.id              = uid
        m.type            = Marker.SPHERE
        m.action          = Marker.ADD
        m.pose.position.x = pose[0]
        m.pose.position.y = pose[1]
        m.pose.position.z = 0.1
        m.pose.orientation.w = 1.0
        m.scale           = Vector3(x=0.25, y=0.25, z=0.25)
        m.color           = ColorRGBA(r=0.0, g=0.8, b=0.2, a=0.85)
        m.lifetime.sec    = 0   # permanent until overwritten
        return m

    def _make_text(self, uid: int, pose, caption: str, ns: str) -> Marker:
        m = Marker()
        m.header.frame_id = self._map_frame
        m.header.stamp    = self.get_clock().now().to_msg()
        m.ns              = ns
        m.id              = uid
        m.type            = Marker.TEXT_VIEW_FACING
        m.action          = Marker.ADD
        m.pose.position.x = pose[0]
        m.pose.position.y = pose[1]
        m.pose.position.z = 0.5
        m.pose.orientation.w = 1.0
        m.scale.z         = 0.12   # text height in metres
        m.color           = ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.9)
        m.text            = caption[:60] + ("…" if len(caption) > 60 else "")
        m.lifetime.sec    = 0
        return m

    def _publish_anchor_marker(self, anchor_id: int, pose, caption: str):
        """Publish sphere + text markers for a single new anchor."""
        ns = "semslam_anchors"
        ma = MarkerArray()
        ma.markers.append(self._make_sphere(anchor_id * 2,     pose, ns))
        ma.markers.append(self._make_text(  anchor_id * 2 + 1, pose, caption, ns))
        self._marker_pub.publish(ma)

    def _republish_all_markers(self):
        """Re-publish every anchor from the DB (handles RViz2 reconnects)."""
        if self._db is None:
            return
        anchors = self._db.get_all_anchors()
        if not anchors:
            return
        ns = "semslam_anchors"
        ma = MarkerArray()
        for a in anchors:
            pose = (a.x, a.y, a.theta)
            ma.markers.append(self._make_sphere(a.id * 2,     pose, ns))
            ma.markers.append(self._make_text(  a.id * 2 + 1, pose, a.caption, ns))
        self._marker_pub.publish(ma)

    # ── Misc ─────────────────────────────────────────────────────────────────

    def _publish_status(self, msg: str):
        self._status_pub.publish(String(data=msg))

    def destroy_node(self):
        self.get_logger().info("SemanticMapper shutting down…")
        self._shutdown_event.set()
        if self._db is not None:
            self._db.save()
            self._db.close()
        super().destroy_node()


# ── Entry point ───────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = SemanticMapperNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

"""Adapter connecting existing YOLO detection and vehicle tracking for the live dashboard.

Implements pure tracking-based vehicle counting:
- Persistent tracking IDs across frames (IoU + Centroid matching)
- Cumulative unique vehicles = count of distinct tracking IDs seen in session
- Current vehicles = count of vehicles currently visible in the active frame
- Live lane-wise counts based on currently tracked vehicle positions (no line-crossing needed)
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vehicle_detection import detect_frame, load_model
from vehicle_detection.config import CLASS_COLORS
from vehicle_counting.tracker import get_center, calculate_distance
from congestion_prediction.congestion_classifier import classify_flow, get_thresholds


def calculate_iou(box1: Dict[str, int], box2: Dict[str, int]) -> float:
    """Calculate Intersection-over-Union between two bounding boxes."""
    x1 = max(box1["x1"], box2["x1"])
    y1 = max(box1["y1"], box2["y1"])
    x2 = min(box1["x2"], box2["x2"])
    y2 = min(box1["y2"], box2["y2"])
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    b1_area = (box1["x2"] - box1["x1"]) * (box1["y2"] - box1["y1"])
    b2_area = (box2["x2"] - box2["x1"]) * (box2["y2"] - box2["y1"])
    union = b1_area + b2_area - inter_area
    return (inter_area / union) if union > 0 else 0.0


class TrackingBasedCounter:
    """Maintains persistent vehicle tracks and session-wide unique vehicle counts."""

    def __init__(
        self,
        frame_width: int = 1920,
        frame_height: int = 1080,
        iou_threshold: float = 0.20,
        max_distance: float = 140.0,
        max_missed_frames: int = 15,
        lane_boundaries_x: Optional[List[int]] = None,
    ):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.iou_threshold = iou_threshold
        self.max_distance = max_distance
        self.max_missed_frames = max_missed_frames

        # Four horizontal lanes spanning the road width
        # Default division for 1920px width: [480, 960, 1440]
        self.lane_boundaries_x = lane_boundaries_x or [
            int(frame_width * 0.25),
            int(frame_width * 0.50),
            int(frame_width * 0.75),
        ]

        # Reset session state
        self.reset()

    def reset(self):
        """Reset all tracking IDs and counters for a clean video session."""
        self.next_id: int = 1
        self.active_tracks: Dict[int, Dict[str, Any]] = {}
        self.seen_unique_ids: Set[int] = set()
        self.id_to_class: Dict[int, str] = {}
        self.id_first_seen: Dict[int, float] = {}

    def get_lane_for_center(self, cx: float, cy: float) -> str:
        """Assign vehicle to one of 4 lanes based on its coordinates."""
        b = self.lane_boundaries_x
        if cx < b[0]:
            return "lane_1"
        elif cx < b[1]:
            return "lane_2"
        elif cx < b[2]:
            return "lane_3"
        return "lane_4"

    def update(self, detections: List[Dict[str, Any]], timestamp: float) -> List[Dict[str, Any]]:
        """Match detections against active tracks using IoU + Centroid fallback."""
        matched_track_ids: Set[int] = set()
        matched_det_indices: Set[int] = set()
        current_tracked_vehicles: List[Dict[str, Any]] = []

        # 1. Primary Association: Match by Bounding Box IoU
        for d_idx, det in enumerate(detections):
            best_iou = 0.0
            best_id = None
            for tid, trk in self.active_tracks.items():
                if tid in matched_track_ids:
                    continue
                # Ensure class match
                if trk["class"] != det["class"]:
                    continue
                iou = calculate_iou(det["bbox"], trk["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_id = tid

            if best_id is not None and best_iou >= self.iou_threshold:
                matched_track_ids.add(best_id)
                matched_det_indices.add(d_idx)
                center = get_center(det["bbox"])
                lane = self.get_lane_for_center(center[0], center[1])
                self.active_tracks[best_id].update({
                    "center": center,
                    "bbox": det["bbox"],
                    "missed": 0,
                    "last_seen": timestamp,
                    "lane": lane,
                })
                current_tracked_vehicles.append({
                    "id": best_id,
                    "class": det["class"],
                    "bbox": det["bbox"],
                    "center": center,
                    "lane": lane,
                })

        # 2. Secondary Association: Match remaining by Centroid Euclidean distance
        for d_idx, det in enumerate(detections):
            if d_idx in matched_det_indices:
                continue
            center = get_center(det["bbox"])
            best_dist = self.max_distance
            best_id = None
            for tid, trk in self.active_tracks.items():
                if tid in matched_track_ids:
                    continue
                if trk["class"] != det["class"]:
                    continue
                dist = calculate_distance(center, trk["center"])
                if dist < best_dist:
                    best_dist = dist
                    best_id = tid

            if best_id is not None:
                matched_track_ids.add(best_id)
                matched_det_indices.add(d_idx)
                lane = self.get_lane_for_center(center[0], center[1])
                self.active_tracks[best_id].update({
                    "center": center,
                    "bbox": det["bbox"],
                    "missed": 0,
                    "last_seen": timestamp,
                    "lane": lane,
                })
                current_tracked_vehicles.append({
                    "id": best_id,
                    "class": det["class"],
                    "bbox": det["bbox"],
                    "center": center,
                    "lane": lane,
                })

        # 3. New Vehicle Registration: Assign fresh persistent ID
        for d_idx, det in enumerate(detections):
            if d_idx in matched_det_indices:
                continue
            vid = self.next_id
            self.next_id += 1
            center = get_center(det["bbox"])
            lane = self.get_lane_for_center(center[0], center[1])

            self.active_tracks[vid] = {
                "id": vid,
                "class": det["class"],
                "bbox": det["bbox"],
                "center": center,
                "missed": 0,
                "first_seen": timestamp,
                "last_seen": timestamp,
                "lane": lane,
            }
            self.seen_unique_ids.add(vid)
            self.id_to_class[vid] = det["class"]
            self.id_first_seen[vid] = timestamp

            current_tracked_vehicles.append({
                "id": vid,
                "class": det["class"],
                "bbox": det["bbox"],
                "center": center,
                "lane": lane,
            })

        # 4. Age and Prune Inactive Tracks
        for tid in list(self.active_tracks.keys()):
            if tid not in matched_track_ids:
                self.active_tracks[tid]["missed"] += 1
                if self.active_tracks[tid]["missed"] > self.max_missed_frames:
                    del self.active_tracks[tid]

        return current_tracked_vehicles

    def get_cumulative_category_counts(self) -> Dict[str, int]:
        """Return cumulative counts of unique vehicles by category."""
        counts = {"cars": 0, "two_wheelers": 0, "buses": 0, "trucks": 0}
        mapping = {
            "car": "cars",
            "bus": "buses",
            "truck": "trucks",
            "motorcycle": "two_wheelers",
            "motorbike": "two_wheelers",
            "two_wheeler": "two_wheelers",
        }
        for _, cls_name in self.id_to_class.items():
            cat = mapping.get(cls_name.lower())
            if cat in counts:
                counts[cat] += 1
        return counts

    def get_current_category_counts(self, tracked_vehicles: List[Dict[str, Any]]) -> Dict[str, int]:
        """Return counts of currently visible vehicles by category."""
        counts = {"cars": 0, "two_wheelers": 0, "buses": 0, "trucks": 0}
        mapping = {
            "car": "cars",
            "bus": "buses",
            "truck": "trucks",
            "motorcycle": "two_wheelers",
            "motorbike": "two_wheelers",
            "two_wheeler": "two_wheelers",
        }
        for v in tracked_vehicles:
            cat = mapping.get(v["class"].lower())
            if cat in counts:
                counts[cat] += 1
        return counts


class VideoStreamProcessor:
    """Manages video capture, YOLO inference, tracking-based counting, and telemetry."""

    def __init__(
        self,
        video_path: str,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        process_every_n_frames: int = 2,
    ):
        self.video_path = Path(video_path)
        if not self.video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")

        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.process_every_n_frames = max(1, process_every_n_frames)

        self.cap: Optional[cv2.VideoCapture] = None
        self.fps: float = 25.0
        self.width: int = 1920
        self.height: int = 1080
        self.total_frames: int = 0
        self.counter: Optional[TrackingBasedCounter] = None
        self.model = None

    def open(self) -> Dict[str, Any]:
        """Open video stream and initialize tracker and YOLO model."""
        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {self.video_path}")

        raw_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = raw_fps if (raw_fps and math.isfinite(raw_fps) and raw_fps > 0) else 25.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self.counter = TrackingBasedCounter(
            frame_width=self.width,
            frame_height=self.height,
            iou_threshold=0.20,
            max_distance=140.0,
            max_missed_frames=15,
        )

        self.model = load_model()

        return {
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "total_frames": self.total_frames,
        }

    def close(self):
        """Release OpenCV video capture safely."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def annotate_frame(
        self,
        frame: np.ndarray,
        tracked_vehicles: List[Dict[str, Any]],
        detections: List[Dict[str, Any]],
        frame_id: int,
        timestamp: float,
        cumulative_count: int,
    ) -> np.ndarray:
        """Render lane divider lines, bounding boxes with persistent IDs, and HUD."""
        out = frame.copy()
        h, w = out.shape[:2]
        scale = max(0.5, min(w, h) / 1000)
        thick = max(1, int(round(scale * 2)))

        # 1. Draw subtle vertical lane dividers
        if self.counter:
            for lx in self.counter.lane_boundaries_x:
                cv2.line(out, (lx, 0), (lx, h), (70, 85, 110), 1, cv2.LINE_AA)

        # 2. Draw Tracked Vehicles with persistent IDs
        for veh in tracked_vehicles:
            bbox = veh["bbox"]
            v_id = veh["id"]
            v_class = veh["class"]
            lane = veh.get("lane", "")
            x1, y1 = int(bbox["x1"]), int(bbox["y1"])
            x2, y2 = int(bbox["x2"]), int(bbox["y2"])

            color = CLASS_COLORS.get(v_class, (0, 255, 128))
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)

            label = f"{v_class} #{v_id} ({lane})"
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.65, thick)
            top = max(y1 - th - base - 4, 0)
            cv2.rectangle(out, (x1, top), (x1 + tw + 6, top + th + base + 4), color, -1)
            cv2.putText(
                out,
                label,
                (x1 + 3, top + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale * 0.65,
                (10, 15, 30),
                thick,
                cv2.LINE_AA,
            )

        # 3. Heads-Up Display (HUD) Banner
        hud_bg_height = int(55 * scale) + 15
        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (w, hud_bg_height), (10, 17, 32), -1)
        cv2.addWeighted(overlay, 0.8, out, 0.2, 0, out)

        time_str = f"t={timestamp:.1f}s | Frame {frame_id}"
        hud_text = (
            f"TRAFFICVISION TRACKING | Active In-Frame: {len(tracked_vehicles)} | "
            f"Cumulative Unique: {cumulative_count} | {time_str}"
        )
        cv2.putText(
            out,
            hud_text,
            (16, int(32 * scale) + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale * 0.85,
            (240, 245, 255),
            thick,
            cv2.LINE_AA,
        )

        return out

    def process_frame(
        self,
        frame_id: int,
        frame: np.ndarray,
        prev_detections: list,
        prev_tracked: list,
    ) -> Tuple[np.ndarray, list, list, Dict[str, Any]]:
        """Process one frame with YOLO and Tracking-based Counter."""
        timestamp = (frame_id - 1) / self.fps
        is_inference_frame = (frame_id % self.process_every_n_frames == 0) or (frame_id == 1)

        if is_inference_frame:
            result = detect_frame(
                frame,
                frame_id=frame_id,
                timestamp=timestamp,
                model=self.model,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
            )
            detections = result["detections"]
            tracked_vehicles = self.counter.update(detections, timestamp)
        else:
            detections = prev_detections
            tracked_vehicles = prev_tracked

        cumulative_unique_count = len(self.counter.seen_unique_ids)
        current_in_frame_count = len(tracked_vehicles)

        annotated_bgr = self.annotate_frame(
            frame, tracked_vehicles, detections, frame_id, timestamp, cumulative_unique_count
        )
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        # Compute current lane counts (based on currently visible vehicles)
        current_lane_counts = {"lane_1": 0, "lane_2": 0, "lane_3": 0, "lane_4": 0}
        lane_category_breakdown = {
            "lane_1": {"cars": 0, "two_wheelers": 0, "buses": 0, "trucks": 0},
            "lane_2": {"cars": 0, "two_wheelers": 0, "buses": 0, "trucks": 0},
            "lane_3": {"cars": 0, "two_wheelers": 0, "buses": 0, "trucks": 0},
            "lane_4": {"cars": 0, "two_wheelers": 0, "buses": 0, "trucks": 0},
        }

        mapping = {
            "car": "cars",
            "bus": "buses",
            "truck": "trucks",
            "motorcycle": "two_wheelers",
            "motorbike": "two_wheelers",
            "two_wheeler": "two_wheelers",
        }

        for veh in tracked_vehicles:
            lane = veh.get("lane", "lane_1")
            if lane in current_lane_counts:
                current_lane_counts[lane] += 1
                cat = mapping.get(veh["class"].lower(), "cars")
                lane_category_breakdown[lane][cat] += 1

        # Calculate lane congestion levels using existing thresholds
        # Standard lane threshold: Free <= 10, Moderate <= 20
        # Flow rate estimated from current vehicle occupancy & velocity
        lane_dynamics = {}
        for l_name, l_count in current_lane_counts.items():
            # Estimated flow per minute based on active occupancy
            # In highway segments, active count of 1-3 is Free, 4-6 is Moderate, 7+ is Heavy
            l_flow_est = l_count * 3.5
            l_level = classify_flow(l_flow_est, lanes=1)
            lane_dynamics[l_name] = {
                "current_count": l_count,
                "flow_per_minute": round(l_flow_est, 1),
                "congestion_level": l_level,
                "categories": lane_category_breakdown[l_name],
            }

        overall_flow = current_in_frame_count * 3.5
        overall_level = classify_flow(overall_flow, lanes=4)

        telemetry = {
            "frame_id": frame_id,
            "timestamp": timestamp,
            "current_vehicles_count": current_in_frame_count,
            "cumulative_unique_count": cumulative_unique_count,
            "active_tracking_ids": [v["id"] for v in tracked_vehicles],
            "raw_detections_count": len(detections),
            "raw_detections": detections,
            "cumulative_categories": self.counter.get_cumulative_category_counts(),
            "current_categories": self.counter.get_current_category_counts(tracked_vehicles),
            "lane_dynamics": lane_dynamics,
            "current_lane_counts": current_lane_counts,
            "overall_flow_per_min": round(overall_flow, 1),
            "overall_congestion_level": overall_level,
            "towards_camera": current_lane_counts["lane_1"] + current_lane_counts["lane_2"],
            "away_from_camera": current_lane_counts["lane_3"] + current_lane_counts["lane_4"],
        }

        return annotated_rgb, detections, tracked_vehicles, telemetry

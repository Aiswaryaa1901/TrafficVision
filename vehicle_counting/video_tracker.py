
"""Member 2 - video vehicle tracking and counting runner."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import cv2

from vehicle_detection import detect_frame, load_model
from vehicle_counting.tracker import VehicleTracker

DEFAULT_VIDEO = PROJECT_ROOT / "sample_data" / "Traffic1.mp4"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "vehicle_counts.json"
META_NAME = "vehicle_counts_meta.json"
DEFAULT_FPS = 25.0

REFERENCE_WIDTH = 1920
REFERENCE_HEIGHT = 1080

# Initial line positions as percentages of the video frame.
# Adjust these after checking the preview.
LINE_Y_RATIO = 0.58
LEFT_START_X_RATIO = 0.03
LEFT_END_X_RATIO = 0.46
RIGHT_START_X_RATIO = 0.54
RIGHT_END_X_RATIO = 0.97


def build_directional_lines(frame_width, frame_height):
    """Create one counting segment for each direction."""
    y = int(frame_height * LINE_Y_RATIO)

    return [
        {
            "name": "towards_camera",
            "start": (
                int(frame_width * LEFT_START_X_RATIO),
                y,
            ),
            "end": (
                int(frame_width * LEFT_END_X_RATIO),
                y,
            ),
        },
        {
            "name": "away_from_camera",
            "start": (
                int(frame_width * RIGHT_START_X_RATIO),
                y,
            ),
            "end": (
                int(frame_width * RIGHT_END_X_RATIO),
                y,
            ),
        },
    ]


def fit_counting_geometry(tracker, frame_width, frame_height):
    """Rescale legacy geometry if it falls outside the video frame."""
    if tracker.counting_line_x >= frame_width:
        new_x = frame_width // 2
        print(
            f"WARNING: counting line x={tracker.counting_line_x} is outside "
            f"the {frame_width}px-wide frame; using x={new_x}."
        )
        tracker.counting_line_x = new_x

    if frame_height and max(tracker.lane_boundaries) >= frame_height:
        scale = frame_height / REFERENCE_HEIGHT
        scaled = [int(y * scale) for y in tracker.lane_boundaries]
        print(
            f"WARNING: lane boundaries do not fit the frame; "
            f"using {scaled}."
        )
        tracker.lane_boundaries = scaled


def get_direction_total(tracker, direction):
    """Get cumulative crossings for one directional group."""
    total = 0

    for lanes in tracker.minute_counts.values():
        counts = lanes.get(direction, {})
        total += sum(counts.values())

    return total


def write_outputs(
    tracker,
    output_path,
    video_path,
    fps,
    fps_assumed,
    frames_processed,
    completed,
    directional_lines=None,
):
    """Write vehicle counts and metadata."""
    duration = frames_processed / fps if fps else 0.0
    last_minute = int(max(duration - 1e-9, 0.0) // 60)

    if tracker.minute_counts:
        last_minute = max(last_minute, max(tracker.minute_counts))

    tracker.fill_missing_minutes(last_minute)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(tracker.export_minute_counts(), file, indent=4)

    meta = {
        "video_file": Path(video_path).name,
        "fps": fps,
        "fps_assumed": fps_assumed,
        "frames_processed": frames_processed,
        "duration_seconds": round(duration, 3),
        "last_minute_index": last_minute,
        "run_completed": completed,
        "counting_line_x": tracker.counting_line_x,
        "lane_boundaries": tracker.lane_boundaries,
        "directional_lines": directional_lines,
        "total_crossings": tracker.vehicle_count,
        "towards_camera_total": get_direction_total(
            tracker, "towards_camera"
        ),
        "away_from_camera_total": get_direction_total(
            tracker, "away_from_camera"
        ),
        "unmapped_class_crossings": tracker.unmapped_count,
    }

    with open(output_path.with_name(META_NAME), "w", encoding="utf-8") as file:
        json.dump(meta, file, indent=4)

    return output_path


def run(
    video_path,
    output_path=DEFAULT_OUTPUT,
    show=True,
    max_frames=None,
    directional=True,
):
    """Process a video and save vehicle counts."""
    video_path = Path(video_path)

    if not video_path.is_file():
        print(f"Error: video not found: {video_path}")
        return 2

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Error: Could not open video")
        return 3

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps_assumed = not (fps and fps > 0 and fps == fps)

    if fps_assumed:
        fps = DEFAULT_FPS
        print(f"WARNING: video reports no FPS; assuming {DEFAULT_FPS:g}.")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print("Video width:", frame_width)
    print("Video height:", frame_height)

    directional_lines = None

    if directional:
        directional_lines = build_directional_lines(
            frame_width, frame_height
        )

        tracker = VehicleTracker(directional_lines=directional_lines)

        print("\nDirectional counting enabled:")
        for line in directional_lines:
            print(
                f"{line['name']}: "
                f"{line['start']} -> {line['end']}"
            )
    else:
        tracker = VehicleTracker()

        if frame_width > 0:
            fit_counting_geometry(tracker, frame_width, frame_height)

        print("\nLegacy vertical-line counting enabled.")

    model = load_model()

    frame_id = 0
    completed = True

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame_id += 1

        if frame_id % 100 == 0:
            print("Processed frames:", frame_id)

        timestamp = (frame_id - 1) / fps

        result = detect_frame(
            frame,
            frame_id=frame_id,
            timestamp=timestamp,
            model=model,
        )

        tracked_vehicles = tracker.update(
            result["detections"], timestamp
        )

        if show:
            if directional:
                for line in directional_lines:
                    start = line["start"]
                    end = line["end"]

                    cv2.line(
                        frame, start, end, (0, 0, 255), 3
                    )

                    cv2.putText(
                        frame,
                        line["name"],
                        (start[0], max(start[1] - 12, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 255),
                        2,
                    )
            else:
                line_x = tracker.counting_line_x
                cv2.line(
                    frame,
                    (line_x, 0),
                    (line_x, frame.shape[0]),
                    (0, 0, 255),
                    3,
                )

            cv2.putText(
                frame,
                f"Total vehicles: {tracker.vehicle_count}",
                (30, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )

            if directional:
                towards = get_direction_total(
                    tracker, "towards_camera"
                )
                away = get_direction_total(
                    tracker, "away_from_camera"
                )

                cv2.putText(
                    frame,
                    f"Towards camera: {towards}",
                    (30, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2,
                )

                cv2.putText(
                    frame,
                    f"Away from camera: {away}",
                    (30, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2,
                )

            for vehicle in tracked_vehicles:
                bbox = vehicle["bbox"]

                x1 = int(bbox["x1"])
                y1 = int(bbox["y1"])
                x2 = int(bbox["x2"])
                y2 = int(bbox["y2"])

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2,
                )

                label = f"{vehicle['class']} ID: {vehicle['id']}"

                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

            try:
                cv2.imshow(
                    "TrafficVision - Directional Vehicle Tracking",
                    frame,
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    completed = False
                    break

            except cv2.error:
                print(
                    "WARNING: no display available; "
                    "continuing without preview."
                )
                show = False

        if max_frames is not None and frame_id >= max_frames:
            completed = False
            break

    cap.release()

    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass

    print("\nMINUTE-WISE VEHICLE COUNTS")

    for minute, lanes in sorted(tracker.minute_counts.items()):
        print(f"\nMinute {minute}")

        for lane, counts in lanes.items():
            print(f"{lane}: {counts}")

    output = write_outputs(
        tracker,
        output_path,
        video_path,
        fps,
        fps_assumed,
        frame_id,
        completed,
        directional_lines,
    )

    print("\nVehicle count JSON saved:", output)
    print("Total vehicles:", tracker.vehicle_count)

    if directional:
        print(
            "Towards camera:",
            get_direction_total(tracker, "towards_camera"),
        )
        print(
            "Away from camera:",
            get_direction_total(tracker, "away_from_camera"),
        )

    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="TrafficVision vehicle counting"
    )

    parser.add_argument(
        "video",
        nargs="?",
        default=str(DEFAULT_VIDEO),
        help="path to the traffic video",
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="where to write vehicle_counts.json",
    )

    parser.add_argument(
        "--no-show",
        action="store_true",
        help="do not open the preview window",
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="stop after this many frames",
    )

    parser.add_argument(
        "--legacy-line",
        action="store_true",
        help="use the original vertical counting line instead",
    )

    args = parser.parse_args(argv)

    return run(
        args.video,
        args.output,
        show=not args.no_show,
        max_frames=args.max_frames,
        directional=not args.legacy_line,
    )


if __name__ == "__main__":
    sys.exit(main())

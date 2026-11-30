
import math


def get_center(bbox):
    cx = (bbox["x1"] + bbox["x2"]) / 2
    cy = (bbox["y1"] + bbox["y2"]) / 2
    return cx, cy


def calculate_distance(center1, center2):
    x1, y1 = center1
    x2, y2 = center2
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def _orientation(a, b, c):
    return ((b[0] - a[0]) * (c[1] - a[1])
            - (b[1] - a[1]) * (c[0] - a[0]))


def _on_segment(a, b, p):
    return (
        min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
        and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])
    )


def segments_intersect(a, b, c, d):
    """Return True if movement segment AB crosses counting segment CD."""
    o1 = _orientation(a, b, c)
    o2 = _orientation(a, b, d)
    o3 = _orientation(c, d, a)
    o4 = _orientation(c, d, b)

    if ((o1 > 0 and o2 < 0 or o1 < 0 and o2 > 0)
            and (o3 > 0 and o4 < 0 or o3 < 0 and o4 > 0)):
        return True

    eps = 1e-9
    if abs(o1) < eps and _on_segment(a, b, c):
        return True
    if abs(o2) < eps and _on_segment(a, b, d):
        return True
    if abs(o3) < eps and _on_segment(c, d, a):
        return True
    if abs(o4) < eps and _on_segment(c, d, b):
        return True

    return False


class VehicleTracker:
    def __init__(
        self,
        counting_line_x=960,
        lane_boundaries=None,
        max_distance=50,
        max_missed=10,
        directional_lines=None,
    ):
        self.next_id = 1
        self.tracks = {}
        self.max_distance = max_distance
        self.max_missed = max_missed

        self.counted_ids = set()
        self.vehicle_count = 0
        self.counting_line_x = counting_line_x
        self.directional_lines = self._validate_directional_lines(
            directional_lines
        )

        self.minute_counts = {}
        self.unmapped_count = 0

        self.lane_boundaries = (
            list(lane_boundaries)
            if lane_boundaries is not None
            else [300, 459, 647]
        )

        self.vehicle_categories = {
            "cars": 0,
            "buses": 0,
            "trucks": 0,
            "two_wheelers": 0,
        }

        self.class_mapping = {
            "car": "cars",
            "bus": "buses",
            "truck": "trucks",
            "motorcycle": "two_wheelers",
            "motorbike": "two_wheelers",
            "two_wheeler": "two_wheelers",
        }

    @staticmethod
    def _validate_directional_lines(lines):
        if lines is None:
            return None

        validated = []
        names = set()

        for line in lines:
            name = line["name"]
            start = tuple(line["start"])
            end = tuple(line["end"])

            if name in names:
                raise ValueError(f"Duplicate directional line: {name}")
            if len(start) != 2 or len(end) != 2 or start == end:
                raise ValueError(f"Invalid line geometry: {name}")

            names.add(name)
            validated.append({
                "name": name,
                "start": start,
                "end": end,
            })

        if not validated:
            raise ValueError("directional_lines cannot be empty")

        return validated

    def _ensure_minute(self, minute):
        if minute not in self.minute_counts:
            if self.directional_lines is not None:
                lane_names = [line["name"] for line in self.directional_lines]
            else:
                lane_names = ["lane_1", "lane_2", "lane_3", "lane_4"]

            self.minute_counts[minute] = {
                name: self.vehicle_categories.copy()
                for name in lane_names
            }

    def fill_missing_minutes(self, last_minute):
        for minute in range(0, int(last_minute) + 1):
            self._ensure_minute(minute)

    def export_minute_counts(self):
        return [
            {"minute": minute, "lanes": lanes}
            for minute, lanes in sorted(self.minute_counts.items())
        ]

    def _find_crossed_lane(self, previous_center, current_center):
        if self.directional_lines is None:
            previous_x = previous_center[0]
            current_x = current_center[0]

            if previous_x > self.counting_line_x >= current_x:
                return self.get_lane(current_center[1])
            return None

        for line in self.directional_lines:
            if segments_intersect(
                previous_center,
                current_center,
                line["start"],
                line["end"],
            ):
                return line["name"]

        return None

    def count_crossing(self, vehicle_id, current_center, timestamp):
        if vehicle_id not in self.tracks:
            return

        if vehicle_id in self.counted_ids:
            return

        previous_center = self.tracks[vehicle_id]["previous_center"]
        lane = self._find_crossed_lane(previous_center, current_center)

        if lane is None:
            return

        self.vehicle_count += 1
        self.counted_ids.add(vehicle_id)

        minute = int(timestamp // 60)
        vehicle_class = self.tracks[vehicle_id]["class"].lower()
        category = self.class_mapping.get(vehicle_class)

        self._ensure_minute(minute)

        if category:
            self.minute_counts[minute][lane][category] += 1
        else:
            self.unmapped_count += 1

        print(
            f"Vehicle crossed: ID {vehicle_id}, "
            f"{lane}, Total: {self.vehicle_count}"
        )

    def update(self, detections, timestamp):
        tracked_vehicles = []
        matched_ids = set()

        try:
            timestamp = float(timestamp)
        except (TypeError, ValueError, OverflowError):
            return []

        if not math.isfinite(timestamp) or timestamp < 0:
            return []

        for detection in detections or []:
            if "bbox" not in detection or "class" not in detection:
                continue

            try:
                bbox = detection["bbox"]
                center = get_center(bbox)
                if not all(math.isfinite(v) for v in center):
                    continue
            except (KeyError, TypeError, ValueError):
                continue

            vehicle_id = None
            min_distance = self.max_distance

            for existing_id, track in self.tracks.items():
                if existing_id in matched_ids:
                    continue
                if track["class"] != detection["class"]:
                    continue

                distance = calculate_distance(center, track["center"])

                if distance < min_distance:
                    min_distance = distance
                    vehicle_id = existing_id

            if vehicle_id is None:
                vehicle_id = self.next_id
                self.next_id += 1
                previous_center = center
            else:
                previous_center = self.tracks[vehicle_id]["center"]

            matched_ids.add(vehicle_id)

            self.tracks[vehicle_id] = {
                "center": center,
                "previous_center": previous_center,
                "class": detection["class"],
                "missed": 0,
            }

            self.count_crossing(vehicle_id, center, timestamp)

            tracked_vehicles.append({
                "id": vehicle_id,
                "class": detection["class"],
                "bbox": bbox,
            })

        for vehicle_id in self.tracks:
            if vehicle_id not in matched_ids:
                self.tracks[vehicle_id]["missed"] += 1

        expired_ids = [
            vehicle_id
            for vehicle_id, track in self.tracks.items()
            if track["missed"] > self.max_missed
        ]

        for vehicle_id in expired_ids:
            del self.tracks[vehicle_id]

        return tracked_vehicles

    def get_lane(self, center_y):
        if center_y < self.lane_boundaries[0]:
            return "lane_1"
        elif center_y < self.lane_boundaries[1]:
            return "lane_2"
        elif center_y < self.lane_boundaries[2]:
            return "lane_3"
        return "lane_4"

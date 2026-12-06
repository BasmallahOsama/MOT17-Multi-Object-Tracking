
import cv2
import numpy as np

from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cosine


def calculate_iou_matrix(a, b):

    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))

    a = np.asarray(a)
    b = np.asarray(b)

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])

    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter = (
        np.maximum(0, x2-x1) *
        np.maximum(0, y2-y1)
    )

    area_a = (
        (a[:, 2]-a[:, 0]) *
        (a[:, 3]-a[:, 1])
    )

    area_b = (
        (b[:, 2]-b[:, 0]) *
        (b[:, 3]-b[:, 1])
    )

    union = (
        area_a[:, None] +
        area_b[None, :] -
        inter
    )

    return inter / np.maximum(union, 1e-9)


def appearance_feature(image, box):

    if image is None:
        return None

    h, w = image.shape[:2]

    x1, y1, x2, y2 = map(int, box)

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, max(x1+1, x2))
    y2 = min(h, max(y1+1, y2))

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2HSV
    )

    hist = cv2.calcHist(
        [hsv], [0, 1], None,
        [16, 8], [0, 180, 0, 256]
    ).flatten()

    return hist / max(np.linalg.norm(hist), 1e-9)


def box_state(box):

    x1, y1, x2, y2 = box

    return np.array([
        (x1+x2)/2,
        (y1+y2)/2,
        max(1, x2-x1),
        max(1, y2-y1)
    ], dtype=float)


class Track:

    def __init__(self, box, score, track_id, feature=None):

        self.box = np.array(box, dtype=float)
        self.score = float(score)
        self.id = track_id
        self.feature = feature

        self.age = 1
        self.hits = 1
        self.time_since_update = 0

        self.velocity = np.zeros(4)

    def predict(self):

        state = box_state(self.box) + self.velocity

        cx, cy, w, h = state

        self.box = np.array([
            cx-w/2,
            cy-h/2,
            cx+w/2,
            cy+h/2
        ])

        self.age += 1
        self.time_since_update += 1

    def update(self, box, score, feature=None):

        old = box_state(self.box)
        new = box_state(box)

        self.velocity = (
            0.7*self.velocity +
            0.3*(new-old)
        )

        self.box = np.array(box, dtype=float)
        self.score = float(score)

        self.hits += 1
        self.time_since_update = 0

        if feature is not None:

            if self.feature is None:
                self.feature = feature

            else:
                self.feature = (
                    0.8*self.feature +
                    0.2*feature
                )

                self.feature /= max(
                    np.linalg.norm(self.feature), 1e-9
                )


class MOTTracker:

    def __init__(
        self,
        method="sort",
        max_age=30,
        min_hits=2,
        iou_threshold=0.2,
        high_threshold=0.5,
        low_threshold=0.1
    ):

        self.method = method.lower()

        self.max_age = max_age
        self.min_hits = min_hits

        self.iou_threshold = iou_threshold

        self.high_threshold = high_threshold
        self.low_threshold = low_threshold

        self.tracks = []
        self.next_id = 1

        if self.method not in [
            "sort", "deepsort",
            "bytetrack", "boosttrack"
        ]:
            raise ValueError("Unknown tracker")

    def association_cost(
        self, tracks, boxes, scores, features
    ):

        ious = calculate_iou_matrix(
            [t.box for t in tracks],
            boxes
        )

        cost = 1 - ious

        if self.method == "deepsort":

            for i, track in enumerate(tracks):

                if track.feature is None:
                    continue

                for j, feature in enumerate(features):

                    if feature is None:
                        continue

                    distance = cosine(
                        track.feature,
                        feature
                    )

                    if np.isfinite(distance):

                        cost[i, j] = (
                            0.55*(1-ious[i, j]) +
                            0.45*distance
                        )

        elif self.method == "boosttrack":

            for i, track in enumerate(tracks):

                a = box_state(track.box)

                for j, box in enumerate(boxes):

                    b = box_state(box)

                    center_distance = np.linalg.norm(
                        (a[:2]-b[:2]) /
                        np.maximum(a[2:], b[2:])
                    )

                    shape_distance = abs(
                        np.log(
                            (a[2]/a[3]) /
                            (b[2]/b[3])
                        )
                    )

                    cost[i, j] = (
                        0.50*(1-ious[i, j]) +
                        0.25*min(center_distance, 2)/2 +
                        0.15*min(shape_distance, 2)/2 -
                        0.10*scores[j]
                    )

        return cost

    def associate(
        self, tracks, boxes, scores,
        features, max_cost
    ):

        if not tracks or len(boxes) == 0:

            return (
                [],
                list(range(len(tracks))),
                list(range(len(boxes)))
            )

        cost = self.association_cost(
            tracks, boxes, scores, features
        )

        rows, cols = linear_sum_assignment(cost)

        matches = []
        used_tracks = set()
        used_detections = set()

        for r, c in zip(rows, cols):

            if cost[r, c] <= max_cost:

                matches.append((r, c))

                used_tracks.add(r)
                used_detections.add(c)

        unmatched_tracks = [
            i for i in range(len(tracks))
            if i not in used_tracks
        ]

        unmatched_detections = [
            i for i in range(len(boxes))
            if i not in used_detections
        ]

        return (
            matches,
            unmatched_tracks,
            unmatched_detections
        )

    def update(self, detections, image=None):

        detections = np.asarray(
            detections, dtype=float
        ).reshape(-1, 5)

        for track in self.tracks:
            track.predict()

        boxes = detections[:, :4]
        scores = detections[:, 4]

        features = []

        if self.method == "deepsort":

            features = [
                appearance_feature(image, box)
                for box in boxes
            ]

        else:
            features = [None] * len(boxes)

        if self.method == "bytetrack":

            high = np.where(
                scores >= self.high_threshold
            )[0]

            low = np.where(
                (scores >= self.low_threshold) &
                (scores < self.high_threshold)
            )[0]

            matches, unmatched_tracks, unmatched_high = (
                self.associate(
                    self.tracks,
                    boxes[high],
                    scores[high],
                    [features[i] for i in high],
                    1-self.iou_threshold
                )
            )

            for ti, di in matches:

                idx = high[di]

                self.tracks[ti].update(
                    boxes[idx], scores[idx]
                )

            remaining = [
                self.tracks[i]
                for i in unmatched_tracks
            ]

            matches2, _, _ = self.associate(
                remaining,
                boxes[low],
                scores[low],
                [None] * len(low),
                0.85
            )

            for ti, di in matches2:

                original_track = unmatched_tracks[ti]
                detection_idx = low[di]

                self.tracks[original_track].update(
                    boxes[detection_idx],
                    scores[detection_idx]
                )

            new_detections = [
                high[i] for i in unmatched_high
            ]

        else:

            max_cost = (
                0.75 if self.method == "boosttrack"
                else 1-self.iou_threshold
            )

            matches, _, unmatched = self.associate(
                self.tracks,
                boxes,
                scores,
                features,
                max_cost
            )

            for ti, di in matches:

                self.tracks[ti].update(
                    boxes[di],
                    scores[di],
                    features[di]
                )

            new_detections = unmatched

        for idx in new_detections:

            if (
                self.method == "boosttrack"
                and scores[idx] < 0.20
            ):
                continue

            self.tracks.append(
                Track(
                    boxes[idx],
                    scores[idx],
                    self.next_id,
                    features[idx]
                )
            )

            self.next_id += 1

        self.tracks = [
            t for t in self.tracks
            if t.time_since_update <= self.max_age
        ]

        output = []

        for track in self.tracks:

            if track.time_since_update == 0:

                if (
                    track.hits >= self.min_hits
                    or track.age <= self.min_hits
                ):

                    output.append([
                        *track.box.tolist(),
                        track.id,
                        track.score
                    ])

        return np.asarray(
            output, dtype=float
        ).reshape(-1, 6)

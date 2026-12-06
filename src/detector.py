

from pathlib import Path
import pandas as pd
import cv2

from tqdm import tqdm
from ultralytics import YOLO

from .preprocessing import get_images


class PersonDetector:

    def __init__(
        self,
        weights="yolo11n.pt",
        device="cpu",
        confidence=0.15
    ):

        self.model = YOLO(weights)
        self.device = device
        self.confidence = confidence

    def detect(self, image):

        result = self.model.predict(
            source=image,
            classes=[0],
            conf=self.confidence,
            device=self.device,
            verbose=False
        )[0]

        detections = []

        if result.boxes is not None:

            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()

            for box, score in zip(boxes, scores):

                detections.append([
                    *box.tolist(),
                    float(score)
                ])

        return detections

    def process_sequence(
        self,
        sequence_path,
        output_path,
        force=False
    ):

        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if output_path.exists() and not force:
            print("Using cached detections")
            return

        images = get_images(sequence_path)

        rows = []

        for frame_id, image_path in enumerate(
            tqdm(images, desc="YOLO Detection"), 1
        ):

            image = cv2.imread(str(image_path))

            if image is None:
                continue

            detections = self.detect(image)

            for det in detections:

                rows.append([
                    frame_id,
                    *det
                ])

        df = pd.DataFrame(
            rows,
            columns=[
                "frame", "x1", "y1",
                "x2", "y2", "confidence"
            ]
        )

        df.to_csv(output_path, index=False)

        print("Saved:", output_path)
        print("Total detections:", len(df))

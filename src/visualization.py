
from pathlib import Path
import cv2
import pandas as pd

from tqdm import tqdm
from .preprocessing import get_images


def render_video(
    sequence_dir,
    tracks_file,
    output_file,
    fps=30
):

    tracks_file = Path(tracks_file)

    df = pd.read_csv(
        tracks_file,
        header=None,
        names=[
            "frame", "id", "x", "y",
            "w", "h", "score", "a", "b", "c"
        ]
    )

    grouped = {
        int(k): v
        for k, v in df.groupby("frame")
    }

    images = get_images(sequence_dir)

    first = cv2.imread(str(images[0]))

    height, width = first.shape[:2]

    output_file = Path(output_file)
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    writer = cv2.VideoWriter(
        str(output_file),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    for frame_id, image_path in enumerate(
        tqdm(images, desc="Rendering video"), 1
    ):

        image = cv2.imread(str(image_path))

        frame_tracks = grouped.get(
            frame_id,
            pd.DataFrame()
        )

        for _, row in frame_tracks.iterrows():

            x = int(row["x"])
            y = int(row["y"])

            w = int(row["w"])
            h = int(row["h"])

            track_id = int(row["id"])

            color = (
                (track_id*37) % 255,
                (track_id*17) % 255,
                (track_id*97) % 255
            )

            cv2.rectangle(
                image,
                (x, y),
                (x+w, y+h),
                color,
                2
            )

            cv2.putText(
                image,
                f"ID {track_id}",
                (x, max(20, y-8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        writer.write(image)

    writer.release()

    print("Video saved:", output_file)


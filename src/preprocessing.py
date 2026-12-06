
from pathlib import Path
import cv2
import pandas as pd

GT_COLUMNS = [
    "frame", "id", "x", "y", "width",
    "height", "confidence", "class", "visibility"
]

def get_sequences(data_dir):
    folder = Path(data_dir) / "train"

    if not folder.exists():
        raise FileNotFoundError(folder)

    return sorted(folder.glob("MOT17-*"))



def get_images(sequence_dir):
    folder = Path(sequence_dir) / "img1"

    images = list(folder.glob("*.jpg")) + list(folder.glob("*.png"))

    return sorted(
        images,
        key=lambda p: int(p.stem)
    )



def read_ground_truth(sequence_dir):
    path = Path(sequence_dir) / "gt" / "gt.txt"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(
        path,
        header=None,
        names=GT_COLUMNS
    )

    return df[
        (df["class"] == 1) &
        (df["confidence"] > 0)
    ].copy()


def validate_dataset(data_dir):
    sequences = get_sequences(data_dir)

    print("Sequences found:", len(sequences))

    for seq in sequences:

        images = get_images(seq)

        valid = 0
        invalid = 0

        for image_path in images:

            image = cv2.imread(str(image_path))

            if image is None:
                invalid += 1
            else:
                valid += 1

        print("\nSequence:", seq.name)
        print("Images:", len(images))
        print("Valid:", valid)
        print("Invalid:", invalid)

        print(
            "GT exists:",
            (seq / "gt" / "gt.txt").exists()
        )

    return sequences

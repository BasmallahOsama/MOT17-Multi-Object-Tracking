
import argparse
from pathlib import Path

import pandas as pd
import cv2

from tqdm import tqdm

from src.preprocessing import (
    validate_dataset,
    get_sequences,
    get_images
)

from src.detector import PersonDetector

from src.trackers import MOTTracker

from src.visualization import render_video

from src.evaluation import evaluate_sequence


def detect_sequence(args):

    sequence_path = (
        Path(args.data) /
        "train" /
        args.sequence
    )

    detector = PersonDetector(
        weights=args.weights,
        device=args.device,
        confidence=args.conf
    )

    output = (
        Path(args.out) /
        "detections" /
        f"{args.sequence}.csv"
    )

    detector.process_sequence(
        sequence_path,
        output,
        force=args.force
    )


def track_sequence(args):

    sequence_path = (
        Path(args.data) /
        "train" /
        args.sequence
    )

    detection_file = (
        Path(args.out) /
        "detections" /
        f"{args.sequence}.csv"
    )

    if not detection_file.exists():
        raise FileNotFoundError(
            "Run detection first!"
        )

    df = pd.read_csv(detection_file)

    grouped = {
        int(k): v[
            ["x1", "y1", "x2", "y2", "confidence"]
        ].to_numpy(float)
        for k, v in df.groupby("frame")
    }

    tracker = MOTTracker(
        method=args.tracker,
        max_age=args.max_age,
        min_hits=args.min_hits,
        iou_threshold=args.iou
    )

    images = get_images(sequence_path)

    results = []

    for frame_id, image_path in enumerate(
        tqdm(images, desc=args.tracker), 1
    ):

        image = cv2.imread(str(image_path))

        detections = grouped.get(
            frame_id,
            []
        )

        tracks = tracker.update(
            detections,
            image
        )

        for x1, y1, x2, y2, track_id, score in tracks:

            results.append([
                frame_id,
                int(track_id),
                x1,
                y1,
                x2-x1,
                y2-y1,
                score,
                -1,
                -1,
                -1
            ])

    output = (
        Path(args.out) /
        "tracks" /
        args.tracker /
        f"{args.sequence}.txt"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame(results).to_csv(
        output,
        index=False,
        header=False,
        float_format="%.2f"
    )

    print("Tracking saved:", output)


def video_sequence(args):

    sequence_path = (
        Path(args.data) /
        "train" /
        args.sequence
    )

    track_file = (
        Path(args.out) /
        "tracks" /
        args.tracker /
        f"{args.sequence}.txt"
    )

    video_file = (
        Path(args.out) /
        "videos" /
        args.tracker /
        f"{args.sequence}.mp4"
    )

    render_video(
        sequence_path,
        track_file,
        video_file
    )


def run_all(args):

    sequences = (
        [s.name for s in get_sequences(args.data)]
        if args.all_sequences
        else [args.sequence]
    )

    for sequence in sequences:

        print("\n======================")
        print("SEQUENCE:", sequence)
        print("======================")

        args.sequence = sequence

        detect_sequence(args)

        for tracker_name in args.trackers:

            args.tracker = tracker_name

            track_sequence(args)

            video_sequence(args)

        evaluate_sequence(
            args.data,
            sequence,
            args.out
        )


def main():

    parser = argparse.ArgumentParser(
        description="MOT17 Multi Object Tracking"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    def add_common_arguments(p):

        p.add_argument("--data", default="MOT17")
        p.add_argument("--out", default="outputs")

        p.add_argument(
            "--sequence",
            default="MOT17-02-FRCNN"
        )

        p.add_argument(
            "--device",
            default="cpu"
        )

        p.add_argument(
            "--weights",
            default="yolo11n.pt"
        )

        p.add_argument("--conf", type=float, default=0.15)

        p.add_argument("--force", action="store_true")

        p.add_argument("--max-age", type=int, default=30)

        p.add_argument("--min-hits", type=int, default=2)

        p.add_argument("--iou", type=float, default=0.2)

    check = subparsers.add_parser("check")

    check.add_argument(
        "--data",
        default="MOT17"
    )

    detect = subparsers.add_parser("detect")
    add_common_arguments(detect)

    track = subparsers.add_parser("track")
    add_common_arguments(track)

    track.add_argument(
        "--tracker",
        choices=[
            "sort",
            "deepsort",
            "bytetrack",
            "boosttrack"
        ],
        default="sort"
    )

    video = subparsers.add_parser("video")
    add_common_arguments(video)

    video.add_argument(
        "--tracker",
        choices=[
            "sort",
            "deepsort",
            "bytetrack",
            "boosttrack"
        ],
        default="sort"
    )

    evaluation = subparsers.add_parser("evaluate")

    evaluation.add_argument("--data", default="MOT17")
    evaluation.add_argument("--out", default="outputs")

    evaluation.add_argument(
        "--sequence",
        default="MOT17-02-FRCNN"
    )

    run = subparsers.add_parser("run")
    add_common_arguments(run)

    run.add_argument(
        "--trackers",
        nargs="+",
        default=[
            "sort",
            "deepsort",
            "bytetrack",
            "boosttrack"
        ],
        choices=[
            "sort",
            "deepsort",
            "bytetrack",
            "boosttrack"
        ]
    )

    run.add_argument(
        "--all-sequences",
        action="store_true"
    )

    args = parser.parse_args()

    if args.command == "check":

        validate_dataset(args.data)

    elif args.command == "detect":

        detect_sequence(args)

    elif args.command == "track":

        track_sequence(args)

    elif args.command == "video":

        video_sequence(args)

    elif args.command == "evaluate":

        evaluate_sequence(
            args.data,
            args.sequence,
            args.out
        )

    elif args.command == "run":

        run_all(args)


if __name__ == "__main__":
    main()

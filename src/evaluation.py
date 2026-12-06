
from pathlib import Path

import pandas as pd
import motmetrics as mm
import matplotlib.pyplot as plt


def evaluate_one(gt_path, prediction_path):

    gt = pd.read_csv(gt_path, header=None)
    pred = pd.read_csv(prediction_path, header=None)

    # Ground truth: pedestrian class = 1
    gt = gt[
        (gt.iloc[:, 6] > 0) &
        (gt.iloc[:, 7] == 1)
    ]

    accumulator = mm.MOTAccumulator(
        auto_id=True
    )

    frames = sorted(
        set(gt.iloc[:, 0]) |
        set(pred.iloc[:, 0])
    )

    for frame in frames:

        g = gt[gt.iloc[:, 0] == frame]
        p = pred[pred.iloc[:, 0] == frame]

        gt_boxes = g.iloc[:, 2:6].values
        pred_boxes = p.iloc[:, 2:6].values

        if len(g) and len(p):

            distance = mm.distances.iou_matrix(
                gt_boxes,
                pred_boxes,
                max_iou=0.5
            )

        else:
            import numpy as np
            distance = np.empty((len(g), len(p)))

        accumulator.update(
            g.iloc[:, 1].astype(int).tolist(),
            p.iloc[:, 1].astype(int).tolist(),
            distance
        )

    metrics = mm.metrics.create().compute(
        accumulator,
        metrics=[
            "mota",
            "idf1",
            "num_switches",
            "num_false_positives",
            "num_misses"
        ],
        name="MOT17"
    )

    result = metrics.iloc[0]

    return {
        "MOTA": result["mota"],
        "IDF1": result["idf1"],
        "ID_switches": result["num_switches"],
        "FP": result["num_false_positives"],
        "FN": result["num_misses"]
    }


def evaluate_sequence(
    data_dir,
    sequence,
    output_dir
):

    gt_path = (
        Path(data_dir) /
        "train" /
        sequence /
        "gt" /
        "gt.txt"
    )

    trackers = [
        "sort",
        "deepsort",
        "bytetrack",
        "boosttrack"
    ]

    rows = []

    for tracker in trackers:

        pred_path = (
            Path(output_dir) /
            "tracks" /
            tracker /
            f"{sequence}.txt"
        )

        if not pred_path.exists():
            print("Missing:", pred_path)
            continue

        if pred_path.stat().st_size == 0:
            print("Empty:", pred_path)
            continue

        result = evaluate_one(
            gt_path,
            pred_path
        )

        rows.append({
            "Tracker": tracker,
            **result
        })

    if not rows:
        print("No results to evaluate.")
        return

    df = pd.DataFrame(rows)

    metrics_dir = Path(output_dir) / "metrics"
    plots_dir = Path(output_dir) / "plots"

    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    csv_path = metrics_dir / f"{sequence}_metrics.csv"

    df.to_csv(csv_path, index=False)

    print("\nFINAL RESULTS")
    print(df.to_string(index=False))

    ax = df.set_index("Tracker")[
        ["MOTA", "IDF1"]
    ].plot(
        kind="bar",
        figsize=(10, 5),
        rot=0
    )

    ax.set_title(f"MOT17 - {sequence}")
    ax.set_ylabel("Score")
    ax.set_xlabel("Tracker")

    plt.tight_layout()

    plt.savefig(
        plots_dir / f"{sequence}_metrics.png",
        dpi=150
    )

    plt.close()

    print("\nMetrics saved:", csv_path)

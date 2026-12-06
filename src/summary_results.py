
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

metrics_dir = Path("outputs/metrics")

sequences = [
    "MOT17-02-FRCNN",
    "MOT17-04-FRCNN",
    "MOT17-05-FRCNN",
    "MOT17-09-FRCNN",
    "MOT17-10-FRCNN",
    "MOT17-11-FRCNN",
    "MOT17-13-FRCNN",
]

all_results = []

for sequence in sequences:
    file_path = metrics_dir / f"{sequence}_metrics.csv"

    if not file_path.exists():
        print("Missing:", file_path)
        continue

    df = pd.read_csv(file_path)
    df["Sequence"] = sequence
    all_results.append(df)

if not all_results:
    print("No metrics files found.")
else:
    combined = pd.concat(all_results, ignore_index=True)

    combined.to_csv(
        metrics_dir / "all_sequences_results.csv",
        index=False
    )

    summary = combined.groupby("Tracker")[
        ["MOTA", "IDF1", "ID_switches", "FP", "FN"]
    ].mean().reset_index()

    summary.to_csv(
        metrics_dir / "overall_summary.csv",
        index=False
    )

    print("\nOVERALL AVERAGE RESULTS")
    print(summary.to_string(index=False))

    ax = summary.set_index("Tracker")[
        ["MOTA", "IDF1"]
    ].plot(kind="bar", figsize=(10, 5), rot=0)

    ax.set_title("MOT17 - Average Tracking Performance")
    ax.set_ylabel("Average Score")
    ax.set_xlabel("Tracker")

    plt.tight_layout()
    plt.savefig(
        "outputs/plots/overall_comparison.png",
        dpi=150
    )
    plt.close()

    print("\nSummary saved:", metrics_dir / "overall_summary.csv")
    print("Plot saved: outputs/plots/overall_comparison.png")

# MOT17 Multi-Object Tracking

A Multi-Object Tracking (MOT) project using YOLO-based person detection and four tracking algorithms: SORT, DeepSORT, ByteTrack, and BoostTrack.

The project processes MOT17 video sequences, detects people, tracks their movements across frames, evaluates tracking performance, and generates visualization videos and performance reports.

## Project Overview

Multi-Object Tracking aims to detect and maintain consistent identities for multiple objects across video frames.

This project implements a complete tracking pipeline:

1. Video frame preprocessing.
2. Person detection using YOLO.
3. Multi-object tracking using four tracking algorithms.
4. Evaluation using MOT metrics.
5. Visualization and result generation.
6. Interactive results dashboard using Streamlit.

## Algorithms

The project compares four tracking algorithms:

- **SORT:** Simple Online and Realtime Tracking.
- **DeepSORT:** Tracking with appearance-based association using HSV color histograms in this implementation.
- **ByteTrack:** Tracking using high- and low-confidence detections.
- **BoostTrack:** A simplified implementation inspired by the BoostTrack approach.

**Note:** The tracker implementations are simplified project implementations and are not exact reproductions of all original research-paper implementations.

## Object Detection

YOLO11n is used for person detection.

- Detection class: Person (Class 0).
- Bounding boxes are extracted for each frame.
- Detection confidence scores are saved for tracking.

The model weights file (`yolo11n.pt`) is not included in this repository and must be provided separately.

## Dataset

The project uses the MOT17 benchmark dataset.

The dataset contains video sequences with annotated ground-truth bounding boxes and object identities.

The reported experiments cover seven sequences using the FRCNN detector variant:

- MOT17-02-FRCNN
- MOT17-04-FRCNN
- MOT17-05-FRCNN
- MOT17-09-FRCNN
- MOT17-10-FRCNN
- MOT17-11-FRCNN
- MOT17-13-FRCNN

The dataset is not included in this repository.

## Evaluation Metrics

The tracking algorithms are evaluated using:

- **MOTA:** Multiple Object Tracking Accuracy.
- **IDF1:** Identity F1 Score.
- **ID Switches:** Number of identity changes.
- **FP:** False Positives.
- **FN:** False Negatives.

## Experimental Results

Average results across the seven evaluated sequences:

| Tracker | MOTA | IDF1 | ID Switches | FP | FN |
|---|---:|---:|---:|---:|---:|
| BoostTrack | 0.3206 | 0.3780 | 225.29 | 1749.29 | 9107.57 |
| ByteTrack | **0.3590** | **0.4354** | **44.86** | **730.86** | 10403.86 |
| DeepSORT | 0.3174 | 0.3428 | 166.71 | 1861.71 | 9049.71 |
| SORT | 0.3150 | 0.4136 | 188.29 | 1861.71 | 9049.71 |

### Results Discussion

ByteTrack achieved the highest average MOTA and IDF1 and the lowest average number of identity switches among the evaluated trackers.

These values are unweighted averages of per-sequence metrics. They represent preliminary project evaluation results and should not be interpreted as official MOTChallenge benchmark scores.

## Project Structure

```text
MOT17_Full_Project/
│
├── src/
│   ├── preprocessing.py
│   ├── detector.py
│   ├── trackers.py
│   ├── evaluation.py
│   ├── visualization.py
│   └── summary_results.py
│
├── outputs/
│   ├── metrics/
│   └── plots/
│
├── main.py
├── app.py
├── convert_videos.py
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/BasmallahOsama/MOT17-Multi-Object-Tracking.git
cd MOT17-Multi-Object-Tracking
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset and model

- Download and extract the MOT17 dataset into the project directory under `MOT17/train/`.
- Place the YOLO11n model weights file (`yolo11n.pt`) in the project root directory.

## Usage

The main script provides different pipeline commands.

Check the dataset:

```bash
python main.py check
```

Run detection:

```bash
python main.py detect
```

Run tracking:

```bash
python main.py track
```

Generate tracking videos:

```bash
python main.py video
```

Evaluate tracking results:

```bash
python main.py evaluate
```

Run the complete pipeline:

```bash
python main.py run
```

## Streamlit Dashboard

The project includes an interactive dashboard for exploring tracking results.

Run the application:

```bash
streamlit run app.py
```

The dashboard provides:

- Sequence and tracker selection.
- Tracking video visualization.
- Performance metrics.
- Overall comparison charts.
- Project information.

## Limitations

- The reported experiments cover seven MOT17 FRCNN sequences.
- The tracking algorithms are simplified implementations.
- DeepSORT uses HSV histogram appearance features rather than a trained Re-Identification network.
- Evaluation is preliminary and does not fully implement the official MOTChallenge evaluation protocol.
- The reported averages are unweighted averages across sequences.
- Some generated tracking videos may be missing from the converted browser-compatible video set.

## Future Improvements

- Implement the original tracking algorithms more faithfully.
- Add a trained Re-Identification model.
- Evaluate on all MOT17 sequences and detector variants.
- Add HOTA and other tracking metrics.
- Improve detection and tracking performance.
- Expand the dashboard with additional visualizations.

## Technologies Used

- Python
- YOLO11
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Streamlit
- motmetrics
- Git and GitHub

## Author

**Basmallah Osama**

GitHub: [BasmallahOsama](https://github.com/BasmallahOsama)

---

*This project was developed for educational and research purposes as a Multi-Object Tracking system using the MOT17 benchmark.*


from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

# Read browser-compatible videos
VIDEO_DIR = BASE_DIR / "outputs" / "videos_browser"

METRICS_FILE = (
    BASE_DIR / "outputs" / "metrics" / "overall_summary.csv"
)

TRACKERS = {
    "sort": "SORT",
    "deepsort": "DeepSORT",
    "bytetrack": "ByteTrack",
    "boosttrack": "BoostTrack"
}

# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MOT17 Tracking Dashboard",
    page_icon="🏃",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 3. CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
    .stApp {
        background-color: #f4f7fc;
    }

    [data-testid="stSidebar"] {
        background-color: #14213d;
    }

    [data-testid="stSidebar"] * {
        color: white !important;
    }

    .main-title {
        font-size: 36px;
        font-weight: 800;
        color: #14213d;
        margin-bottom: 5px;
    }

    .subtitle {
        color: #64748b;
        font-size: 16px;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 22px;
        font-weight: 700;
        color: #14213d;
        margin-top: 15px;
        margin-bottom: 12px;
    }

    .winner-card {
        background: #eaf2ff;
        border: 1px solid #bfdbfe;
        border-radius: 14px;
        padding: 18px;
        color: #1e40af;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e2e8f0;
        padding: 15px;
        border-radius: 12px;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. LOAD METRICS
# ==========================================

@st.cache_data
def load_metrics():

    if not METRICS_FILE.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(METRICS_FILE)

    except Exception as error:
        st.error(f"Could not load metrics: {error}")
        return pd.DataFrame()


# ==========================================
# 5. LOAD VIDEOS
# ==========================================

def load_videos():

    result = {}

    for tracker in TRACKERS:

        folder = VIDEO_DIR / tracker

        if folder.exists():

            result[tracker] = {
                file.stem: file
                for file in folder.glob("*.mp4")
            }

        else:
            result[tracker] = {}

    return result


metrics = load_metrics()
videos = load_videos()


# ==========================================
# 6. HELPER: DISPLAY HTML TABLE
# ==========================================

def show_table(data):

    html = data.to_html(
        index=False,
        border=0,
        classes="results-table"
    )

    st.markdown("""
    <style>
        .results-table {
            width: 100%;
            border-collapse: collapse;
            background: white;
        }

        .results-table th {
            background: #e8eef9;
            color: #14213d;
            padding: 12px;
            text-align: center;
            border: 1px solid #dce4f0;
        }

        .results-table td {
            padding: 12px;
            text-align: center;
            border: 1px solid #dce4f0;
            color: #26354d;
        }

        .results-table tr:nth-child(even) {
            background: #f8faff;
        }
    </style>
    """, unsafe_allow_html=True)

    st.markdown(html, unsafe_allow_html=True)


# ==========================================
# 7. HELPER: DISPLAY CHART
# ==========================================

def show_chart(data, metric):

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(data["Tracker"], data[metric])

    ax.set_title(f"{metric} Comparison")
    ax.set_xlabel("Tracking Algorithm")
    ax.set_ylabel(metric)

    ax.grid(axis="y", alpha=0.25)

    plt.xticks(rotation=15)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


# ==========================================
# 8. SIDEBAR
# ==========================================

st.sidebar.markdown("# 🏃 MOT17")
st.sidebar.markdown("### Multi-Object Tracking")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "🏠 Dashboard",
        "📊 Results",
        "ℹ️ About"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Project Information**")
st.sidebar.caption("Dataset: MOT17")
st.sidebar.caption("Detection: YOLO")
st.sidebar.caption("Tracking Algorithms: 4")
st.sidebar.markdown("---")
st.sidebar.caption("MOT17 Tracking Project")


# ==========================================
# 9. DASHBOARD PAGE
# ==========================================

if page == "🏠 Dashboard":

    st.markdown(
        '<div class="main-title">'
        'MOT17 Tracking Dashboard'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Compare different tracking algorithms '
        'on pedestrian videos.'
        '</div>',
        unsafe_allow_html=True
    )

    # Find all sequences
    sequences = sorted({
        sequence
        for tracker_videos in videos.values()
        for sequence in tracker_videos
    })

    if not sequences:

        st.error("No converted videos were found.")

        st.write("Expected folder:")
        st.code(str(VIDEO_DIR))

        st.info(
            "Run convert_videos.py first to create "
            "browser-compatible videos."
        )

        st.stop()

    # Select sequence
    col1, col2 = st.columns(2)

    with col1:

        selected_sequence = st.selectbox(
            "📁 Select MOT17 Sequence",
            sequences
        )

    # Always show the four tracker choices
    with col2:

        selected_tracker = st.selectbox(
            "🎯 Select Tracking Algorithm",
            list(TRACKERS.keys()),
            format_func=lambda x: TRACKERS[x]
        )

    selected_label = TRACKERS[selected_tracker]

    st.markdown("---")

    # Video and project overview
    video_col, info_col = st.columns([1.7, 1])

    with video_col:

        st.markdown(
            '<div class="section-title">'
            '🎥 Tracking Visualization'
            '</div>',
            unsafe_allow_html=True
        )

        video_path = videos.get(
            selected_tracker, {}
        ).get(selected_sequence)

        if video_path and video_path.exists():

            try:

                video_bytes = video_path.read_bytes()

                st.video(
                    video_bytes,
                    format="video/mp4"
                )

            except Exception as error:

                st.error(f"Could not read video: {error}")

        else:

            st.warning(
                f"No {selected_label} video is available "
                f"for {selected_sequence}."
            )

            st.caption(
                f"Expected file: "
                f"{VIDEO_DIR / selected_tracker / (selected_sequence + '.mp4')}"
            )

        st.caption(
            f"Sequence: {selected_sequence} | "
            f"Algorithm: {selected_label}"
        )

    with info_col:

        st.markdown(
            '<div class="section-title">'
            '📌 Project Overview'
            '</div>',
            unsafe_allow_html=True
        )

        st.metric(
            "Available Sequences",
            len(sequences)
        )

        st.metric(
            "Tracking Algorithms",
            len(TRACKERS)
        )

        st.metric(
            "Selected Algorithm",
            selected_label
        )

        st.markdown("""
        <div class="winner-card">
            <b>Project Goal</b><br><br>
            Detect pedestrians and track their identities
            across video frames using different algorithms.
        </div>
        """, unsafe_allow_html=True)

    # Overall metrics
    st.markdown("---")

    st.markdown(
        '<div class="section-title">'
        '📊 Overall Performance'
        '</div>',
        unsafe_allow_html=True
    )

    if not metrics.empty and "Tracker" in metrics.columns:

        df = metrics.copy()

        df["Tracker"] = (
            df["Tracker"].astype(str).str.lower()
        )

        selected_row = df[
            df["Tracker"] == selected_tracker
        ]

        if not selected_row.empty:

            row = selected_row.iloc[0]

            metric_cols = st.columns(5)

            metric_names = [
                ("MOTA", "MOTA"),
                ("IDF1", "IDF1"),
                ("ID_switches", "ID Switches"),
                ("FP", "False Positives"),
                ("FN", "False Negatives")
            ]

            for col, (key, label) in zip(
                metric_cols, metric_names
            ):

                if key in df.columns:

                    value = row[key]

                    with col:

                        if key in ["MOTA", "IDF1"]:

                            st.metric(
                                label,
                                f"{float(value):.4f}"
                            )

                        else:

                            st.metric(
                                label,
                                f"{float(value):.2f}"
                            )

        else:

            st.warning(
                "No metrics found for this tracker."
            )

    else:

        st.warning(
            "Overall metrics file was not found."
        )


# ==========================================
# 10. RESULTS PAGE
# ==========================================

elif page == "📊 Results":

    st.markdown(
        '<div class="main-title">'
        'Performance Results'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Comparison of four tracking algorithms '
        'across seven MOT17 FRCNN sequences.'
        '</div>',
        unsafe_allow_html=True
    )

    if metrics.empty:

        st.error("Metrics file could not be loaded.")
        st.code(str(METRICS_FILE))
        st.stop()

    df = metrics.copy()

    if "Tracker" not in df.columns:

        st.error("Tracker column is missing.")
        st.stop()

    df["Tracker"] = df["Tracker"].map(
        lambda x: TRACKERS.get(
            str(x).lower(),
            str(x)
        )
    )

    st.markdown("### 📋 Overall Comparison Table")

    show_table(df)

    chart_options = [
        metric
        for metric in [
            "MOTA",
            "IDF1",
            "ID_switches",
            "FP",
            "FN"
        ]
        if metric in df.columns
    ]

    if chart_options:

        st.markdown("---")

        selected_metric = st.selectbox(
            "Choose Performance Metric",
            chart_options
        )

        st.markdown(
            f"### 📈 {selected_metric} Comparison"
        )

        show_chart(df, selected_metric)

    st.markdown("---")

    st.markdown("### 🏆 Best Overall Tracker")

    col1, col2 = st.columns(2)

    if "MOTA" in df.columns:

        mota_winner = df.loc[
            df["MOTA"].idxmax(), "Tracker"
        ]

        with col1:
            st.metric(
                "Highest MOTA",
                mota_winner
            )

    if "IDF1" in df.columns:

        idf1_winner = df.loc[
            df["IDF1"].idxmax(), "Tracker"
        ]

        with col2:
            st.metric(
                "Highest IDF1",
                idf1_winner
            )

    st.info(
        "Note: These are unweighted averages across "
        "seven sequences. They are preliminary evaluation "
        "results, not an official combined MOTChallenge evaluation."
    )


# ==========================================
# 11. ABOUT PAGE
# ==========================================

elif page == "ℹ️ About":

    st.markdown(
        '<div class="main-title">'
        'About the Project'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Multi-Object Tracking using the MOT17 dataset.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("### 🎯 Project Description")

    st.write("""
    The goal of this project is to detect and track multiple
    pedestrians across video frames and compare the performance
    of different Multi-Object Tracking algorithms.
    """)

    st.markdown("### ⚙️ Technologies Used")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("**Python**\n\nMain programming language")

    with col2:
        st.info("**YOLO**\n\nPedestrian detection")

    with col3:
        st.info("**Streamlit**\n\nInteractive web dashboard")

    st.markdown("### 🧠 Tracking Algorithms")

    st.write("""
    - **SORT:** Simple Online and Realtime Tracking
    - **DeepSORT:** Appearance-based tracking
    - **ByteTrack:** Tracking using detection confidence
    - **BoostTrack:** Enhanced tracking approach
    """)

    st.markdown("### 📏 Evaluation Metrics")

    st.write("""
    - MOTA
    - IDF1
    - ID Switches
    - False Positives (FP)
    - False Negatives (FN)
    """)

    st.markdown("### 📂 Dataset")

    st.write(
        "MOT17 — Seven FRCNN sequences used in the experiments."
    )

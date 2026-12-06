
from pathlib import Path
import subprocess
import imageio_ffmpeg

BASE_DIR = Path(__file__).resolve().parent

SOURCE_DIR = BASE_DIR / "outputs" / "videos"
OUTPUT_DIR = BASE_DIR / "outputs" / "videos_browser"

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

video_files = list(SOURCE_DIR.glob("*/*.mp4"))

print("Found videos:", len(video_files))

for video in video_files:

    tracker = video.parent.name

    output_folder = OUTPUT_DIR / tracker
    output_folder.mkdir(parents=True, exist_ok=True)

    output_video = output_folder / video.name

    print("Converting:", video.name, tracker)

    command = [
        ffmpeg,
        "-y",
        "-i", str(video),
        "-c:v", "libx264",
        "-preset", "fast",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        str(output_video)
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    if result.returncode == 0:
        print("SUCCESS:", output_video)
    else:
        print("FAILED:", video.name)
        print(result.stderr[-1000:])

print("Conversion finished!")

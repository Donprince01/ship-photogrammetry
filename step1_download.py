"""Step 1: download the videos in config.VIDEOS at the best available quality."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import config


def ffmpeg_dir():
    found = shutil.which("ffmpeg")
    if found:
        return str(Path(found).parent)
    links = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links"
    if (links / "ffmpeg.exe").exists():
        return str(links)
    for p in (Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages").glob("Gyan.FFmpeg*/*/bin/ffmpeg.exe"):
        return str(p.parent)
    sys.exit("ffmpeg not found (install with: winget install Gyan.FFmpeg)")


def main():
    config.VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    ff = ffmpeg_dir()
    for v in config.VIDEOS:
        vid = v["id"]
        if any(config.VIDEO_DIR.glob(f"{vid}.*")):
            print(f"[skip] {vid} already downloaded")
            continue
        cmd = [
            sys.executable, "-m", "yt_dlp",
            "-f", "bv*[height<=2160]+ba/b",   # best video up to 4K
            "--merge-output-format", "mp4",
            "--ffmpeg-location", ff,
            "-o", str(config.VIDEO_DIR / "%(id)s.%(ext)s"),
            f"https://www.youtube.com/watch?v={vid}",
        ]
        print("[get]", vid)
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"[warn] download failed for {vid}")


if __name__ == "__main__":
    main()

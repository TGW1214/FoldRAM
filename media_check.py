"""Optional playback check. Run python -B media_check.py with ffmpeg and ffprobe on PATH."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

from foldfast import build
from foldram import create
from foldserve import LocalFile


def run(tool, *args):
    binary = shutil.which(tool)
    if not binary:
        raise RuntimeError(f"{tool} is required for this optional test")
    env = {k: v for k, v in os.environ.items()
           if not k.lower().endswith("_proxy") and k.upper() != "FFREPORT"}
    env["NO_PROXY"] = "127.0.0.1"
    result = subprocess.run([binary, "-v", "error", *args], stdin=subprocess.DEVNULL,
                            capture_output=True, env=env, timeout=20,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise RuntimeError(f"{tool} failed with exit code {result.returncode}")
    return result.stdout


def decode(source, options):
    return run("ffmpeg", "-ss", "3", "-i", source, "-t", "1", *options, "pipe:1")


def pack_pair(source):
    archives = [source.with_suffix(source.suffix + ext) for ext in (".fram", ".frx")]
    create(source, archives[0])
    build(source, archives[1])
    return source.stat().st_size, archives


def check(pair, expected, options):
    size, archives = pair
    records = {}
    for archive in archives:
        with LocalFile(archive, cache_bytes=2 << 20) as service:
            duration = float(run("ffprobe", "-show_entries", "format=duration",
                                 "-of", "csv=p=0", service.url))
            actual = decode(service.url, options)
        if abs(duration - 5.0) > 0.001 or expected != actual:
            raise RuntimeError(f"Player output mismatch for {archive.name}")
        records[archive.suffix] = dict(archive_bytes=archive.stat().st_size,
                                       duration_s=duration, decoded_bytes=len(actual),
                                       sha256=hashlib.sha256(actual).hexdigest(),
                                       exact_match=True)
    return dict(source_bytes=size, expected_bytes=len(expected),
                expected_sha256=hashlib.sha256(expected).hexdigest(), readers=records)


def benchmark():
    result = dict(
        python=platform.python_version(), os=platform.platform(),
        ffmpeg=run("ffmpeg", "-version").decode().splitlines()[0],
        ffprobe=run("ffprobe", "-version").decode().splitlines()[0],
        seek_s=3, decoded_duration_s=1, cache_bytes=2 << 20,
        method="Pack each 5 s fixture, remove the original, probe and decode via loopback HTTP.",
    )
    with tempfile.TemporaryDirectory() as work:
        wav = Path(work) / "sample.wav"
        pcm = b"".join((i % 15000).to_bytes(2, "little") for i in range(240000))
        with wave.open(str(wav), "wb") as f:
            f.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
            f.writeframes(pcm)
        audio_pair = pack_pair(wav)
        wav.unlink()
        result["wav_pcm_s16le_mono_48000"] = check(audio_pair, pcm[288000:384000], ["-f", "s16le"])

        video = Path(work) / "sample.mp4"
        run("ffmpeg", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=5",
            "-an", "-c:v", "mpeg4", "-threads", "1", "-q:v", "4", "-g", "24",
            "-pix_fmt", "yuv420p", video)
        options = ["-pix_fmt", "yuv420p", "-f", "rawvideo"]
        reference = decode(video, options)
        if len(reference) != 24 * 320 * 180 * 3 // 2:
            raise RuntimeError("Unexpected number of frames in decoded video")
        video_pair = pack_pair(video)
        video.unlink()
        result["mp4_yuv420p_320x180_24fps"] = check(video_pair, reference, options)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Save a new JSON file instead of printing")
    args = parser.parse_args()
    report = json.dumps(benchmark(), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as out:
            print(report, file=out)
    else:
        print(report)

"""All ffmpeg / ffprobe work: extract, probe, fit, assemble, mux.

Nothing here loads audio into Python memory. Even a 2-hour video is only
ever handled as files on disk that ffmpeg streams through, so RAM use
stays small.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from .utils import atempo_filter

# Dubbed track format: 24 kHz mono WAV. edge-tts speaks at 24 kHz, and mono
# keeps a 2-hour intermediate file modest (~350 MB worst case, deleted with
# the cache). The final video gets AAC, which is what players expect.
SAMPLE_RATE = 24000


class ToolMissingError(RuntimeError):
    """Raised when ffmpeg/ffprobe is not installed, with install hints."""


def require_ffmpeg() -> None:
    """Fail early with a helpful message if ffmpeg/ffprobe is missing."""
    missing = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
    if missing:
        raise ToolMissingError(
            f"Missing required tool(s): {', '.join(missing)}.\n"
            "Install ffmpeg first:\n"
            "  Windows : winget install Gyan.FFmpeg   (then open a new terminal)\n"
            "  macOS   : brew install ffmpeg\n"
            "  Ubuntu  : sudo apt install ffmpeg\n"
            "Check it worked with:  ffmpeg -version"
        )


def _run(cmd: list[str], what: str) -> subprocess.CompletedProcess:
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        tail = "\n".join(result.stderr.strip().splitlines()[-8:])
        raise RuntimeError(f"ffmpeg failed while trying to {what}:\n{tail}")
    return result


def probe_duration(path: Path) -> float:
    """Duration of a media file in seconds (via ffprobe)."""
    result = _run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json", str(path),
        ],
        f"read the duration of {path.name}",
    )
    return float(json.loads(result.stdout)["format"]["duration"])


def has_video_stream(path: Path) -> bool:
    result = _run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0", str(path),
        ],
        f"inspect {path.name}",
    )
    return "video" in result.stdout


def extract_audio(video_path: Path, wav_path: Path) -> None:
    """Extract 16 kHz mono WAV — exactly what Whisper wants as input."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(video_path),
            "-vn", "-ac", "1", "-ar", "16000",
            "-c:a", "pcm_s16le", str(wav_path),
        ],
        "extract the audio track",
    )


def fit_clip(
    clip_path: Path,
    out_path: Path,
    window_seconds: float,
    speed: float,
) -> None:
    """Fit one TTS clip into its time window, in a single ffmpeg pass.

    Steps, in order: speed up if needed (``atempo`` keeps the pitch
    natural), pad with silence if the clip ends early (``apad``), then trim
    to exactly the window length (``atrim``) so the next line starts
    precisely on time. Output is normalised to 24 kHz mono WAV so every
    piece can be concatenated losslessly later.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    filters = []
    if abs(speed - 1.0) > 0.001:
        filters.append(atempo_filter(speed))
    filters += [
        "apad",  # silence after the speech if it finished early
        f"atrim=0:{window_seconds:.3f}",  # exact window length, no drift
        "asetpts=N/SR/TB",
        f"aresample={SAMPLE_RATE}",
    ]
    _run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(clip_path),
            "-af", ",".join(filters),
            "-ac", "1", "-c:a", "pcm_s16le", str(out_path),
        ],
        f"fit clip {clip_path.name} into its time slot",
    )


def make_silence(out_path: Path, seconds: float) -> None:
    """Create a silent WAV of an exact length (gaps before/between lines)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi",
            "-i", f"anullsrc=channel_layout=mono:sample_rate={SAMPLE_RATE}",
            "-t", f"{seconds:.3f}",
            "-c:a", "pcm_s16le", str(out_path),
        ],
        "create a silence gap",
    )


def concat_wavs(parts: list[Path], out_path: Path) -> None:
    """Join WAV pieces into one track with ffmpeg's concat demuxer.

    The pieces are already in timeline order (silence, line, silence,
    line, ...), each trimmed to its exact window, so the joined track is
    aligned with the original video from start to finish. Using the concat
    demuxer means ffmpeg streams the files; Python never holds the audio.
    """
    list_file = out_path.with_suffix(".concat.txt")
    # ffmpeg concat lists need single-quoted paths; escape embedded quotes.
    lines = [
        "file '{}'".format(str(p.resolve()).replace("'", "'\\''")) for p in parts
    ]
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "concat", "-safe", "0",
            "-i", str(list_file),
            "-c:a", "pcm_s16le", str(out_path),
        ],
        "assemble the full dubbed audio track",
    )


def mux(video_path: Path, dubbed_audio: Path, out_path: Path) -> str:
    """Combine the original picture with the dubbed audio.

    The video stream is copied as-is when possible (fast, zero quality
    loss). If the source codec/container refuses a copy, fall back to
    re-encoding with libx264. Returns which method was used.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    copy_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(video_path),
        "-i", str(dubbed_audio),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart",
        str(out_path),
    ]
    result = subprocess.run(copy_cmd, capture_output=True, text=True)
    if result.returncode == 0:
        return "stream-copy (video untouched)"

    _run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(video_path),
            "-i", str(dubbed_audio),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-c:a", "aac", "-b:a", "160k",
            "-movflags", "+faststart",
            str(out_path),
        ],
        "combine video and dubbed audio (re-encode fallback)",
    )
    return "re-encoded video (stream copy was not possible)"

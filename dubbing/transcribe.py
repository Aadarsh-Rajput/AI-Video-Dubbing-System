"""Transcribe + translate speech to English with Whisper, with timestamps.

Whisper does two jobs in one pass here: it recognises the original speech
(any language — it auto-detects) and, with ``task="translate"``, outputs
English text. Every segment carries the start/end time of the original
speech, which is what the dub is later aligned to.

Backend choice:
- ``faster-whisper`` is preferred: same models, much faster on CPU thanks
  to CTranslate2, and it streams segments instead of loading everything.
  That matters for a 2-hour video.
- ``openai-whisper`` is the fallback if faster-whisper is not installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from .models import Segment

ProgressFn = Callable[[str], None]


class TranscriptionError(RuntimeError):
    pass


def transcribe(
    audio_path: Path,
    model_size: str = "small",
    source_language: str | None = None,
    progress: ProgressFn = print,
) -> tuple[list[Segment], dict]:
    """Return (English segments with timestamps, info about the run)."""
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        progress("faster-whisper not found; trying openai-whisper instead...")
        return _transcribe_openai(audio_path, model_size, source_language, progress)
    return _transcribe_faster(audio_path, model_size, source_language, progress)


def _transcribe_faster(audio_path, model_size, source_language, progress):
    from faster_whisper import WhisperModel

    progress(
        f"Loading Whisper model '{model_size}' "
        "(first run downloads it once, then it is cached)..."
    )
    # int8 on CPU: roughly 2-4x faster than float32 with negligible
    # accuracy loss — the right trade-off for long videos on a laptop.
    model = WhisperModel(model_size, device="auto", compute_type="int8")

    segment_iter, info = model.transcribe(
        str(audio_path),
        task="translate",  # any language in -> English out
        language=source_language,  # None = auto-detect
        beam_size=5,
        vad_filter=True,  # skip long silences; fewer hallucinated lines
    )
    progress(
        f"Detected language: {info.language} "
        f"(confidence {info.language_probability:.0%}). Transcribing..."
    )

    segments: list[Segment] = []
    for seg in segment_iter:  # streamed one by one, not loaded all at once
        text = (seg.text or "").strip()
        if text:
            segments.append(Segment(start=float(seg.start), end=float(seg.end), text=text))
        if len(segments) % 100 == 0 and segments:
            progress(f"  ...{len(segments)} segments so far (at {seg.end:.0f}s)")

    meta = {
        "backend": "faster-whisper",
        "model": model_size,
        "detected_language": info.language,
        "language_probability": round(float(info.language_probability), 3),
    }
    return segments, meta


def _transcribe_openai(audio_path, model_size, source_language, progress):
    try:
        import whisper
    except ImportError as exc:
        raise TranscriptionError(
            "No Whisper backend is installed.\n"
            "Fix:  pip install -r requirements.txt\n"
            "(That installs faster-whisper, the recommended backend.)"
        ) from exc

    progress(f"Loading openai-whisper model '{model_size}'...")
    model = whisper.load_model(model_size)
    result = model.transcribe(
        str(audio_path),
        task="translate",
        language=source_language,
        fp16=False,  # CPU-safe
    )
    segments = [
        Segment(float(s["start"]), float(s["end"]), str(s["text"]).strip())
        for s in result.get("segments", [])
        if str(s["text"]).strip()
    ]
    meta = {
        "backend": "openai-whisper",
        "model": model_size,
        "detected_language": result.get("language"),
    }
    return segments, meta

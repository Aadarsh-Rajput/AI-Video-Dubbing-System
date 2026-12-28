"""Pure helper functions: no files, no network, no ffmpeg.

Everything here is plain logic so it can be unit-tested quickly
(see ``tests/test_utils.py``). The interesting decisions of the project —
how segments are merged and how speech is fitted into its time slot —
live here on purpose, where they are easy to read and test.
"""

from __future__ import annotations

import hashlib
import re

from .models import Segment

# Speech faster than this sounds rushed and unnatural, so we never speed a
# clip up beyond it (see ``compute_speed``).
DEFAULT_MAX_SPEED = 1.35


def clean_text(text: str) -> str:
    """Collapse whitespace and strip stray characters from a transcript line."""
    text = re.sub(r"\s+", " ", text or "").strip()
    return text.strip(" \t\r\n")


def merge_short_segments(
    segments: list[Segment],
    *,
    min_duration: float = 1.2,
    min_chars: int = 25,
    max_gap: float = 0.8,
    max_duration: float = 12.0,
    max_chars: int = 300,
) -> list[Segment]:
    """Merge very short segments into their neighbour.

    Whisper sometimes emits tiny fragments ("Yes.", "And then..."). Sending
    each fragment to text-to-speech on its own sounds choppy and wastes API
    calls, so a fragment is merged with the following segment when the gap
    between them is small. Merging stops before a segment gets too long,
    because very long lines are hard to fit back into their time slot.

    Empty / silent segments (no text) are dropped.
    """
    cleaned = [
        Segment(s.start, s.end, clean_text(s.text))
        for s in segments
        if clean_text(s.text) and s.end > s.start
    ]
    cleaned.sort(key=lambda s: s.start)

    merged: list[Segment] = []
    for seg in cleaned:
        if merged:
            prev = merged[-1]
            gap = seg.start - prev.end
            prev_is_short = prev.duration < min_duration or len(prev.text) < min_chars
            combined_duration = seg.end - prev.start
            combined_chars = len(prev.text) + 1 + len(seg.text)
            if (
                prev_is_short
                and gap <= max_gap
                and combined_duration <= max_duration
                and combined_chars <= max_chars
            ):
                merged[-1] = Segment(
                    start=prev.start,
                    end=seg.end,
                    text=f"{prev.text} {seg.text}",
                )
                continue
        merged.append(seg)
    return merged


def segment_windows(
    segments: list[Segment], total_duration: float
) -> list[tuple[float, float]]:
    """Return the time window each dubbed line may occupy: (start, length).

    A line may use its own slot *plus* the silence after it, up to the
    moment the next line starts. That extra room is free — nobody is
    speaking then — and it means we rarely have to speed speech up much.
    The last line may run to the end of the video.
    """
    windows: list[tuple[float, float]] = []
    for i, seg in enumerate(segments):
        window_end = segments[i + 1].start if i + 1 < len(segments) else total_duration
        window_end = max(window_end, seg.end)  # never shrink below the slot
        windows.append((seg.start, max(0.1, window_end - seg.start)))
    return windows


def compute_speed(
    clip_duration: float,
    slot_duration: float,
    max_speed: float = DEFAULT_MAX_SPEED,
) -> float:
    """How much to speed up a TTS clip so it fits its slot (1.0 = unchanged).

    - Clip already fits  -> 1.0. We pad the leftover with silence instead of
      slowing the voice down, because slowed-down speech sounds worse than a
      short pause, and pauses are natural.
    - Clip is too long   -> speed up by exactly the needed ratio, but never
      beyond ``max_speed`` (default 1.35x). Past that, speech sounds rushed
      and robotic; a rare slight trim at the very end is the lesser evil and
      is counted in the run report so it is never silent data loss.
    """
    if clip_duration <= 0 or slot_duration <= 0:
        return 1.0
    if clip_duration <= slot_duration:
        return 1.0
    return min(clip_duration / slot_duration, max_speed)


def atempo_filter(speed: float) -> str:
    """Build an ffmpeg ``atempo`` filter string for a speed factor.

    A single ``atempo`` only accepts 0.5–100 in modern ffmpeg (0.5–2.0 in
    old versions), so chain factors to stay safe on any version.
    """
    if speed <= 0:
        raise ValueError("speed must be positive")
    parts: list[str] = []
    remaining = speed
    while remaining > 2.0:
        parts.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        parts.append("atempo=0.5")
        remaining /= 0.5
    parts.append(f"atempo={remaining:.4f}")
    return ",".join(parts)


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as an SRT timestamp: ``HH:MM:SS,mmm``."""
    if seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def segments_to_srt(segments: list[Segment]) -> str:
    """Render segments as a SubRip (.srt) subtitle file."""
    blocks = []
    for i, seg in enumerate(segments, start=1):
        blocks.append(
            f"{i}\n"
            f"{format_srt_timestamp(seg.start)} --> {format_srt_timestamp(seg.end)}\n"
            f"{clean_text(seg.text)}\n"
        )
    return "\n".join(blocks)


def cache_key(*parts: object) -> str:
    """Stable short hash used to name cached files (TTS clips, fitted clips)."""
    joined = "|".join(str(p) for p in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:20]


def format_duration(seconds: float) -> str:
    """Human-friendly duration, e.g. ``1h 05m 09s`` or ``42.3s``."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"

"""Synthesise English speech for each segment with edge-tts.

edge-tts uses Microsoft Edge's neural voices: free, no API key, and far
more natural than older robotic TTS. It needs an internet connection.

Three practical details:
- Limited concurrency (default 4 at a time): a 2-hour video can have
  1,000+ segments; firing all requests at once would get throttled.
- Retries with backoff: individual requests occasionally fail; one failed
  line should not kill a multi-hour job.
- Caching: each clip is stored under a hash of (voice + text). Re-running
  after a crash, or tweaking a later stage, reuses every clip already made.
"""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

from .models import Segment
from .utils import cache_key

DEFAULT_VOICE = "en-US-AriaNeural"


class TTSError(RuntimeError):
    pass


def clip_path_for(cache_dir: Path, voice: str, text: str) -> Path:
    return cache_dir / f"{cache_key(voice, text)}.mp3"


async def _synthesise_one(
    text: str,
    voice: str,
    out_path: Path,
    semaphore: asyncio.Semaphore,
    on_done=None,
) -> None:
    import edge_tts

    if out_path.exists() and out_path.stat().st_size > 0:
        if on_done:
            on_done()
        return  # cached from an earlier run

    async with semaphore:
        # Another task may have completed this exact clip while we waited.
        if out_path.exists() and out_path.stat().st_size > 0:
            if on_done:
                on_done()
            return

        last_error: Exception | None = None
        for attempt in range(3):
            # A unique temporary name prevents duplicate lines (or retries)
            # from writing to and renaming the same file at the same time.
            # That collision raises WinError 32 on Windows.
            tmp_path = out_path.with_name(
                f"{out_path.stem}.{uuid.uuid4().hex}.tmp.mp3"
            )
            try:
                communicate = edge_tts.Communicate(text, voice)
                await communicate.save(str(tmp_path))
                if tmp_path.stat().st_size == 0:
                    raise TTSError("edge-tts returned an empty audio file")
                if out_path.exists() and out_path.stat().st_size > 0:
                    tmp_path.unlink(missing_ok=True)
                else:
                    tmp_path.replace(out_path)  # only publish complete files
                if on_done:
                    on_done()
                return
            except Exception as exc:  # network hiccups, throttling, ...
                last_error = exc
                tmp_path.unlink(missing_ok=True)
                await asyncio.sleep(2**attempt)  # 1s, 2s, 4s backoff
        raise TTSError(
            f"Text-to-speech failed after 3 attempts for line: {text[:80]!r}\n"
            f"Last error: {last_error}\n"
            "Check your internet connection and re-run — finished lines are "
            "cached, so the re-run picks up where this one stopped."
        )


async def _synthesise_all(
    segments: list[Segment], voice: str, cache_dir: Path, concurrency: int
) -> list[Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(max(1, concurrency))
    paths = [clip_path_for(cache_dir, voice, seg.text) for seg in segments]

    # The same line can occur several times in a lecture. Voice each unique
    # clip once and reuse it for every occurrence; running duplicates in
    # parallel makes them fight over the same cache file on Windows.
    unique_jobs: dict[Path, list] = {}
    for seg, path in zip(segments, paths):
        if path in unique_jobs:
            unique_jobs[path][2] += 1
        else:
            unique_jobs[path] = [seg.text, path, 1]

    done_count = 0

    def make_on_done(count: int):
        def on_done() -> None:
            nonlocal done_count
            done_count += count
            if done_count % 50 < count:
                print(f"  ...{done_count}/{len(segments)} lines voiced")

        return on_done

    jobs = list(unique_jobs.values())
    tasks = [
        _synthesise_one(text, voice, path, semaphore, make_on_done(count))
        for text, path, count in jobs
    ]
    # Let every task settle (finished lines stay cached for the re-run),
    # then report the first failure instead of abandoning tasks mid-flight.
    results = await asyncio.gather(*tasks, return_exceptions=True)
    failures = [r for r in results if isinstance(r, BaseException)]
    voiced_segments = sum(
        count
        for (_text, _path, count), result in zip(jobs, results)
        if not isinstance(result, BaseException)
    )
    print(f"  ...{voiced_segments}/{len(segments)} lines voiced")
    if failures:
        raise failures[0]
    return paths


def synthesise_segments(
    segments: list[Segment],
    voice: str,
    cache_dir: Path,
    concurrency: int = 4,
) -> list[Path]:
    """Voice every segment; returns clip paths in segment order."""
    try:
        import edge_tts  # noqa: F401
    except ImportError as exc:
        raise TTSError(
            "edge-tts is not installed.\nFix:  pip install -r requirements.txt"
        ) from exc
    if not segments:
        return []
    return asyncio.run(_synthesise_all(segments, voice, cache_dir, concurrency))
